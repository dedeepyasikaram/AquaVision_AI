"""Django views for AquaVision AI."""

import datetime
import ipaddress
import json
import logging
import os
import uuid
from functools import wraps

import pandas as pd
from django.conf import settings
from django.contrib import messages
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required
from django.contrib.auth.models import User
from django.core.files.base import ContentFile
from django.core.files.storage import default_storage
from django.db.models import Avg, Q
from django.http import FileResponse, HttpResponse, HttpResponseForbidden, JsonResponse
from django.shortcuts import redirect, render
from django.utils.cache import patch_cache_control
from django.utils.http import url_has_allowed_host_and_scheme
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_GET, require_POST
from PIL import Image, UnidentifiedImageError

from .forms import (
    AdminLoginForm,
    CloudDatasetUploadForm,
    IoTDatasetUploadForm,
    ThingSpeakForm,
    UserLoginForm,
    UserRegistrationForm,
    WaterPredictionForm,
)
from .ip_camera import IPCameraError, camera_service
from .ml_prediction import generate_and_train, get_ml_model
from .models import IoTSensorReading, UserProfile, WaterPrediction
from .services import (
    SAFE_RANGES,
    build_result_context,
    create_prediction_record,
    ensure_sample_image,
    generate_instant_location_clarity,
    resolve_col,
    safe_float,
    save_image_or_webcam,
)

logger = logging.getLogger(__name__)


def staff_required(view_func):
    """Require authenticated staff/admin user, redirecting otherwise to admin_login."""

    @wraps(view_func)
    def _wrapped(request, *args, **kwargs):
        if not request.user.is_authenticated or not request.user.is_staff:
            messages.warning(request, "Admin login required to access this page.")
            return redirect("water_quality:admin_login")
        return view_func(request, *args, **kwargs)

    return _wrapped


def home(request):
    total_scans = WaterPrediction.objects.count()
    safe_scans = WaterPrediction.objects.filter(clarity_valid=True).count()
    unsafe_scans = total_scans - safe_scans
    latest = WaterPrediction.objects.order_by("-id").first()
    return render(
        request,
        "home.html",
        {
            "total": total_scans,
            "safe": safe_scans,
            "unsafe": unsafe_scans,
            "latest": latest,
        },
    )


def about(request):
    return render(
        request,
        "about.html",
        {
            "iot_api_key": settings.IOT_API_KEY,
            "safe_ranges": SAFE_RANGES,
        },
    )


def register_view(request):
    if request.method == "POST":
        form = UserRegistrationForm(request.POST)
        if form.is_valid():
            name = form.cleaned_data["name"].strip()
            email = form.cleaned_data["email"].strip().lower()
            password = form.cleaned_data["password"]
            user = User.objects.create_user(
                username=email,
                email=email,
                password=password,
                first_name=name,
            )
            UserProfile.objects.create(user=user, full_name=name, role="user")
            messages.success(request, "User registration successful! Please login.")
            return redirect("water_quality:login")
        for field_errors in form.errors.values():
            for err in field_errors:
                messages.error(request, err)
    else:
        form = UserRegistrationForm()
    return render(request, "signup.html", {"form": form})


def login_view(request):
    if request.method == "POST":
        form = UserLoginForm(request.POST)
        if form.is_valid():
            email = form.cleaned_data["email"].strip().lower()
            password = form.cleaned_data["password"]
            matched_user = User.objects.filter(email__iexact=email).first()
            user = None
            if matched_user is not None:
                user = authenticate(request, username=matched_user.username, password=password)
            if user is None:
                user = authenticate(request, username=email, password=password)
            if user is not None and user.is_active:
                login(request, user)
                next_url = request.POST.get("next") or request.GET.get("next")
                if next_url and url_has_allowed_host_and_scheme(next_url, allowed_hosts={request.get_host()}):
                    return redirect(next_url)
                return redirect("water_quality:user_dashboard")
        messages.error(request, "Invalid user email or password.")
    else:
        form = UserLoginForm()
    return render(request, "login.html", {"form": form})


def logout_view(request):
    logout(request)
    messages.info(request, "You have been logged out.")
    return redirect("water_quality:home")


def admin_login_view(request):
    if request.method == "POST":
        form = AdminLoginForm(request.POST)
        if form.is_valid():
            username = form.cleaned_data["username"].strip()
            password = form.cleaned_data["password"]
            user = authenticate(request, username=username, password=password)
            if user is not None and user.is_active and user.is_staff:
                login(request, user)
                next_url = request.POST.get("next") or request.GET.get("next")
                if next_url and url_has_allowed_host_and_scheme(next_url, allowed_hosts={request.get_host()}):
                    return redirect(next_url)
                return redirect("water_quality:admin_dashboard")
        messages.error(request, "Invalid Admin Credentials (Default: admin / admin123)")
    else:
        form = AdminLoginForm()
    return render(request, "admin_login.html", {"form": form})


@staff_required
def admin_dashboard(request):
    get_ml_model()
    df = pd.read_csv(settings.DATASET_PATH)
    records = df.head(50).to_dict(orient="records")
    stats = {
        "total_rows": len(df),
        "clear_count": int((df["Clarity_Status"] == "Clear").sum()) if "Clarity_Status" in df.columns else 0,
        "moderate_count": int((df["Clarity_Status"] == "Moderate").sum()) if "Clarity_Status" in df.columns else 0,
        "turbid_count": int((df["Clarity_Status"] == "Turbid").sum()) if "Clarity_Status" in df.columns else 0,
        "total_users": User.objects.count(),
        "total_predictions": WaterPrediction.objects.count(),
        "total_iot_readings": IoTSensorReading.objects.count(),
    }
    recent_admin = WaterPrediction.objects.order_by("-id")[:10]
    latest_sensors = IoTSensorReading.objects.order_by("-id")[:6]
    return render(
        request,
        "admin_dashboard.html",
        {
            "records": records,
            "stats": stats,
            "recent_predictions": recent_admin,
            "latest_sensors": latest_sensors,
            "iot_api_key": settings.IOT_API_KEY,
        },
    )


@staff_required
@require_POST
def admin_predict(request):
    location_name = request.POST.get("location_name") or "Admin IOT Sensor Point"
    area_type = request.POST.get("area_type") or "District"
    village_street = request.POST.get("village_street") or "Admin Station"
    district_name = request.POST.get("district_name") or "Bapatla"
    state_name = request.POST.get("state_name") or "Andhra Pradesh"

    turbidity_raw = request.POST.get("Water_Turbidity_NTU")
    turbidity = safe_float(turbidity_raw, None) if turbidity_raw and turbidity_raw.strip() != "" else None
    ph = safe_float(request.POST.get("Water_pH"), 7.2)
    tds = safe_float(request.POST.get("TDS_mg_L"), 250.0)
    temp = safe_float(request.POST.get("Water_Temperature_C"), 27.5)
    lat = safe_float(request.POST.get("Latitude"), 16.0850)
    lon = safe_float(request.POST.get("Longitude"), 80.1650)
    timestamp = request.POST.get("Timestamp") or datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    try:
        image_filename, saved_path, original_filename, is_webcam, has_real_image, media_mode = save_image_or_webcam(
            request.POST,
            request.FILES,
            default_label="admin_iot_sample.png",
            clarity_hint="Clear" if (turbidity is None or turbidity <= 5.0) else "Turbid",
        )
    except ValueError as exc:
        messages.error(request, str(exc))
        return redirect("water_quality:admin_dashboard")

    pred = create_prediction_record(
        user=request.user,
        user_email=request.user.email or "admin@system.in",
        location_name=location_name,
        area_type=area_type,
        village_street=village_street,
        district_name=district_name,
        state_name=state_name,
        turbidity=turbidity,
        ph=ph,
        tds=tds,
        temp=temp,
        lat=lat,
        lon=lon,
        timestamp=timestamp,
        image_filename=image_filename,
        saved_path=saved_path,
        original_filename=original_filename,
        is_webcam=is_webcam,
        has_real_image=has_real_image,
        source_type=f"Admin {media_mode}",
    )

    messages.success(request, "Admin prediction & image/IOT Sensor record saved to History & GPS Map.")
    return render(request, "prediction_result.html", build_result_context(pred))


@staff_required
@require_POST
def upload_cloud_dataset(request):
    form = CloudDatasetUploadForm(request.POST, request.FILES)
    if not form.is_valid():
        messages.warning(request, "Please select a CSV dataset file to upload.")
        return redirect("water_quality:admin_dashboard")

    file = form.cleaned_data["cloud_csv_file"]
    try:
        df = pd.read_csv(file)
    except Exception as exc:
        messages.error(request, f"Could not read CSV file: {exc}")
        return redirect("water_quality:admin_dashboard")

    required_cols = ["Water_Turbidity_NTU", "Water_pH", "TDS_mg_L", "Water_Temperature_C"]
    if not all(col in df.columns for col in required_cols):
        messages.error(request, "CSV must include Water_Turbidity_NTU, Water_pH, TDS_mg_L, Water_Temperature_C.")
        return redirect("water_quality:admin_dashboard")

    predicted_count = 0
    for idx, row in df.iterrows():
        t_val = safe_float(row["Water_Turbidity_NTU"], 2.2)
        ph_val = safe_float(row["Water_pH"], 7.2)
        tds_val = safe_float(row["TDS_mg_L"], 250.0)
        temp_val = safe_float(row["Water_Temperature_C"], 27.5)
        lat_val = safe_float(row.get("Latitude"), 16.0850)
        lon_val = safe_float(row.get("Longitude"), 80.1650)
        loc_name = str(row["Location_Name"]) if "Location_Name" in df.columns and pd.notna(row["Location_Name"]) else f"Cloud Dataset Point #{idx + 1}"
        area_tp = str(row["Area_Type"]) if "Area_Type" in df.columns and pd.notna(row["Area_Type"]) else "Village"
        st_name = str(row["State_Name"]) if "State_Name" in df.columns and pd.notna(row["State_Name"]) else "Andhra Pradesh"
        raw_img = str(row["Water_Image"]) if "Water_Image" in df.columns and pd.notna(row["Water_Image"]) else f"cloud_row_{idx + 1}.png"
        img_name = ensure_sample_image(raw_img, "Clear" if t_val <= 5.0 else "Turbid")
        ts_val = str(row["Timestamp"]) if "Timestamp" in df.columns and pd.notna(row["Timestamp"]) else datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        create_prediction_record(
            user=request.user,
            user_email="cloud_upload@admin.in",
            location_name=loc_name,
            area_type=area_tp,
            village_street="Cloud Batch Sector",
            district_name="Bapatla",
            state_name=st_name,
            turbidity=t_val,
            ph=ph_val,
            tds=tds_val,
            temp=temp_val,
            lat=lat_val,
            lon=lon_val,
            timestamp=ts_val,
            image_filename=img_name,
            saved_path=os.path.join(settings.CAPTURED_IMAGES_DIR, img_name),
            original_filename=raw_img,
            is_webcam=False,
            has_real_image=False,
            source_type="Uploaded Cloud Dataset (IOT Sensor)",
        )
        predicted_count += 1

    df.to_csv(settings.DATASET_PATH, index=False)
    messages.success(request, f"Cloud CSV uploaded & predicted {predicted_count} records! Saved to History & GPS Map.")
    return redirect("water_quality:mapping")


@staff_required
@require_POST
def sync_cloud_dataset(request):
    generate_and_train()
    messages.success(request, "Cloud dataset synced and ML model retrained!")
    return redirect("water_quality:admin_dashboard")


@staff_required
@require_GET
def download_dataset(request):
    get_ml_model()
    return FileResponse(
        open(settings.DATASET_PATH, "rb"),
        as_attachment=True,
        filename="cloud_water_dataset.csv",
    )


@login_required
def user_dashboard(request):
    user_email = request.user.email or request.user.username
    user_history = WaterPrediction.objects.filter(
        Q(user=request.user) | Q(user_email__iexact=user_email)
    ).order_by("-id")[:10]
    latest_iot = WaterPrediction.objects.filter(
        Q(source_type__icontains="ThingSpeak") | Q(source_type__icontains="IOT")
    ).order_by("-id").first()
    display_name = (
        getattr(getattr(request.user, "profile", None), "full_name", "")
        or request.user.first_name
        or request.user.username
    )
    return render(
        request,
        "user_dashboard.html",
        {
            "history": user_history,
            "latest_iot": latest_iot,
            "iot_api_key": settings.IOT_API_KEY,
            "safe_ranges": SAFE_RANGES,
            "display_name": display_name,
            "ip_webcam_ip": request.session.get("ip_webcam_ip", ""),
            "ip_webcam_port": request.session.get("ip_webcam_port", 8080),
        },
    )


def _ip_webcam_config(request):
    ip_address = (request.POST.get("ip_address") or "").strip()
    try:
        parsed_ip = ipaddress.ip_address(ip_address)
    except ValueError as exc:
        raise ValueError("Enter a valid private IPv4 address, such as 192.168.1.105.") from exc
    allowed_networks = (
        ipaddress.ip_network("10.0.0.0/8"),
        ipaddress.ip_network("172.16.0.0/12"),
        ipaddress.ip_network("192.168.0.0/16"),
    )
    if parsed_ip.version != 4 or not any(parsed_ip in network for network in allowed_networks):
        raise ValueError("IP Webcam must use a private IPv4 address on your local Wi-Fi network.")

    try:
        port = int(request.POST.get("port", "8080"))
    except (TypeError, ValueError) as exc:
        raise ValueError("Enter a valid camera port between 1 and 65535.") from exc
    if not 1 <= port <= 65535:
        raise ValueError("Enter a valid camera port between 1 and 65535.")
    return str(parsed_ip), port


@login_required
@require_POST
def start_ip_webcam(request):
    try:
        ip_address, port = _ip_webcam_config(request)
        camera_service.start(ip_address, port, request.user.pk)
    except ValueError as exc:
        return JsonResponse({"status": "error", "message": str(exc)}, status=400)
    except IPCameraError as exc:
        return JsonResponse({"status": "error", "message": str(exc)}, status=503)
    except Exception:
        logger.exception("Unexpected error while starting IP Webcam")
        return JsonResponse(
            {"status": "error", "message": "The camera could not be started. Check the IP Webcam app and try again."},
            status=503,
        )

    request.session["ip_webcam_ip"] = ip_address
    request.session["ip_webcam_port"] = port
    return JsonResponse({"status": "connected", "message": "IP Webcam connected."})


@login_required
@require_GET
def ip_webcam_frame(request):
    try:
        frame = camera_service.get_jpeg(request.user.pk)
    except IPCameraError as exc:
        return JsonResponse({"status": "error", "message": str(exc)}, status=503)
    if frame is None:
        return HttpResponse(status=204)
    response = HttpResponse(frame, content_type="image/jpeg")
    patch_cache_control(response, no_store=True, no_cache=True, must_revalidate=True)
    response["X-Content-Type-Options"] = "nosniff"
    return response


@login_required
@require_POST
def capture_ip_webcam(request):
    try:
        image_bytes = camera_service.get_jpeg(request.user.pk, quality=95)
    except IPCameraError as exc:
        return JsonResponse({"status": "error", "message": str(exc)}, status=503)
    if not image_bytes:
        return JsonResponse(
            {"status": "error", "message": "No camera frame is available yet. Wait for the preview and try again."},
            status=409,
        )
    if len(image_bytes) > settings.DATA_UPLOAD_MAX_MEMORY_SIZE:
        return JsonResponse(
            {
                "status": "error",
                "message": "The captured image exceeds the configured size limit. Lower IP Webcam resolution and retry.",
            },
            status=413,
        )

    try:
        with Image.open(ContentFile(image_bytes)) as image:
            image.verify()
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError):
        return JsonResponse(
            {"status": "error", "message": "The camera returned an invalid image. Check the stream and try again."},
            status=400,
        )

    filename = f"webcam_ip_{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:8]}.jpg"
    try:
        saved_name = default_storage.save(
            f"captured_images/{filename}",
            ContentFile(image_bytes),
        )
        image_url = default_storage.url(saved_name)
    except Exception:
        logger.exception("Could not save an IP Webcam capture")
        return JsonResponse(
            {"status": "error", "message": "The captured image could not be saved. Check media storage permissions."},
            status=500,
        )

    return JsonResponse(
        {
            "status": "success",
            "filename": os.path.basename(saved_name),
            "image_url": image_url,
            "message": "Image captured and saved. Select Predict Water Clarity to analyze it.",
        }
    )


@login_required
@require_POST
def stop_ip_webcam(request):
    camera_service.stop(request.user.pk)
    return JsonResponse({"status": "stopped", "message": "IP Webcam stopped."})


@login_required
def predict(request):
    if request.method == "GET":
        form = WaterPredictionForm()
        return render(request, "prediction.html", {"form": form, "safe_ranges": SAFE_RANGES})

    user_email = request.user.email or request.user.username or "user@system.in"
    location_name = request.POST.get("location_name") or "Local Sample Point"
    area_type = request.POST.get("area_type") or "Village"
    village_street = request.POST.get("village_street") or "Main Street"
    district_name = request.POST.get("district_name") or "Bapatla"
    state_name = request.POST.get("state_name") or "Andhra Pradesh"

    turbidity_raw = request.POST.get("Water_Turbidity_NTU")
    turbidity = safe_float(turbidity_raw, None) if turbidity_raw and turbidity_raw.strip() != "" else None
    ph = safe_float(request.POST.get("Water_pH"), 7.2)
    tds = safe_float(request.POST.get("TDS_mg_L"), 250.0)
    temp = safe_float(request.POST.get("Water_Temperature_C"), 27.5)
    lat = safe_float(request.POST.get("Latitude"), 16.0850)
    lon = safe_float(request.POST.get("Longitude"), 80.1650)
    timestamp = request.POST.get("Timestamp") or datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    try:
        image_filename, saved_path, original_filename, is_webcam, has_real_image, media_mode = save_image_or_webcam(
            request.POST,
            request.FILES,
            default_label="iot_sensor_sample.png",
            clarity_hint="Clear" if (turbidity is None or turbidity <= 5.0) else "Turbid",
        )
    except ValueError as exc:
        messages.error(request, str(exc))
        return redirect("water_quality:user_dashboard")

    pred = create_prediction_record(
        user=request.user,
        user_email=user_email,
        location_name=location_name,
        area_type=area_type,
        village_street=village_street,
        district_name=district_name,
        state_name=state_name,
        turbidity=turbidity,
        ph=ph,
        tds=tds,
        temp=temp,
        lat=lat,
        lon=lon,
        timestamp=timestamp,
        image_filename=image_filename,
        saved_path=saved_path,
        original_filename=original_filename,
        is_webcam=is_webcam,
        has_real_image=has_real_image,
        source_type=media_mode,
    )

    messages.success(request, "Prediction & image/IOT Sensor data saved to History & GPS Map.")
    return render(request, "prediction_result.html", build_result_context(pred))


@login_required
def predict_thingspeak(request):
    if request.method != "POST":
        return redirect("water_quality:user_dashboard")

    import requests as http_requests

    user_email = request.user.email or request.user.username or "user@system.in"
    form = ThingSpeakForm(request.POST)
    data = form.cleaned_data if form.is_valid() else request.POST

    channel_id = (data.get("thingspeak_channel_id") or "").strip()
    read_api_key = (data.get("thingspeak_read_api_key") or "").strip()
    results_limit = int(data.get("thingspeak_results") or 6)
    results_limit = max(1, min(30, results_limit))

    turb_field = data.get("turbidity_field") or "field1"
    ph_field = data.get("ph_field") or "field2"
    tds_field = data.get("tds_field") or "field3"
    temp_field = data.get("temp_field") or "field4"

    loc_name = (data.get("ts_location_name") or "ThingSpeak IOT Sensor Station").strip()
    area_type = data.get("ts_area_type") or "Village"
    district_name = data.get("ts_district_name") or "Bapatla"
    state_name = data.get("ts_state_name") or "Andhra Pradesh"
    lat = safe_float(data.get("ts_lat"), 16.0850)
    lon = safe_float(data.get("ts_lon"), 80.1650)

    feeds = []
    fetched_from_cloud = False

    if channel_id:
        try:
            params = {"results": results_limit}
            if read_api_key:
                params["api_key"] = read_api_key
            url = f"https://api.thingspeak.com/channels/{channel_id}/feeds.json"
            resp = http_requests.get(url, params=params, timeout=8)
            if resp.ok:
                payload = resp.json()
                raw_feeds = payload.get("feeds") or []
                ch_meta = payload.get("channel") or {}
                if ch_meta.get("latitude"):
                    lat = safe_float(ch_meta["latitude"], lat)
                if ch_meta.get("longitude"):
                    lon = safe_float(ch_meta["longitude"], lon)
                for entry in raw_feeds:
                    t_v = entry.get(turb_field)
                    p_v = entry.get(ph_field)
                    d_v = entry.get(tds_field)
                    tp_v = entry.get(temp_field)
                    if any(x is not None for x in (t_v, p_v, d_v, tp_v)):
                        feeds.append(
                            {
                                "turbidity": safe_float(t_v, 2.2),
                                "ph": safe_float(p_v, 7.2),
                                "tds": safe_float(d_v, 250.0),
                                "temp": safe_float(tp_v, 27.5),
                                "timestamp": (
                                    entry.get("created_at") or datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                                )
                                .replace("T", " ")
                                .replace("Z", ""),
                            }
                        )
                fetched_from_cloud = True
            else:
                messages.warning(
                    request,
                    f"ThingSpeak returned HTTP {resp.status_code}. Used cloud dataset rows so prediction completes with realistic TRUE/FALSE results.",
                )
        except Exception as exc:
            messages.warning(
                request,
                f"Could not reach ThingSpeak ({exc}). Used cloud dataset rows so prediction completes with realistic TRUE/FALSE results.",
            )
    else:
        messages.info(
            request,
            "No ThingSpeak Channel ID entered; loaded mixed clear & dirty cloud dataset rows from IOT Sensor cloud.",
        )

    if not feeds:
        get_ml_model()
        df = pd.read_csv(settings.DATASET_PATH)
        clear_sample = df[df["Is_Safe_Bool"] == 1].head(max(1, results_limit // 2))
        dirty_sample = df[df["Is_Safe_Bool"] == 0].head(max(1, results_limit - len(clear_sample)))
        mixed_df = pd.concat([clear_sample, dirty_sample]).head(results_limit)
        for _, r in mixed_df.iterrows():
            feeds.append(
                {
                    "turbidity": float(r["Water_Turbidity_NTU"]),
                    "ph": float(r["Water_pH"]),
                    "tds": float(r["TDS_mg_L"]),
                    "temp": float(r["Water_Temperature_C"]),
                    "timestamp": str(r.get("Timestamp") or datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
                }
            )

    inserted_rows = []
    for idx, f_item in enumerate(feeds):
        img_tag = ensure_sample_image(
            f"thingspeak_ch{channel_id or 'cloud'}_row{idx + 1}.png",
            "Clear" if f_item["turbidity"] <= 5.0 else "Turbid",
        )
        src_label = (
            f"IOT Sensor (ThingSpeak Cloud Ch {channel_id})"
            if fetched_from_cloud
            else "IOT Sensor (ThingSpeak Cloud Dataset)"
        )
        pred = create_prediction_record(
            user=request.user,
            user_email=user_email,
            location_name=loc_name,
            area_type=area_type,
            village_street="IOT Telemetry Station",
            district_name=district_name,
            state_name=state_name,
            turbidity=f_item["turbidity"],
            ph=f_item["ph"],
            tds=f_item["tds"],
            temp=f_item["temp"],
            lat=lat,
            lon=lon,
            timestamp=f_item["timestamp"],
            image_filename=img_tag,
            saved_path=os.path.join(settings.CAPTURED_IMAGES_DIR, img_tag),
            original_filename=img_tag,
            is_webcam=False,
            has_real_image=False,
            source_type=src_label,
            channel_id=channel_id,
        )
        inserted_rows.append(pred)

    messages.success(
        request,
        f"Predicted {len(inserted_rows)} IOT Sensor rows from ThingSpeak cloud dataset and saved to History & GPS Map.",
    )
    return render(
        request,
        "prediction_result.html",
        build_result_context(inserted_rows[-1], batch_rows=inserted_rows),
    )


@login_required
def predict_iot_dataset(request):
    if request.method != "POST":
        return redirect("water_quality:admin_dashboard" if request.user.is_staff else "water_quality:user_dashboard")

    user_email = request.user.email or request.user.username or "iot_user@system.in"
    form = IoTDatasetUploadForm(request.POST, request.FILES)
    if not form.is_valid():
        messages.warning(request, "Please select an IOT Sensor CSV dataset file to upload.")
        return redirect("water_quality:admin_dashboard" if request.user.is_staff else "water_quality:user_dashboard")

    csv_file = form.cleaned_data["iot_csv_file"]
    try:
        df = pd.read_csv(csv_file)
    except Exception as exc:
        messages.error(request, f"Could not read CSV file: {exc}")
        return redirect("water_quality:admin_dashboard" if request.user.is_staff else "water_quality:user_dashboard")

    if df.empty:
        messages.warning(request, "Uploaded IOT Sensor CSV file is empty.")
        return redirect("water_quality:admin_dashboard" if request.user.is_staff else "water_quality:user_dashboard")

    turb_col = resolve_col(df, ["Water_Turbidity_NTU", "Turbidity", "turbidity_ntu", "ntu", "field1"])
    ph_col = resolve_col(df, ["Water_pH", "pH", "ph_value", "field2"])
    tds_col = resolve_col(df, ["TDS_mg_L", "TDS", "tds_ppm", "total_dissolved_solids", "field3"])
    temp_col = resolve_col(df, ["Water_Temperature_C", "Temperature", "Temp", "temp_c", "water_temp", "field4"])

    if not any([turb_col, ph_col, tds_col, temp_col]):
        messages.error(
            request,
            "IOT Sensor CSV must contain sensor columns (e.g., Water_Turbidity_NTU, Water_pH, TDS_mg_L, Water_Temperature_C).",
        )
        return redirect("water_quality:admin_dashboard" if request.user.is_staff else "water_quality:user_dashboard")

    lat_col = resolve_col(df, ["Latitude", "Lat", "lat"])
    lon_col = resolve_col(df, ["Longitude", "Lon", "Lng", "long", "lon"])
    loc_col = resolve_col(df, ["Location_Name", "Location", "Station", "Site"])
    area_col = resolve_col(df, ["Area_Type", "Area", "Category"])
    dist_col = resolve_col(df, ["District_Name", "District"])
    state_col = resolve_col(df, ["State_Name", "State"])
    img_col = resolve_col(df, ["Water_Image", "Image", "Image_File"])
    ts_col = resolve_col(df, ["Timestamp", "Created_At", "DateTime", "Time", "Date"])

    default_lat = safe_float(request.POST.get("iot_lat"), 16.0850)
    default_lon = safe_float(request.POST.get("iot_lon"), 80.1650)
    default_loc = (request.POST.get("iot_location_name") or "IOT Sensor Dataset Station").strip()
    default_area = request.POST.get("iot_area_type") or "Village"
    default_dist = (request.POST.get("iot_district_name") or "Bapatla").strip()
    default_state = (request.POST.get("iot_state_name") or "Andhra Pradesh").strip()

    shared_img_name = None
    shared_img_path = None
    shared_orig_name = ""
    shared_has_real = False
    if "Water_Image" in request.FILES and request.FILES["Water_Image"]:
        try:
            img_name, img_path, orig_nm, _, has_real, _ = save_image_or_webcam(
                {}, request.FILES, default_label="iot_batch.png"
            )
        except ValueError as exc:
            messages.error(request, str(exc))
            return redirect("water_quality:admin_dashboard" if request.user.is_staff else "water_quality:user_dashboard")
        if has_real:
            shared_img_name = img_name
            shared_img_path = img_path
            shared_orig_name = orig_nm
            shared_has_real = True

    inserted_rows = []
    normalized_records = []

    for idx, row in df.iterrows():
        t_val = safe_float(row[turb_col], 2.2) if turb_col else 2.2
        ph_val = safe_float(row[ph_col], 7.2) if ph_col else 7.2
        tds_val = safe_float(row[tds_col], 250.0) if tds_col else 250.0
        temp_val = safe_float(row[temp_col], 27.5) if temp_col else 27.5
        lat_val = safe_float(row[lat_col], default_lat) if lat_col else default_lat
        lon_val = safe_float(row[lon_col], default_lon) if lon_col else default_lon
        loc_name = (
            str(row[loc_col]).strip()
            if (loc_col and pd.notna(row[loc_col]) and str(row[loc_col]).strip())
            else default_loc
        )
        area_tp = (
            str(row[area_col]).strip()
            if (area_col and pd.notna(row[area_col]) and str(row[area_col]).strip())
            else default_area
        )
        dist_nm = (
            str(row[dist_col]).strip()
            if (dist_col and pd.notna(row[dist_col]) and str(row[dist_col]).strip())
            else default_dist
        )
        st_name = (
            str(row[state_col]).strip()
            if (state_col and pd.notna(row[state_col]) and str(row[state_col]).strip())
            else default_state
        )
        ts_val = (
            str(row[ts_col]).strip()
            if (ts_col and pd.notna(row[ts_col]) and str(row[ts_col]).strip())
            else datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        )

        if shared_has_real:
            img_name = shared_img_name
            eval_path = shared_img_path
            orig_nm = shared_orig_name
            real_img_flag = True
        else:
            raw_img = (
                str(row[img_col]).strip()
                if (img_col and pd.notna(row[img_col]) and str(row[img_col]).strip())
                else f"iot_row_{idx + 1}_{'clear' if t_val <= 5.0 else 'turbid'}.png"
            )
            img_name = ensure_sample_image(raw_img, "Clear" if t_val <= 5.0 else "Turbid")
            eval_path = os.path.join(settings.CAPTURED_IMAGES_DIR, img_name)
            orig_nm = raw_img
            real_img_flag = False

        pred = create_prediction_record(
            user=request.user,
            user_email=user_email,
            location_name=loc_name,
            area_type=area_tp,
            village_street="IOT Sensor Batch",
            district_name=dist_nm,
            state_name=st_name,
            turbidity=t_val,
            ph=ph_val,
            tds=tds_val,
            temp=temp_val,
            lat=lat_val,
            lon=lon_val,
            timestamp=ts_val,
            image_filename=img_name,
            saved_path=eval_path,
            original_filename=orig_nm,
            is_webcam=False,
            has_real_image=real_img_flag,
            source_type="IOT Sensor Dataset Upload",
        )
        inserted_rows.append(pred)
        normalized_records.append(
            {
                "Water_Turbidity_NTU": pred.water_turbidity_ntu,
                "Water_pH": ph_val,
                "TDS_mg_L": tds_val,
                "Water_Temperature_C": temp_val,
                "Water_Image": img_name,
                "Latitude": lat_val,
                "Longitude": lon_val,
                "Timestamp": ts_val,
                "Clarity_Status": pred.clarity_level,
                "Is_Safe_Bool": int(pred.clarity_valid),
            }
        )

    if normalized_records:
        pd.DataFrame(normalized_records).to_csv(settings.DATASET_PATH, index=False)

    messages.success(
        request,
        f"IOT Sensor dataset uploaded & predicted {len(inserted_rows)} rows! Saved to History & GPS Map with Suggestions and Graphs.",
    )
    return render(
        request,
        "prediction_result.html",
        build_result_context(inserted_rows[-1], batch_rows=inserted_rows),
    )


@require_POST
def auto_save_image(request):
    if not request.user.is_authenticated:
        return JsonResponse({"status": "error", "message": "Authentication required"}, status=401)

    user_email = request.user.email or request.user.username or "user@system.in"
    lat = safe_float(request.POST.get("Latitude"), 16.0850)
    lon = safe_float(request.POST.get("Longitude"), 80.1650)
    loc_name = (request.POST.get("location_name") or "Captured/Uploaded Water Sample").strip()
    area_type = request.POST.get("area_type") or "Village"
    village_street = request.POST.get("village_street") or "Main Street"
    district_name = request.POST.get("district_name") or "Bapatla"
    state_name = request.POST.get("state_name") or "Andhra Pradesh"
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    try:
        image_filename, saved_path, original_filename, is_webcam, has_real_image, media_mode = save_image_or_webcam(
            request.POST, request.FILES, default_label="captured_sample.png", clarity_hint="Clear"
        )
    except ValueError as exc:
        return JsonResponse({"status": "error", "message": str(exc)}, status=400)
    if not has_real_image:
        return JsonResponse({"status": "error", "message": "No image provided"}, status=400)

    pred = create_prediction_record(
        user=request.user,
        user_email=user_email,
        location_name=loc_name,
        area_type=area_type,
        village_street=village_street,
        district_name=district_name,
        state_name=state_name,
        turbidity=None,
        ph=7.2,
        tds=250.0,
        temp=27.5,
        lat=lat,
        lon=lon,
        timestamp=ts,
        image_filename=image_filename,
        saved_path=saved_path,
        original_filename=original_filename,
        is_webcam=is_webcam,
        has_real_image=True,
        source_type=f"Auto-Saved {media_mode}",
    )
    return JsonResponse(
        {
            "status": "success",
            "id": pred.id,
            "filename": image_filename,
            "image_url": pred.image_url,
            "subject": pred.image_subject_name,
            "clarity_valid": bool(pred.clarity_valid),
            "clarity_level": pred.clarity_level,
            "confidence_score": pred.confidence_score,
            "suggestions": pred.treatment_plan,
        }
    )


@login_required
def history(request):
    scope = request.GET.get("scope", "all")
    qs = WaterPrediction.objects.order_by("-id")
    if scope == "mine":
        user_email = request.user.email or request.user.username
        qs = qs.filter(Q(user=request.user) | Q(user_email__iexact=user_email))
    rows = [p.to_dict() for p in qs]
    return render(request, "history.html", {"rows": rows, "scope": scope})


def mapping(request):
    search_q = (request.GET.get("q") or "").strip()
    category = (request.GET.get("category") or "All").strip()
    save_search = request.GET.get("save_search") == "1"

    all_markers = [
    p.to_dict()
    for p in WaterPrediction.objects.order_by("-id")[:500]
]
    matched_results = []

    if search_q:
        q_low = search_q.lower()
        for m in all_markers:
            haystack = " ".join(
                [
                    str(m.get("location_name") or ""),
                    str(m.get("area_type") or ""),
                    str(m.get("village_street") or ""),
                    str(m.get("district_name") or ""),
                    str(m.get("state_name") or ""),
                ]
            ).lower()
            cat_ok = (category == "All") or ((m.get("area_type") or "").lower() == category.lower())
            if q_low in haystack and cat_ok:
                matched_results.append(m)

        if not matched_results:
            generated = generate_instant_location_clarity(search_q, category_hint=category)
            if save_search:
                pred = create_prediction_record(
                    user=request.user if request.user.is_authenticated else None,
                    user_email=(
                        (request.user.email or request.user.username)
                        if request.user.is_authenticated
                        else "search@map.in"
                    ),
                    location_name=generated["location_name"],
                    area_type=generated["area_type"],
                    village_street=generated["village_street"],
                    district_name=generated["district_name"],
                    state_name=generated["state_name"],
                    turbidity=generated["Water_Turbidity_NTU"],
                    ph=generated["Water_pH"],
                    tds=generated["TDS_mg_L"],
                    temp=generated["Water_Temperature_C"],
                    lat=generated["Latitude"],
                    lon=generated["Longitude"],
                    timestamp=generated["Timestamp"],
                    image_filename=generated["Water_Image"],
                    saved_path=os.path.join(settings.CAPTURED_IMAGES_DIR, generated["Water_Image"]),
                    original_filename=generated["Water_Image"],
                    is_webcam=False,
                    has_real_image=False,
                    source_type=generated["source_type"],
                )
                new_dict = pred.to_dict()
                all_markers.insert(0, new_dict)
                matched_results.append(new_dict)
            else:
                matched_results.append(generated)
                all_markers.insert(0, generated)

    return render(
        request,
        "mapping.html",
        {
            "markers": all_markers,
            "search_q": search_q,
            "category": category,
            "matched_results": matched_results,
        },
    )


@login_required
def visualization(request):
    recent = list(WaterPrediction.objects.order_by("-id")[:25])
    recent_chron = list(reversed(recent))

    total = WaterPrediction.objects.count()
    clear_count = WaterPrediction.objects.filter(clarity_level="Clear").count()
    moderate_count = WaterPrediction.objects.filter(clarity_level="Moderate").count()
    turbid_count = total - clear_count - moderate_count

    avgs = WaterPrediction.objects.aggregate(
        avg_turb=Avg("water_turbidity_ntu"),
        avg_ph=Avg("water_ph"),
        avg_tds=Avg("tds_mg_l"),
        avg_temp=Avg("water_temperature_c"),
        avg_score=Avg("clarity_score"),
    )

    chart_payload = {
        "labels": [f"#{p.id} {p.location_name[:18]}" for p in recent_chron],
        "turbidity": [p.water_turbidity_ntu for p in recent_chron],
        "ph": [p.water_ph for p in recent_chron],
        "tds": [p.tds_mg_l for p in recent_chron],
        "temp": [p.water_temperature_c for p in recent_chron],
        "score": [p.clarity_score for p in recent_chron],
        "confidence": [p.confidence_score for p in recent_chron],
        "status_counts": [clear_count, moderate_count, turbid_count],
    }

    return render(
        request,
        "visualization.html",
        {
            "total": total,
            "clear_count": clear_count,
            "moderate_count": moderate_count,
            "turbid_count": turbid_count,
            "avgs": avgs,
            "chart_data": chart_payload,
            "recent": [p.to_dict() for p in recent[:10]],
            "safe_ranges": SAFE_RANGES,
        },
    )


@csrf_exempt
@require_POST
def iot_ingest(request):
    api_key = request.headers.get("X-API-KEY") or request.GET.get("api_key")
    if api_key != settings.IOT_API_KEY:
        return JsonResponse({"status": "error", "message": "Invalid or missing IOT Sensor API Key"}, status=401)

    try:
        data = json.loads(request.body.decode("utf-8") or "{}")
    except Exception:
        data = {}

    turbidity = safe_float(data.get("Water_Turbidity_NTU"), 2.2)
    ph = safe_float(data.get("Water_pH"), 7.2)
    tds = safe_float(data.get("TDS_mg_L"), 250.0)
    temp = safe_float(data.get("Water_Temperature_C"), 27.5)
    lat = safe_float(data.get("Latitude"), 16.0850)
    lon = safe_float(data.get("Longitude"), 80.1650)
    ts = data.get("Timestamp") or datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    img_name = ensure_sample_image(
        data.get("Water_Image", "iot_sample.png"),
        "Clear" if turbidity <= 5.0 else "Turbid",
    )

    pred = create_prediction_record(
        user=None,
        user_email="iot@system.in",
        location_name=data.get("location_name", "IOT Sensor Node"),
        area_type=data.get("area_type", "Village"),
        village_street=data.get("village_street", "Main Street"),
        district_name=data.get("district_name", "Bapatla"),
        state_name=data.get("state_name", "Andhra Pradesh"),
        turbidity=turbidity,
        ph=ph,
        tds=tds,
        temp=temp,
        lat=lat,
        lon=lon,
        timestamp=ts,
        image_filename=img_name,
        saved_path=os.path.join(settings.CAPTURED_IMAGES_DIR, img_name),
        original_filename=img_name,
        is_webcam=False,
        has_real_image=False,
        source_type="IOT Sensor Node",
    )

    return JsonResponse(
        {
            "status": "success",
            "id": pred.id,
            "Clarity_Valid": bool(pred.clarity_valid),
            "Clarity_Level": pred.clarity_level,
            "Clarity_Score": pred.clarity_score,
            "Confidence_Score": pred.confidence_score,
            "Reason": pred.failure_reason,
            "Treatment_Plan": pred.treatment_plan,
        }
    )
