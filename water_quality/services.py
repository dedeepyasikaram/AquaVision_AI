"""
Business logic, image storage, geocoding, IoT integration, and database seeding services
for AquaVision AI.
"""

import base64
import binascii
import datetime
import io
import json
import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import requests
from django.conf import settings
from django.contrib.auth.models import User
from django.utils.text import get_valid_filename
from PIL import Image, ImageDraw

from .ml_prediction import evaluate_water_sample
from .models import (
    CapturedImage,
    IoTSensorReading,
    LocationInfo,
    UserProfile,
    WaterPrediction,
)

SAFE_RANGES = {
    "turbidity": {"min": 0.0, "max": 5.0, "unit": "NTU", "label": "Water_Turbidity_NTU"},
    "ph": {"min": 6.5, "max": 8.5, "unit": "pH", "label": "Water_pH"},
    "tds": {"min": 50.0, "max": 500.0, "unit": "mg/L", "label": "TDS_mg_L"},
    "temp": {"min": 10.0, "max": 34.0, "unit": "°C", "label": "Water_Temperature_C"},
}

REFERENCE_LOCATIONS = [
    {"location_name": "Murukondapadu Village Pond", "area_type": "Village", "village_street": "Panchayat Street", "district_name": "Bapatla", "state_name": "Andhra Pradesh", "Water_Turbidity_NTU": 2.1, "Water_pH": 7.3, "TDS_mg_L": 260.0, "Water_Temperature_C": 27.5, "Latitude": 16.0850, "Longitude": 80.1650, "Water_Image": "murukondapadu.jpg"},
    {"location_name": "Bapatla Municipal Water Tank", "area_type": "District", "village_street": "Car Street Ward #4", "district_name": "Bapatla", "state_name": "Andhra Pradesh", "Water_Turbidity_NTU": 1.8, "Water_pH": 7.4, "TDS_mg_L": 240.0, "Water_Temperature_C": 27.2, "Latitude": 15.9044, "Longitude": 80.4675, "Water_Image": "bapatla_tank.jpg"},
    {"location_name": "Guntur Canal Junction", "area_type": "District", "village_street": "Arundelpet Main Road", "district_name": "Guntur", "state_name": "Andhra Pradesh", "Water_Turbidity_NTU": 14.4, "Water_pH": 7.7, "TDS_mg_L": 680.0, "Water_Temperature_C": 28.8, "Latitude": 16.3067, "Longitude": 80.4365, "Water_Image": "guntur_canal.jpg"},
    {"location_name": "Kolleru Lake", "area_type": "Lake", "village_street": "Kaikaluru Wetland Belt", "district_name": "Eluru", "state_name": "Andhra Pradesh", "Water_Turbidity_NTU": 12.6, "Water_pH": 7.9, "TDS_mg_L": 610.0, "Water_Temperature_C": 28.4, "Latitude": 16.6150, "Longitude": 81.2050, "Water_Image": "kolleru_lake.jpg"},
    {"location_name": "Pulicat Lake", "area_type": "Lake", "village_street": "Sullurpeta Coast", "district_name": "Tirupati", "state_name": "Andhra Pradesh", "Water_Turbidity_NTU": 6.8, "Water_pH": 8.1, "TDS_mg_L": 720.0, "Water_Temperature_C": 29.0, "Latitude": 13.6667, "Longitude": 80.1833, "Water_Image": "pulicat_lake.jpg"},
    {"location_name": "Hussain Sagar Lake", "area_type": "Lake", "village_street": "Tank Bund Shoreline", "district_name": "Hyderabad", "state_name": "Telangana", "Water_Turbidity_NTU": 26.2, "Water_pH": 8.7, "TDS_mg_L": 860.0, "Water_Temperature_C": 28.5, "Latitude": 17.4239, "Longitude": 78.4738, "Water_Image": "hussain_sagar.jpg"},
    {"location_name": "Osmansagar Lake", "area_type": "Lake", "village_street": "Gandipet Reservoir Road", "district_name": "Rangareddy", "state_name": "Telangana", "Water_Turbidity_NTU": 2.9, "Water_pH": 7.5, "TDS_mg_L": 295.0, "Water_Temperature_C": 26.8, "Latitude": 17.3833, "Longitude": 78.3083, "Water_Image": "osmansagar.jpg"},
    {"location_name": "Dal Lake", "area_type": "Lake", "village_street": "Hazratbal Ghat", "district_name": "Srinagar", "state_name": "Jammu & Kashmir", "Water_Turbidity_NTU": 2.6, "Water_pH": 7.4, "TDS_mg_L": 180.0, "Water_Temperature_C": 14.2, "Latitude": 34.1106, "Longitude": 74.8683, "Water_Image": "dal_lake.jpg"},
    {"location_name": "Wular Lake", "area_type": "Lake", "village_street": "Bandipora North Shore", "district_name": "Bandipora", "state_name": "Jammu & Kashmir", "Water_Turbidity_NTU": 4.1, "Water_pH": 7.6, "TDS_mg_L": 210.0, "Water_Temperature_C": 13.8, "Latitude": 34.3333, "Longitude": 74.5667, "Water_Image": "wular_lake.jpg"},
    {"location_name": "Powai Lake", "area_type": "Lake", "village_street": "IIT Bombay Jetty", "district_name": "Mumbai Suburban", "state_name": "Maharashtra", "Water_Turbidity_NTU": 21.8, "Water_pH": 6.2, "TDS_mg_L": 740.0, "Water_Temperature_C": 28.6, "Latitude": 19.1273, "Longitude": 72.9048, "Water_Image": "powai_lake.jpg"},
    {"location_name": "Pichola Lake", "area_type": "Lake", "village_street": "City Palace Ghat", "district_name": "Udaipur", "state_name": "Rajasthan", "Water_Turbidity_NTU": 4.4, "Water_pH": 7.8, "TDS_mg_L": 340.0, "Water_Temperature_C": 23.5, "Latitude": 24.5720, "Longitude": 73.6790, "Water_Image": "pichola_lake.jpg"},
    {"location_name": "Sambhar Salt Lake", "area_type": "Lake", "village_street": "Phulera Basin", "district_name": "Jaipur", "state_name": "Rajasthan", "Water_Turbidity_NTU": 31.0, "Water_pH": 9.1, "TDS_mg_L": 1150.0, "Water_Temperature_C": 25.0, "Latitude": 26.9167, "Longitude": 75.0833, "Water_Image": "sambhar_lake.jpg"},
    {"location_name": "Chilika Lake", "area_type": "Lake", "village_street": "Barkul Lagoon", "district_name": "Puri", "state_name": "Odisha", "Water_Turbidity_NTU": 3.8, "Water_pH": 7.9, "TDS_mg_L": 460.0, "Water_Temperature_C": 27.0, "Latitude": 19.7167, "Longitude": 85.3167, "Water_Image": "chilika_lake.jpg"},
    {"location_name": "Vembanad Lake", "area_type": "Lake", "village_street": "Kumarakom Backwaters", "district_name": "Kottayam", "state_name": "Kerala", "Water_Turbidity_NTU": 3.4, "Water_pH": 7.2, "TDS_mg_L": 320.0, "Water_Temperature_C": 28.2, "Latitude": 9.6167, "Longitude": 76.4333, "Water_Image": "vembanad_lake.jpg"},
    {"location_name": "Chembarambakkam Lake", "area_type": "Lake", "village_street": "Intake Sluice", "district_name": "Kancheepuram", "state_name": "Tamil Nadu", "Water_Turbidity_NTU": 3.1, "Water_pH": 7.5, "TDS_mg_L": 290.0, "Water_Temperature_C": 29.1, "Latitude": 13.0114, "Longitude": 80.0592, "Water_Image": "chembarambakkam.jpg"},
    {"location_name": "Ulsoor Lake", "area_type": "Lake", "village_street": "Halasuru Lakeside", "district_name": "Bengaluru Urban", "state_name": "Karnataka", "Water_Turbidity_NTU": 11.2, "Water_pH": 7.6, "TDS_mg_L": 530.0, "Water_Temperature_C": 24.6, "Latitude": 12.9817, "Longitude": 77.6200, "Water_Image": "ulsoor_lake.jpg"},
]


def safe_float(val, default: float) -> float:
    """Safely parse float value with fallback."""
    try:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return default
        s = str(val).strip()
        if s == "" or s.lower() in ("nan", "none", "null"):
            return default
        return float(s)
    except Exception:
        return default


def resolve_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    """Match DataFrame column names flexibly."""
    norm_map = {
        str(c).strip().lower().replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_"): c
        for c in df.columns
    }
    for cand in candidates:
        key = cand.strip().lower().replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
        if key in norm_map:
            return norm_map[key]
    return None


def ensure_sample_image(filename: str, clarity_level: str = "Clear") -> str:
    """Ensure a representative sample image exists inside media/captured_images/."""
    os.makedirs(settings.CAPTURED_IMAGES_DIR, exist_ok=True)
    safe_name = get_valid_filename(filename or "sample.png")
    path = os.path.join(settings.CAPTURED_IMAGES_DIR, safe_name)
    if not os.path.exists(path):
        color = (
            (45, 130, 190)
            if clarity_level == "Clear"
            else ((130, 135, 85) if clarity_level == "Moderate" else (128, 86, 48))
        )
        img = Image.new("RGB", (240, 160), color)
        draw = ImageDraw.Draw(img)
        draw.text((16, 20), f"Water Sample: {clarity_level}", fill=(255, 255, 255))
        draw.text((16, 45), safe_name[:28], fill=(240, 240, 240))
        img.save(path)
    return safe_name


def save_image_or_webcam(
    post_data, files_data, default_label: str = "iot_sensor_sample.png", clarity_hint: str = "Clear"
):
    """Handle uploaded image, base64 webcam capture, or pre-saved image into MEDIA_ROOT/captured_images."""
    os.makedirs(settings.CAPTURED_IMAGES_DIR, exist_ok=True)
    image_filename = ensure_sample_image(default_label, clarity_hint)
    saved_path = os.path.join(settings.CAPTURED_IMAGES_DIR, image_filename)
    original_filename = default_label
    is_webcam = False
    has_real_image = False
    media_mode = "IOT Sensor"

    if "Water_Image" in files_data and files_data["Water_Image"]:
        up_file = files_data["Water_Image"]
        if up_file.name:
            max_image_bytes = settings.DATA_UPLOAD_MAX_MEMORY_SIZE
            if up_file.size <= 0 or up_file.size > max_image_bytes:
                raise ValueError(
                    f"Image must be non-empty and no larger than {max_image_bytes // (1024 * 1024)} MB."
                )
            try:
                with Image.open(up_file) as image:
                    image.verify()
            except (Image.DecompressionBombError, OSError, Image.UnidentifiedImageError) as exc:
                raise ValueError("The uploaded file is not a valid supported image.") from exc
            finally:
                up_file.seek(0)

            original_filename = up_file.name
            fname = f"upload_{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}_{get_valid_filename(up_file.name)}"
            saved_path = os.path.join(settings.CAPTURED_IMAGES_DIR, fname)
            with open(saved_path, "wb") as dest:
                for chunk in up_file.chunks():
                    dest.write(chunk)
            image_filename = fname
            has_real_image = True
            media_mode = "Uploaded Image + IOT Sensor"
    elif post_data.get("webcam_image_data"):
        data_url = post_data.get("webcam_image_data")
        if "," not in data_url:
            raise ValueError("The captured webcam data is not a valid image.")
        header, encoded = data_url.split(",", 1)
        if not header.lower().startswith("data:image/"):
            raise ValueError("The captured webcam data is not an image.")
        try:
            img_bytes = base64.b64decode(encoded, validate=True)
            if not img_bytes or len(img_bytes) > settings.DATA_UPLOAD_MAX_MEMORY_SIZE:
                raise ValueError("The captured webcam image is empty or too large.")
            with Image.open(io.BytesIO(img_bytes)) as image:
                image.verify()
        except (binascii.Error, Image.DecompressionBombError, OSError, Image.UnidentifiedImageError) as exc:
            raise ValueError("The captured webcam data is not a valid supported image.") from exc
        fname = f"webcam_{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}.png"
        saved_path = os.path.join(settings.CAPTURED_IMAGES_DIR, fname)
        with open(saved_path, "wb") as f:
            f.write(img_bytes)
        image_filename = fname
        original_filename = fname
        is_webcam = True
        has_real_image = True
        media_mode = "Captured Image + IOT Sensor"
    elif post_data.get("pre_saved_image"):
        pre_fn = get_valid_filename(post_data.get("pre_saved_image"))
        cand_path = os.path.join(settings.CAPTURED_IMAGES_DIR, pre_fn)
        if not pre_fn or not os.path.isfile(cand_path):
            raise ValueError("The saved capture could not be found. Capture or upload the image again.")
        image_size = os.path.getsize(cand_path)
        if image_size <= 0 or image_size > settings.DATA_UPLOAD_MAX_MEMORY_SIZE:
            raise ValueError("The saved image is empty or exceeds the image size limit.")
        try:
            with Image.open(cand_path) as image:
                image.verify()
        except (Image.DecompressionBombError, OSError, Image.UnidentifiedImageError) as exc:
            raise ValueError("The saved file is not a valid supported image.") from exc
        image_filename = pre_fn
        saved_path = cand_path
        original_filename = pre_fn
        is_webcam = pre_fn.startswith("webcam_")
        has_real_image = True
        if pre_fn.startswith("webcam_ip_"):
            media_mode = "IP Webcam Image + IOT Sensor"
        elif is_webcam:
            media_mode = "Captured Image + IOT Sensor"
        else:
            media_mode = "Uploaded Image + IOT Sensor"

    return image_filename, saved_path, original_filename, is_webcam, has_real_image, media_mode


def create_prediction_record(
    *,
    user: Optional[User],
    user_email: str,
    location_name: str,
    area_type: str,
    village_street: str,
    district_name: str,
    state_name: str,
    turbidity: Optional[float],
    ph: float,
    tds: float,
    temp: float,
    lat: float,
    lon: float,
    timestamp: str,
    image_filename: str,
    saved_path: str,
    original_filename: str,
    is_webcam: bool,
    has_real_image: bool,
    source_type: str,
    channel_id: str = "",
) -> WaterPrediction:
    """Evaluate a sample and persist LocationInfo, CapturedImage, IoTSensorReading, and WaterPrediction."""
    eval_res = evaluate_water_sample(
        saved_path,
        turbidity,
        ph,
        tds,
        temp,
        original_filename=original_filename,
        is_webcam=is_webcam,
        has_real_image=has_real_image,
    )

    loc_obj, _ = LocationInfo.objects.get_or_create(
        location_name=location_name,
        district_name=district_name,
        state_name=state_name,
        defaults={
            "area_type": area_type,
            "village_street": village_street,
            "latitude": lat,
            "longitude": lon,
        },
    )

    rel_image_path = f"captured_images/{image_filename}"
    cap_obj = CapturedImage.objects.create(
        user=user,
        image=rel_image_path,
        original_filename=original_filename or image_filename,
        image_subject_name=eval_res["subject_label"],
        is_webcam=is_webcam,
        has_real_image=has_real_image,
        img_turbidity_est=eval_res["img_turbidity_est"],
        img_clarity_index=eval_res["img_clarity_index"],
    )

    sensor_obj = IoTSensorReading.objects.create(
        user=user,
        location=loc_obj,
        turbidity_ntu=eval_res["final_turbidity"],
        ph=ph,
        tds_mg_l=tds,
        temperature_c=temp,
        source_type=source_type,
        channel_id=channel_id,
        recorded_at=timestamp,
    )

    pred = WaterPrediction.objects.create(
        user=user,
        user_email=user_email,
        location=loc_obj,
        captured_image=cap_obj,
        sensor_reading=sensor_obj,
        location_name=location_name,
        area_type=area_type,
        village_street=village_street,
        district_name=district_name,
        state_name=state_name,
        water_turbidity_ntu=eval_res["final_turbidity"],
        water_ph=ph,
        tds_mg_l=tds,
        water_temperature_c=temp,
        water_image=rel_image_path,
        image_filename=image_filename,
        image_subject_name=eval_res["subject_label"],
        latitude=lat,
        longitude=lon,
        timestamp=timestamp,
        clarity_valid=eval_res["is_safe"],
        clarity_level=eval_res["clarity_level"],
        clarity_score=eval_res["clarity_score"],
        confidence_score=eval_res["confidence_score"],
        min_max_summary=eval_res["min_max_summary"],
        failure_reason=eval_res["reason"],
        treatment_plan=eval_res["treatment_plan"],
        source_type=source_type,
    )
    return pred


def build_result_context(pred: WaterPrediction, batch_rows: Optional[List[WaterPrediction]] = None) -> Dict[str, Any]:
    """Build template context for prediction_result.html."""
    r_dict = pred.to_dict()
    batch_list = [x.to_dict() for x in batch_rows] if batch_rows else [r_dict]
    chart_payload = {
        "labels": [f"#{item.get('id', i + 1)} ({str(item.get('Timestamp', ''))[-8:]})" for i, item in enumerate(batch_list)],
        "turbidity": [float(item.get("Water_Turbidity_NTU") or 0.0) for item in batch_list],
        "ph": [float(item.get("Water_pH") or 7.0) for item in batch_list],
        "tds": [float(item.get("TDS_mg_L") or 0.0) for item in batch_list],
        "temp": [float(item.get("Water_Temperature_C") or 0.0) for item in batch_list],
        "score": [float(item.get("clarity_score") or 0.0) for item in batch_list],
        "valid": [int(item.get("clarity_valid") or 0) for item in batch_list],
    }
    return {
        "r": r_dict,
        "batch_records": batch_list,
        "chart_json": json.dumps(chart_payload),
        "safe_ranges": SAFE_RANGES,
    }


def geocode_place(query_text: str):
    """Resolve place name using reference locations or OpenStreetMap Nominatim."""
    q = (query_text or "").strip()
    if not q:
        return None
    for ref in REFERENCE_LOCATIONS:
        if (
            q.lower() in ref["location_name"].lower()
            or q.lower() in ref["district_name"].lower()
            or q.lower() in ref["state_name"].lower()
        ):
            return float(ref["Latitude"]), float(ref["Longitude"]), ref["district_name"], ref["state_name"]
    try:
        resp = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params={"q": f"{q}, India", "format": "json", "limit": 1},
            headers={"User-Agent": "AquaVisionAI-WaterClarity/6.0"},
            timeout=5,
        )
        if resp.ok:
            data = resp.json()
            if data:
                lat = round(float(data[0]["lat"]), 5)
                lon = round(float(data[0]["lon"]), 5)
                return lat, lon, q.title(), "India"
    except Exception:
        pass
    return None


def generate_instant_location_clarity(query_text: str, category_hint: str = "All") -> Dict[str, Any]:
    """Generate instant location clarity evaluation when searching an unlisted map place."""
    q = (query_text or "").strip()
    geo = geocode_place(q)
    if geo:
        lat, lon, dist_name, st_name = geo
    else:
        lat, lon, dist_name, st_name = 16.0850, 80.1650, "Bapatla", "Andhra Pradesh"

    h = abs(sum(ord(ch) * (i + 13) for i, ch in enumerate(q.lower())))
    mode = h % 3
    if mode == 0:
        t_val, ph_val, tds_val, temp_val = (
            round(1.6 + (h % 28) / 10.0, 2),
            round(7.0 + (h % 10) / 10.0, 2),
            round(180.0 + (h % 250), 1),
            round(24.0 + (h % 70) / 10.0, 1),
        )
    elif mode == 1:
        t_val, ph_val, tds_val, temp_val = (
            round(9.5 + (h % 65) / 10.0, 2),
            round(7.4 + (h % 8) / 10.0, 2),
            round(560.0 + (h % 230), 1),
            round(26.0 + (h % 65) / 10.0, 1),
        )
    else:
        t_val, ph_val, tds_val, temp_val = (
            round(18.0 + (h % 160) / 10.0, 2),
            round(8.7 + (h % 6) / 10.0, 2),
            round(820.0 + (h % 320), 1),
            round(28.0 + (h % 75) / 10.0, 1),
        )

    area_tp = (
        category_hint
        if category_hint in ("State", "Lake", "District", "Village", "Area")
        else ("Lake" if "lake" in q.lower() else "Area")
    )
    fname = ensure_sample_image(
        f"{q.lower().replace(' ', '_') or 'searched_place'}.png",
        "Clear" if t_val <= 5.0 else "Turbid",
    )
    eval_res = evaluate_water_sample(
        os.path.join(settings.CAPTURED_IMAGES_DIR, fname),
        t_val,
        ph_val,
        tds_val,
        temp_val,
        original_filename=fname,
        is_webcam=False,
        has_real_image=False,
    )
    return {
        "location_name": q.title(),
        "area_type": area_tp,
        "village_street": f"{q.title()} Sector",
        "district_name": dist_name,
        "state_name": st_name,
        "Water_Turbidity_NTU": eval_res["final_turbidity"],
        "Water_pH": ph_val,
        "TDS_mg_L": tds_val,
        "Water_Temperature_C": temp_val,
        "Water_Image": fname,
        "image_url": f"/media/captured_images/{fname}",
        "image_subject_name": eval_res["subject_label"],
        "Latitude": lat,
        "Longitude": lon,
        "Timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "clarity_valid": int(eval_res["is_safe"]),
        "clarity_level": eval_res["clarity_level"],
        "clarity_score": eval_res["clarity_score"],
        "confidence_score": eval_res["confidence_score"],
        "min_max_summary": eval_res["min_max_summary"],
        "failure_reason": eval_res["reason"],
        "treatment_plan": eval_res["treatment_plan"],
        "source_type": "Searched Location Clarity (IOT Sensor)",
    }


def seed_default_data():
    """Seed default admin superuser and initial reference location predictions if empty."""
    admin_user, created = User.objects.get_or_create(
        username="admin",
        defaults={
            "email": "admin@system.in",
            "first_name": "Administrator",
            "is_staff": True,
            "is_superuser": True,
        },
    )
    if created:
        admin_user.set_password("admin123")
        admin_user.save()
    UserProfile.objects.get_or_create(
        user=admin_user,
        defaults={"full_name": "Administrator", "role": "admin", "organization": "AquaVision AI"},
    )

    if WaterPrediction.objects.exists():
        return

    for idx, loc in enumerate(REFERENCE_LOCATIONS):
        img_saved = ensure_sample_image(
            loc["Water_Image"], "Clear" if loc["Water_Turbidity_NTU"] <= 5.0 else "Turbid"
        )
        saved_path = os.path.join(settings.CAPTURED_IMAGES_DIR, img_saved)
        ts = f"2026-12-14 {(8 + (idx % 12)):02d}:{(idx * 5) % 60:02d}:00"
        create_prediction_record(
            user=None,
            user_email="system@cloud.in",
            location_name=loc["location_name"],
            area_type=loc["area_type"],
            village_street=loc["village_street"],
            district_name=loc["district_name"],
            state_name=loc["state_name"],
            turbidity=loc["Water_Turbidity_NTU"],
            ph=loc["Water_pH"],
            tds=loc["TDS_mg_L"],
            temp=loc["Water_Temperature_C"],
            lat=loc["Latitude"],
            lon=loc["Longitude"],
            timestamp=ts,
            image_filename=img_saved,
            saved_path=saved_path,
            original_filename=img_saved,
            is_webcam=False,
            has_real_image=False,
            source_type="IOT Sensor / Cloud Dataset",
        )
