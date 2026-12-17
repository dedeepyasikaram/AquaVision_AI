"""Comprehensive test suite for AquaVision AI Django project."""
import base64
import io
import json
import os
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from django.conf import settings
from django.contrib.auth.models import User
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, TestCase, override_settings
from django.urls import reverse
from PIL import Image

from .models import (
    CapturedImage,
    IoTSensorReading,
    LocationInfo,
    UserProfile,
    WaterPrediction,
)
from .ip_camera import IPCameraError, IPCameraService
from .services import seed_default_data


def _make_test_image_bytes(color=(30, 120, 210), size=(64, 64)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    buf.seek(0)
    return buf.getvalue()


def _make_test_jpeg_bytes(color=(35, 135, 220), size=(64, 64)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


class AquaVisionDjangoTests(TestCase):
    def setUp(self):
        seed_default_data()
        self.client = Client()

    def test_seeded_data_and_home_page(self):
        self.assertGreaterEqual(WaterPrediction.objects.count(), 16)
        self.assertTrue(User.objects.filter(username="admin", is_staff=True).exists())
        resp = self.client.get(reverse("water_quality:home"))
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "Water Clarity Intelligence")

    def test_about_and_mapping_pages(self):
        resp_about = self.client.get(reverse("water_quality:about"))
        self.assertEqual(resp_about.status_code, 200)
        self.assertContains(resp_about, "Water_Turbidity_NTU")

        resp_map = self.client.get(reverse("water_quality:mapping"))
        self.assertEqual(resp_map.status_code, 200)
        self.assertContains(resp_map, "allInOneMap")
        self.assertContains(resp_map, "Murukondapadu Village Pond")

        resp_search = self.client.get(reverse("water_quality:mapping"), {"q": "Dal Lake", "category": "Lake"})
        self.assertEqual(resp_search.status_code, 200)
        self.assertContains(resp_search, "Dal Lake")

    def test_user_signup_login_logout_and_protected_routes(self):
        # Protected route redirects when unauthenticated
        resp = self.client.get(reverse("water_quality:user_dashboard"))
        self.assertEqual(resp.status_code, 302)

        # Register user
        resp = self.client.post(
            reverse("water_quality:signup"),
            {"name": "Test User", "email": "testuser@example.com", "password": "pass1234"},
        )
        self.assertRedirects(resp, reverse("water_quality:login"))
        self.assertTrue(UserProfile.objects.filter(full_name="Test User").exists())

        # Login user
        resp = self.client.post(
            reverse("water_quality:login"),
            {"email": "testuser@example.com", "password": "pass1234"},
        )
        self.assertRedirects(resp, reverse("water_quality:user_dashboard"))

        # Access dashboard, prediction page & visualization
        dashboard_response = self.client.get(reverse("water_quality:user_dashboard"))
        self.assertEqual(dashboard_response.status_code, 200)
        self.assertContains(dashboard_response, "Live IP Webcam")
        self.assertContains(dashboard_response, "Capture Water Image")
        self.assertEqual(self.client.get(reverse("water_quality:predict")).status_code, 200)
        self.assertEqual(self.client.get(reverse("water_quality:visualization")).status_code, 200)

        # Logout
        self.client.get(reverse("water_quality:logout"))
        self.assertEqual(self.client.get(reverse("water_quality:user_dashboard")).status_code, 302)

    def test_image_prediction_clear_and_dirty_results(self):
        self.client.post(
            reverse("water_quality:signup"),
            {"name": "Predictor", "email": "pred@example.com", "password": "pass1234"},
        )
        self.client.post(
            reverse("water_quality:login"),
            {"email": "pred@example.com", "password": "pass1234"},
        )

        # Clear water prediction (blue-tinted clear image + safe sensor values)
        clear_img = SimpleUploadedFile("clear_pond.png", _make_test_image_bytes((35, 135, 220)), content_type="image/png")
        resp_clear = self.client.post(
            reverse("water_quality:predict"),
            {
                "area_type": "Lake",
                "location_name": "Clean Spring",
                "village_street": "North Road",
                "district_name": "Bapatla",
                "state_name": "Andhra Pradesh",
                "Water_Turbidity_NTU": "1.8",
                "Water_pH": "7.2",
                "TDS_mg_L": "220",
                "Water_Temperature_C": "26.0",
                "Latitude": "16.1000",
                "Longitude": "80.2000",
                "Water_Image": clear_img,
            },
        )
        self.assertEqual(resp_clear.status_code, 200)
        self.assertContains(resp_clear, "TRUE (Clear & Safe)")
        self.assertContains(resp_clear, "Confidence:")

        # Dirty water prediction (muddy brown image + unsafe turbidity & TDS)
        dirty_img = SimpleUploadedFile("muddy_canal.png", _make_test_image_bytes((150, 95, 45)), content_type="image/png")
        resp_dirty = self.client.post(
            reverse("water_quality:predict"),
            {
                "area_type": "District",
                "location_name": "Muddy Drain",
                "village_street": "Canal Bank",
                "district_name": "Guntur",
                "state_name": "Andhra Pradesh",
                "Water_Turbidity_NTU": "24.5",
                "Water_pH": "8.9",
                "TDS_mg_L": "890",
                "Water_Temperature_C": "30.0",
                "Latitude": "16.3000",
                "Longitude": "80.4000",
                "Water_Image": dirty_img,
            },
        )
        self.assertEqual(resp_dirty.status_code, 200)
        self.assertContains(resp_dirty, "FALSE (Dirty / Unsafe)")
        self.assertContains(resp_dirty, "Alum/PAC")
        self.assertContains(resp_dirty, "Reverse Osmosis")

        # Verify history shows both predictions
        resp_hist = self.client.get(reverse("water_quality:history"))
        self.assertEqual(resp_hist.status_code, 200)
        self.assertContains(resp_hist, "Clean Spring")
        self.assertContains(resp_hist, "Muddy Drain")

    def test_webcam_auto_save_and_iot_csv_and_ingest(self):
        self.client.post(
            reverse("water_quality:signup"),
            {"name": "IoT User", "email": "iot@example.com", "password": "pass1234"},
        )
        self.client.post(
            reverse("water_quality:login"),
            {"email": "iot@example.com", "password": "pass1234"},
        )

        # Base64 webcam capture auto-save
        b64_img = base64.b64encode(_make_test_image_bytes((40, 140, 210))).decode("ascii")
        resp_auto = self.client.post(
            reverse("water_quality:auto_save_image"),
            {"webcam_image_data": f"data:image/png;base64,{b64_img}", "Latitude": "16.0850", "Longitude": "80.1650"},
        )
        self.assertEqual(resp_auto.status_code, 200)
        self.assertEqual(resp_auto.json()["status"], "success")

        # IoT CSV upload using sample_iot_sensor_dataset.csv
        with open(settings.SAMPLE_IOT_DATASET_PATH, "rb") as f:
            csv_file = SimpleUploadedFile("sample_iot_sensor_dataset.csv", f.read(), content_type="text/csv")
        resp_csv = self.client.post(
            reverse("water_quality:predict_iot_dataset"),
            {"iot_csv_file": csv_file, "iot_location_name": "Test IoT Station"},
        )
        self.assertEqual(resp_csv.status_code, 200)
        self.assertContains(resp_csv, "Batch Predictions")

        # ThingSpeak fallback prediction
        resp_ts = self.client.post(
            reverse("water_quality:predict_thingspeak"),
            {"thingspeak_channel_id": "", "thingspeak_results": "4", "ts_location_name": "TS Station"},
        )
        self.assertEqual(resp_ts.status_code, 200)
        self.assertContains(resp_ts, "Batch Predictions")

        # IoT JSON API ingest
        resp_api = self.client.post(
            "/api/iot/ingest",
            data=json.dumps(
                {
                    "Water_Turbidity_NTU": 19.2,
                    "Water_pH": 6.1,
                    "TDS_mg_L": 760.0,
                    "Water_Temperature_C": 29.5,
                    "location_name": "ESP32 Sensor Node",
                    "Latitude": 16.50,
                    "Longitude": 80.64,
                }
            ),
            content_type="application/json",
            HTTP_X_API_KEY=settings.IOT_API_KEY,
        )
        self.assertEqual(resp_api.status_code, 200)
        payload = resp_api.json()
        self.assertEqual(payload["status"], "success")
        self.assertFalse(payload["Clarity_Valid"])

    def test_admin_login_dashboard_and_django_admin(self):
        resp = self.client.post(
            reverse("water_quality:admin_login"),
            {"username": "admin", "password": "admin123"},
        )
        self.assertRedirects(resp, reverse("water_quality:admin_dashboard"))
        self.assertEqual(self.client.get(reverse("water_quality:admin_dashboard")).status_code, 200)
        self.assertEqual(self.client.get(reverse("water_quality:download_dataset")).status_code, 200)
        self.assertEqual(self.client.get("/admin/").status_code, 200)


class IPWebcamIntegrationTests(TestCase):
    def setUp(self):
        self.media_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.media_dir.cleanup)
        settings_override = override_settings(
            MEDIA_ROOT=self.media_dir.name,
            CAPTURED_IMAGES_DIR=Path(self.media_dir.name) / "captured_images",
        )
        settings_override.enable()
        self.addCleanup(settings_override.disable)

        self.user = User.objects.create_user(
            username="camera-user@example.com",
            email="camera-user@example.com",
            password="pass1234",
        )
        self.client = Client()
        self.client.force_login(self.user)

    def test_ip_webcam_capture_uses_existing_prediction_and_history(self):
        with patch("water_quality.views.camera_service.start") as start_camera:
            response = self.client.post(
                reverse("water_quality:ip_webcam_start"),
                {"ip_address": "192.168.1.105", "port": "8080"},
            )
        self.assertEqual(response.status_code, 200)
        start_camera.assert_called_once_with("192.168.1.105", 8080, self.user.pk)

        with patch(
            "water_quality.views.camera_service.get_jpeg",
            return_value=_make_test_jpeg_bytes(),
        ):
            capture_response = self.client.post(reverse("water_quality:ip_webcam_capture"))
        self.assertEqual(capture_response.status_code, 200)
        capture = capture_response.json()
        self.assertEqual(capture["status"], "success")
        image_path = Path(self.media_dir.name) / "captured_images" / capture["filename"]
        self.assertTrue(image_path.is_file())

        prediction_response = self.client.post(
            reverse("water_quality:predict"),
            {
                "area_type": "Lake",
                "location_name": "IP Webcam Test Pond",
                "village_street": "Test Shore",
                "district_name": "Bapatla",
                "state_name": "Andhra Pradesh",
                "Water_pH": "7.2",
                "TDS_mg_L": "220",
                "Water_Temperature_C": "26.0",
                "Latitude": "16.1000",
                "Longitude": "80.2000",
                "Timestamp": "2026-12-16 12:00:00",
                "pre_saved_image": capture["filename"],
            },
        )
        self.assertEqual(prediction_response.status_code, 200)
        prediction = WaterPrediction.objects.get(user=self.user, location_name="IP Webcam Test Pond")
        self.assertTrue(prediction.image_filename.startswith("webcam_ip_"))
        self.assertIn("IP Webcam", prediction.source_type)
        self.assertIn(prediction.clarity_level, ("Clear", "Moderate", "Dirty / Turbid"))
        self.assertGreaterEqual(prediction.confidence_score, 0)
        self.assertLessEqual(prediction.confidence_score, 100)

        history_response = self.client.get(reverse("water_quality:history"), {"scope": "mine"})
        self.assertEqual(history_response.status_code, 200)
        self.assertContains(history_response, capture["filename"])
        self.assertContains(history_response, "IP Webcam Test Pond")

    def test_ip_webcam_rejects_non_private_camera_addresses(self):
        with patch("water_quality.views.camera_service.start") as start_camera:
            response = self.client.post(
                reverse("water_quality:ip_webcam_start"),
                {"ip_address": "8.8.8.8", "port": "8080"},
            )
        self.assertEqual(response.status_code, 400)
        self.assertIn("private IPv4", response.json()["message"])
        start_camera.assert_not_called()

    def test_invalid_image_upload_is_rejected_without_creating_prediction(self):
        image = SimpleUploadedFile("not-an-image.png", b"not an image", content_type="image/png")
        response = self.client.post(
            reverse("water_quality:predict"),
            {"Water_Image": image, "location_name": "Invalid Image Test"},
            follow=True,
        )
        self.assertContains(response, "not a valid supported image")
        self.assertFalse(WaterPrediction.objects.filter(user=self.user, location_name="Invalid Image Test").exists())

    def test_missing_saved_capture_does_not_fall_back_to_sample_image(self):
        response = self.client.post(
            reverse("water_quality:predict"),
            {"pre_saved_image": "webcam_ip_missing.jpg", "location_name": "Missing Capture Test"},
            follow=True,
        )
        self.assertContains(response, "saved capture could not be found")
        self.assertFalse(
            WaterPrediction.objects.filter(user=self.user, location_name="Missing Capture Test").exists()
        )


class IPCameraServiceTests(TestCase):
    def test_reader_caches_frames_and_releases_camera_on_stop(self):
        class FakeCapture:
            def __init__(self):
                self.released = False

            def isOpened(self):
                return True

            def read(self):
                time.sleep(0.01)
                return True, np.zeros((24, 32, 3), dtype=np.uint8)

            def release(self):
                self.released = True

        fake_capture = FakeCapture()
        with patch("water_quality.ip_camera.cv2.VideoCapture", return_value=fake_capture):
            service = IPCameraService()
            service.start("192.168.1.105", 8080, owner_id=7)
            image_bytes = service.get_jpeg(owner_id=7)
            self.assertTrue(image_bytes.startswith(b"\xff\xd8"))
            with self.assertRaises(IPCameraError):
                service.get_jpeg(owner_id=8)
            service.stop(owner_id=7)

        self.assertTrue(fake_capture.released)
        with self.assertRaises(IPCameraError):
            service.get_jpeg(owner_id=7)

    def test_start_reconnects_after_stale_stream_error(self):
        class FakeCapture:
            def __init__(self):
                self.released = False

            def isOpened(self):
                return True

            def read(self):
                time.sleep(0.01)
                return True, np.zeros((24, 32, 3), dtype=np.uint8)

            def release(self):
                self.released = True

        old_capture = FakeCapture()
        new_capture = FakeCapture()
        service = IPCameraService()
        with patch(
            "water_quality.ip_camera.cv2.VideoCapture",
            side_effect=[old_capture, new_capture],
        ) as open_camera:
            service.start("192.168.1.105", 8080, owner_id=7)
            with service._lock:
                service._error = "stale frame"
            service.start("192.168.1.105", 8080, owner_id=7)
            self.assertEqual(open_camera.call_count, 2)
            service.stop(owner_id=7)

        self.assertTrue(old_capture.released)
        self.assertTrue(new_capture.released)

    def test_reader_reports_failed_open_and_disconnected_stream(self):
        class FakeCapture:
            def __init__(self, opened, read_result):
                self.opened = opened
                self.read_result = read_result
                self.released = False

            def isOpened(self):
                return self.opened

            def read(self):
                if isinstance(self.read_result, Exception):
                    raise self.read_result
                return self.read_result

            def release(self):
                self.released = True

        service = IPCameraService()
        unopened_capture = FakeCapture(False, (False, None))
        with patch("water_quality.ip_camera.cv2.VideoCapture", return_value=unopened_capture):
            with self.assertRaisesRegex(IPCameraError, "Could not connect"):
                service.start("192.168.1.105", 8080, owner_id=7)
        self.assertTrue(unopened_capture.released)

        disconnected_capture = FakeCapture(True, (False, None))
        with patch("water_quality.ip_camera.cv2.VideoCapture", return_value=disconnected_capture):
            with self.assertRaisesRegex(IPCameraError, "stopped sending frames"):
                service.start("192.168.1.105", 8080, owner_id=7)
        self.assertTrue(disconnected_capture.released)
