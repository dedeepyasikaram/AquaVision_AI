"""URL routing for water_quality application."""
from django.urls import path, re_path

from . import views

app_name = "water_quality"

urlpatterns = [
    path("", views.home, name="home"),
    path("about/", views.about, name="about"),
    path("register/", views.register_view, name="register"),
    path("signup/", views.register_view, name="signup"),
    path("login/", views.login_view, name="login"),
    path("logout/", views.logout_view, name="logout"),
    path("dashboard/", views.user_dashboard, name="user_dashboard"),
    path("predict/", views.predict, name="predict"),
    path("camera/ip-webcam/start/", views.start_ip_webcam, name="ip_webcam_start"),
    path("camera/ip-webcam/frame/", views.ip_webcam_frame, name="ip_webcam_frame"),
    path("camera/ip-webcam/capture/", views.capture_ip_webcam, name="ip_webcam_capture"),
    path("camera/ip-webcam/stop/", views.stop_ip_webcam, name="ip_webcam_stop"),
    path("predict/thingspeak/", views.predict_thingspeak, name="predict_thingspeak"),
    path("predict/iot_dataset/", views.predict_iot_dataset, name="predict_iot_dataset"),
    path("history/", views.history, name="history"),
    path("mapping/", views.mapping, name="mapping"),
    path("visualization/", views.visualization, name="visualization"),
    # Admin dashboard & dataset management routes (registered before Django's admin.site.urls)
    path("admin/login/", views.admin_login_view, name="admin_login"),
    path("admin/dashboard/", views.admin_dashboard, name="admin_dashboard"),
    path("admin/predict/", views.admin_predict, name="admin_predict"),
    path("admin/upload_cloud_dataset/", views.upload_cloud_dataset, name="upload_cloud_dataset"),
    path("admin/sync_cloud/", views.sync_cloud_dataset, name="sync_cloud"),
    path("admin/download_dataset/", views.download_dataset, name="download_dataset"),
    # JSON APIs (optional trailing slash for POST/JS compatibility)
    re_path(r"^api/auto_save_image/?$", views.auto_save_image, name="auto_save_image"),
    re_path(r"^api/iot/ingest/?$", views.iot_ingest, name="iot_ingest"),
]
