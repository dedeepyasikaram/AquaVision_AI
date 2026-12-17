"""
Django settings for AquaVision AI: Camera-Based Water Clarity Intelligence and Treatment Planning.
Compatible with Python 3.9.7 and Django 4.2 LTS.
"""

import os
from pathlib import Path
from django.contrib.messages import constants as messages

BASE_DIR = Path(__file__).resolve().parent.parent

SECRET_KEY = os.environ.get(
    "DJANGO_SECRET_KEY",
    "aquavision-django-water-clarity-2026-local-secret-key",
)

DEBUG = os.environ.get("DJANGO_DEBUG", "True").lower() in ("true", "1", "yes")

ALLOWED_HOSTS = ["*"]

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "water_quality.apps.WaterQualityConfig",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "config.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [BASE_DIR / "templates"],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.debug",
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

WSGI_APPLICATION = "config.wsgi.application"
ASGI_APPLICATION = "config.asgi.application"

DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": BASE_DIR / "db.sqlite3",
    }
}

AUTH_PASSWORD_VALIDATORS = [
    {
        "NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator",
    },
    {
        "NAME": "django.contrib.auth.password_validation.MinimumLengthValidator",
        "OPTIONS": {"min_length": 4},
    },
]

LANGUAGE_CODE = "en-us"
TIME_ZONE = "Asia/Kolkata"
USE_I18N = True
USE_TZ = True

STATIC_URL = "/static/"
STATICFILES_DIRS = [BASE_DIR / "static"]
STATIC_ROOT = BASE_DIR / "staticfiles"

MEDIA_URL = "/media/"
MEDIA_ROOT = BASE_DIR / "media"

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

LOGIN_URL = "water_quality:login"
LOGIN_REDIRECT_URL = "water_quality:user_dashboard"
LOGOUT_REDIRECT_URL = "water_quality:home"

DATA_UPLOAD_MAX_MEMORY_SIZE = 10 * 1024 * 1024
FILE_UPLOAD_MAX_MEMORY_SIZE = 10 * 1024 * 1024

MESSAGE_TAGS = {
    messages.DEBUG: "secondary",
    messages.INFO: "info",
    messages.SUCCESS: "success",
    messages.WARNING: "warning",
    messages.ERROR: "danger",
}

# AquaVision ML, Dataset & IoT Settings
DATASET_DIR = BASE_DIR / "dataset"
DATASET_PATH = DATASET_DIR / "cloud_water_dataset.csv"
SAMPLE_IOT_DATASET_PATH = DATASET_DIR / "sample_iot_sensor_dataset.csv"
MODEL_PATH = BASE_DIR / "ml_models" / "clarity_model.pkl"
CAPTURED_IMAGES_DIR = MEDIA_ROOT / "captured_images"
IOT_API_KEY = os.environ.get("IOT_API_KEY", "WC_IOT_KEY_2026_SECURE")

# IP Webcam uses a private-LAN IPv4 address and the app's /video stream endpoint.
IP_WEBCAM_OPEN_TIMEOUT_MS = int(os.environ.get("IP_WEBCAM_OPEN_TIMEOUT_MS", "5000"))
IP_WEBCAM_READ_TIMEOUT_MS = int(os.environ.get("IP_WEBCAM_READ_TIMEOUT_MS", "2000"))
IP_WEBCAM_IDLE_TIMEOUT_SECONDS = int(os.environ.get("IP_WEBCAM_IDLE_TIMEOUT_SECONDS", "90"))
