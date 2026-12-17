"""Django Admin registrations for AquaVision AI."""
from django.contrib import admin
from django.utils.html import format_html

from .models import (
    CapturedImage,
    IoTSensorReading,
    LocationInfo,
    UserProfile,
    WaterPrediction,
)


@admin.register(UserProfile)
class UserProfileAdmin(admin.ModelAdmin):
    list_display = ("full_name", "user", "role", "organization", "created_at")
    list_filter = ("role", "created_at")
    search_fields = ("full_name", "user__username", "user__email", "organization")


@admin.register(LocationInfo)
class LocationInfoAdmin(admin.ModelAdmin):
    list_display = ("location_name", "area_type", "district_name", "state_name", "latitude", "longitude")
    list_filter = ("area_type", "state_name")
    search_fields = ("location_name", "district_name", "state_name", "village_street")


@admin.register(CapturedImage)
class CapturedImageAdmin(admin.ModelAdmin):
    list_display = ("id", "image_subject_name", "original_filename", "is_webcam", "img_turbidity_est", "captured_at", "preview")
    list_filter = ("is_webcam", "has_real_image", "captured_at")
    search_fields = ("image_subject_name", "original_filename")

    def preview(self, obj):
        if obj.image:
            return format_html('<img src="{}" style="width:60px;height:40px;object-fit:cover;border-radius:4px;" />', obj.image.url)
        return "-"

    preview.short_description = "Image"


@admin.register(IoTSensorReading)
class IoTSensorReadingAdmin(admin.ModelAdmin):
    list_display = ("id", "location", "turbidity_ntu", "ph", "tds_mg_l", "temperature_c", "source_type", "recorded_at")
    list_filter = ("source_type", "created_at")
    search_fields = ("location__location_name", "channel_id", "source_type")


@admin.register(WaterPrediction)
class WaterPredictionAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "location_name",
        "area_type",
        "state_name",
        "water_turbidity_ntu",
        "water_ph",
        "tds_mg_l",
        "water_temperature_c",
        "clarity_level",
        "clarity_valid",
        "clarity_score",
        "confidence_score",
        "timestamp",
        "thumbnail",
    )
    list_filter = ("clarity_valid", "clarity_level", "area_type", "state_name", "source_type")
    search_fields = ("location_name", "district_name", "state_name", "user_email", "image_subject_name")
    readonly_fields = ("created_at",)

    def thumbnail(self, obj):
        url = obj.image_url
        if url:
            return format_html('<img src="{}" style="width:60px;height:40px;object-fit:cover;border-radius:4px;" />', url)
        return "-"

    thumbnail.short_description = "Sample"
