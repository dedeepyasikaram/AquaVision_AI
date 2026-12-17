"""Django ORM models for AquaVision AI."""
from django.contrib.auth.models import User
from django.db import models


class UserProfile(models.Model):
    """Extended profile for AquaVision AI users and administrators."""

    ROLE_CHOICES = [
        ("user", "Standard User"),
        ("admin", "Administrator"),
    ]

    user = models.OneToOneField(User, on_delete=models.CASCADE, related_name="profile")
    full_name = models.CharField(max_length=150)
    role = models.CharField(max_length=20, choices=ROLE_CHOICES, default="user")
    organization = models.CharField(max_length=150, blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        verbose_name = "User Profile"
        verbose_name_plural = "User Profiles"

    def __str__(self):
        return f"{self.full_name} ({self.user.email or self.user.username})"


class LocationInfo(models.Model):
    """Geographical location metadata for water sampling stations."""

    location_name = models.CharField(max_length=255)
    area_type = models.CharField(max_length=50, default="Village")
    village_street = models.CharField(max_length=255, blank=True, default="Main Street")
    district_name = models.CharField(max_length=120, blank=True, default="Bapatla")
    state_name = models.CharField(max_length=120, blank=True, default="Andhra Pradesh")
    latitude = models.FloatField(default=16.0850)
    longitude = models.FloatField(default=80.1650)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        verbose_name = "Location Info"
        verbose_name_plural = "Location Info"

    def __str__(self):
        return f"{self.location_name} ({self.district_name}, {self.state_name})"


class CapturedImage(models.Model):
    """Stores camera-captured or uploaded water sample images and visual features."""

    user = models.ForeignKey(
        User, on_delete=models.SET_NULL, null=True, blank=True, related_name="captured_images"
    )
    image = models.ImageField(upload_to="captured_images/")
    original_filename = models.CharField(max_length=255, blank=True, default="")
    image_subject_name = models.CharField(max_length=255, blank=True, default="Water Sample")
    is_webcam = models.BooleanField(default=False)
    has_real_image = models.BooleanField(default=True)
    img_turbidity_est = models.FloatField(null=True, blank=True)
    img_clarity_index = models.FloatField(null=True, blank=True)
    captured_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        verbose_name = "Captured Image"
        verbose_name_plural = "Captured Images"
        ordering = ["-id"]

    def __str__(self):
        return f"{self.image_subject_name} ({self.original_filename or self.image.name})"


class IoTSensorReading(models.Model):
    """Stores IoT sensor telemetry readings (Turbidity, pH, TDS, Temperature)."""

    user = models.ForeignKey(
        User, on_delete=models.SET_NULL, null=True, blank=True, related_name="sensor_readings"
    )
    location = models.ForeignKey(
        LocationInfo, on_delete=models.SET_NULL, null=True, blank=True, related_name="sensor_readings"
    )
    turbidity_ntu = models.FloatField()
    ph = models.FloatField()
    tds_mg_l = models.FloatField()
    temperature_c = models.FloatField()
    source_type = models.CharField(max_length=120, default="IOT Sensor")
    channel_id = models.CharField(max_length=64, blank=True, default="")
    recorded_at = models.CharField(max_length=64)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        verbose_name = "IoT Sensor Reading"
        verbose_name_plural = "IoT Sensor Readings"
        ordering = ["-id"]

    def __str__(self):
        return f"NTU:{self.turbidity_ntu} pH:{self.ph} TDS:{self.tds_mg_l} ({self.recorded_at})"


class WaterPrediction(models.Model):
    """Complete water clarity prediction record combining camera, ML, IoT sensors, GPS, and treatment plan."""

    user = models.ForeignKey(
        User, on_delete=models.SET_NULL, null=True, blank=True, related_name="predictions"
    )
    user_email = models.CharField(max_length=255, default="system@cloud.in")
    location = models.ForeignKey(
        LocationInfo, on_delete=models.SET_NULL, null=True, blank=True, related_name="predictions"
    )
    captured_image = models.ForeignKey(
        CapturedImage, on_delete=models.SET_NULL, null=True, blank=True, related_name="predictions"
    )
    sensor_reading = models.ForeignKey(
        IoTSensorReading, on_delete=models.SET_NULL, null=True, blank=True, related_name="predictions"
    )

    location_name = models.CharField(max_length=255)
    area_type = models.CharField(max_length=50, default="Village")
    village_street = models.CharField(max_length=255, blank=True, default="Main Street")
    district_name = models.CharField(max_length=120, blank=True, default="Bapatla")
    state_name = models.CharField(max_length=120, blank=True, default="Andhra Pradesh")

    water_turbidity_ntu = models.FloatField()
    water_ph = models.FloatField()
    tds_mg_l = models.FloatField()
    water_temperature_c = models.FloatField()

    water_image = models.ImageField(upload_to="captured_images/", blank=True, null=True)
    image_filename = models.CharField(max_length=255, blank=True, default="")
    image_subject_name = models.CharField(max_length=255, blank=True, default="Water Sample")

    latitude = models.FloatField(default=16.0850)
    longitude = models.FloatField(default=80.1650)
    timestamp = models.CharField(max_length=64)

    clarity_valid = models.BooleanField(default=True)
    clarity_level = models.CharField(max_length=50, default="Clear")
    clarity_score = models.FloatField(default=0.0)
    confidence_score = models.FloatField(default=0.0)
    min_max_summary = models.TextField(blank=True, default="")
    failure_reason = models.TextField(blank=True, default="")
    treatment_plan = models.TextField(blank=True, default="")
    source_type = models.CharField(max_length=120, default="IOT Sensor")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        verbose_name = "Water Prediction"
        verbose_name_plural = "Water Predictions"
        ordering = ["-id"]

    def __str__(self):
        status = "TRUE" if self.clarity_valid else "FALSE"
        return f"#{self.id} {self.location_name} [{self.clarity_level} / {status}]"

    @property
    def image_url(self):
        if self.water_image:
            try:
                return self.water_image.url
            except Exception:
                pass
        if self.image_filename:
            return f"/media/captured_images/{self.image_filename}"
        return ""

    # Compatibility aliases for template attributes matching original column names
    @property
    def Water_Turbidity_NTU(self):
        return self.water_turbidity_ntu

    @property
    def Water_pH(self):
        return self.water_ph

    @property
    def TDS_mg_L(self):
        return self.tds_mg_l

    @property
    def Water_Temperature_C(self):
        return self.water_temperature_c

    @property
    def Water_Image(self):
        return self.image_filename or (self.water_image.name.split("/")[-1] if self.water_image else "")

    @property
    def Latitude(self):
        return self.latitude

    @property
    def Longitude(self):
        return self.longitude

    @property
    def Timestamp(self):
        return self.timestamp

    def to_dict(self):
        """Serialize prediction into a JSON-friendly dictionary."""
        return {
            "id": self.id,
            "user_email": self.user_email,
            "location_name": self.location_name,
            "area_type": self.area_type,
            "village_street": self.village_street,
            "district_name": self.district_name,
            "state_name": self.state_name,
            "Water_Turbidity_NTU": self.water_turbidity_ntu,
            "Water_pH": self.water_ph,
            "TDS_mg_L": self.tds_mg_l,
            "Water_Temperature_C": self.water_temperature_c,
            "Water_Image": self.Water_Image,
            "image_url": self.image_url,
            "image_subject_name": self.image_subject_name,
            "Latitude": self.latitude,
            "Longitude": self.longitude,
            "Timestamp": self.timestamp,
            "clarity_valid": 1 if self.clarity_valid else 0,
            "clarity_level": self.clarity_level,
            "clarity_score": self.clarity_score,
            "confidence_score": self.confidence_score,
            "min_max_summary": self.min_max_summary,
            "failure_reason": self.failure_reason,
            "treatment_plan": self.treatment_plan,
            "source_type": self.source_type,
        }
