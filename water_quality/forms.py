"""Django forms for authentication, prediction inputs, and IoT/Cloud dataset uploads."""
from django import forms
from django.contrib.auth.models import User


class UserRegistrationForm(forms.Form):
    """User signup form matching existing registration fields."""

    name = forms.CharField(
        max_length=150,
        label="Full Name",
        widget=forms.TextInput(attrs={"class": "form-control", "required": True}),
    )
    email = forms.EmailField(
        label="Email",
        widget=forms.EmailInput(attrs={"class": "form-control", "required": True}),
    )
    password = forms.CharField(
        label="Password",
        min_length=4,
        widget=forms.PasswordInput(attrs={"class": "form-control", "required": True}),
    )

    def clean_email(self):
        email = self.cleaned_data["email"].strip().lower()
        if User.objects.filter(email__iexact=email).exists() or User.objects.filter(username__iexact=email).exists():
            raise forms.ValidationError("Email already registered. Please login.")
        return email


class UserLoginForm(forms.Form):
    """User login form using email and password."""

    email = forms.EmailField(
        label="Email",
        widget=forms.EmailInput(attrs={"class": "form-control", "required": True}),
    )
    password = forms.CharField(
        label="Password",
        widget=forms.PasswordInput(attrs={"class": "form-control", "required": True}),
    )


class AdminLoginForm(forms.Form):
    """Admin login form using username and password."""

    username = forms.CharField(
        max_length=150,
        label="Username",
        widget=forms.TextInput(attrs={"class": "form-control", "placeholder": "admin", "required": True}),
    )
    password = forms.CharField(
        label="Password",
        widget=forms.PasswordInput(attrs={"class": "form-control", "placeholder": "admin123", "required": True}),
    )


class WaterPredictionForm(forms.Form):
    """Form validating single camera/image + IoT sensor prediction input."""

    AREA_CHOICES = [
        ("Village", "Village"),
        ("Street", "Street"),
        ("District", "District"),
        ("State", "State"),
        ("Lake", "Lake"),
    ]

    area_type = forms.ChoiceField(choices=AREA_CHOICES, required=False, initial="Village")
    location_name = forms.CharField(max_length=255, required=False, initial="Local Sample Point")
    village_street = forms.CharField(max_length=255, required=False, initial="Main Street")
    district_name = forms.CharField(max_length=120, required=False, initial="Bapatla")
    state_name = forms.CharField(max_length=120, required=False, initial="Andhra Pradesh")
    Water_Turbidity_NTU = forms.FloatField(required=False)
    Water_pH = forms.FloatField(required=False, initial=7.2)
    TDS_mg_L = forms.FloatField(required=False, initial=250.0)
    Water_Temperature_C = forms.FloatField(required=False, initial=27.5)
    Latitude = forms.FloatField(required=False, initial=16.0850)
    Longitude = forms.FloatField(required=False, initial=80.1650)
    Timestamp = forms.CharField(max_length=64, required=False)
    Water_Image = forms.ImageField(required=False)
    webcam_image_data = forms.CharField(required=False, widget=forms.HiddenInput())
    pre_saved_image = forms.CharField(required=False, widget=forms.HiddenInput())


class IoTDatasetUploadForm(forms.Form):
    """Form for IoT sensor CSV dataset batch prediction."""

    iot_csv_file = forms.FileField(required=True)
    iot_location_name = forms.CharField(max_length=255, required=False, initial="IOT Sensor Dataset Station")
    iot_area_type = forms.CharField(max_length=50, required=False, initial="Village")
    iot_district_name = forms.CharField(max_length=120, required=False, initial="Bapatla")
    iot_state_name = forms.CharField(max_length=120, required=False, initial="Andhra Pradesh")
    iot_lat = forms.FloatField(required=False, initial=16.0850)
    iot_lon = forms.FloatField(required=False, initial=80.1650)
    Water_Image = forms.ImageField(required=False)


class CloudDatasetUploadForm(forms.Form):
    """Form for Admin Cloud CSV dataset upload."""

    cloud_csv_file = forms.FileField(required=True)


class ThingSpeakForm(forms.Form):
    """Form for fetching and predicting ThingSpeak cloud IoT feeds."""

    thingspeak_channel_id = forms.CharField(max_length=64, required=False)
    thingspeak_read_api_key = forms.CharField(max_length=128, required=False)
    thingspeak_results = forms.IntegerField(required=False, initial=6, min_value=1, max_value=30)
    turbidity_field = forms.CharField(max_length=32, required=False, initial="field1")
    ph_field = forms.CharField(max_length=32, required=False, initial="field2")
    tds_field = forms.CharField(max_length=32, required=False, initial="field3")
    temp_field = forms.CharField(max_length=32, required=False, initial="field4")
    ts_location_name = forms.CharField(max_length=255, required=False, initial="ThingSpeak IOT Sensor Station")
    ts_area_type = forms.CharField(max_length=50, required=False, initial="Village")
    ts_district_name = forms.CharField(max_length=120, required=False, initial="Bapatla")
    ts_state_name = forms.CharField(max_length=120, required=False, initial="Andhra Pradesh")
    ts_lat = forms.FloatField(required=False, initial=16.0850)
    ts_lon = forms.FloatField(required=False, initial=80.1650)
