"""App configuration for water_quality."""
from django.apps import AppConfig
from django.db import connection
from django.db.models.signals import post_migrate


def _on_post_migrate(sender, **kwargs):
    if sender.name == "water_quality":
        existing_tables = connection.introspection.table_names()
        if "water_quality_userprofile" in existing_tables and "water_quality_waterprediction" in existing_tables:
            from .ml_prediction import get_ml_model
            from .services import seed_default_data

            get_ml_model()
            seed_default_data()


class WaterQualityConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "water_quality"
    verbose_name = "AquaVision Water Quality & IoT"

    def ready(self):
        post_migrate.connect(_on_post_migrate, sender=self)
