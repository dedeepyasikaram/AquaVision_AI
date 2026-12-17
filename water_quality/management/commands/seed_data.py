"""Management command to seed default admin user, ML model, and reference locations."""
from django.core.management.base import BaseCommand

from water_quality.ml_prediction import get_ml_model
from water_quality.services import seed_default_data


class Command(BaseCommand):
    help = "Seed default admin user, ML model, and initial reference water clarity records."

    def handle(self, *args, **options):
        get_ml_model()
        seed_default_data()
        self.stdout.write(self.style.SUCCESS("AquaVision AI initial data and ML model verified."))
