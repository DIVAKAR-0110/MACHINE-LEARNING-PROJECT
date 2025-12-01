from django.core.management.base import BaseCommand
from .models import Dataset, NLPModel
from .views import train_model  # Import your training function here

class Command(BaseCommand):
    def handle(self, *args, **options):
        for dataset in Dataset.objects.all():
            if not NLPModel.objects.filter(dataset=dataset).exists():
                self.stdout.write(f"Training dataset: {dataset.name}")
                train_model(dataset)
