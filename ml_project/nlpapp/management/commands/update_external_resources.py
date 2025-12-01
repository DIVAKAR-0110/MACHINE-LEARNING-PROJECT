from django.core.management.base import BaseCommand
from nlpapp.models import ExternalResource
from nlpapp.external_resources import google_search, youtube_search



class Command(BaseCommand):
    help = 'Update external resources for recent queries'

    def handle(self, *args, **kwargs):
        # Get last 10 distinct queries
        recent_queries = list(
            ExternalResource.objects.values_list('query', flat=True).distinct()[:10]
        )

        for query in recent_queries:
            self.stdout.write(f"Updating external data for query: {query}")

            # Update Google results
            google_results = google_search(query)
            for res in google_results:
                ExternalResource.objects.get_or_create(
                    resource_type='google',
                    query=query,
                    title=res['title'],
                    url=res['link'],
                    snippet=res['snippet']
                )

            # Update YouTube results
            youtube_results = youtube_search(query)
            for video in youtube_results:
                ExternalResource.objects.get_or_create(
                    resource_type='youtube',
                    query=query,
                    title=video['title'],
                    url=video['url'],
                    snippet=video['description']
                )

        self.stdout.write(self.style.SUCCESS("External resource update complete."))
