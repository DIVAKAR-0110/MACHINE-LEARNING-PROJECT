import pandas as pd
from django.core.management.base import BaseCommand
from nlpapp.models import Dataset
from nlpapp.views import ds_search, embedding_model, predict_intent, tokenizer, model
from nlpapp.utils import predict_intent
from nlpapp.views import predict_intent
from nlpapp.models import tokenizer, model, ds_search, embedding_model  # adjust imports accordingly

class Command(BaseCommand):
    help = "Debug uploaded datasets, semantic search, and intent prediction"

    def handle(self, *args, **kwargs):
        datasets = Dataset.objects.all()

        if not datasets:
            self.stdout.write("No datasets uploaded.")
            return

        texts = []
        labels = []
        self.stdout.write("\nLoaded datasets:\n")
        for ds in datasets:
            self.stdout.write(f" - {ds.name}: {ds.upload.path}")
            df = pd.read_csv(ds.upload.path)
            if 'text' in df.columns:
                texts.extend(df['text'].astype(str).tolist())
            if 'label' in df.columns:
                labels.extend(df['label'].tolist())

        self.stdout.write(f"\nTotal text entries: {len(texts)}")
        if texts:
            self.stdout.write(f"Sample text: {texts[0]}")

            # Build semantic index for loaded texts (overwrite existing)
            ds_search.build_index(texts)
            self.stdout.write("Built semantic search index.")

            # Show sample embeddings vector
            sample_emb = embedding_model.encode([texts[0]])[0]
            self.stdout.write(f"Sample embedding vector for first text (first 5 values): {sample_emb[:5]}")

            # Example semantic search for a simple query
            example_query = "example query"
            self.stdout.write(f"\nSemantic search results for query: '{example_query}'")
            results = ds_search.semantic_search(example_query)
            for res_text, score in results:
                self.stdout.write(f" - Score: {score:.4f} | Text: {res_text}")

            # Intent prediction test if labels and model exist
            if labels and model and tokenizer:
                self.stdout.write("\nIntent predictions on sample texts:")
                for test_text in texts[:5]:
                    pred_class = predict_intent(test_text, tokenizer, model)
                    self.stdout.write(f"Text: {test_text[:30]}... Predicted class: {pred_class}")
            else:
                self.stdout.write("No labels or model/tokenizer loaded, skipping intent prediction test.")
        else:
            self.stdout.write("No texts found in uploaded datasets.")
