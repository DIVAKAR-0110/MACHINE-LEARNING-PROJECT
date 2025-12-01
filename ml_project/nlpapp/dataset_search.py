import numpy as np
import os
INDEX_DIR = "semantic_index"
EMBEDDINGS_FILE = os.path.join(INDEX_DIR, "dataset_embeddings.pkl")
SENTENCES_FILE = os.path.join(INDEX_DIR, "dataset_sentences.pkl")
import pickle
from sentence_transformers import SentenceTransformer

EMBEDDINGS_FILE = "dataset_embeddings.pkl"
SENTENCES_FILE = "dataset_sentences.pkl"

class DatasetSearch:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        os.makedirs(INDEX_DIR, exist_ok=True)
        self.model = SentenceTransformer(model_name)
        self.embeddings = None
        self.sentences = None
        self.load_embeddings()

    def load_embeddings(self):
        try:
            with open(EMBEDDINGS_FILE, 'rb') as f:
                self.embeddings = pickle.load(f)
            with open(SENTENCES_FILE, 'rb') as f:
                self.sentences = pickle.load(f)
        except FileNotFoundError:
            self.embeddings = []
            self.sentences = []
        # Optional catch for corrupt files here

    def save_embeddings(self):
        with open(EMBEDDINGS_FILE, 'wb') as f:
            pickle.dump(self.embeddings, f)
        with open(SENTENCES_FILE, 'wb') as f:
            pickle.dump(self.sentences, f)

    def build_index(self, texts):
        self.sentences = texts
        self.embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
        self.save_embeddings()

    def semantic_search(self, query, top_k=1):
        if not self.embeddings or not self.sentences:
            return []
        query_emb = self.model.encode([query], convert_to_numpy=True)[0]
        # Cosine similarity
        scores = np.dot(self.embeddings, query_emb) / (np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(query_emb))
        top_idx = np.argsort(scores)[::-1][:top_k]
        results = [(self.sentences[i], scores[i]) for i in top_idx]
        return results