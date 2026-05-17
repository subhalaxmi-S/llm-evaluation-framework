from sentence_transformers import SentenceTransformer
import yaml

# Load config once at module level
with open("config.yaml") as f:
    config = yaml.safe_load(f)

# Load embedding model once - downloading happens only first time
# After first run it's cached locally, no internet needed
embedding_model = SentenceTransformer(config["embeddings"]["model_name"])

def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Convert a list of text strings into embedding vectors.
    
    Why embeddings: Computers can't compare text directly.
    Embeddings convert text into vectors of numbers where
    similar meanings = similar vectors. This lets ChromaDB
    find the most relevant document chunks for a question.
    """
    return embedding_model.encode(texts, show_progress_bar=False).tolist()

def embed_query(query: str) -> list[float]:
    """Single query embedding — used at search time"""
    return embedding_model.encode([query], show_progress_bar=False)[0].tolist()