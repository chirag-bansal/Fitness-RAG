"""
embedder.py — loads the local embedding model once and reuses it everywhere
(both for semantic chunking and for vector storage/retrieval), so there's no
duplicate model loading and no external API calls.
"""
from sentence_transformers import SentenceTransformer
import config

_model = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(config.EMBED_MODEL)
    return _model


def embed(texts: list[str]) -> list[list[float]]:
    model = get_model()
    vectors = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    return vectors.tolist()
