"""
vector_store.py — thin wrapper around a local, persistent ChromaDB collection.
We compute embeddings ourselves (via embedder.py) and pass them in directly,
rather than letting Chroma manage the embedding model, so there's a single
source of truth for how text gets embedded.
"""
import chromadb

import config
from embedder import embed

_client = None
_collection = None


def get_collection():
    global _client, _collection
    if _collection is None:
        _client = chromadb.PersistentClient(path=config.DB_DIR)
        _collection = _client.get_or_create_collection(config.COLLECTION_NAME)
    return _collection


def add_chunks(doc_id: str, filename: str, chunks: list[str]) -> None:
    if not chunks:
        return
    collection = get_collection()
    embeddings = embed(chunks)
    ids = [f"{doc_id}-{i}" for i in range(len(chunks))]
    metadatas = [
        {"source": filename, "doc_id": doc_id, "chunk_index": i}
        for i in range(len(chunks))
    ]
    # Chroma limits how many rows one call may add, so long books go in batches.
    size = _client.get_max_batch_size()
    for i in range(0, len(chunks), size):
        part = slice(i, i + size)
        collection.add(
            ids=ids[part],
            documents=chunks[part],
            embeddings=embeddings[part],
            metadatas=metadatas[part],
        )


def delete_document(doc_id: str) -> bool:
    """Removes a document's chunks. Returns False if there was no such document."""
    collection = get_collection()
    if not collection.get(where={"doc_id": doc_id}, limit=1, include=[])["ids"]:
        return False
    collection.delete(where={"doc_id": doc_id})
    return True


def list_documents() -> list[dict]:
    """Returns one entry per uploaded document (not per chunk)."""
    collection = get_collection()
    data = collection.get(include=["metadatas"])
    seen = {}
    for meta in data.get("metadatas", []) or []:
        seen[meta.get("doc_id")] = meta.get("source")
    return [{"doc_id": doc_id, "filename": filename} for doc_id, filename in seen.items()]


def query(question: str, k: int = 4):
    """Returns a list of (chunk_text, metadata) tuples, most relevant first."""
    collection = get_collection()
    q_embedding = embed([question])[0]
    results = collection.query(query_embeddings=[q_embedding], n_results=k)
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    return list(zip(docs, metas))
