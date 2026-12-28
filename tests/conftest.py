"""Stand-ins for the embedding model and Ollama, so tests are fast and offline."""
import sys
import types

import numpy as np
import pytest

TOPICS = ["protein", "squat", "sleep"]


class FakeModel:
    """Places a text by how often it mentions each topic word."""

    def __init__(self, *args):
        pass

    def encode(self, texts, **kwargs):
        return np.array(
            [[t.lower().count(w) + 0.01 for w in TOPICS] for t in texts], dtype=float
        )


fake = types.ModuleType("sentence_transformers")
fake.SentenceTransformer = FakeModel
sys.modules["sentence_transformers"] = fake


@pytest.fixture
def app(tmp_path, monkeypatch):
    """The API with an empty database, its own upload folder and a scripted LLM."""
    import config
    import llm
    import main
    import vector_store

    uploads = tmp_path / "uploads"
    uploads.mkdir()
    monkeypatch.setattr(config, "UPLOAD_DIR", str(uploads))
    monkeypatch.setattr(config, "DB_DIR", str(tmp_path / "db"))
    monkeypatch.setattr(vector_store, "_client", None)
    monkeypatch.setattr(vector_store, "_collection", None)

    prompts = []
    monkeypatch.setattr(llm, "is_running", lambda: True)
    monkeypatch.setattr(llm, "list_models", lambda: ["llama3.1:latest"])
    monkeypatch.setattr(llm, "ask", lambda prompt, model=None: prompts.append(prompt) or "An answer.")

    from fastapi.testclient import TestClient

    client = TestClient(main.app)
    client.prompts = prompts
    client.uploads = uploads
    return client
