import io

import docx
import requests

import llm
import vector_store


def upload(app, name, text):
    data = text if isinstance(text, bytes) else text.encode()
    return app.post("/documents/upload", files=[("files", (name, data))]).json()["results"][0]


def test_upload_ask_and_delete(app):
    food = upload(app, "food.txt", "Protein builds muscle. Eat protein daily.")
    upload(app, "legs.md", "The squat trains legs. Do a squat twice a week.")
    assert food["status"] == "ingested"
    assert {d["filename"] for d in app.get("/documents").json()} == {"food.txt", "legs.md"}

    reply = app.post("/query", json={"question": "How much protein?", "k": 1}).json()
    assert reply == {"answer": "An answer.", "sources": ["food.txt"]}
    assert "Eat protein daily." in app.prompts[0]
    assert "squat" not in app.prompts[0]

    assert app.delete(f"/documents/{food['doc_id']}").status_code == 200
    assert [d["filename"] for d in app.get("/documents").json()] == ["legs.md"]
    assert len(list(app.uploads.iterdir())) == 1


def test_reads_docx(app):
    d = docx.Document()
    d.add_paragraph("Sleep helps recovery.")
    out = io.BytesIO()
    d.save(out)
    assert upload(app, "sleep.docx", out.getvalue())["status"] == "ingested"


def test_bad_files_are_reported_and_not_kept(app):
    assert upload(app, "photo.png", "x")["status"] == "skipped"
    assert upload(app, "empty.txt", "  ")["status"] == "error"
    assert upload(app, "broken.pdf", "not a pdf")["status"] == "error"
    assert list(app.uploads.iterdir()) == []


def test_delete_needs_the_exact_id(app):
    doc = upload(app, "food.txt", "Protein builds muscle.")
    assert app.delete(f"/documents/{doc['doc_id'][:3]}").status_code == 404
    assert len(list(app.uploads.iterdir())) == 1


def test_question_is_checked(app):
    assert app.post("/query", json={"question": "  "}).status_code == 400
    assert app.post("/query", json={"question": "protein?", "k": 0}).status_code == 422


def test_works_with_no_documents(app):
    reply = app.post("/query", json={"question": "protein?"}).json()
    assert reply["sources"] == []
    assert "no relevant documents" in app.prompts[0]


def test_ollama_not_running(app, monkeypatch):
    monkeypatch.setattr(llm, "is_running", lambda: False)
    assert app.post("/query", json={"question": "protein?"}).status_code == 503


def test_model_not_installed_is_explained(app, monkeypatch):
    monkeypatch.undo()  # use the real llm.ask
    monkeypatch.setattr(llm, "is_running", lambda: True)
    monkeypatch.setattr(vector_store, "query", lambda q, k: [])
    missing = requests.Response()
    missing.status_code = 404
    monkeypatch.setattr(requests, "post", lambda *a, **k: missing)
    reply = app.post("/query", json={"question": "protein?", "model": "phi3"})
    assert reply.status_code == 502
    assert "ollama pull phi3" in reply.json()["detail"]


def test_long_books_are_added_in_batches(app, monkeypatch):
    vector_store.get_collection()
    monkeypatch.setattr(vector_store._client, "get_max_batch_size", lambda: 3, raising=False)
    vector_store.add_chunks("book", "book.pdf", [f"protein {i}" for i in range(8)])
    assert vector_store.get_collection().count() == 8


def test_only_local_pages_may_call_the_api(app):
    def allowed(origin):
        return app.get("/documents", headers={"Origin": origin}).headers.get("access-control-allow-origin")

    assert allowed("http://localhost:5500") == "http://localhost:5500"
    assert allowed("https://example.com") is None
    assert allowed("http://localhost.example.com") is None
