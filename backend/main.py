"""
main.py — FastAPI backend.

Endpoints:
  GET    /health              -> backend + Ollama status, available models
  GET    /documents           -> list ingested documents
  POST   /documents/upload    -> upload one or more files; extracts, semantically
                                  chunks, embeds, and stores them
  DELETE /documents/{doc_id}  -> remove a document and its chunks
  POST   /query                -> ask a question, get an answer + sources

Run with:
    uvicorn main:app --reload --port 8000
"""
import os
import shutil
import uuid
from typing import List, Optional

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import config
import extractors
import chunking
import vector_store
import llm
import rag

app = FastAPI(title="Fitness & Nutrition RAG API")

# The frontend runs on a different port (e.g. 5500) than the backend (8000), so CORS
# has to allow that. Only pages served from this machine are allowed: with "*", any
# website open in the browser could read or delete the user's documents.
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    question: str
    k: int = Field(default=4, ge=1, le=20)
    model: Optional[str] = None


@app.get("/health")
def health():
    return {
        "backend": "ok",
        "ollama_running": llm.is_running(),
        "available_models": llm.list_models(),
    }


@app.get("/documents")
def get_documents():
    return vector_store.list_documents()


@app.post("/documents/upload")
def upload_documents(files: List[UploadFile] = File(...)):
    results = []
    for file in files:
        ext = os.path.splitext(file.filename)[1].lower()
        if ext not in config.ALLOWED_EXTENSIONS:
            results.append({
                "filename": file.filename,
                "status": "skipped",
                "reason": f"unsupported file type '{ext}'",
            })
            continue

        doc_id = uuid.uuid4().hex
        dest_path = os.path.join(config.UPLOAD_DIR, f"{doc_id}{ext}")
        with open(dest_path, "wb") as out:
            shutil.copyfileobj(file.file, out)

        try:
            text = extractors.extract_text(dest_path)
            if not text.strip():
                raise ValueError("No extractable text found in file")
            chunks = chunking.semantic_chunk(text)
            vector_store.add_chunks(doc_id, file.filename, chunks)
            results.append({
                "filename": file.filename,
                "status": "ingested",
                "chunks": len(chunks),
                "doc_id": doc_id,
            })
        except Exception as e:
            os.remove(dest_path)
            results.append({"filename": file.filename, "status": "error", "reason": str(e)})

    return {"results": results}


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str):
    if not vector_store.delete_document(doc_id):
        raise HTTPException(404, "No such document")
    for f in os.listdir(config.UPLOAD_DIR):
        if os.path.splitext(f)[0] == doc_id:
            os.remove(os.path.join(config.UPLOAD_DIR, f))
    return {"status": "deleted", "doc_id": doc_id}


@app.post("/query")
def query(req: QueryRequest):
    if not req.question.strip():
        raise HTTPException(400, "Question cannot be empty")
    if not llm.is_running():
        raise HTTPException(503, "Ollama is not running. Start it with `ollama serve`.")
    try:
        answer_text, sources = rag.answer(req.question, k=req.k, model=req.model)
    except llm.LLMError as e:
        raise HTTPException(502, str(e))
    return {"answer": answer_text, "sources": sources}
