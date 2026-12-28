# Fitness RAG

Ask nutrition, exercise and gym questions and get answers based on **your own
documents**. It runs entirely on your machine: no API keys and no per-query cost.

```mermaid
flowchart LR
    A[PDF, DOCX, TXT, MD] --> B[Semantic chunking]
    B --> C[Local embeddings]
    C --> D[(ChromaDB)]
    Q[Question] --> E[Find closest chunks]
    D --> E
    E --> F[Local LLM via Ollama]
    F --> G[Answer + source files]
```

**Stack**
- Backend: FastAPI, ChromaDB (vector store), sentence-transformers (local embeddings),
  Ollama (local LLM)
- Chunking: **semantic chunking**, which splits text where the topic changes instead of
  at a fixed length (see `backend/chunking.py`)
- Frontend: plain HTML/CSS/JS calling the backend over REST

No documents are included. Bring your own, for example the free
Dietary Guidelines for Americans or Physical Activity Guidelines for Americans PDFs.

---

## Step 1 — Install Ollama (free local LLM)

Download from https://ollama.com, then pull a model:

```bash
ollama pull llama3.1     # 8B, best quality, needs ~8GB RAM free
# or, for a lighter machine:
ollama pull phi3         # 3.8B, faster, less RAM
```

Ollama usually starts automatically. If not: `ollama serve` in a terminal (leave it open).

## Step 2 — Set up the backend

```bash
git clone https://github.com/chirag-bansal/fitness-rag.git
cd fitness-rag/backend
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

The first time you run anything, `sentence-transformers` downloads its embedding
model (~90MB, one-time). After that it's fully offline.

## Step 3 — Run the backend

```bash
uvicorn main:app --reload --port 8000
```

Leave this running. Check it's alive at http://localhost:8000/health — you should see
`"ollama_running": true` once Ollama is up.

## Step 4 — Run the frontend

Open a **second terminal**:

```bash
cd frontend
python3 -m http.server 5500
```

Then open **http://localhost:5500** in your browser. (Serving it this way — rather
than double-clicking `index.html` — avoids browser CORS restrictions on local files.)

## Step 5 — Upload your documents

Drag PDF/DOCX/TXT/MD files onto the sidebar dropzone (or click to browse). Each file
is:
1. Text-extracted
2. **Semantically chunked** (topic-boundary detection via local sentence embeddings)
3. Embedded and stored in ChromaDB (`backend/chroma_db/`, persisted on disk)

You'll see a per-file chunk count once it's done. Remove a document any time with the
✕ next to it in the list — this deletes its vectors from the store.

**Alternative — bulk ingest from a folder** (skips the UI, useful for many files at once):
```bash
cd backend
python bulk_ingest.py /path/to/your/documents
```

## Step 6 — Ask questions

Type in the chat box. Answers are grounded in your uploaded documents, with source
filenames shown under each response. Adjust in the sidebar:
- **Model** — whichever Ollama models you've pulled
- **Chunks retrieved (k)** — how many chunks are pulled into context per question

---

## How semantic chunking works (`backend/chunking.py`)

Fixed-size chunking cuts text every N characters, often slicing a sentence or idea in
half. This project instead:

1. Splits each document into sentences (`pysbd`).
2. Embeds each sentence together with its neighbors, so the embedding reflects local
   context.
3. Measures the semantic distance between each consecutive pair of these context
   windows.
4. Wherever that distance spikes (a real topic shift, statistically an outlier for
   that document), a chunk boundary is placed.
5. Chunks that end up too small are merged forward; oversized ones are safety-split.

Tunable in `backend/config.py`:
- `BUFFER_SIZE` — how many neighboring sentences provide context (default 1)
- `BREAKPOINT_PERCENTILE` — higher = fewer/bigger chunks, lower = more/smaller chunks
  (default 90)
- `MIN_CHUNK_CHARS` / `MAX_CHUNK_CHARS` — size safety bounds

## Project structure

```
fitness-rag/
├── backend/
│   ├── main.py             # FastAPI app + endpoints
│   ├── config.py           # paths, model names, chunking params
│   ├── chunking.py         # semantic chunking
│   ├── embedder.py         # local embedding model (shared)
│   ├── extractors.py       # PDF/DOCX/TXT/MD text extraction
│   ├── vector_store.py     # ChromaDB wrapper
│   ├── llm.py              # Ollama client
│   ├── rag.py              # retrieve -> prompt -> generate
│   ├── bulk_ingest.py      # optional CLI bulk-ingest
│   ├── requirements.txt
│   ├── uploads/            # your uploaded files (not in git)
│   └── chroma_db/          # the vector database (created on first run, not in git)
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
└── tests/                  # run without Ollama or the embedding model
```

## Tests

```bash
pip install -r backend/requirements.txt pytest httpx
pytest
```

The tests replace the embedding model and Ollama with small stand-ins, so they check
the app's own logic and not the quality of the answers.

## Limitations

- Uploading the same file twice stores it twice. Remove the old copy first.
- A PDF that is only scanned images has no text to read. It would need OCR first.
- The model may fall back on general knowledge when the documents don't cover a
  question. The source tags show what was retrieved, not proof that it was used.
- With many chunks retrieved, a long prompt can exceed Ollama's context window and be
  cut. Raise the context length in Ollama if answers ignore your documents.
- There is no login. Run it on your own machine, not on a public server.

## Troubleshooting

- **"Ollama not detected"** in the sidebar: run `ollama serve`, confirm
  `http://localhost:11434` responds.
- **"Backend unreachable"**: confirm `uvicorn` is running on port 8000.
- **CORS errors in browser console**: make sure you're loading the frontend via
  `http://localhost:5500` (the `http.server` step), not `file://`.
- **Upload says "error" on a file**: usually a scanned/image-only PDF with no
  extractable text — you'd need OCR first, which this project doesn't include.
- **Slow answers**: switch to `phi3` in the model dropdown, or lower "Chunks retrieved."

## Note

This is for general education, not individualized medical advice — for injuries,
medical conditions, medications, or eating disorders, a doctor, registered dietitian,
or certified trainer is the right resource, not this tool.
