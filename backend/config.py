"""
config.py — central configuration for the backend.
"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
DB_DIR = os.path.join(BASE_DIR, "chroma_db")
COLLECTION_NAME = "fitness_knowledge"

# Local embedding model (sentence-transformers). Downloaded once, cached, then offline.
EMBED_MODEL = "all-MiniLM-L6-v2"

# Local LLM via Ollama — no API key, no cost.
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_GENERATE_URL = f"{OLLAMA_BASE_URL}/api/generate"
OLLAMA_TAGS_URL = f"{OLLAMA_BASE_URL}/api/tags"
DEFAULT_MODEL = "llama3.1"

# --- Semantic chunking parameters ---
# Each sentence is embedded together with its neighbors (a "buffer window") so the
# embedding reflects local context, not just one isolated sentence.
BUFFER_SIZE = 1
# A new chunk starts wherever the semantic distance between consecutive windows
# exceeds this percentile of all distances in the document (higher = fewer, bigger
# chunks; lower = more, smaller chunks).
BREAKPOINT_PERCENTILE = 90
# Safety bounds so chunks don't end up absurdly tiny or huge regardless of topic shifts.
MIN_CHUNK_CHARS = 200
MAX_CHUNK_CHARS = 1500

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"}

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(DB_DIR, exist_ok=True)
