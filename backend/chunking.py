"""
chunking.py — semantic chunking.

Standard fixed-size chunking cuts every N characters regardless of meaning, often
slicing a sentence or idea in half. Semantic chunking instead:

  1. Splits the document into sentences.
  2. Embeds each sentence together with its neighbors (a small "buffer window"),
     so the embedding captures local context rather than one sentence in isolation.
  3. Measures the semantic distance between each consecutive pair of windows.
  4. Wherever that distance spikes above a threshold (a big topic shift), a chunk
     boundary is placed.
  5. Sentences between boundaries are grouped into a chunk.
  6. Chunks that end up too small are merged forward; chunks that end up too large
     (e.g. one giant unbroken section) are safety-split.

This keeps each chunk topically coherent, which improves retrieval quality.
"""
import textwrap

import numpy as np
import pysbd

import config
from embedder import get_model

_segmenter = pysbd.Segmenter(language="en", clean=True)


def split_sentences(text: str) -> list[str]:
    sentences = _segmenter.segment(text)
    return [s.strip() for s in sentences if s and s.strip()]


def semantic_chunk(text: str) -> list[str]:
    sentences = split_sentences(text)
    if len(sentences) == 0:
        return []
    if len(sentences) == 1:
        return [sentences[0]]

    # Step 1: build context windows around each sentence
    buffer = config.BUFFER_SIZE
    windows = []
    for i in range(len(sentences)):
        start = max(0, i - buffer)
        end = min(len(sentences), i + buffer + 1)
        windows.append(" ".join(sentences[start:end]))

    # Step 2: embed every window locally
    model = get_model()
    embeddings = model.encode(windows, show_progress_bar=False, convert_to_numpy=True)

    # Step 3: cosine distance between each consecutive pair of windows
    distances = []
    for i in range(len(embeddings) - 1):
        a, b = embeddings[i], embeddings[i + 1]
        cos_sim = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
        distances.append(1 - cos_sim)

    if not distances:
        return [" ".join(sentences)]

    # Step 4: a breakpoint is any distance that's an outlier spike relative to the
    # rest of the document (i.e. an unusually large topic shift)
    threshold = np.percentile(distances, config.BREAKPOINT_PERCENTILE)
    breakpoints = [i for i, d in enumerate(distances) if d > threshold]

    # Step 5: group sentences between breakpoints into chunks
    chunks = []
    start_idx = 0
    for bp in breakpoints:
        chunks.append(" ".join(sentences[start_idx:bp + 1]).strip())
        start_idx = bp + 1
    if start_idx < len(sentences):
        chunks.append(" ".join(sentences[start_idx:]).strip())

    # Step 6: enforce sane size bounds
    chunks = _merge_small_chunks(chunks, config.MIN_CHUNK_CHARS)
    chunks = _split_large_chunks(chunks, config.MAX_CHUNK_CHARS)

    return [c for c in chunks if c.strip()]


def _merge_small_chunks(chunks: list[str], min_chars: int) -> list[str]:
    """Chunks shorter than min_chars get merged with what follows, so we don't
    end up with a 'chunk' that's just one short sentence with no context."""
    merged = []
    buf = ""
    for c in chunks:
        buf = f"{buf} {c}".strip() if buf else c
        if len(buf) >= min_chars:
            merged.append(buf)
            buf = ""
    if buf:
        if merged:
            merged[-1] = f"{merged[-1]} {buf}".strip()
        else:
            merged.append(buf)
    return merged


def _split_large_chunks(chunks: list[str], max_chars: int) -> list[str]:
    """Safety net: if semantic boundaries are sparse and a chunk is still huge,
    fall back to a size-based split (between words where possible) so nothing
    overwhelms the context window."""
    out = []
    for c in chunks:
        if len(c) <= max_chars:
            out.append(c)
        else:
            out.extend(textwrap.wrap(c, max_chars, break_on_hyphens=False))
    return out
