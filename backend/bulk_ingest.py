"""
bulk_ingest.py — optional convenience script: point it at a folder of your own
documents and it ingests all of them at once (same pipeline as the upload
endpoint), without needing to use the UI. Useful for large batches.

Usage:
    python bulk_ingest.py /path/to/your/documents
"""
import os
import sys
import uuid

import config
import extractors
import chunking
import vector_store


def ingest_folder(folder_path: str):
    if not os.path.isdir(folder_path):
        print(f"Not a folder: {folder_path}")
        return

    files = [
        os.path.join(folder_path, f)
        for f in os.listdir(folder_path)
        if os.path.splitext(f)[1].lower() in config.ALLOWED_EXTENSIONS
    ]

    if not files:
        print(f"No supported files ({', '.join(config.ALLOWED_EXTENSIONS)}) found in {folder_path}")
        return

    print(f"Found {len(files)} file(s). Ingesting...")
    for path in files:
        filename = os.path.basename(path)
        try:
            text = extractors.extract_text(path)
            if not text.strip():
                print(f"  [skip] {filename}: no extractable text")
                continue
            chunks = chunking.semantic_chunk(text)
            doc_id = uuid.uuid4().hex
            vector_store.add_chunks(doc_id, filename, chunks)
            print(f"  [ok]   {filename}: {len(chunks)} chunks")
        except Exception as e:
            print(f"  [error] {filename}: {e}")

    print("Done.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python bulk_ingest.py /path/to/your/documents")
        sys.exit(1)
    ingest_folder(sys.argv[1])
