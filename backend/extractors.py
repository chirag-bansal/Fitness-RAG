"""
extractors.py — pulls plain text out of whatever file format the user uploads.
"""
import os
from pypdf import PdfReader


def extract_text(filepath: str) -> str:
    ext = os.path.splitext(filepath)[1].lower()

    if ext in (".txt", ".md"):
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()

    if ext == ".pdf":
        reader = PdfReader(filepath)
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    if ext == ".docx":
        import docx  # python-docx
        d = docx.Document(filepath)
        return "\n".join(p.text for p in d.paragraphs)

    raise ValueError(f"Unsupported file type: {ext}")
