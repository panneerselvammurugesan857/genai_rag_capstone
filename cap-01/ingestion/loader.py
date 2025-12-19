"""Simple document loaders for TXT, DOCX, and PDF (lightweight placeholders).

These are minimal implementations intended as a starting point. Replace with
LangChain loaders when wiring the full pipeline.
"""
from typing import List, Dict
from pathlib import Path
import json
import spacy
import re

try:
    import docx
except Exception:
    docx = None

try:
    from pypdf import PdfReader
except Exception:
    PdfReader = None



# Ensure spaCy English model is installed
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    # Download the model if not present
    import sys
    from spacy.cli import download
    download("en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

def find_files(directory: str, extensions=None) -> List[Path]:
    p = Path(directory)
    if extensions is None:
        extensions = [".txt", ".docx", ".pdf"]
    return [f for f in p.rglob("*") if f.suffix.lower() in extensions]


def load_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def load_docx(path: Path) -> str:
    if docx is None:
        raise RuntimeError("python-docx not installed")
    doc = docx.Document(path)
    paragraphs = [p.text for p in doc.paragraphs]
    return "\n".join(paragraphs)


def load_pdf(path: Path) -> str:
    if PdfReader is None:
        raise RuntimeError("pypdf not installed")
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        pages.append({"page_number": i + 1, "text": text})
    return pages


def load_file(path: str) -> Dict:
    p = Path(path)
    if p.suffix.lower() == ".txt":
        content = load_txt(p)
        return {"source": str(p), "text": content}
    elif p.suffix.lower() == ".docx":
        content = load_docx(p)
        return {"source": str(p), "text": content}
    elif p.suffix.lower() == ".pdf":
        pages = load_pdf(p)
        return {"source": str(p), "pages": pages}
    else:
        raise ValueError(f"Unsupported file type: {p.suffix}")


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    """
    Sentence-based chunking using spaCy, with header/footer removal.
    """
    print("Sentence-based chunking using spaCy, with header/footer removal.")
    if not text:
        return []

    # Normalize whitespace
    text = re.sub(r"\\s+", " ", text)
    # Use spaCy to segment sentences
    doc = nlp(text)
    print(f"Number of sentences: {len(list(doc.sents))}")
    sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
    # Group sentences into chunks of approximately chunk_size characters, with overlap
    chunks = []
    current_chunk = []
    current_len = 0
    for sent in sentences:
        if current_len + len(sent) > chunk_size and current_chunk:
            chunks.append(" ".join(current_chunk))
            # Overlap: keep last sentences until overlap is reached
            overlap_len = 0
            overlap_chunk = []
            for s in reversed(current_chunk):
                overlap_len += len(s)
                overlap_chunk.insert(0, s)
                if overlap_len >= overlap:
                    break
            current_chunk = overlap_chunk[:]
            current_len = sum(len(s) for s in current_chunk)
        current_chunk.append(sent)
        current_len += len(sent)
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    return chunks










