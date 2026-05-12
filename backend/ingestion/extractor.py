"""
Text extraction from uploaded documents.
Supports: PDF (PyMuPDF), DOCX (python-docx), CSV (pandas), HTML (BeautifulSoup)
Returns list of (page/row, text) tuples.
"""

import io
import re
from pathlib import Path
from typing import List, Tuple
import fitz                          # PyMuPDF
from docx import Document as DocxDoc
import pandas as pd
from bs4 import BeautifulSoup
from loguru import logger


PageText = Tuple[int, str]   # (page_or_row_number, raw_text)


def extract_text(file_bytes: bytes, filename: str) -> List[PageText]:
    """
    Route to the correct extractor based on file extension.
    Returns [(page_num, text), ...] — page_num is 1-based.
    """
    ext = Path(filename).suffix.lower()
    logger.info(f"Extracting text from {filename!r} (type={ext})")

    if ext == ".pdf":
        return _extract_pdf(file_bytes)
    elif ext == ".docx":
        return _extract_docx(file_bytes)
    elif ext == ".csv":
        return _extract_csv(file_bytes)
    elif ext in (".html", ".htm"):
        return _extract_html(file_bytes)
    else:
        raise ValueError(f"Unsupported file type: {ext}")


# ── PDF ─────────────────────────────────────────────────────────────
def _extract_pdf(data: bytes) -> List[PageText]:
    doc = fitz.open(stream=data, filetype="pdf")
    pages: List[PageText] = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text")
        text = _clean(text)
        if text.strip():
            pages.append((page_num + 1, text))
    doc.close()
    logger.debug(f"PDF: extracted {len(pages)} non-empty pages")
    return pages


# ── DOCX ────────────────────────────────────────────────────────────
def _extract_docx(data: bytes) -> List[PageText]:
    doc = DocxDoc(io.BytesIO(data))
    # Group paragraphs into ~pseudo-pages of 30 paragraphs each
    all_paras = [p.text for p in doc.paragraphs if p.text.strip()]
    page_size = 30
    pages: List[PageText] = []
    for i in range(0, len(all_paras), page_size):
        chunk = " ".join(all_paras[i : i + page_size])
        pages.append((i // page_size + 1, _clean(chunk)))
    logger.debug(f"DOCX: {len(doc.paragraphs)} paragraphs → {len(pages)} groups")
    return pages


# ── CSV ─────────────────────────────────────────────────────────────
def _extract_csv(data: bytes) -> List[PageText]:
    try:
        df = pd.read_csv(io.BytesIO(data))
    except Exception:
        df = pd.read_csv(io.BytesIO(data), encoding="latin-1")

    rows: List[PageText] = []
    for idx, row in df.iterrows():
        # Combine column name + value pairs into readable text
        parts = [f"{col}: {val}" for col, val in row.items() if pd.notna(val)]
        text = _clean(", ".join(parts))
        if text:
            rows.append((int(idx) + 1, text))  # type: ignore[arg-type]
    logger.debug(f"CSV: {len(rows)} rows extracted")
    return rows


# ── HTML ─────────────────────────────────────────────────────────────
def _extract_html(data: bytes) -> List[PageText]:
    soup = BeautifulSoup(data, "lxml")
    # Remove script/style tags
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    text = _clean(text)
    # Split into pseudo-pages of 2000 chars each
    page_size = 2000
    pages: List[PageText] = []
    for i in range(0, len(text), page_size):
        pages.append((i // page_size + 1, text[i : i + page_size]))
    return pages


# ── Helpers ─────────────────────────────────────────────────────────
def _clean(text: str) -> str:
    """Normalize whitespace, remove control characters."""
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()