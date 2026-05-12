"""
Chunking engine — splits extracted page text into overlapping chunks.

Strategy:
  1. Split on sentence boundaries (NLTK)
  2. Accumulate tokens up to CHUNK_SIZE
  3. Slide backward by CHUNK_OVERLAP tokens for each new chunk
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List
import tiktoken
import nltk
from loguru import logger
from config import get_settings

# Download NLTK sentence tokenizer data (once)
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt", quiet=True)

settings = get_settings()
_enc = tiktoken.get_encoding("cl100k_base")


@dataclass
class TextChunk:
    content: str
    chunk_index: int
    page_number: int
    row_number: int | None
    word_count: int
    token_count: int


def chunk_pages(
    pages: list[tuple[int, str]],
    chunk_size: int | None = None,
    overlap: int | None = None,
    is_csv: bool = False,
) -> List[TextChunk]:
    """
    Takes [(page_num, text), ...] and returns flat list of TextChunks.
    CSV rows are kept as individual chunks (no further splitting needed).
    """
    chunk_size = chunk_size or settings.chunk_size
    overlap = overlap or settings.chunk_overlap
    chunks: List[TextChunk] = []
    idx = 0

    for page_num, page_text in pages:
        if not page_text.strip():
            continue

        if is_csv:
            # Each CSV row is already a chunk
            tok_count = len(_enc.encode(page_text))
            chunks.append(
                TextChunk(
                    content=page_text,
                    chunk_index=idx,
                    page_number=page_num,
                    row_number=page_num,
                    word_count=len(page_text.split()),
                    token_count=tok_count,
                )
            )
            idx += 1
        else:
            page_chunks = _sliding_window(
                page_text, chunk_size, overlap, page_num, start_idx=idx
            )
            chunks.extend(page_chunks)
            idx += len(page_chunks)

    logger.info(
        f"Chunking complete: {len(pages)} pages → {len(chunks)} chunks "
        f"(size={chunk_size}, overlap={overlap})"
    )
    return chunks


def _sliding_window(
    text: str,
    chunk_size: int,
    overlap: int,
    page_num: int,
    start_idx: int,
) -> List[TextChunk]:
    """Sentence-aware sliding window."""
    sentences = nltk.sent_tokenize(text)
    sentence_tokens = [_enc.encode(s) for s in sentences]

    chunks: List[TextChunk] = []
    current_tokens: list[int] = []
    current_sentences: list[str] = []

    for sent, toks in zip(sentences, sentence_tokens):
        if len(current_tokens) + len(toks) > chunk_size and current_tokens:
            # Flush current chunk
            chunk_text = " ".join(current_sentences)
            chunks.append(
                _make_chunk(chunk_text, start_idx + len(chunks), page_num)
            )
            # Overlap: keep last N tokens worth of sentences
            current_tokens, current_sentences = _trim_overlap(
                current_tokens, current_sentences, sentence_tokens, overlap
            )

        current_tokens.extend(toks)
        current_sentences.append(sent)

    # Flush remaining
    if current_sentences:
        chunk_text = " ".join(current_sentences)
        chunks.append(_make_chunk(chunk_text, start_idx + len(chunks), page_num))

    return chunks


def _trim_overlap(
    tokens: list[int],
    sentences: list[str],
    all_sentence_tokens: list[list[int]],
    overlap: int,
) -> tuple[list[int], list[str]]:
    """Keep only the last `overlap` tokens worth of sentences."""
    kept_tokens: list[int] = []
    kept_sentences: list[str] = []
    for s, t in zip(reversed(sentences), reversed(all_sentence_tokens)):
        if len(kept_tokens) + len(t) > overlap:
            break
        kept_tokens = t + kept_tokens
        kept_sentences = [s] + kept_sentences
    return kept_tokens, kept_sentences


def _make_chunk(text: str, idx: int, page_num: int) -> TextChunk:
    tok_count = len(_enc.encode(text))
    return TextChunk(
        content=text.strip(),
        chunk_index=idx,
        page_number=page_num,
        row_number=None,
        word_count=len(text.split()),
        token_count=tok_count,
    )