"""
RAG Pipeline — the core reasoning loop.

Flow:
  retrieved chunks → prompt builder → Groq LLM → answer + citations
"""

from __future__ import annotations
import json
import time
import hashlib

from groq import Groq
from loguru import logger

from config import get_settings
from retrieval.retriever import RetrievedChunk

settings = get_settings()
_client = Groq(api_key=settings.groq_api_key)

# ── Prompt template ─────────────────────────────────────────────────
_SYSTEM_PROMPT = """You are an expert knowledge assistant for an enterprise.
Your job is to answer questions STRICTLY based on the provided context.

Rules:
- Only use information from the context below
- If the context doesn't contain enough information, say so clearly
- Always cite which document and page/section your answer comes from
- Be concise but complete
- Never hallucinate or make up information
- Temperature is 0 — be factual and precise"""

_USER_TEMPLATE = """Context from internal documents:
{context}

---
Question: {query}

Please answer the question based on the context above.
At the end of your answer, list the sources you used in this format:
[Source: <filename>, Page/Row: <number>]"""


class RAGPipeline:
    def __init__(self, redis=None):
        self._redis = redis

    async def generate(
        self,
        query: str,
        expanded_query: str,
        chunks: list[RetrievedChunk],
    ) -> tuple[str, bool]:
        """
        Returns (answer_text, was_cached).
        """
        if not chunks:
            return (
                "I couldn't find relevant information in the uploaded documents "
                "to answer your question. Please try rephrasing or upload more relevant documents.",
                False,
            )

        # ── Cache check ──────────────────────────────────────────
        cache_key = _cache_key(query, [c.chunk_id for c in chunks])
        if self._redis:
            try:
                cached = await self._redis.get(cache_key)
                if cached:
                    logger.debug(f"Cache HIT for query: {query[:60]}")
                    return json.loads(cached), True
            except Exception:
                pass

        # ── Build context ────────────────────────────────────────
        context = _build_context(chunks)
        user_msg = _USER_TEMPLATE.format(context=context, query=query)

        # ── Call Groq ────────────────────────────────────────────
        logger.info(f"Calling Groq ({settings.groq_model}) for: {query[:60]!r}")
        t0 = time.time()

        response = _client.chat.completions.create(
            model=settings.groq_model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=0,
            max_tokens=1024,
        )

        elapsed = int((time.time() - t0) * 1000)
        answer = response.choices[0].message.content or ""
        logger.info(f"LLM responded in {elapsed}ms ({len(answer)} chars)")

        # ── Cache result ─────────────────────────────────────────
        if self._redis:
            try:
                await self._redis.setex(
                    cache_key,
                    settings.cache_ttl_seconds,
                    json.dumps(answer),
                )
            except Exception:
                pass

        return answer, False


# ── Helpers ─────────────────────────────────────────────────────────
def _build_context(chunks: list[RetrievedChunk]) -> str:
    """Format chunks into a numbered context block."""
    parts = []
    for i, chunk in enumerate(chunks, 1):
        loc = f"Page {chunk.page_number}" if chunk.page_number else f"Row {chunk.row_number}"
        parts.append(
            f"[{i}] Source: {chunk.filename} | {loc}\n"
            f"{chunk.content}\n"
        )
    return "\n---\n".join(parts)


def _cache_key(query: str, chunk_ids: list[str]) -> str:
    payload = query + "|" + ",".join(sorted(chunk_ids))
    return "rag:" + hashlib.sha256(payload.encode()).hexdigest()