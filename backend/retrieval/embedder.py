"""
Embedding layer — wraps sentence-transformers with:
  - Batch encoding
  - L2 normalisation (needed for cosine similarity in FAISS)
  - Redis cache (optional — cache individual text hashes)
"""

from __future__ import annotations
import hashlib
import json
from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer
from loguru import logger

from config import get_settings

settings = get_settings()


class Embedder:
    def __init__(self, redis=None):
        logger.info(f"Loading embedding model: {settings.embedding_model}")
        self._model = SentenceTransformer(settings.embedding_model)
        self._dim = settings.embedding_dimension
        self._redis = redis    # optional async redis client

    @property
    def dimension(self) -> int:
        return self._dim

    def encode(
        self,
        texts: list[str],
        batch_size: int = 64,
        show_progress: bool = False,
    ) -> np.ndarray:
        """
        Synchronous encode (used in ingestion pipeline / background tasks).
        Returns float32 ndarray of shape (N, dim), L2-normalised.
        """
        if not texts:
            return np.empty((0, self._dim), dtype=np.float32)

        embeddings = self._model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=True,   # cosine similarity via dot product
            convert_to_numpy=True,
        )
        return embeddings.astype(np.float32)

    def encode_single(self, text: str) -> np.ndarray:
        """Encode one query at inference time."""
        return self.encode([text])[0]

    async def encode_single_cached(
        self, text: str
    ) -> tuple[np.ndarray, bool]:
        """
        Try Redis cache first, fall back to model.
        Returns (embedding, was_cached).
        """
        if self._redis is None:
            return self.encode_single(text), False

        key = "emb:" + hashlib.sha256(text.encode()).hexdigest()
        try:
            cached = await self._redis.get(key)
            if cached:
                vec = np.array(json.loads(cached), dtype=np.float32)
                return vec, True
        except Exception:
            pass

        vec = self.encode_single(text)

        try:
            await self._redis.setex(
                key,
                settings.cache_ttl_seconds,
                json.dumps(vec.tolist()),
            )
        except Exception:
            pass

        return vec, False