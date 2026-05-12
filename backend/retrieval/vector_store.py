"""
FAISS vector store wrapper.

Uses an IndexFlatIP (inner product on L2-normalised vecs = cosine similarity).
Persists index + doc_id mapping to disk so it survives restarts.

Thread-safe via a simple lock (single-process; use Faiss-GPU or Qdrant for multi-process).
"""

from __future__ import annotations
import json
import os
import threading
from pathlib import Path

import faiss
import numpy as np
from loguru import logger

from config import get_settings

settings = get_settings()

_INDEX_FILE = Path(settings.vector_store_path) / "index.faiss"
_MAP_FILE   = Path(settings.vector_store_path) / "id_map.json"


class VectorStore:
    """
    Manages a FAISS index.
    id_map: {faiss_int_id: doc_id_str}
    """

    def __init__(self, dimension: int):
        self._dim = dimension
        self._lock = threading.Lock()
        Path(settings.vector_store_path).mkdir(parents=True, exist_ok=True)
        self._index, self._id_map = self._load_or_create()
        logger.info(
            f"VectorStore ready — {self._index.ntotal} vectors, dim={dimension}"
        )

    # ── Public API ──────────────────────────────────────────────────
    def add(self, embeddings: np.ndarray, doc_id: str) -> list[int]:
        """
        Add embeddings, returns list of FAISS integer IDs assigned.
        """
        if embeddings.ndim == 1:
            embeddings = embeddings[np.newaxis, :]

        with self._lock:
            start = self._index.ntotal
            self._index.add(embeddings.astype(np.float32))
            end = self._index.ntotal
            faiss_ids = list(range(start, end))
            for fid in faiss_ids:
                self._id_map[fid] = doc_id
            self._persist()

        return faiss_ids

    def search(
        self, query_vec: np.ndarray, top_k: int = 5
    ) -> list[tuple[int, float]]:
        """
        Returns [(faiss_id, score), ...] sorted by score descending.
        """
        if self._index.ntotal == 0:
            return []

        q = query_vec.reshape(1, -1).astype(np.float32)
        k = min(top_k, self._index.ntotal)

        with self._lock:
            scores, ids = self._index.search(q, k)

        results = [
            (int(i), float(s))
            for i, s in zip(ids[0], scores[0])
            if i != -1
        ]
        return sorted(results, key=lambda x: x[1], reverse=True)

    def delete_by_doc(self, doc_id: str) -> int:
        """
        Remove all vectors belonging to a document.
        FAISS IndexFlatIP doesn't support deletion, so we rebuild.
        """
        fids_to_remove = {
            fid for fid, did in self._id_map.items() if did == doc_id
        }
        if not fids_to_remove:
            return 0

        # Rebuild index without removed vectors
        with self._lock:
            ntotal = self._index.ntotal
            # Reconstruct all vectors one by one (works on all IndexFlat types)
            all_vecs = np.zeros((ntotal, self._dim), dtype=np.float32)
            for i in range(ntotal):
                self._index.reconstruct(i, all_vecs[i])

            keep_ids = [i for i in range(ntotal) if i not in fids_to_remove]
            new_index = faiss.IndexFlatIP(self._dim)
            if keep_ids:
                new_index.add(all_vecs[keep_ids])

            # Rebuild id_map with re-indexed positions
            new_map: dict[int, str] = {}
            for new_pos, old_id in enumerate(keep_ids):
                new_map[new_pos] = self._id_map[old_id]

            self._index = new_index
            self._id_map = new_map
            self._persist()

        logger.info(f"Deleted {len(fids_to_remove)} vectors for doc {doc_id}")
        return len(fids_to_remove)

    @property
    def total_vectors(self) -> int:
        return self._index.ntotal

    def get_doc_id(self, faiss_id: int) -> str | None:
        return self._id_map.get(faiss_id)

    # ── Private ─────────────────────────────────────────────────────
    def _load_or_create(self):
        if _INDEX_FILE.exists() and _MAP_FILE.exists():
            try:
                index = faiss.read_index(str(_INDEX_FILE))
                with open(_MAP_FILE) as f:
                    raw = json.load(f)
                id_map = {int(k): v for k, v in raw.items()}
                logger.info("Loaded existing FAISS index from disk")
                return index, id_map
            except Exception as e:
                logger.warning(f"Failed to load index: {e} — creating fresh")

        index = faiss.IndexFlatIP(self._dim)
        return index, {}

    def _persist(self):
        faiss.write_index(self._index, str(_INDEX_FILE))
        with open(_MAP_FILE, "w") as f:
            json.dump({str(k): v for k, v in self._id_map.items()}, f)