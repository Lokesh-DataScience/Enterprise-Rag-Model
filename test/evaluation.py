"""
RAG Evaluation Module

Metrics:
  - Precision@k    — how many retrieved chunks are relevant
  - Recall@k       — how many relevant chunks were retrieved
  - Faithfulness   — does the answer stay within retrieved context?
  - Answer Relevance — does the answer address the question?

Run: python -m tests.evaluation --help
"""

from __future__ import annotations
import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer


@dataclass
class EvalSample:
    query: str
    expected_answer: str
    ground_truth_chunks: list[str]    # exact chunk texts that are relevant
    retrieved_chunks: list[str]       # what the system retrieved
    generated_answer: str


@dataclass
class EvalResult:
    query: str
    precision_at_k: float
    recall_at_k: float
    faithfulness: float
    answer_relevance: float
    f1: float = field(init=False)

    def __post_init__(self):
        p, r = self.precision_at_k, self.recall_at_k
        self.f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0

    def __str__(self):
        return (
            f"Query: {self.query[:60]}\n"
            f"  Precision@k:      {self.precision_at_k:.3f}\n"
            f"  Recall@k:         {self.recall_at_k:.3f}\n"
            f"  F1:               {self.f1:.3f}\n"
            f"  Faithfulness:     {self.faithfulness:.3f}\n"
            f"  Answer Relevance: {self.answer_relevance:.3f}\n"
        )


class RAGEvaluator:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self._model = SentenceTransformer(model_name)

    def evaluate(self, sample: EvalSample) -> EvalResult:
        return EvalResult(
            query=sample.query,
            precision_at_k=self._precision_at_k(
                sample.retrieved_chunks, sample.ground_truth_chunks
            ),
            recall_at_k=self._recall_at_k(
                sample.retrieved_chunks, sample.ground_truth_chunks
            ),
            faithfulness=self._faithfulness(
                sample.generated_answer, sample.retrieved_chunks
            ),
            answer_relevance=self._answer_relevance(
                sample.query, sample.generated_answer
            ),
        )

    def evaluate_batch(self, samples: list[EvalSample]) -> dict:
        results = [self.evaluate(s) for s in samples]
        return {
            "n_samples": len(results),
            "avg_precision_at_k": np.mean([r.precision_at_k for r in results]),
            "avg_recall_at_k": np.mean([r.recall_at_k for r in results]),
            "avg_f1": np.mean([r.f1 for r in results]),
            "avg_faithfulness": np.mean([r.faithfulness for r in results]),
            "avg_answer_relevance": np.mean([r.answer_relevance for r in results]),
            "details": results,
        }

    # ── Metrics ────────────────────────────────────────────────────
    def _precision_at_k(
        self, retrieved: list[str], ground_truth: list[str], threshold: float = 0.75
    ) -> float:
        if not retrieved:
            return 0.0
        relevant = sum(
            1
            for r in retrieved
            if self._max_similarity(r, ground_truth) >= threshold
        )
        return relevant / len(retrieved)

    def _recall_at_k(
        self, retrieved: list[str], ground_truth: list[str], threshold: float = 0.75
    ) -> float:
        if not ground_truth:
            return 1.0
        recalled = sum(
            1
            for g in ground_truth
            if self._max_similarity(g, retrieved) >= threshold
        )
        return recalled / len(ground_truth)

    def _faithfulness(
        self, answer: str, context_chunks: list[str], threshold: float = 0.60
    ) -> float:
        """
        Approximate faithfulness: each sentence in the answer should be
        similar to at least one context chunk.
        """
        sentences = _split_sentences(answer)
        if not sentences or not context_chunks:
            return 0.0
        faithful = sum(
            1
            for s in sentences
            if self._max_similarity(s, context_chunks) >= threshold
        )
        return faithful / len(sentences)

    def _answer_relevance(self, query: str, answer: str) -> float:
        """Cosine similarity between query and answer embeddings."""
        vecs = self._model.encode([query, answer], normalize_embeddings=True)
        return float(np.dot(vecs[0], vecs[1]))

    def _max_similarity(self, text: str, candidates: list[str]) -> float:
        if not candidates:
            return 0.0
        all_texts = [text] + candidates
        vecs = self._model.encode(all_texts, normalize_embeddings=True)
        sims = np.dot(vecs[0], vecs[1:].T)
        return float(np.max(sims))


def _split_sentences(text: str) -> list[str]:
    raw = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s for s in raw if len(s.split()) > 3]


# ── CLI runner ─────────────────────────────────────────────────────
if __name__ == "__main__":
    import json

    # Demo evaluation with synthetic data
    evaluator = RAGEvaluator()

    samples = [
        EvalSample(
            query="What is the Q3 revenue?",
            expected_answer="Q3 revenue was $4.2M",
            ground_truth_chunks=[
                "Q3 revenue reached $4.2M, a 12% increase year-over-year.",
                "The third quarter showed strong performance with $4.2M in revenue.",
            ],
            retrieved_chunks=[
                "Q3 revenue reached $4.2M, a 12% increase year-over-year.",
                "Marketing expenses in Q3 were $800K.",
                "The company hired 15 new employees in Q3.",
            ],
            generated_answer=(
                "Based on the documents, Q3 revenue was $4.2M, representing "
                "a 12% increase compared to the same period last year."
            ),
        ),
    ]

    report = evaluator.evaluate_batch(samples)
    print("\n" + "=" * 60)
    print("RAG EVALUATION REPORT")
    print("=" * 60)
    print(f"Samples evaluated: {report['n_samples']}")
    print(f"Avg Precision@k:   {report['avg_precision_at_k']:.3f}")
    print(f"Avg Recall@k:      {report['avg_recall_at_k']:.3f}")
    print(f"Avg F1:            {report['avg_f1']:.3f}")
    print(f"Avg Faithfulness:  {report['avg_faithfulness']:.3f}")
    print(f"Avg Answer Rel.:   {report['avg_answer_relevance']:.3f}")
    print("=" * 60)