"""The three small open models that run on this machine. Each loads the first time it is needed."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from functools import cached_property

import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
ENTAILMENT = "cross-encoder/nli-MiniLM2-L6-H768"


class Models:
    """Calls are serialised: on a laptop CPU, two at once would only slow each other down."""

    def __init__(self) -> None:
        self._lock = threading.RLock()

    @cached_property
    def _embedder(self) -> SentenceTransformer:
        return SentenceTransformer(EMBEDDER, device="cpu")

    @cached_property
    def _reranker(self) -> CrossEncoder:
        model: CrossEncoder = CrossEncoder(RERANKER, device="cpu")
        return model

    @cached_property
    def _entailment(self) -> CrossEncoder:
        model: CrossEncoder = CrossEncoder(ENTAILMENT, device="cpu")
        return model

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Unit vectors, so a dot product is a cosine similarity."""
        with self._lock:
            vectors = self._embedder.encode(
                list(texts), batch_size=32, normalize_embeddings=True, show_progress_bar=False
            )
        return np.asarray(vectors, dtype=np.float32)

    def rerank(self, query: str, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros(0, dtype=np.float32)
        with self._lock:
            scores = self._reranker.predict([(query, text) for text in texts], show_progress_bar=False)
        return np.asarray(scores, dtype=np.float32)

    def entailment(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray:
        """For each (evidence, claim), the probability that the evidence supports the claim."""
        if not pairs:
            return np.zeros(0, dtype=np.float32)
        with self._lock:
            logits = np.asarray(self._entailment.predict(list(pairs), show_progress_bar=False))
        # Column order is fixed by the model: contradiction, entailment, neutral.
        shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
        return np.asarray(shifted[:, 1] / shifted.sum(axis=1), dtype=np.float32)
