from __future__ import annotations

import re
import zlib
from collections.abc import Sequence

import numpy as np
import pytest
from pydantic import BaseModel


class FakeModels:
    """Stands in for the neural models: similarity is shared words, and support is set by the test."""

    supported = True

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), 512), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                vectors[row, zlib.crc32(word.encode()) % 512] += 1
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)

    def rerank(self, query: str, texts: Sequence[str]) -> np.ndarray:
        return self.embed(texts) @ self.embed([query])[0]

    def entailment(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray:
        return np.full(len(pairs), 0.9 if self.supported else 0.1, dtype=np.float32)


class FakeLanguageModel:
    """Returns a prepared reply and remembers the prompt."""

    def __init__(self, reply: str = "") -> None:
        self.reply = reply
        self.prompts: list[str] = []
        self.error: Exception | None = None

    def ask(self, rules: str, prompt: str, schema: type[BaseModel] | None, max_tokens: int) -> str:
        self.prompts.append(prompt)
        if self.error:
            raise self.error
        return self.reply


@pytest.fixture
def models() -> FakeModels:
    return FakeModels()


@pytest.fixture
def language_model() -> FakeLanguageModel:
    return FakeLanguageModel()
