from pathlib import Path
import hashlib
import math
import re

import pytest
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from chromadb.utils.embedding_functions import register_embedding_function
from lib.models import RetrievalEvaluation


@pytest.fixture
def solution_dir() -> Path:
    return Path(__file__).resolve().parents[1]


@register_embedding_function
class DeterministicEmbeddingFunction(EmbeddingFunction[Documents]):
    """Small lexical embedding for repeatable offline retrieval tests."""

    DIMENSIONS = 128

    def __init__(self) -> None:
        pass

    @staticmethod
    def name() -> str:
        return "udaplay-test-embedding"

    @staticmethod
    def build_from_config(config: dict) -> "DeterministicEmbeddingFunction":
        if config.get("dimensions") != DeterministicEmbeddingFunction.DIMENSIONS:
            raise ValueError("Unexpected deterministic embedding dimensions")
        return DeterministicEmbeddingFunction()

    def get_config(self) -> dict:
        return {"dimensions": self.DIMENSIONS}

    def __call__(self, input: Documents) -> Embeddings:
        vectors: list[list[float]] = []
        for text in input:
            values = [0.0] * self.DIMENSIONS
            for token in re.findall(r"\w+", text.casefold()):
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                bucket = int.from_bytes(digest[:2], "big") % len(values)
                sign = 1.0 if digest[2] % 2 == 0 else -1.0
                values[bucket] += sign
            norm = math.sqrt(sum(value * value for value in values)) or 1.0
            vectors.append([value / norm for value in values])
        return vectors

    def embed_query(self, input: Documents) -> Embeddings:
        return self(input)


@pytest.fixture
def embedding_function():
    return DeterministicEmbeddingFunction()


class FakeEvaluator:
    def __init__(self, useful: bool, confidence: float, reason: str = "fixture"):
        self.response = RetrievalEvaluation(
            useful=useful,
            confidence=confidence,
            reason=reason,
            missing_information=[] if useful else ["requested fact"],
        )
        self.calls: list[tuple[str, int]] = []

    def evaluate(self, query, documents):
        self.calls.append((query, len(documents)))
        return self.response


class FakeSearchClient:
    def __init__(self, results=None, error: Exception | None = None):
        self.results = results or []
        self.error = error
        self.calls: list[tuple[str, int]] = []

    def search(self, query: str, max_results: int):
        self.calls.append((query, max_results))
        if self.error:
            raise self.error
        return self.results
