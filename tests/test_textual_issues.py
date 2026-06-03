from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from nn_discrimination_mf.embedding import (
    DeterministicMockEmbeddingBackend,
    EmbeddingService,
    ProjectionConfig,
    SQLiteEmbeddingCache,
)
from nn_discrimination_mf.hybrid_io import deliver_issue_to_hybrid_agents
from nn_discrimination_mf.issues import IssueBatch


def test_textual_issues_convert_to_stable_vectors(tmp_path) -> None:
    texts = [
        "Public institutions should prioritize long-term social trust.",
        "Communities should coordinate on shared infrastructure projects.",
    ]
    ids = ["trust", "infrastructure"]
    cache_path = tmp_path / "embeddings.sqlite"
    backend = DeterministicMockEmbeddingBackend(dimension=12)
    service = EmbeddingService(
        backend,
        projection=ProjectionConfig(target_dim=5, method="truncate_pad", normalize=True),
        cache=SQLiteEmbeddingCache(cache_path),
    )

    batch_a = IssueBatch.from_texts(texts, ids=ids, embedding_service=service)
    batch_b = IssueBatch.from_texts(texts, ids=ids, embedding_service=service)

    assert batch_a.texts == texts
    assert batch_a.vectors.shape == (2, 5)
    assert np.allclose(batch_a.vectors, batch_b.vectors)
    assert np.allclose(np.linalg.norm(batch_a.vectors, axis=1), 1.0)
    assert batch_a[0].metadata["embedding_model"] == "mock-sha256-v1"
    assert batch_a[0].metadata["issue_vector_dim"] == 5


def test_cached_embeddings_are_reused(tmp_path) -> None:
    backend = DeterministicMockEmbeddingBackend(dimension=8)
    cache = SQLiteEmbeddingCache(tmp_path / "embeddings.sqlite")
    service = EmbeddingService(
        backend,
        projection=ProjectionConfig(target_dim=4),
        cache=cache,
    )
    texts = ["A stable issue statement."]

    IssueBatch.from_texts(texts, embedding_service=service)
    IssueBatch.from_texts(texts, embedding_service=service)

    assert backend.call_count == 1


def test_projection_can_reduce_embedding_dimension_deterministically(tmp_path) -> None:
    texts = ["A high-dimensional issue that must be projected."]
    backend = DeterministicMockEmbeddingBackend(dimension=32)
    service_a = EmbeddingService(
        backend,
        projection=ProjectionConfig(target_dim=7, method="random_gaussian", seed=123),
        cache=SQLiteEmbeddingCache(tmp_path / "a.sqlite"),
    )
    service_b = EmbeddingService(
        DeterministicMockEmbeddingBackend(dimension=32),
        projection=ProjectionConfig(target_dim=7, method="random_gaussian", seed=123),
        cache=SQLiteEmbeddingCache(tmp_path / "b.sqlite"),
    )

    batch_a = IssueBatch.from_texts(texts, embedding_service=service_a)
    batch_b = IssueBatch.from_texts(texts, embedding_service=service_b)

    assert batch_a.vectors.shape == (1, 7)
    assert np.allclose(batch_a.vectors, batch_b.vectors)


@dataclass
class RecordingPerceptron:
    received: list[tuple[str, np.ndarray]] = field(default_factory=list)

    def receive_issue_vector(self, issue_id: str, vector: np.ndarray) -> None:
        assert isinstance(vector, np.ndarray)
        self.received.append((issue_id, vector.copy()))


@dataclass
class RecordingLLM:
    received: list[tuple[str, str, dict[str, object]]] = field(default_factory=list)

    def receive_issue_text(self, issue_id: str, text: str, metadata: dict[str, object]) -> None:
        assert isinstance(text, str)
        self.received.append((issue_id, text, dict(metadata)))


def test_hybrid_delivery_splits_text_and_vector(tmp_path) -> None:
    text = "Citizens should deliberate before changing public rules."
    service = EmbeddingService(
        DeterministicMockEmbeddingBackend(dimension=10),
        projection=ProjectionConfig(target_dim=6),
        cache=SQLiteEmbeddingCache(tmp_path / "embeddings.sqlite"),
    )
    batch = IssueBatch.from_texts(
        [text],
        ids=["deliberation"],
        metadata=[{"category": "civic", "source": "unit-test", "seed": 42}],
        embedding_service=service,
    )
    perceptron = RecordingPerceptron()
    llm = RecordingLLM()

    delivered = deliver_issue_to_hybrid_agents(batch[0], perceptron=perceptron, llm_agent=llm)

    assert perceptron.received[0][0] == "deliberation"
    assert np.allclose(perceptron.received[0][1], batch[0].vector)
    assert llm.received[0][0] == "deliberation"
    assert llm.received[0][1] == text
    assert llm.received[0][2]["category"] == "civic"
    assert delivered.llm_text == text
    assert np.allclose(delivered.perceptron_vector, batch[0].vector)
