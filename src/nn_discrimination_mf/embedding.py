"""Embedding backends, caching, and projection for textual issues."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import os
import sqlite3
from pathlib import Path
import urllib.error
import urllib.request
from typing import Any, Callable, Protocol, Sequence

import numpy as np


class EmbeddingBackend(Protocol):
    """Provider-neutral contract for text embedding backends."""

    name: str
    model: str
    dimension: int

    def embed_texts(self, texts: Sequence[str]) -> list[np.ndarray]:
        """Return one raw embedding per input text."""


class EmbeddingCache(Protocol):
    """Cache contract for raw embeddings before projection."""

    def get(self, key: str) -> np.ndarray | None:
        ...

    def set(self, key: str, vector: np.ndarray) -> None:
        ...


@dataclass(frozen=True)
class ProjectionConfig:
    """Projection from backend embedding space to perceptron issue space."""

    target_dim: int
    method: str = "truncate_pad"
    normalize: bool = True
    seed: int = 0

    def __post_init__(self) -> None:
        if self.target_dim <= 0:
            raise ValueError("target_dim must be positive.")
        if self.method not in {"truncate_pad", "random_gaussian"}:
            raise ValueError("method must be 'truncate_pad' or 'random_gaussian'.")


@dataclass(frozen=True)
class EmbeddedBatch:
    """Projected issue vectors plus per-issue embedding metadata."""

    vectors: tuple[np.ndarray, ...]
    metadata: tuple[dict[str, object], ...]


class EmbeddingService:
    """Fetch raw embeddings, cache them, and project to perceptron dimension."""

    def __init__(
        self,
        backend: EmbeddingBackend,
        *,
        projection: ProjectionConfig,
        cache: EmbeddingCache | None = None,
    ) -> None:
        self.backend = backend
        self.projection = projection
        self.cache = cache
        self._projector_cache: dict[tuple[int, int, int], np.ndarray] = {}

    def embed_texts(self, texts: Sequence[str]) -> EmbeddedBatch:
        if not texts:
            return EmbeddedBatch(vectors=(), metadata=())

        raw_vectors: list[np.ndarray | None] = []
        missing_indices: list[int] = []
        missing_texts: list[str] = []
        keys = [self._cache_key(text) for text in texts]

        for index, (key, text) in enumerate(zip(keys, texts, strict=True)):
            cached = self.cache.get(key) if self.cache is not None else None
            if cached is None:
                raw_vectors.append(None)
                missing_indices.append(index)
                missing_texts.append(text)
            else:
                raw_vectors.append(cached)

        if missing_texts:
            fresh = self.backend.embed_texts(missing_texts)
            if len(fresh) != len(missing_texts):
                raise ValueError("Embedding backend returned the wrong number of vectors.")
            for index, vector in zip(missing_indices, fresh, strict=True):
                raw = _as_1d_float_vector(vector)
                raw_vectors[index] = raw
                if self.cache is not None:
                    self.cache.set(keys[index], raw)

        projected: list[np.ndarray] = []
        metadata: list[dict[str, object]] = []
        for key, raw in zip(keys, raw_vectors, strict=True):
            if raw is None:
                raise RuntimeError("internal error: missing raw embedding after backend call.")
            raw_array = _as_1d_float_vector(raw)
            projected_vector = self._project(raw_array)
            projected.append(projected_vector)
            metadata.append(
                {
                    "embedding_backend": self.backend.name,
                    "embedding_model": self.backend.model,
                    "embedding_cache_key": key,
                    "raw_embedding_dim": int(raw_array.size),
                    "issue_vector_dim": int(projected_vector.size),
                    "projection_method": self.projection.method,
                    "projection_seed": int(self.projection.seed),
                    "normalized": bool(self.projection.normalize),
                }
            )
        return EmbeddedBatch(vectors=tuple(projected), metadata=tuple(metadata))

    def _cache_key(self, text: str) -> str:
        payload = {
            "backend": self.backend.name,
            "model": self.backend.model,
            "dimension": self.backend.dimension,
            "text": text,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return sha256(raw.encode("utf-8")).hexdigest()

    def _project(self, vector: np.ndarray) -> np.ndarray:
        if self.projection.method == "truncate_pad":
            projected = np.zeros(self.projection.target_dim, dtype=np.float64)
            count = min(vector.size, self.projection.target_dim)
            projected[:count] = vector[:count]
        else:
            matrix = self._random_projection_matrix(vector.size, self.projection.target_dim)
            projected = vector @ matrix
        if self.projection.normalize:
            projected = normalize_vector(projected)
        return projected.astype(np.float64, copy=False)

    def _random_projection_matrix(self, source_dim: int, target_dim: int) -> np.ndarray:
        key = (source_dim, target_dim, self.projection.seed)
        if key not in self._projector_cache:
            rng = np.random.default_rng(self.projection.seed)
            matrix = rng.normal(0.0, 1.0 / np.sqrt(target_dim), size=(source_dim, target_dim))
            self._projector_cache[key] = matrix.astype(np.float64)
        return self._projector_cache[key]


class SQLiteEmbeddingCache:
    """SQLite-backed raw embedding cache."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._ensure()

    def get(self, key: str) -> np.ndarray | None:
        with self._connect() as conn:
            row = conn.execute("SELECT vector_json FROM embeddings WHERE cache_key = ?", (key,)).fetchone()
        if row is None:
            return None
        values = json.loads(str(row[0]))
        return np.asarray(values, dtype=np.float64)

    def set(self, key: str, vector: np.ndarray) -> None:
        values = _as_1d_float_vector(vector).tolist()
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO embeddings (cache_key, vector_json) VALUES (?, ?)",
                (key, json.dumps(values, separators=(",", ":"))),
            )

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        return sqlite3.connect(self.path)

    def _ensure(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embeddings (
                    cache_key TEXT PRIMARY KEY,
                    vector_json TEXT NOT NULL
                )
                """
            )


class DeterministicMockEmbeddingBackend:
    """Stable hash-based embeddings for tests and offline examples."""

    name = "deterministic-mock"

    def __init__(self, *, dimension: int = 16, model: str = "mock-sha256-v1") -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive.")
        self.dimension = dimension
        self.model = model
        self.call_count = 0

    def embed_texts(self, texts: Sequence[str]) -> list[np.ndarray]:
        self.call_count += 1
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> np.ndarray:
        values: list[float] = []
        counter = 0
        while len(values) < self.dimension:
            digest = sha256(f"{self.model}:{counter}:{text}".encode("utf-8")).digest()
            for byte in digest:
                values.append((byte / 127.5) - 1.0)
                if len(values) == self.dimension:
                    break
            counter += 1
        return np.asarray(values, dtype=np.float64)


class CallableEmbeddingBackend:
    """Adapter for external API embedding clients.

    The callable should accept a sequence of texts and return one vector-like object
    per text. API authentication and retry behavior stay outside this generic layer.
    """

    def __init__(
        self,
        *,
        name: str,
        model: str,
        dimension: int,
        embed_fn: Callable[[Sequence[str]], Sequence[Sequence[float]]],
    ) -> None:
        self.name = name
        self.model = model
        self.dimension = dimension
        self._embed_fn = embed_fn

    def embed_texts(self, texts: Sequence[str]) -> list[np.ndarray]:
        return [_as_1d_float_vector(vector) for vector in self._embed_fn(texts)]


class OpenAIEmbeddingBackend:
    """OpenAI-compatible embeddings backend using the standard library.

    This backend intentionally stores only provider/model metadata. The API key is
    read from the environment or ``.env`` at construction time and is never exposed
    through metadata or artifact writers.
    """

    name = "openai"

    def __init__(
        self,
        *,
        model: str = "text-embedding-3-small",
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_seconds: float = 60.0,
        dimension: int = 1536,
        env_path: str | Path | None = None,
    ) -> None:
        env = load_dotenv(env_path)
        resolved_key = api_key or os.environ.get("OPENAI_API_KEY") or env.get("OPENAI_API_KEY")
        if not resolved_key:
            raise RuntimeError("OPENAI_API_KEY is required for OpenAI embeddings.")
        self._api_key = resolved_key
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or env.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.model = model
        self.dimension = dimension
        self.timeout_seconds = timeout_seconds

    def embed_texts(self, texts: Sequence[str]) -> list[np.ndarray]:
        if not texts:
            return []
        payload = json.dumps({"model": self.model, "input": list(texts)}).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/embeddings",
            data=payload,
            method="POST",
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"OpenAI embeddings request failed with HTTP {exc.code}: {_safe_error_detail(detail)}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"OpenAI embeddings request failed: {exc.reason}") from exc

        parsed = json.loads(body)
        data = parsed.get("data")
        if not isinstance(data, list):
            raise RuntimeError("OpenAI embeddings response missing data array.")
        ordered = sorted(data, key=lambda item: int(item.get("index", 0)))
        vectors = [_as_1d_float_vector(item["embedding"]) for item in ordered]
        if len(vectors) != len(texts):
            raise RuntimeError("OpenAI embeddings response returned the wrong number of vectors.")
        if vectors:
            self.dimension = int(vectors[0].size)
        return vectors


class SentenceTransformerEmbeddingBackend:
    """Lazy adapter for local sentence-transformer-style models."""

    name = "sentence-transformer"

    def __init__(self, model_name: str, *, normalize_model_output: bool = False) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("Install sentence-transformers to use this backend.") from exc
        self.model = model_name
        self._model = SentenceTransformer(model_name)
        self._normalize_model_output = normalize_model_output
        self.dimension = int(self._model.get_sentence_embedding_dimension())

    def embed_texts(self, texts: Sequence[str]) -> list[np.ndarray]:
        vectors = self._model.encode(
            list(texts),
            normalize_embeddings=self._normalize_model_output,
            convert_to_numpy=True,
        )
        return [_as_1d_float_vector(vector) for vector in vectors]


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    array = _as_1d_float_vector(vector)
    norm = float(np.linalg.norm(array))
    if norm == 0.0:
        raise ValueError("Cannot normalize a zero vector.")
    return array / norm


def _as_1d_float_vector(vector: object) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError("Embedding vectors must be one-dimensional.")
    if array.size == 0:
        raise ValueError("Embedding vectors must not be empty.")
    if not np.all(np.isfinite(array)):
        raise ValueError("Embedding vectors must contain only finite values.")
    return array


def load_dotenv(path: str | Path | None = None) -> dict[str, str]:
    """Load simple KEY=VALUE lines from a dotenv file without mutating env."""

    env_path = Path(path) if path is not None else Path.cwd() / ".env"
    if not env_path.exists():
        return {}
    values: dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            values[key] = value
    return values


def _safe_error_detail(detail: str) -> str:
    try:
        payload: Any = json.loads(detail)
    except json.JSONDecodeError:
        return detail[:500]
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            message = str(error.get("message", ""))
            code = str(error.get("code", ""))
            return " ".join(part for part in (message, code) if part)[:500]
    return detail[:500]
