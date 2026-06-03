"""Experiment 0: OpenAI text-issue embedding smoke test."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

import numpy as np

from nn_discrimination_mf.embedding import (
    DeterministicMockEmbeddingBackend,
    EmbeddingService,
    OpenAIEmbeddingBackend,
    ProjectionConfig,
    SQLiteEmbeddingCache,
)
from nn_discrimination_mf.hybrid_io import deliver_issue_to_hybrid_agents
from nn_discrimination_mf.issues import IssueBatch

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    tomllib = None


@dataclass(frozen=True)
class EmbeddingSmokeConfig:
    name: str
    output_dir: Path
    cache_path: Path
    provider: str
    model: str
    mock_dimension: int
    target_dim: int
    projection_method: str
    projection_seed: int
    normalize: bool
    issues: tuple[dict[str, object], ...]


@dataclass
class SmokePerceptronConsumer:
    received: list[tuple[str, np.ndarray]]

    def receive_issue_vector(self, issue_id: str, vector: np.ndarray) -> None:
        self.received.append((issue_id, vector.copy()))


@dataclass
class SmokeLLMConsumer:
    received: list[tuple[str, str, dict[str, object]]]

    def receive_issue_text(self, issue_id: str, text: str, metadata: dict[str, object]) -> None:
        self.received.append((issue_id, text, dict(metadata)))


def load_config(path: str | Path) -> EmbeddingSmokeConfig:
    if tomllib is None:  # pragma: no cover
        raise RuntimeError("Python 3.11+ is required for TOML parsing.")
    manifest_path = Path(path).expanduser().resolve()
    raw = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    experiment = raw["experiment"]
    embedding = raw["embedding"]
    projection = raw["projection"]
    issues = raw["issues"]

    output_dir = _resolve_path(manifest_path, str(experiment.get("output_dir", "../output/embedding_smoke")))
    cache_path = _resolve_path(manifest_path, str(embedding.get("cache_path", "../output/embedding_smoke/embeddings.sqlite")))
    issue_records = tuple(dict(record) for record in issues.get("records", []))
    if not issue_records:
        raise ValueError("issues.records must contain at least one issue.")

    return EmbeddingSmokeConfig(
        name=str(experiment.get("name", "embedding-smoke")),
        output_dir=output_dir,
        cache_path=cache_path,
        provider=str(embedding.get("provider", "openai")),
        model=str(embedding.get("model", "text-embedding-3-small")),
        mock_dimension=int(embedding.get("mock_dimension", 32)),
        target_dim=int(projection.get("target_dim", 10)),
        projection_method=str(projection.get("method", "random_gaussian")),
        projection_seed=int(projection.get("seed", 20250603)),
        normalize=bool(projection.get("normalize", True)),
        issues=issue_records,
    )


def run(config: EmbeddingSmokeConfig) -> dict[str, Any]:
    backend = _build_backend(config)
    service = EmbeddingService(
        backend,
        projection=ProjectionConfig(
            target_dim=config.target_dim,
            method=config.projection_method,
            normalize=config.normalize,
            seed=config.projection_seed,
        ),
        cache=SQLiteEmbeddingCache(config.cache_path),
    )
    batch = IssueBatch.from_records(config.issues, embedding_service=service)
    vectors = batch.vectors
    perceptron = SmokePerceptronConsumer(received=[])
    llm_agent = SmokeLLMConsumer(received=[])
    for issue in batch:
        deliver_issue_to_hybrid_agents(issue, perceptron=perceptron, llm_agent=llm_agent)

    _write_artifacts(config, batch, vectors, perceptron=perceptron, llm_agent=llm_agent)
    return _summary_payload(config, batch, vectors, perceptron=perceptron, llm_agent=llm_agent)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Path to embedding smoke TOML manifest.")
    args = parser.parse_args(argv)
    summary = run(load_config(args.manifest))
    print(json.dumps({
        "experiment": summary["experiment"],
        "issue_count": summary["issue_count"],
        "vector_shape": summary["vector_shape"],
        "cache_path": summary["cache_path"],
        "summary_path": summary["summary_path"],
    }, indent=2, sort_keys=True))
    return 0


def _build_backend(config: EmbeddingSmokeConfig):
    if config.provider == "openai":
        return OpenAIEmbeddingBackend(model=config.model, env_path=Path.cwd() / ".env")
    if config.provider == "mock":
        return DeterministicMockEmbeddingBackend(dimension=config.mock_dimension, model=config.model)
    raise ValueError("embedding.provider must be 'openai' or 'mock'.")


def _write_artifacts(
    config: EmbeddingSmokeConfig,
    batch: IssueBatch,
    vectors: np.ndarray,
    *,
    perceptron: SmokePerceptronConsumer,
    llm_agent: SmokeLLMConsumer,
) -> None:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    np.save(config.output_dir / "vectors.npy", vectors)
    issues_payload = [
        {
            "issue_id": issue.issue_id,
            "text": issue.text,
            "metadata": dict(issue.metadata),
            "vector_norm": float(np.linalg.norm(issue.vector)),
        }
        for issue in batch
    ]
    (config.output_dir / "issues.json").write_text(
        json.dumps(issues_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    summary = _summary_payload(config, batch, vectors, perceptron=perceptron, llm_agent=llm_agent)
    (config.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _summary_payload(
    config: EmbeddingSmokeConfig,
    batch: IssueBatch,
    vectors: np.ndarray,
    *,
    perceptron: SmokePerceptronConsumer,
    llm_agent: SmokeLLMConsumer,
) -> dict[str, Any]:
    first_meta = dict(batch[0].metadata)
    text_digest = sha256("\n".join(batch.texts).encode("utf-8")).hexdigest()
    norms = np.linalg.norm(vectors, axis=1)
    return {
        "experiment": config.name,
        "issue_count": len(batch),
        "issue_text_sha256": text_digest,
        "embedding_backend": first_meta.get("embedding_backend"),
        "embedding_model": first_meta.get("embedding_model"),
        "raw_embedding_dim": first_meta.get("raw_embedding_dim"),
        "projection_method": config.projection_method,
        "projection_seed": config.projection_seed,
        "target_dim": config.target_dim,
        "normalized": config.normalize,
        "vector_shape": list(vectors.shape),
        "vector_norms": [float(value) for value in norms],
        "cache_path": str(config.cache_path),
        "output_dir": str(config.output_dir),
        "summary_path": str(config.output_dir / "summary.json"),
        "perceptron_received_numpy_vectors": all(isinstance(vector, np.ndarray) for _, vector in perceptron.received),
        "llm_received_original_text": [text for _, text, _ in llm_agent.received] == batch.texts,
        "paper_mapping": "Projected normalized embeddings are used as x_mu issue vectors for perceptron agents; original text is delivered to the focal LLM agent.",
    }


def _resolve_path(manifest_path: Path, value: str) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return (manifest_path.parent / path).resolve()


if __name__ == "__main__":
    raise SystemExit(main())
