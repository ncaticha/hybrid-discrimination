from __future__ import annotations

import json
import os
import sqlite3

import numpy as np
import pytest

from nn_discrimination_mf.embedding import OpenAIEmbeddingBackend
from nn_discrimination_mf.experiments.embedding_smoke import load_config, run


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return self._body


def test_openai_embedding_backend_parses_mocked_response(monkeypatch) -> None:
    seen: dict[str, object] = {}

    def fake_urlopen(request, timeout):
        seen["url"] = request.full_url
        seen["timeout"] = timeout
        seen["headers"] = dict(request.header_items())
        return _FakeHTTPResponse(
            {
                "data": [
                    {"index": 0, "embedding": [1.0, 0.0, 0.0]},
                    {"index": 1, "embedding": [0.0, 1.0, 0.0]},
                ]
            }
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    backend = OpenAIEmbeddingBackend(
        model="text-embedding-3-small",
        api_key="test-key",
        base_url="https://api.example.test/v1",
        dimension=3,
    )

    vectors = backend.embed_texts(["one", "two"])

    assert seen["url"] == "https://api.example.test/v1/embeddings"
    assert seen["timeout"] == 60.0
    assert len(vectors) == 2
    assert np.allclose(vectors[0], [1.0, 0.0, 0.0])
    assert np.allclose(vectors[1], [0.0, 1.0, 0.0])
    assert backend.dimension == 3


def test_embedding_smoke_mock_manifest_writes_expected_artifacts(tmp_path) -> None:
    manifest = tmp_path / "embedding_smoke.toml"
    output_dir = tmp_path / "out"
    cache_path = tmp_path / "cache.sqlite"
    manifest.write_text(
        f"""
        [experiment]
        name = "test-smoke"
        output_dir = "{output_dir}"

        [embedding]
        provider = "mock"
        model = "mock-sha256-v1"
        mock_dimension = 24
        cache_path = "{cache_path}"

        [projection]
        target_dim = 10
        method = "random_gaussian"
        seed = 20250603
        normalize = true

        [issues]
        records = [
          {{ issue_id = "a", text = "A neutral public issue.", category = "civic", source = "test" }},
          {{ issue_id = "b", text = "A second neutral public issue.", category = "cooperation", source = "test" }}
        ]
        """,
        encoding="utf-8",
    )

    summary = run(load_config(manifest))
    summary_again = run(load_config(manifest))

    assert summary["vector_shape"] == [2, 10]
    assert all(abs(value - 1.0) < 1e-12 for value in summary["vector_norms"])
    assert summary["perceptron_received_numpy_vectors"] is True
    assert summary["llm_received_original_text"] is True
    assert summary["raw_embedding_dim"] == 24
    assert summary_again["issue_text_sha256"] == summary["issue_text_sha256"]
    assert (output_dir / "issues.json").exists()
    assert (output_dir / "vectors.npy").exists()
    assert (output_dir / "summary.json").exists()

    vectors = np.load(output_dir / "vectors.npy")
    assert vectors.shape == (2, 10)
    with sqlite3.connect(cache_path) as conn:
        row_count = conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
    assert row_count == 2

    artifact = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert "OPENAI_API_KEY" not in json.dumps(artifact)
    assert artifact["paper_mapping"].startswith("Projected normalized embeddings")


@pytest.mark.live_openai
def test_live_openai_embedding_backend_opt_in() -> None:
    if os.environ.get("RUN_LIVE_OPENAI_EMBEDDING_TEST") != "1":
        pytest.skip("Set RUN_LIVE_OPENAI_EMBEDDING_TEST=1 to run live OpenAI embedding test.")
    backend = OpenAIEmbeddingBackend(model="text-embedding-3-small")
    vectors = backend.embed_texts(["A tiny live embedding smoke test."])
    assert len(vectors) == 1
    assert vectors[0].ndim == 1
    assert vectors[0].size > 0
