# Textual Issues And Perceptron Vectors

In the paper, each issue is a vector `x_mu in R^K`. In this Python project, that
vector is interpreted as an embedding-derived representation of a natural-language
issue statement.

The mapping is explicit:

1. A run starts from textual issue records, such as policy prompts or short
   assertions.
2. An embedding backend converts each text into a raw embedding vector.
3. Raw embeddings are cached by backend, model, dimension, and text hash.
4. A configurable projection maps the raw embedding dimension into the
   perceptron dimension `K`.
5. The projected vector is optionally normalized to unit length, matching the
   Julia model's normalized issue vectors.

The LLM focal agent receives the original issue text. The perceptron population
receives only the projected numeric vector. This preserves the conceptual link to
the theoretical model while making the issue representation text-grounded.

Supported embedding backends:

- `DeterministicMockEmbeddingBackend` for tests and offline reproducibility.
- `OpenAIEmbeddingBackend` for OpenAI-compatible `/embeddings` calls, reading
  `OPENAI_API_KEY` and `OPENAI_BASE_URL` from the environment or `.env`.
- `CallableEmbeddingBackend` for external API clients.
- `SentenceTransformerEmbeddingBackend` for local sentence-transformer-style
  models when the optional dependency is installed.

Projection is configured with `ProjectionConfig`. Use `truncate_pad` for a simple,
transparent baseline, or `random_gaussian` for deterministic dimensionality
reduction with a fixed projection seed.

## Experiment 0

The first live smoke experiment is configured at `manifests/embedding_smoke.toml`.
It uses six neutral civic/social issue statements, OpenAI
`text-embedding-3-small`, a SQLite embedding cache, deterministic Gaussian
projection to `K=10`, and unit normalization.

Run it from the repository root after filling `.env`:

```bash
python -m pip install -e .
python -m nn_discrimination_mf.experiments.embedding_smoke --manifest manifests/embedding_smoke.toml
```

Expected artifacts are written under `output/embedding_smoke/`:

- `issues.json`: text issues plus embedding/projection metadata.
- `vectors.npy`: the final perceptron issue matrix.
- `summary.json`: reproducibility metadata and paper mapping.

To avoid accidental API use, automated tests mock OpenAI by default. The live
test is opt-in only:

```bash
RUN_LIVE_OPENAI_EMBEDDING_TEST=1 pytest -q -m live_openai
```
