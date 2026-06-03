"""Text-backed issue vectors for the hybrid discrimination simulator.

The paper's issue vector ``x_mu`` is represented here as an embedding-derived
numeric vector. LLM components see the original text; perceptron components see
only the projected, normalized numeric vector.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Iterator, Mapping, Sequence

import numpy as np

from .embedding import EmbeddingService


Metadata = dict[str, object]


@dataclass(frozen=True)
class Issue:
    """One issue with both natural-language and vector representations."""

    issue_id: str
    text: str
    vector: np.ndarray
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        text = self.text.strip()
        if not text:
            raise ValueError("Issue text must not be empty.")
        vector = np.asarray(self.vector, dtype=np.float64)
        if vector.ndim != 1:
            raise ValueError("Issue vector must be one-dimensional.")
        if vector.size == 0:
            raise ValueError("Issue vector must not be empty.")
        if not np.all(np.isfinite(vector)):
            raise ValueError("Issue vector must contain only finite values.")
        object.__setattr__(self, "text", text)
        object.__setattr__(self, "vector", vector.copy())
        object.__setattr__(self, "metadata", dict(self.metadata))


@dataclass(frozen=True)
class IssueBatch:
    """An ordered collection of text-backed issues."""

    issues: tuple[Issue, ...]

    def __post_init__(self) -> None:
        if not self.issues:
            raise ValueError("IssueBatch must contain at least one issue.")
        seen: set[str] = set()
        for issue in self.issues:
            if issue.issue_id in seen:
                raise ValueError(f"Duplicate issue_id {issue.issue_id!r}.")
            seen.add(issue.issue_id)

    def __iter__(self) -> Iterator[Issue]:
        return iter(self.issues)

    def __len__(self) -> int:
        return len(self.issues)

    def __getitem__(self, index: int) -> Issue:
        return self.issues[index]

    @property
    def texts(self) -> list[str]:
        return [issue.text for issue in self.issues]

    @property
    def vectors(self) -> np.ndarray:
        return np.vstack([issue.vector for issue in self.issues])

    @classmethod
    def from_texts(
        cls,
        texts: Sequence[str],
        *,
        embedding_service: EmbeddingService,
        ids: Sequence[str] | None = None,
        metadata: Sequence[Mapping[str, object]] | None = None,
    ) -> "IssueBatch":
        if ids is not None and len(ids) != len(texts):
            raise ValueError("ids length must match texts length.")
        if metadata is not None and len(metadata) != len(texts):
            raise ValueError("metadata length must match texts length.")

        resolved_ids = list(ids) if ids is not None else [f"issue-{i + 1}" for i in range(len(texts))]
        raw_metadata = list(metadata) if metadata is not None else [{} for _ in texts]
        embedded = embedding_service.embed_texts(texts)

        issues: list[Issue] = []
        for issue_id, text, vector, emb_meta, user_meta in zip(
            resolved_ids,
            texts,
            embedded.vectors,
            embedded.metadata,
            raw_metadata,
            strict=True,
        ):
            merged_meta: Metadata = dict(user_meta)
            merged_meta.update(emb_meta)
            issues.append(Issue(issue_id=issue_id, text=text, vector=vector, metadata=merged_meta))
        return cls(tuple(issues))

    @classmethod
    def from_records(
        cls,
        records: Iterable[Mapping[str, object]],
        *,
        embedding_service: EmbeddingService,
    ) -> "IssueBatch":
        texts: list[str] = []
        ids: list[str] = []
        metadata: list[Mapping[str, object]] = []
        for index, record in enumerate(records, start=1):
            text = str(record["text"])
            issue_id = str(record.get("issue_id", f"issue-{index}"))
            meta = {
                key: value
                for key, value in record.items()
                if key not in {"issue_id", "text"}
            }
            texts.append(text)
            ids.append(issue_id)
            metadata.append(meta)
        return cls.from_texts(texts, embedding_service=embedding_service, ids=ids, metadata=metadata)
