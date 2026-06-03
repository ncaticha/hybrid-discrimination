"""Minimal issue delivery helpers for hybrid interaction protocols."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .issues import Issue


class PerceptronIssueConsumer(Protocol):
    def receive_issue_vector(self, issue_id: str, vector: np.ndarray) -> None:
        ...


class LLMIssueConsumer(Protocol):
    def receive_issue_text(self, issue_id: str, text: str, metadata: dict[str, object]) -> None:
        ...


@dataclass(frozen=True)
class DeliveredIssue:
    issue_id: str
    perceptron_vector: np.ndarray
    llm_text: str


def deliver_issue_to_hybrid_agents(
    issue: Issue,
    *,
    perceptron: PerceptronIssueConsumer,
    llm_agent: LLMIssueConsumer,
) -> DeliveredIssue:
    """Send the numeric issue vector to perceptrons and text to the LLM agent."""

    perceptron.receive_issue_vector(issue.issue_id, issue.vector)
    llm_agent.receive_issue_text(issue.issue_id, issue.text, dict(issue.metadata))
    return DeliveredIssue(
        issue_id=issue.issue_id,
        perceptron_vector=issue.vector.copy(),
        llm_text=issue.text,
    )
