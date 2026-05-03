"""DAG reasoning chain — structured step-level logging for agent reasoning.

Each agent node records reasoning steps (not just final output) as a chain.
Steps have IDs, parent references, and status hashes for auditability.
The chain is persisted to the run log for post-hoc analysis and selective replay.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from src.utils import utc_now


@dataclass(frozen=True)
class ReasoningStep:
    """A single step in the reasoning chain."""
    step_id: str
    parent_id: str | None
    node: str
    action: str  # e.g., "query", "analyze", "synthesize", "cite", "validate"
    input_summary: str
    output_summary: str
    status: str  # "ok", "warning", "error"
    evidence_ids: list[str] = field(default_factory=list)
    timestamp: str = field(default_factory=utc_now)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def status_hash(self) -> str:
        """Content-based hash for chain integrity verification."""
        content = f"{self.step_id}|{self.node}|{self.action}|{self.output_summary}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "parent_id": self.parent_id,
            "node": self.node,
            "action": self.action,
            "input_summary": self.input_summary,
            "output_summary": self.output_summary,
            "status": self.status,
            "status_hash": self.status_hash,
            "evidence_ids": self.evidence_ids,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
        }


class ReasoningChain:
    """Accumulates reasoning steps across the pipeline run."""

    def __init__(self) -> None:
        self._steps: list[ReasoningStep] = []
        self._counter = 0

    def _next_id(self, node: str) -> str:
        self._counter += 1
        return f"{node}.{self._counter}"

    def add_step(
        self,
        node: str,
        action: str,
        input_summary: str,
        output_summary: str,
        status: str = "ok",
        parent_id: str | None = None,
        evidence_ids: list[str] | None = None,
        **metadata: Any,
    ) -> ReasoningStep:
        step = ReasoningStep(
            step_id=self._next_id(node),
            parent_id=parent_id,
            node=node,
            action=action,
            input_summary=input_summary[:300],
            output_summary=output_summary[:500],
            status=status,
            evidence_ids=evidence_ids or [],
            metadata=metadata,
        )
        self._steps.append(step)
        return step

    @property
    def steps(self) -> list[ReasoningStep]:
        return list(self._steps)

    def steps_for_node(self, node: str) -> list[ReasoningStep]:
        return [s for s in self._steps if s.node == node]

    def chain_confidence(self) -> float:
        """Overall chain confidence: ratio of ok steps to total steps."""
        if not self._steps:
            return 1.0
        ok = sum(1 for s in self._steps if s.status == "ok")
        return round(ok / len(self._steps), 3)

    def to_list(self) -> list[dict[str, Any]]:
        return [s.to_dict() for s in self._steps]

    @classmethod
    def from_list(cls, data: list[dict[str, Any]]) -> ReasoningChain:
        """Reconstruct a ReasoningChain from serialized step dicts."""
        chain = cls()
        for d in data:
            step = ReasoningStep(
                step_id=d["step_id"],
                parent_id=d.get("parent_id"),
                node=d["node"],
                action=d["action"],
                input_summary=d.get("input_summary", ""),
                output_summary=d.get("output_summary", ""),
                status=d.get("status", "ok"),
                evidence_ids=d.get("evidence_ids", []),
                timestamp=d.get("timestamp", ""),
                metadata=d.get("metadata", {}),
            )
            chain._steps.append(step)
            chain._counter += 1
        return chain

    def save(self, path: str) -> None:
        from pathlib import Path
        Path(path).write_text(
            json.dumps(self.to_list(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
