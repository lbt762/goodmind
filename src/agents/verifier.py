"""Verifier node — claim-level verification against evidence table."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.graph import PipelineState

from src.agents.base import make_simple_node
from src.utils import format_evidence_table


def _state_mapper(state: "PipelineState") -> dict[str, str]:
    return {
        "topic": state["topic"],
        "draft": state["draft"],
        "evidence_table": format_evidence_table(state.get("evidence_table", [])),
    }


verify_node = make_simple_node(
    role="verifier",
    prompt_name="verify",
    state_mapper=_state_mapper,
    output_key="verification_report",
    track_chain=True,
    extract_text=False,  # raw content, same as original
)
