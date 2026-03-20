"""Reviewer nodes — technical critique + product critique in parallel.

Both reviewers follow the same pattern: format prompt with state, call LLM,
return critique text. Generated via make_simple_node to avoid duplication.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.graph import PipelineState

from src.agents.base import make_simple_node
from src.utils import format_evidence_table


def _tech_mapper(state: "PipelineState") -> dict[str, str]:
    return {
        "topic": state["topic"],
        "engineering_report": state["engineering_report"],
        "deep_analysis": state["deep_analysis"],
        "draft": state["draft"],
        "verification_report": state.get("verification_report", ""),
        "evidence_table": format_evidence_table(state.get("evidence_table", [])),
    }


def _prod_mapper(state: "PipelineState") -> dict[str, str]:
    return {
        "topic": state["topic"],
        "product_report": state["product_report"],
        "deep_analysis": state["deep_analysis"],
        "draft": state["draft"],
        "verification_report": state.get("verification_report", ""),
        "evidence_table": format_evidence_table(state.get("evidence_table", [])),
    }


review_technical_node = make_simple_node(
    role="technical_reviewer",
    prompt_name="review_technical",
    state_mapper=_tech_mapper,
    output_key="critique_technical",
)

review_product_node = make_simple_node(
    role="product_reviewer",
    prompt_name="review_product",
    state_mapper=_prod_mapper,
    output_key="critique_product",
    extract_text=False,  # original returned raw resp.content
)
