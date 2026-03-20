"""Deep Analysis node — cross-references all reports with evidence."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.graph import PipelineState

from src.agents.base import make_simple_node
from src.utils import format_evidence_table

_ASPECTS = None


def _get_aspects() -> str:
    from src.project import get_role_config
    global _ASPECTS
    if _ASPECTS is None:
        da = get_role_config("deep_analyst")
        _ASPECTS = "\n".join(f"{i+1}. {a}" for i, a in enumerate(da["analysis_aspects"]))
    return _ASPECTS


def _state_mapper(state: "PipelineState") -> dict[str, str]:
    return {
        "topic": state["topic"],
        "constraints": state["constraints"],
        "engineering_report": state["engineering_report"],
        "product_report": state["product_report"],
        "trend_report": state["trend_report"],
        "risk_report": state["risk_report"],
        "memory_hits_json": json.dumps(state["memory_hits"], ensure_ascii=False),
        "evidence_table": format_evidence_table(state.get("evidence_table", [])),
        "aspects": _get_aspects(),
    }


deep_analysis_node = make_simple_node(
    role="deep_analysis",
    prompt_name="deep_analysis",
    state_mapper=_state_mapper,
    output_key="deep_analysis",
    track_chain=True,
)
