"""Planner node — synthesizes all reports into a draft plan."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.graph import PipelineState

from src.agents.providers import Providers
from src.project import get_prompt, get_role_config
from src.roles import get_llm
from src.utils import build_messages, extract_evidence_ids, format_evidence_table

_PLAN = get_role_config("planner")


def _build_routing_hints(signals: dict[str, Any]) -> str:
    """Convert routing signals into natural language hints for the draft agent."""
    if not signals:
        return ""
    hints: list[str] = []
    if signals.get("require_benchmarks"):
        hints.append(
            "Evidence is predominantly academic. For each claim, include "
            "specific benchmark names, datasets, metrics, and exact numbers."
        )
    if signals.get("evidence_scarce"):
        hints.append(
            "Evidence is limited. Maximize use of every available source. "
            "Do not leave any evidence item uncited."
        )
    if signals.get("academic_ratio", 0) < 0.2:
        hints.append(
            "Evidence is mostly non-academic (industry reports, documentation, news). "
            "Focus on practical insights and real-world case studies rather than "
            "benchmark comparisons."
        )
    if signals.get("depth_ratio", 1) < 0.3:
        hints.append(
            "Report depth is uneven across perspectives. Pay extra attention "
            "to perspectives with thinner coverage — expand with evidence from "
            "the evidence table rather than skipping them."
        )
    return "\n".join(f"- {h}" for h in hints) if hints else ""


async def draft_node(state: "PipelineState", providers: Providers) -> dict[str, Any]:
    """Synthesize all research reports into a comprehensive draft plan."""
    llm = get_llm(providers, "planner")
    chain = state.get("reasoning_chain")
    evidence_text = format_evidence_table(state.get("evidence_table", []))
    signals = state.get("routing_signals") or {}
    prompt = get_prompt("draft").format_map({
        "topic": state["topic"],
        "constraints": state["constraints"],
        "direction": state["direction_context"],
        "sources_json": evidence_text,
        "memory_hits_json": json.dumps(state["memory_hits"], ensure_ascii=False),
        "deep_analysis": state["deep_analysis"],
        "engineering_report": state["engineering_report"],
        "product_report": state["product_report"],
        "risk_report": state["risk_report"],
        "evidence_table": evidence_text,
        "safety_requirement": _PLAN.get("safety_requirement", ""),
        "routing_hints": _build_routing_hints(signals),
    })
    if chain:
        chain.add_step("draft", "query", "reports + analysis + evidence", "Synthesizing draft plan")
    resp = await llm.ainvoke(build_messages(_PLAN["system"], prompt))
    text = resp.content
    if chain:
        eids = extract_evidence_ids(text)
        chain.add_step(
            "draft", "conclude", "LLM draft",
            f"{len(text.split())} words, {len(eids)} citations",
            evidence_ids=eids,
        )
    return {"draft": text}
