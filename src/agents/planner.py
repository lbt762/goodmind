"""Planner node — synthesizes all reports into a draft plan."""

from __future__ import annotations

import asyncio
import json
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.graph import PipelineState

from src.agents.providers import get_registry
from src.project import get_prompt, get_role_config
from src.reasoning_chain import ReasoningChain
from langchain_core.runnables import RunnableConfig

from src.context import check_budget, trim_evidence_table
from src.utils import build_all_reports_text, build_messages, count_words, extract_evidence_ids, format_evidence_table

_PLAN = get_role_config("planner")


def _build_routing_hints(signals: dict[str, Any]) -> str:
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
            "Focus on practical insights and real-world case studies."
        )
    if signals.get("depth_ratio", 1) < 0.3:
        hints.append(
            "Report depth is uneven across perspectives. Pay extra attention "
            "to perspectives with thinner coverage."
        )
    return "\n".join(f"- {h}" for h in hints) if hints else ""


async def draft_node(state: "PipelineState", config: RunnableConfig) -> dict[str, Any]:
    registry = get_registry()
    llm = registry.get_for_stage("draft")

    # Log model selection
    from src.node_logger import log_stage_model
    provider = registry.get_stage_provider_name("draft")
    log_stage_model("draft", provider)

    chain_data = state.get("reasoning_chain") or []
    chain = ReasoningChain.from_list(chain_data)
    evidence_text = format_evidence_table(state.get("evidence_table", []))
    signals = state.get("routing_signals") or {}
    # Research needs full reports for comprehensive synthesis — no compaction.
    all_reports = build_all_reports_text(state)

    draft_provider = registry.get_stage_provider_name("draft")
    budget = check_budget(all_reports + evidence_text, draft_provider)
    if not budget["ok"]:
        max_ev_tokens = budget["limit"] - budget["tokens"] + budget["overflow"]
        evidence_text = trim_evidence_table(evidence_text, max(1000, max_ev_tokens))

    prompt = get_prompt("draft").format_map({
        "topic": state["topic"],
        "constraints": state["constraints"],
        "direction": state.get("direction_context", ""),
        "memory_hits_json": json.dumps(state.get("memory_hits", []), ensure_ascii=False),
        "deep_analysis": state.get("deep_analysis", ""),
        "all_reports": all_reports,
        "evidence_table": evidence_text,
        "safety_requirement": _PLAN.get("safety_requirement", ""),
        "routing_hints": _build_routing_hints(signals),
    })
    # Draft gate retry: append the failed draft + specific feedback so the LLM
    # revises incrementally. Without this, it would regenerate from scratch and
    # likely produce the same structural issues.
    feedback = state.get("_draft_feedback", "")
    prev_draft = state.get("draft", "")
    if feedback and prev_draft:
        prompt += (
            f"\n\n--- REVISION REQUEST ---\n"
            f"{feedback}\n\n"
            f"YOUR PREVIOUS DRAFT (revise and expand, do NOT start over):\n"
            f"{prev_draft}\n"
            f"--- END PREVIOUS DRAFT ---\n"
        )

    chain.add_step("draft", "query", "reports + analysis + evidence", "Synthesizing draft plan")

    def _is_connection_error(e: Exception) -> bool:
        return "Connection error" in str(e) or "APIConnectionError" in type(e).__name__

    async def _invoke_with_retry():
        last_err = None
        for attempt in range(3):
            try:
                print(f"[INFO] draft: invoking {provider} (attempt {attempt + 1}/3)...", file=sys.stderr, flush=True)
                resp = await llm.ainvoke(build_messages(_PLAN["system"], prompt))
                print(f"[INFO] draft: received response", file=sys.stderr, flush=True)
                return resp
            except Exception as e:
                if not _is_connection_error(e):
                    raise
                last_err = e
                if attempt < 2:
                    wait = 4 * (2 ** attempt)
                    print(f"[WARN] draft: connection error, retrying in {wait}s...", file=sys.stderr, flush=True)
                    await asyncio.sleep(wait)

        print(f"[WARN] draft: primary {provider} failed 3 times, trying fallbacks", file=sys.stderr, flush=True)
        for fb_name, fb_llm in registry.get_fallback_chain("draft", exclude=provider):
            try:
                print(f"[INFO] draft: trying {fb_name}", file=sys.stderr, flush=True)
                return await fb_llm.ainvoke(build_messages(_PLAN["system"], prompt))
            except Exception:
                continue
        raise last_err

    resp = await _invoke_with_retry()
    text = resp.content
    eids = extract_evidence_ids(text)
    chain.add_step(
        "draft", "conclude", "LLM draft",
        f"{count_words(text)} words, {len(eids)} citations",
        evidence_ids=eids,
    )
    return {"draft": text, "reasoning_chain": chain.to_list()}
