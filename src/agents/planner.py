"""Planner node — synthesizes all reports into a draft plan."""

from __future__ import annotations

import asyncio
import json
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.graph import PipelineState

from langchain_core.runnables import RunnableConfig

from src.agents.providers import get_registry
from src.context import check_budget, trim_evidence_table
from src.project import get_prompt, get_role_config
from src.reasoning_chain import ReasoningChain
from src.utils import (
    build_all_reports_text,
    build_messages,
    count_words,
    extract_evidence_ids,
    format_evidence_table,
    is_provider_fallback_error,
)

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
    workspace = config["configurable"].get("workspace")
    if workspace:
        from src.model_selection import append_selection_to_config, select_llm_for_stage
        selection = select_llm_for_stage(workspace, "draft", config)
        llm = selection["llm"]
        append_selection_to_config(config, selection)
    else:
        llm = registry.get_for_stage("draft")

    # Log model selection
    from src.node_logger import log_stage_model
    provider = selection["provider"] if workspace else registry.get_stage_provider_name("draft")
    log_stage_model("draft", provider)

    chain_data = state.get("reasoning_chain") or []
    chain = ReasoningChain.from_list(chain_data)
    evidence_text = format_evidence_table(state.get("evidence_table", []))
    signals = state.get("routing_signals") or {}
    # Research needs full reports for comprehensive synthesis — no compaction.
    all_reports = build_all_reports_text(state)

    draft_provider = provider
    budget = check_budget(all_reports + evidence_text, draft_provider)
    if not budget["ok"]:
        max_ev_tokens = budget["limit"] - budget["tokens"] + budget["overflow"]
        evidence_text = trim_evidence_table(evidence_text, max(1000, max_ev_tokens))

    variables = {
        "topic": state["topic"],
        "constraints": state["constraints"],
        "direction": state.get("direction_context", ""),
        "memory_hits_json": json.dumps(state.get("memory_hits", []), ensure_ascii=False),
        "deep_analysis": state.get("deep_analysis", ""),
        "all_reports": all_reports,
        "evidence_table": evidence_text,
        "safety_requirement": _PLAN.get("safety_requirement", ""),
        "routing_hints": _build_routing_hints(signals),
        "revision_context": _build_revision_context(state),
    }
    if workspace:
        from src.workspace_prompts import build_workspace_prompt
        prompt = build_workspace_prompt(workspace, "draft", variables)
    else:
        prompt = get_prompt("draft").format_map(variables)
    prompt += _final_document_title_policy()
    revision_context = variables["revision_context"]
    if revision_context:
        prompt += (
            "\n\n--- VERIFICATION AND REVIEW REVISION CONTEXT ---\n"
            f"{revision_context}\n"
            "When revising, remove, narrow, or explicitly caveat claims that "
            "verification marked unsupported, unverified, fabricated, or "
            "needing external checks. Do not repeat numeric claims unless the "
            "provided evidence directly supports them.\n"
        )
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
        return is_provider_fallback_error(e)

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


def _build_revision_context(state: "PipelineState") -> str:
    parts: list[str] = []
    verification = str(state.get("verification_report") or "").strip()
    if verification:
        parts.append("Verification report:\n" + verification[:6000])

    for label, value in (
        ("Technical critique", state.get("critique_technical", "")),
        ("Product critique", state.get("critique_product", "")),
    ):
        text = str(value or "").strip()
        if text:
            parts.append(f"{label}:\n{text[:3000]}")

    reviews = state.get("reviews", []) or []
    for review in reviews[:4]:
        if not isinstance(review, dict):
            continue
        angle = str(review.get("angle") or "Review")
        text = str(review.get("text") or "").strip()
        if text:
            parts.append(f"{angle}:\n{text[:3000]}")

    return "\n\n".join(parts)


def _final_document_title_policy() -> str:
    return (
        "\n\n--- FINAL DOCUMENT TITLE POLICY ---\n"
        "You are responsible for the final reader-facing section titles in the draft.\n"
        "Use top-level Markdown headings (#) only for final document sections, not "
        "for code comments, numbered implementation steps, or internal notes.\n"
        "Use concise, polished titles that describe the decision or deliverable.\n"
        "Avoid generic titles such as \"Final table\", \"Summary\", \"Section 4\", "
        "\"Option B\", or one-word headings.\n"
        "Each top-level section title should be stable enough for final_plan.sections[].title.\n"
        "Good examples:\n"
        "# Decision 1: Model Complexity Upgrade Path\n"
        "# Decision 2: Prerequisite Graph Granularity\n"
        "# Decision 3: Knowledge Graph Adoption Boundary\n"
        "# Integrated Decision Matrix\n"
        "# 90-Day Implementation Roadmap\n"
        "Keep all evidence citations [E###] in the body of the relevant section."
    )
