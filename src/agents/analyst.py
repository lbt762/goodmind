"""Deep Analysis node — cross-references all reports with evidence.

Single LLM call (not ReAct). The model needs full report text to find
contradictions and convergences — tools would distract from deep reasoning.
"""

from __future__ import annotations

import asyncio
import json
import sys
from typing import Any

from langchain_core.runnables import RunnableConfig


from src.agents.providers import get_registry
from src.context import check_budget, trim_evidence_table
from src.cot import ainvoke_with_private_cot
from src.project import get_prompt, get_role_config
from src.utils import (
    build_all_reports_text,
    build_messages,
    extract_evidence_ids,
    extract_text_from_response,
    format_evidence_table,
    is_provider_fallback_error,
)

_ASPECTS = None


def _get_aspects() -> str:
    global _ASPECTS
    if _ASPECTS is None:
        da = get_role_config("deep_analyst")
        _ASPECTS = "\n".join(f"{i+1}. {a}" for i, a in enumerate(da["analysis_aspects"]))
    return _ASPECTS


async def deep_analysis_node(
    state: dict[str, Any], config: RunnableConfig,
) -> dict[str, Any]:
    """Cross-reference all perspective reports in a single LLM call."""
    registry = get_registry()
    workspace = config["configurable"].get("workspace")
    if workspace:
        from src.model_selection import append_selection_to_config, select_llm_for_stage
        selection = select_llm_for_stage(workspace, "deep_analysis", config)
        llm = selection["llm"]
        append_selection_to_config(config, selection)
    else:
        llm = registry.get_for_stage("deep_analysis")

    # Log model selection
    from src.node_logger import log_stage_model
    provider = selection["provider"] if workspace else registry.get_stage_provider_name("deep_analysis")
    log_stage_model("deep_analysis", provider)

    evidence_table = state.get("evidence_table", [])
    evidence_text = format_evidence_table(evidence_table)
    # Full reports — no compaction; cross-referencing needs complete arguments
    all_reports = build_all_reports_text(state)

    # Only trim evidence if total prompt approaches context limit
    analysis_provider = provider
    budget = check_budget(all_reports + evidence_text, analysis_provider)
    if not budget["ok"]:
        max_ev_tokens = budget["limit"] - budget["tokens"] + budget["overflow"]
        evidence_text = trim_evidence_table(evidence_text, max(1000, max_ev_tokens))

    # Build interactions hint for cross-perspective synthesis
    interactions = state.get("interactions", [])
    if interactions:
        interaction_lines = []
        for it in interactions:
            between = " × ".join(it.get("between", []))
            itype = it.get("type", "")
            desc = it.get("description", "")
            interaction_lines.append(f"- [{itype}] {between}: {desc}")
        interactions_text = "\n".join(interaction_lines)
    else:
        interactions_text = "(none specified)"

    cfg = get_role_config("deep_analyst")
    variables = {
        "topic": state["topic"],
        "constraints": state["constraints"],
        "all_reports": all_reports,
        "memory_hits_json": json.dumps(state.get("memory_hits", []), ensure_ascii=False),
        "evidence_table": evidence_text,
        "interactions": interactions_text,
        "aspects": _get_aspects(),
    }
    if workspace:
        from src.workspace.prompts import build_workspace_prompt
        prompt_text = build_workspace_prompt(workspace, "deep_analysis", variables)
    else:
        prompt_text = get_prompt("deep_analysis").format_map(variables)
    messages = build_messages(cfg["system"], prompt_text)

    def _is_connection_error(e: Exception) -> bool:
        return is_provider_fallback_error(e)

    async def _invoke_with_retry():
        # Phase 1: retry primary provider up to 3 times
        last_err = None
        for attempt in range(3):
            try:
                print(f"[INFO] deep_analysis: invoking {provider} (attempt {attempt + 1}/3)...", file=sys.stderr, flush=True)
                resp = await ainvoke_with_private_cot(
                    llm,
                    messages,
                    stage="deep_analysis",
                    agent="deep_analysis",
                    config=config,
                    output_contract="cross-perspective synthesis with inline [E###] citations",
                )
                print(f"[INFO] deep_analysis: received response", file=sys.stderr, flush=True)
                return resp
            except Exception as e:
                if not _is_connection_error(e):
                    raise
                last_err = e
                if attempt < 2:
                    wait = 4 * (2 ** attempt)
                    print(f"[WARN] deep_analysis: connection error, retrying in {wait}s...", file=sys.stderr, flush=True)
                    await asyncio.sleep(wait)

        # Phase 2: primary exhausted, try fallbacks
        print(f"[WARN] deep_analysis: primary {provider} failed 3 times, trying fallbacks", file=sys.stderr, flush=True)
        for fb_name, fb_llm in registry.get_fallback_chain("deep_analysis", exclude=provider):
            try:
                print(f"[INFO] deep_analysis: trying {fb_name}", file=sys.stderr, flush=True)
                return await ainvoke_with_private_cot(
                    fb_llm,
                    messages,
                    stage="deep_analysis",
                    agent="deep_analysis",
                    config=config,
                    output_contract="cross-perspective synthesis with inline [E###] citations",
                )
            except Exception:
                continue
        raise last_err

    resp = await _invoke_with_retry()
    print(f"[INFO] deep_analysis: extracting text...", file=sys.stderr, flush=True)
    text = extract_text_from_response(resp.content)
    print(f"[INFO] deep_analysis: extracted {len(text)} chars", file=sys.stderr, flush=True)

    ledger = _build_insight_ledger(state, text)
    return {
        "deep_analysis": text,
        "insight_ledger": ledger,
        "interaction_brief": _build_interaction_brief(state, ledger, text),
    }


def _build_insight_ledger(
    state: dict[str, Any],
    analysis_text: str,
) -> list[dict[str, Any]]:
    raw_insights = [
        item for item in state.get("perspective_insights", []) or []
        if isinstance(item, dict)
    ]
    ledger: list[dict[str, Any]] = []
    for idx, insight in enumerate(raw_insights, start=1):
        findings = [
            str(item).strip()
            for item in insight.get("key_findings", []) or []
            if str(item).strip()
        ][:5]
        if not findings:
            continue
        ledger.append({
            "id": f"PI{idx:03d}",
            "type": "perspective_insight",
            "perspective": insight.get("perspective", ""),
            "focus": insight.get("focus", ""),
            "summary": findings[0][:600],
            "key_findings": findings,
            "questions_for_other_perspectives": insight.get("questions_for_other_perspectives", [])[:5],
            "evidence_ids": insight.get("evidence_ids", [])[:12],
            "confidence": insight.get("confidence", "medium"),
            "relevant_stages": ["draft", "review", "finalize"],
        })
    for idx, item in enumerate(_extract_cross_perspective_items(analysis_text), start=1):
        ledger.append({
            "id": f"XI{idx:03d}",
            "type": "cross_perspective",
            "summary": item[:900],
            "evidence_ids": extract_evidence_ids(item),
            "confidence": "high",
            "relevant_stages": ["draft", "review", "finalize"],
        })
    return ledger[:40]


def _build_interaction_brief(
    state: dict[str, Any],
    ledger: list[dict[str, Any]],
    analysis_text: str,
) -> list[dict[str, Any]]:
    brief: list[dict[str, Any]] = []
    for idx, interaction in enumerate(state.get("interactions", []) or [], start=1):
        if not isinstance(interaction, dict):
            continue
        between = interaction.get("between", [])
        if not isinstance(between, list):
            between = []
        brief.append({
            "id": f"IB{idx:03d}",
            "type": interaction.get("type", "interaction"),
            "between": between,
            "description": interaction.get("description", ""),
            "draft_instruction": (
                "Turn this interaction into an explicit trade-off, dependency, "
                "conflict, caveat, or sequencing decision in the draft."
            ),
            "related_insight_ids": [
                item.get("id", "")
                for item in ledger
                if _mentions_any(item, between)
            ][:8],
        })
    cross_items = [
        item for item in ledger
        if item.get("type") == "cross_perspective"
    ]
    for item in cross_items[:12]:
        brief.append({
            "id": f"IB-X-{item.get('id', '')}",
            "type": "cross_perspective",
            "between": [],
            "description": item.get("summary", ""),
            "draft_instruction": (
                "Preserve this high-confidence cross-perspective insight in "
                "the relevant recommendation section."
            ),
            "related_insight_ids": [item.get("id", "")],
        })
    return brief[:30]


def _extract_cross_perspective_items(text: str) -> list[str]:
    lines: list[str] = []
    capture = False
    current: list[str] = []
    for raw in str(text or "").splitlines():
        line = raw.strip()
        if line.startswith("## "):
            if current:
                lines.append(" ".join(current).strip())
                current = []
            capture = "cross-perspective" in line.lower() or "interaction" in line.lower()
            continue
        if not capture:
            continue
        if line.startswith("### ") or line.startswith("- "):
            if current:
                lines.append(" ".join(current).strip())
            current = [line.lstrip("#- ").strip()]
        elif current and line:
            current.append(line)
    if current:
        lines.append(" ".join(current).strip())
    return [item for item in lines if len(item) >= 80][:16]


def _mentions_any(item: dict[str, Any], names: list[Any]) -> bool:
    blob = " ".join(
        str(item.get(key, ""))
        for key in ("perspective", "focus", "summary")
    ).lower()
    return any(str(name).lower() in blob for name in names if str(name).strip())
