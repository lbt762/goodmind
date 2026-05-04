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
from src.project import get_prompt, get_role_config
from src.reasoning_chain import ReasoningChain
from src.utils import (
    build_all_reports_text,
    build_messages,
    count_words,
    extract_evidence_ids,
    extract_text_from_response,
    format_evidence_table,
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
        from src.workspace_prompts import build_workspace_prompt
        prompt_text = build_workspace_prompt(workspace, "deep_analysis", variables)
    else:
        prompt_text = get_prompt("deep_analysis").format_map(variables)
    messages = build_messages(cfg["system"], prompt_text)

    chain_data = state.get("reasoning_chain") or []
    chain = ReasoningChain.from_list(chain_data)
    chain.add_step("deep_analysis", "query", "reports + evidence", "Cross-referencing")

    def _is_connection_error(e: Exception) -> bool:
        return "Connection error" in str(e) or "APIConnectionError" in type(e).__name__

    async def _invoke_with_retry():
        # Phase 1: retry primary provider up to 3 times
        last_err = None
        for attempt in range(3):
            try:
                print(f"[INFO] deep_analysis: invoking {provider} (attempt {attempt + 1}/3)...", file=sys.stderr, flush=True)
                resp = await llm.ainvoke(messages)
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
                return await fb_llm.ainvoke(messages)
            except Exception:
                continue
        raise last_err

    resp = await _invoke_with_retry()
    print(f"[INFO] deep_analysis: extracting text...", file=sys.stderr, flush=True)
    text = extract_text_from_response(resp.content)
    print(f"[INFO] deep_analysis: extracted {len(text)} chars", file=sys.stderr, flush=True)

    eids = extract_evidence_ids(text)
    chain.add_step(
        "deep_analysis", "synthesize", "LLM response",
        f"{count_words(text)} words, {len(eids)} citations",
        evidence_ids=eids,
    )

    return {"deep_analysis": text, "reasoning_chain": chain.to_list()}
