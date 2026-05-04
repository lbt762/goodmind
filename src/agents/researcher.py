"""Researcher nodes — Send-based single-perspective query and report workers.

Both query and report use single LLM calls (not ReAct agents).
Evidence is already prepared by search → url_verify; report nodes synthesize it.
"""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.runnables import RunnableConfig

from src.agents.providers import get_registry
from src.memory import memory_query_enhanced
from src.project import get_prompt, load_project_config
from src.utils import (
    build_messages,
    count_words,
    extract_evidence_ids,
    extract_text_from_response,
    format_evidence_table,
)

# Quality gate thresholds — reports below these are flagged as thin
MIN_REPORT_WORDS = 800
MIN_REPORT_EIDS = 3

_CFG = load_project_config()


# ---------------------------------------------------------------------------
# Query generation
# ---------------------------------------------------------------------------
# Thinking models (e.g. Claude with extended thinking) sometimes leak
# internal reasoning as output lines. Filter these from query results.
_THINKING_NOISE = re.compile(
    r"^(thinking|exploring|focusing|surveying|targeting|considering|analyzing|let me)",
    re.IGNORECASE,
)


def _extract_query_lines(resp_content: str, fallback: str) -> str:
    text = extract_text_from_response(resp_content)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if not text:
        return fallback
    lines = [
        ln.strip().strip("`\"'").lstrip("0123456789.-) ")
        for ln in text.splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    queries = [
        ln for ln in lines
        if len(ln) >= 10
        and not _THINKING_NOISE.match(ln)
        and not ln.startswith("-")
    ][:3]
    return "\n".join(queries) if queries else fallback


async def generate_query_node(
    state: dict[str, Any], config: RunnableConfig,
) -> dict[str, Any]:
    """Generate search queries for a single perspective (Send worker)."""
    perspective = state["perspective"]
    workspace = config["configurable"].get("workspace")
    registry = get_registry()
    if workspace:
        from src.model_selection import append_selection_to_config, select_llm_for_stage
        selection = select_llm_for_stage(
            workspace, "generate_query", config,
            perspective.get("requirements"),
        )
        llm = selection["llm"]
        append_selection_to_config(config, selection)
    else:
        llm = registry.get(perspective.get("provider", "gpt"))

    variables = {
        "perspective": perspective.get("description", perspective["name"]),
        "topic": state["topic"],
        "constraints": state["constraints"],
        "direction": state.get("direction_context", ""),
        "guidance": perspective.get("query_guidance", _CFG.get("query_guidance", "")),
    }
    if workspace:
        from src.workspace_prompts import build_workspace_prompt
        prompt = build_workspace_prompt(workspace, "query", variables)
    else:
        prompt = get_prompt("query").format_map(variables)
    resp = await llm.ainvoke(build_messages(get_prompt("query_system"), prompt))
    text = _extract_query_lines(resp.content, state["topic"])

    return {"queries": [{"perspective": perspective["name"], "text": text}]}


# ---------------------------------------------------------------------------
# Report generation — single LLM call with RAG-enhanced context
# ---------------------------------------------------------------------------

def _format_rag_hits(hits: list[dict[str, Any]]) -> str:
    if not hits:
        return "(no prior knowledge available)"
    parts: list[str] = []
    for h in hits:
        text = h.get("text", "")[:300]
        source = h.get("metadata", {}).get("source", "")
        score = h.get("score", 0)
        line = f"- [{score:.2f}] {text}"
        if source:
            line += f" (source: {source})"
        parts.append(line)
    return "\n".join(parts)


async def write_report_node(
    state: dict[str, Any], config: RunnableConfig,
) -> dict[str, Any]:
    """Write a research report for a single perspective (Send worker).

    Uses a single LLM call with all evidence + RAG knowledge in prompt.
    Evidence is already high-quality from search → url_verify pipeline.
    """
    perspective = state["perspective"]
    workspace = config["configurable"].get("workspace")
    registry = get_registry()
    if workspace:
        from src.model_selection import append_selection_to_config, select_llm_for_stage
        selection = select_llm_for_stage(
            workspace, "write_report", config,
            perspective.get("requirements"),
        )
        llm = selection["llm"]
        append_selection_to_config(config, selection)
    else:
        llm = registry.get(perspective.get("provider", "gpt"))

    # Prefer structured evidence table; fall back to raw search results
    # if evidence hasn't been built yet (shouldn't happen in normal flow).
    evidence = state.get("evidence_table", [])
    evidence_text = format_evidence_table(evidence) if evidence else json.dumps(
        state.get("sources", [])[:10], ensure_ascii=False,
    )

    # RAG knowledge retrieval
    rag_query = f"{state['topic']} {perspective.get('focus', perspective['name'])}"
    rag_hits = await memory_query_enhanced(rag_query, top_k=3)
    rag_text = _format_rag_hits(rag_hits)

    variables = {
        "perspective_name": perspective["name"],
        "perspective_description": perspective.get("description", ""),
        "perspective_focus": perspective.get("focus", ""),
        "topic": state["topic"],
        "constraints": state["constraints"],
        "direction": state.get("direction_context", ""),
        "sources_json": evidence_text,
        "rag_knowledge": rag_text,
    }
    if workspace:
        from src.workspace_prompts import build_workspace_prompt
        prompt = build_workspace_prompt(workspace, "report_v2", variables)
    else:
        prompt = get_prompt("report_v2").format_map(variables)

    system = (
        f"You are a research specialist investigating: {perspective['name']}. "
        f"Your expertise: {perspective.get('description', '')}. "
        "Write thorough, evidence-grounded analysis with inline [E###] citations."
    )
    resp = await llm.ainvoke(build_messages(system, prompt))
    text = extract_text_from_response(resp.content)

    word_count = count_words(text)
    eid_count = len(extract_evidence_ids(text))
    is_thin = word_count < MIN_REPORT_WORDS or eid_count < MIN_REPORT_EIDS

    return {"reports": [{
        "perspective": perspective["name"],
        "text": text,
        "word_count": word_count,
        "eid_count": eid_count,
        "is_thin": is_thin,
    }]}
