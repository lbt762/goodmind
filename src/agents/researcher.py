"""Researcher graph nodes — engineering, product, trend, risk.

4 query nodes (parallel) + 4 report nodes (parallel), generated from a
declarative config table. All prompt templates loaded from project.yaml.
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.graph import PipelineState

from src.agents.providers import Providers
from src.memory import memory_query_enhanced
from src.project import get_prompt, get_role_config, get_spec_config, load_project_config
from src.roles import get_llm
from src.utils import build_messages, extract_evidence_ids, extract_text_from_response, format_evidence_table

_CFG = load_project_config()

# ---------------------------------------------------------------------------
# Researcher perspectives — single source of truth for all 4 researchers
# ---------------------------------------------------------------------------
_PERSPECTIVES = (
    # (prefix, role_config_key, spec_key, query_role, report_role)
    ("engineering", "engineering_researcher", "engineering", "engineering_query", "engineering_report"),
    ("product",     "product_researcher",     "product",     "product_query",     "product_report"),
    ("trend",       "trend_researcher",       "trend",       "trend_query",       "trend_report"),
    ("risk",        "risk_researcher",        "risk",        "risk_query",        "risk_report"),
)

# ---------------------------------------------------------------------------
# Query generation helpers
# ---------------------------------------------------------------------------
_THINKING_NOISE = re.compile(
    r"^(thinking|exploring|focusing|surveying|targeting|considering|analyzing|let me)",
    re.IGNORECASE,
)


def _extract_query_lines(resp_content: str, fallback: str) -> str:
    """Extract up to 3 query lines from LLM response, filtering thinking noise."""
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


def _fill_query(state: "PipelineState", perspective: str) -> str:
    return get_prompt("query").format_map({
        "perspective": perspective,
        "topic": state["topic"],
        "constraints": state["constraints"],
        "direction": state["direction_context"],
        "guidance": _CFG.get("query_guidance", ""),
    })


# ---------------------------------------------------------------------------
# Report generation helpers (with RAG enhancement)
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


async def _fill_report(spec_key: str, state: "PipelineState", focus: str) -> str:
    """Build report prompt with RAG-enhanced knowledge retrieval."""
    spec = get_spec_config(spec_key)
    focus_areas = "\n".join(f"{i+1}) {f}" for i, f in enumerate(spec["focus_areas"]))
    sections = "\n".join(f"- {s}" for s in spec["output_sections"])
    evidence = state.get("evidence_table", [])
    rag_query = f"{state['topic']} {focus}"
    rag_hits = await memory_query_enhanced(rag_query, top_k=3)
    rag_text = _format_rag_hits(rag_hits)
    return get_prompt("report").format_map({
        "role_intro": spec["role_intro"],
        "task": spec["task"],
        "topic": state["topic"],
        "constraints": state["constraints"],
        "direction": state["direction_context"],
        "sources_json": format_evidence_table(evidence) if evidence else json.dumps(state["sources"][:10], ensure_ascii=False),
        "focus": focus,
        "focus_areas": focus_areas,
        "output_sections": sections,
        "safety_note": spec["safety_note"],
        "rag_knowledge": rag_text,
    })


# ---------------------------------------------------------------------------
# Node factories — generate query and report nodes from the config table
# ---------------------------------------------------------------------------
def _make_query_node(role_cfg_key: str, query_role: str):
    """Generate an async query node for one research perspective."""
    cfg = get_role_config(role_cfg_key)

    async def _node(state: "PipelineState", providers: Providers) -> dict[str, Any]:
        llm = get_llm(providers, query_role)
        prompt = _fill_query(state, cfg["query_perspective"])
        resp = await llm.ainvoke(build_messages(get_prompt("query_system"), prompt))
        return {query_role: _extract_query_lines(resp.content, state["topic"])}

    _node.__name__ = f"{query_role}_node"
    _node.__qualname__ = f"{query_role}_node"
    return _node


def _make_report_node(role_cfg_key: str, spec_key: str, report_role: str):
    """Generate an async report node for one research perspective."""
    cfg = get_role_config(role_cfg_key)

    async def _node(state: "PipelineState", providers: Providers) -> dict[str, Any]:
        llm = get_llm(providers, report_role)
        chain = state.get("reasoning_chain")
        prompt_text = await _fill_report(spec_key, state, cfg["brief_focus"])
        if chain:
            chain.add_step(report_role, "query", cfg["brief_focus"], f"Generating {report_role}")
        resp = await llm.ainvoke(build_messages(cfg["system"], prompt_text))
        text = extract_text_from_response(resp.content)
        if chain:
            eids = extract_evidence_ids(text)
            chain.add_step(
                report_role, "synthesize", "LLM response",
                f"{len(text.split())} words, {len(eids)} citations",
                evidence_ids=eids,
            )
        return {report_role: text}

    _node.__name__ = f"{report_role}_node"
    _node.__qualname__ = f"{report_role}_node"
    return _node


# ---------------------------------------------------------------------------
# Generate all 8 nodes from the perspective table
# ---------------------------------------------------------------------------
def _generate_nodes() -> dict[str, Any]:
    """Build all query and report node functions from _PERSPECTIVES."""
    nodes = {}
    for _prefix, role_cfg_key, spec_key, query_role, report_role in _PERSPECTIVES:
        nodes[f"{query_role}_node"] = _make_query_node(role_cfg_key, query_role)
        nodes[f"{report_role}_node"] = _make_report_node(role_cfg_key, spec_key, report_role)
    return nodes


_NODES = _generate_nodes()

# Public API — same names as before for backward compatibility with graph.py
engineering_query_node = _NODES["engineering_query_node"]
engineering_report_node = _NODES["engineering_report_node"]
product_query_node = _NODES["product_query_node"]
product_report_node = _NODES["product_report_node"]
trend_query_node = _NODES["trend_query_node"]
trend_report_node = _NODES["trend_report_node"]
risk_query_node = _NODES["risk_query_node"]
risk_report_node = _NODES["risk_report_node"]
