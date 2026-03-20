"""Search node — parallel search across all adapters, single-pass dedup."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

from src.logger import RunLogger
from src.project import load_project_config
from src.search.adapters import SearchAdapter, build_search_adapters
from src.search.rerank import (
    merge_search_results,
    rerank,
    _safe_adapter_search,
)

_SEARCH_ADAPTERS: list[SearchAdapter] | None = None


def _get_adapters() -> list[SearchAdapter]:
    global _SEARCH_ADAPTERS
    if _SEARCH_ADAPTERS is None:
        _SEARCH_ADAPTERS = build_search_adapters()
    return _SEARCH_ADAPTERS


async def search_node(
    state: dict[str, Any], logger: RunLogger,
) -> dict[str, Any]:
    topic = state["topic"]
    cfg = load_project_config()
    templates = cfg.get("search", {}).get("enrichment_queries", [])
    base_queries = [topic]
    for tmpl in templates:
        base_queries.append(tmpl.replace("{topic}", topic))
    # Each query node may return multiple lines (up to 3 sub-queries)
    for key in ("engineering_query", "product_query", "trend_query", "risk_query"):
        raw = state.get(key) or ""
        for line in raw.splitlines():
            if line.strip():
                base_queries.append(line.strip())
    query_list = list(dict.fromkeys(
        " ".join(q.split()) for q in base_queries if q.strip()
    ))
    logger.log_event("search_query_plan", "ok",
                     queries=query_list, count=len(query_list))

    adapters = _get_adapters()

    # Phase 1: Fire ALL (query × adapter) combinations in parallel
    async with httpx.AsyncClient(
        timeout=30,
        headers={"User-Agent": "ResearchPlanner/2.0 (+langgraph)"},
    ) as client:
        tasks = []
        task_meta: list[tuple[str, str]] = []  # (query, adapter_name)
        for query in query_list:
            for adapter in adapters:
                tasks.append(_safe_adapter_search(adapter, query, 8, client))
                task_meta.append((query, adapter.name))

        logger.log_event("search_dispatch", "ok",
                         total_tasks=len(tasks),
                         queries=len(query_list),
                         adapters=len(adapters))

        raw_outputs = await asyncio.gather(*tasks, return_exceptions=True)

    # Phase 2: Group results by query, merge with RRF, then global dedup
    query_runs: dict[str, list[dict[str, Any]]] = {}
    diagnostics: list[dict[str, Any]] = []
    for i, output in enumerate(raw_outputs):
        query, adapter_name = task_meta[i]
        if isinstance(output, Exception):
            logger.log_event("search_query", "error",
                             query=query[:80], adapter=adapter_name,
                             error=f"{type(output).__name__}: {output}")
            output = {"adapter": adapter_name, "results": [], "error": str(output)}
        query_runs.setdefault(query, []).append(output)

    all_merged: list[dict[str, Any]] = []
    for query in query_list:
        runs = query_runs.get(query, [])
        merged = merge_search_results(runs, query_origin=query)
        ranked = rerank(query, merged)
        all_merged.extend(ranked[:8])
        diagnostics.append({
            "query": query,
            "adapters": [
                {"adapter": r["adapter"], "error": r.get("error"),
                 "result_count": len(r.get("results", []))}
                for r in runs
            ],
            "merged_count": len(merged),
            "returned_count": min(8, len(ranked)),
        })

    logger.save_json("search_diagnostics.json", diagnostics)

    # Phase 3: Global URL dedup
    seen: dict[str, dict[str, Any]] = {}
    for s in all_merged:
        url = s.get("url", "")
        if url and url not in seen:
            seen[url] = s
    sources = list(seen.values())

    # Build evidence table with stable IDs
    evidence_table: list[dict[str, Any]] = []
    for idx, s in enumerate(sources):
        evidence_table.append({
            "eid": f"E{idx + 1:03d}",
            "title": s.get("title", ""),
            "url": s.get("url", ""),
            "snippet": s.get("snippet", ""),
            "query_origin": s.get("query_origin", ""),
        })

    logger.log_event(
        "search_aggregate", "ok",
        query_count=len(query_list),
        flat_count=len(all_merged), unique_count=len(sources),
        evidence_count=len(evidence_table),
    )
    if len(sources) < 3:
        msg = (
            "Search returned fewer than 3 unique sources. "
            "Check adapter keys in .env and fallback_sources in project.yaml."
        )
        logger.log_event("search_aggregate", "error", error=msg)
        raise RuntimeError(msg)

    return {
        "sources": sources,
        "search_diagnostics": diagnostics,
        "evidence_table": evidence_table,
    }
