"""Search node — parallel search across all adapters, single-pass dedup."""

from __future__ import annotations

import asyncio
from typing import Any

import re
import unicodedata

from langchain_core.runnables import RunnableConfig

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


def _normalize_title(title: str) -> str:
    """Normalize a title for fuzzy comparison."""
    t = unicodedata.normalize("NFKC", title).lower()
    t = re.sub(r"[^a-z0-9\u4e00-\u9fff]", "", t)
    return t


def _dedup_by_title(sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove sources whose titles are near-identical, keeping the first seen."""
    seen_titles: dict[str, int] = {}
    result: list[dict[str, Any]] = []
    for s in sources:
        norm = _normalize_title(s.get("title", ""))
        if not norm or len(norm) < 8:
            result.append(s)
            continue
        # Use first 60 chars as key to catch partial title matches
        key = norm[:60]
        if key not in seen_titles:
            seen_titles[key] = len(result)
            result.append(s)
        else:
            # Keep the one with longer snippet
            idx = seen_titles[key]
            old_snippet = result[idx].get("snippet", "")
            new_snippet = s.get("snippet", "")
            if len(new_snippet) > len(old_snippet):
                result[idx] = s
    return result


def _get_adapters() -> list[SearchAdapter]:
    global _SEARCH_ADAPTERS
    if _SEARCH_ADAPTERS is None:
        _SEARCH_ADAPTERS = build_search_adapters()
    return _SEARCH_ADAPTERS


async def search_node(
    state: dict[str, Any], config: RunnableConfig,
) -> dict[str, Any]:
    logger: RunLogger = config["configurable"]["logger"]
    topic = state["topic"]
    cfg = load_project_config()
    search_cfg = cfg.get("search", {})
    workspace = config["configurable"].get("workspace")
    if workspace:
        workspace_search = (
            workspace.get("configuration", {})
            .get("active", {})
            .get("search", {})
        )
        if isinstance(workspace_search, dict):
            merged_search = dict(search_cfg)
            for key, value in workspace_search.items():
                if isinstance(value, list) and isinstance(merged_search.get(key), list):
                    merged_search[key] = merged_search[key] + value
                elif value:
                    merged_search[key] = value
            search_cfg = merged_search
    templates = search_cfg.get("enrichment_queries", [])
    base_queries = [topic]
    for tmpl in templates:
        base_queries.append(tmpl.replace("{topic}", topic))
    # v2: read from queries list (each entry has "text" with up to 3 sub-queries)
    for q in state.get("queries", []):
        raw = q.get("text", "") if isinstance(q, dict) else str(q)
        for line in raw.splitlines():
            if line.strip():
                base_queries.append(line.strip())
    query_list = list(dict.fromkeys(
        " ".join(q.split()) for q in base_queries if q.strip()
    ))
    logger.log_event("search_query_plan", "ok",
                     queries=query_list, count=len(query_list))

    adapters = _get_adapters()

    # Phase 1: Cartesian product of (queries × adapters), all fired concurrently.
    # Each adapter returns top-8 results per query.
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

    # Phase 2: Per-query RRF fusion across adapters, then take top 8 per query.
    # RRF (Reciprocal Rank Fusion) merges ranked lists from different engines.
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

    # Phase 3b: Title-based dedup — same paper from different mirrors
    sources = _dedup_by_title(sources)

    # Build evidence table with sequential IDs (E001, E002, ...).
    # These EIDs are the canonical citation keys used throughout the pipeline.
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
        fallback = search_cfg.get("fallback_sources", [])
        if fallback:
            logger.log_event("search_fallback", "warning",
                           message=f"Using {len(fallback)} fallback sources")
            for idx, fb in enumerate(fallback[:10]):
                evidence_table.append({
                    "eid": f"E{idx + 1:03d}",
                    "title": fb.get("title", ""),
                    "url": fb.get("url", ""),
                    "snippet": fb.get("snippet", ""),
                    "query_origin": "fallback",
                })
            sources = fallback[:10]
        else:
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
