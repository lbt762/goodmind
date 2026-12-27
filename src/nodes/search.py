"""Search node — parallel search across all adapters, single-pass dedup."""

from __future__ import annotations

import asyncio
import math
import os
from typing import Any

import re
import unicodedata

from langchain_core.runnables import RunnableConfig

import httpx

from src.constants import SEARCH_ADAPTER_TIMEOUT_SECONDS, SEARCH_MAX_CONCURRENT
from src.logger import RunLogger
from src.project import load_project_config
from src.search.adapters import SearchAdapter, build_search_adapters
from src.search.rerank import (
    merge_search_results,
    rerank,
    _safe_adapter_search,
)
from src.utils import await_with_hard_timeout, sanitize_search_query, stable_hash

_SEARCH_ADAPTERS: list[SearchAdapter] | None = None


def _scope_term_present(text: str, terms: Any) -> bool:
    """Return whether *text* contains any configured scope context term.

    Scope terms are intentionally a lightweight query guard, not a relevance
    classifier.  Longer terms use substring matching so Chinese and compound
    English phrases work; very short terms (for example ``OJ``) use word
    boundaries to avoid accidental matches inside unrelated words.
    """
    value = unicodedata.normalize("NFKC", str(text or "")).lower()
    if not value:
        return False
    if not isinstance(terms, (list, tuple, set)):
        return False
    for raw_term in terms:
        term = unicodedata.normalize("NFKC", str(raw_term or "")).strip().lower()
        if not term:
            continue
        if len(term) <= 3 and re.fullmatch(r"[a-z0-9]+", term):
            if re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", value):
                return True
        elif term in value:
            return True
    return False


def _scope_query(raw_query: Any, scope_policy: Any) -> tuple[str, str]:
    """Keep generated searches inside a configured primary domain.

    Queries that already carry a domain context are unchanged.  Generic
    queries are augmented with the configured context; explicitly excluded
    benchmark queries are dropped unless they already mention that context.
    Returning a reason makes the decision auditable in search diagnostics.
    """
    query = str(raw_query or "").strip()
    if not query or not isinstance(scope_policy, dict):
        return query, ""
    if not bool(scope_policy.get("enforce_query_scope")):
        return query, ""
    context_terms = scope_policy.get("required_context_terms", [])
    if _scope_term_present(query, context_terms):
        return query, ""
    excluded_terms = scope_policy.get("excluded_query_terms", [])
    if _scope_term_present(query, excluded_terms):
        return "", "excluded_without_domain_context"
    context = str(scope_policy.get("query_context") or "").strip()
    if context:
        return f"{context} {query}".strip(), "domain_context_added"
    return query, ""


def _normalize_title(title: str) -> str:
    """Normalize a title for fuzzy comparison."""
    t = unicodedata.normalize("NFKC", str(title or "")).lower()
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
            old_snippet = str(result[idx].get("snippet", "") or "")
            new_snippet = str(s.get("snippet", "") or "")
            if len(new_snippet) > len(old_snippet):
                result[idx] = s
    return result


def _evidence_identity(item: dict[str, Any]) -> str:
    memory_id = str(item.get("memory_id") or "").strip()
    if memory_id:
        return f"memory:{memory_id}"
    url = str(item.get("url") or "").strip().rstrip("/").lower()
    if url:
        return f"url:{url}"
    title = _normalize_title(str(item.get("title") or ""))
    return f"title:{title}" if title else ""


def _evidence_number(eid: Any) -> int:
    match = re.fullmatch(r"E(\d+)", str(eid or "").strip(), flags=re.IGNORECASE)
    return int(match.group(1)) if match else 0


def _merge_evidence_table(
    existing: list[dict[str, Any]],
    discovered: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge search results without changing citation IDs from earlier rounds."""
    merged = [dict(item) for item in existing if isinstance(item, dict)]
    by_identity = {
        identity: index
        for index, item in enumerate(merged)
        if (identity := _evidence_identity(item))
    }
    next_number = max((_evidence_number(item.get("eid")) for item in merged), default=0) + 1
    for raw in discovered:
        if not isinstance(raw, dict):
            continue
        item = dict(raw)
        identity = _evidence_identity(item)
        if identity and identity in by_identity:
            current = merged[by_identity[identity]]
            for key in ("title", "url", "snippet", "query_origin"):
                if not current.get(key) and item.get(key):
                    current[key] = item[key]
            continue
        item["eid"] = f"E{next_number:03d}"
        next_number += 1
        merged.append(item)
        if identity:
            by_identity[identity] = len(merged) - 1
    return merged


async def _query_local_primary_evidence(
    config: RunnableConfig,
    topic: str,
    *,
    top_k: int = 8,
    raise_on_error: bool = False,
) -> list[dict[str, Any]]:
    """Promote user-imported documents into the numbered evidence pool."""
    configurable = config.get("configurable", {})
    memory = configurable.get("memory")
    logger = configurable.get("logger")
    if memory is None:
        return []

    try:
        query_user_imports = getattr(memory, "query_user_imports", None)
        if callable(query_user_imports):
            hits = await await_with_hard_timeout(
                query_user_imports(topic, top_k),
                _local_memory_timeout_seconds(),
                operation="local primary memory query",
                cancel_grace_seconds=0.05,
            )
        else:
            hits = await await_with_hard_timeout(
                memory.query(topic, max(top_k * 3, 24)),
                _local_memory_timeout_seconds(),
                operation="local memory query",
                cancel_grace_seconds=0.05,
            )
    except Exception as exc:
        if raise_on_error:
            raise
        if logger and hasattr(logger, "log_event"):
            logger.log_event(
                "local_evidence_query",
                "warning",
                error=f"{type(exc).__name__}: {exc}"[:500],
            )
        return []

    evidence: list[dict[str, Any]] = []
    for hit in hits if isinstance(hits, list) else []:
        if not isinstance(hit, dict):
            continue
        metadata = hit.get("metadata") or {}
        if not isinstance(metadata, dict) or metadata.get("kind") != "user_import":
            continue
        text = str(hit.get("text") or "").strip()
        memory_id = str(hit.get("id") or "").strip()
        if not text or not memory_id:
            continue
        source = str(metadata.get("source") or "Local source").strip()
        chunk_index = metadata.get("chunk_index")
        chunk_label = (
            f" (chunk {int(chunk_index) + 1})"
            if isinstance(chunk_index, int)
            else ""
        )
        evidence.append({
            "title": f"{source}{chunk_label}",
            "url": f"urn:goodmind:local:{stable_hash(memory_id)}",
            "snippet": " ".join(text.split())[:500],
            "extracted_text": text[:8000],
            "query_origin": topic,
            "source_tier": "primary_local",
            "url_verified": True,
            "title_match": True,
            "citable": True,
            "local_source": True,
            "memory_kind": "user_import",
            "memory_id": memory_id,
        })
        if len(evidence) >= top_k:
            break

    if evidence and logger and hasattr(logger, "log_event"):
        logger.log_event(
            "local_evidence_query",
            "ok",
            count=len(evidence),
            sources=sorted({item["title"].split(" (chunk", 1)[0] for item in evidence}),
        )
    return evidence


def _get_adapters() -> list[SearchAdapter]:
    global _SEARCH_ADAPTERS
    if _SEARCH_ADAPTERS is None:
        _SEARCH_ADAPTERS = build_search_adapters()
    return _SEARCH_ADAPTERS


def _local_memory_timeout_seconds() -> float:
    """Bound optional Chroma lookups used before remote search dispatch."""
    raw = os.getenv("LOCAL_MEMORY_TIMEOUT_SECONDS", "15")
    try:
        value = max(0.05, float(raw))
    except (TypeError, ValueError):
        value = 15.0
    if not math.isfinite(value):
        value = 15.0
    if os.getenv("MULTAGENT_ALLOW_LONG_TIMEOUTS", "").strip().lower() not in {
        "1", "true", "yes", "on",
    }:
        try:
            cap = max(0.05, float(os.getenv("MULTAGENT_MAX_LOCAL_MEMORY_TIMEOUT_SECONDS", "30")))
        except (TypeError, ValueError):
            cap = 30.0
        if not math.isfinite(cap):
            cap = 30.0
        value = min(value, cap)
    return value


async def search_node(
    state: dict[str, Any], config: RunnableConfig,
) -> dict[str, Any]:
    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    configurable = configurable if isinstance(configurable, dict) else {}
    logger: RunLogger = configurable.get("logger")
    if logger is None:
        logger = RunLogger()
    topic = str(state.get("topic") or "Research topic").strip()
    cfg = load_project_config()
    search_cfg = cfg.get("search", {})
    search_cfg = search_cfg if isinstance(search_cfg, dict) else {}
    scope_policy = cfg.get("scope_policy", {})
    scope_policy = scope_policy if isinstance(scope_policy, dict) else {}
    workspace = configurable.get("workspace")
    if workspace:
        workspace_configuration = workspace.get("configuration", {})
        workspace_configuration = (
            workspace_configuration if isinstance(workspace_configuration, dict) else {}
        )
        workspace_active = workspace_configuration.get("active", {})
        workspace_active = workspace_active if isinstance(workspace_active, dict) else {}
        workspace_scope = workspace_active.get("scope_policy", {})
        if isinstance(workspace_scope, dict) and workspace_scope:
            scope_policy = dict(scope_policy)
            scope_policy.update(workspace_scope)
        workspace_search = workspace_active.get("search", {})
        if isinstance(workspace_search, dict):
            merged_search = dict(search_cfg)
            for key, value in workspace_search.items():
                if isinstance(value, list) and isinstance(merged_search.get(key), list):
                    merged_search[key] = merged_search[key] + value
                elif value:
                    merged_search[key] = value
            search_cfg = merged_search
    templates = search_cfg.get("enrichment_queries", [])
    if not isinstance(templates, (list, tuple)):
        templates = []
    base_queries = [topic]
    for tmpl in templates:
        if isinstance(tmpl, str):
            base_queries.append(tmpl.replace("{topic}", topic))
    # v2: read from queries list (each entry has "text" with up to 3 sub-queries)
    for q in state.get("queries", []):
        raw = q.get("text", "") if isinstance(q, dict) else str(q)
        for line in raw.splitlines():
            if line.strip():
                base_queries.append(line.strip())
    query_list: list[str] = []
    rejected_queries: list[str] = []
    scope_rejected_queries: list[str] = []
    scope_augmented_queries: list[dict[str, str]] = []
    for raw_query in base_queries:
        scoped_query, scope_reason = _scope_query(raw_query, scope_policy)
        if not scoped_query and scope_reason:
            scope_rejected_queries.append(str(raw_query).strip()[:160])
            continue
        if scope_reason:
            scope_augmented_queries.append({
                "original": str(raw_query).strip()[:160],
                "scoped": scoped_query[:200],
                "reason": scope_reason,
            })
        query = sanitize_search_query(scoped_query)
        if not query:
            if str(raw_query or "").strip():
                rejected_queries.append(str(raw_query).strip()[:160])
            continue
        if query not in query_list:
            query_list.append(query)
    if rejected_queries:
        logger.log_event(
            "search_query_filter",
            "warning",
            dropped=len(rejected_queries),
            samples=rejected_queries[:20],
        )
    if scope_rejected_queries or scope_augmented_queries:
        logger.log_event(
            "search_scope_filter",
            "warning" if scope_rejected_queries else "ok",
            rejected=len(scope_rejected_queries),
            augmented=len(scope_augmented_queries),
            rejected_samples=scope_rejected_queries[:20],
            augmented_samples=scope_augmented_queries[:20],
        )
    if not query_list:
        # Keep the graph alive long enough for the controller's bounded search
        # budget to select a deterministic failure reason.  Raising here used
        # to abort the entire run before a resumable terminal snapshot could be
        # committed.
        message = "No admissible search queries remained after query filtering."
        logger.log_event("search_query_plan", "warning", error=message)
        return {
            "sources": [],
            "evidence_table": [],
            "search_diagnostics": [{"error": message, "queries": []}],
        }
    logger.log_event("search_query_plan", "ok",
                     queries=query_list, count=len(query_list))

    try:
        adapters = _get_adapters()
    except Exception as exc:
        adapters = []
        logger.log_event(
            "search_adapters",
            "warning",
            message="failed to initialize search adapters; trying configured fallback sources",
            error=f"{type(exc).__name__}: {exc}"[:500],
        )
    try:
        max_concurrency = max(
            1,
            int(search_cfg.get("max_concurrency", SEARCH_MAX_CONCURRENT)),
        )
    except (TypeError, ValueError):
        max_concurrency = SEARCH_MAX_CONCURRENT
    if os.getenv("MULTAGENT_ALLOW_LONG_TIMEOUTS", "").strip().lower() not in {
        "1", "true", "yes", "on",
    }:
        try:
            max_concurrency = min(
                max_concurrency,
                max(1, int(os.getenv("MULTAGENT_MAX_SEARCH_CONCURRENCY", "32"))),
            )
        except (TypeError, ValueError):
            max_concurrency = min(max_concurrency, 32)
    try:
        adapter_timeout = max(
            0.01,
            float(
                search_cfg.get(
                    "adapter_timeout_seconds",
                    SEARCH_ADAPTER_TIMEOUT_SECONDS,
                )
            ),
        )
    except (TypeError, ValueError):
        adapter_timeout = SEARCH_ADAPTER_TIMEOUT_SECONDS
    if not math.isfinite(adapter_timeout):
        adapter_timeout = SEARCH_ADAPTER_TIMEOUT_SECONDS
    if os.getenv("MULTAGENT_ALLOW_LONG_TIMEOUTS", "").strip().lower() not in {
        "1", "true", "yes", "on",
    }:
        try:
            adapter_timeout = min(
                adapter_timeout,
                max(0.05, float(os.getenv("MULTAGENT_MAX_SEARCH_ADAPTER_TIMEOUT_SECONDS", "60"))),
            )
        except (TypeError, ValueError):
            adapter_timeout = min(adapter_timeout, 60.0)
    semaphore = asyncio.Semaphore(max_concurrency)

    # Phase 1: Cartesian product of (queries × adapters), all fired concurrently.
    # Each adapter returns top-8 results per query.
    tasks = []
    task_meta: list[tuple[str, str]] = []  # (query, adapter_name)
    try:
        async with httpx.AsyncClient(
            timeout=30,
            headers={"User-Agent": "ResearchPlanner/2.0 (+langgraph)"},
        ) as client:
            for query in query_list:
                for adapter in adapters:
                    tasks.append(
                        _safe_adapter_search(
                            adapter,
                            query,
                            8,
                            client,
                            semaphore=semaphore,
                            timeout_seconds=adapter_timeout,
                        )
                    )
                    task_meta.append((query, adapter.name))

            logger.log_event("search_dispatch", "ok",
                             total_tasks=len(tasks),
                             queries=len(query_list),
                             adapters=len(adapters),
                             max_concurrency=max_concurrency,
                             adapter_timeout_seconds=adapter_timeout)

            raw_outputs = await asyncio.gather(*tasks, return_exceptions=True)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        # Transport/client setup failures are equivalent to an adapter outage;
        # continue to deterministic/fallback sources below.
        raw_outputs = [{
            "adapter": adapter_name,
            "results": [],
            "error": f"{type(exc).__name__}: {exc}",
        } for _query, adapter_name in task_meta]
        logger.log_event(
            "search_dispatch",
            "warning",
            message="search client failed; using fallback sources if configured",
            error=f"{type(exc).__name__}: {exc}"[:500],
        )

    # Phase 2: Per-query RRF fusion across adapters, then take top 8 per query.
    # RRF (Reciprocal Rank Fusion) merges ranked lists from different engines.
    query_runs: dict[str, list[dict[str, Any]]] = {}
    diagnostics: list[dict[str, Any]] = []
    for i, output in enumerate(raw_outputs):
        query, adapter_name = task_meta[i]
        if isinstance(output, asyncio.CancelledError):
            raise output
        if isinstance(output, BaseException):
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
                {
                    "adapter": str(r.get("adapter", "")) if isinstance(r, dict) else "",
                    "error": r.get("error") if isinstance(r, dict) else "invalid adapter result",
                    "result_count": (
                        len(r.get("results", []))
                        if isinstance(r, dict) and isinstance(r.get("results", []), (list, tuple))
                        else 0
                    ),
                }
                for r in runs
            ],
            "merged_count": len(merged),
            "returned_count": min(8, len(ranked)),
        })

    logger.save_json("search_diagnostics.json", diagnostics)

    # Phase 3: Global URL dedup
    seen: dict[str, dict[str, Any]] = {}
    for s in all_merged:
        if not isinstance(s, dict):
            continue
        url = s.get("url", "")
        url = str(url or "").strip()
        if url and url not in seen:
            normalized = dict(s)
            normalized["url"] = url
            normalized["title"] = str(normalized.get("title") or "")
            normalized["snippet"] = str(normalized.get("snippet") or "")
            seen[url] = normalized
    discovered_sources = list(seen.values())

    # Phase 3b: Title-based dedup — same paper from different mirrors
    discovered_sources = _dedup_by_title(discovered_sources)
    discovered_evidence: list[dict[str, Any]] = []
    for s in discovered_sources:
        discovered_evidence.append({
            "title": s.get("title", ""),
            "url": s.get("url", ""),
            "snippet": s.get("snippet", ""),
            "query_origin": s.get("query_origin", ""),
        })

    local_evidence = await _query_local_primary_evidence(config, topic)
    discovered_evidence.extend(local_evidence)

    existing_evidence = [
        item for item in state.get("evidence_table", []) or []
        if isinstance(item, dict)
    ]
    evidence_table = _merge_evidence_table(existing_evidence, discovered_evidence)
    sources = [dict(item) for item in evidence_table]

    logger.log_event(
        "search_aggregate", "ok",
        query_count=len(query_list),
        flat_count=len(all_merged), unique_count=len(discovered_sources),
        evidence_count=len(evidence_table),
    )
    if len(evidence_table) < 3:
        fallback = search_cfg.get("fallback_sources", [])
        if isinstance(fallback, (list, tuple)) and fallback:
            logger.log_event("search_fallback", "warning",
                           message=f"Using {len(fallback)} fallback sources")
            fallback_items = []
            for fb in fallback[:10]:
                item = fb if isinstance(fb, dict) else {"title": str(fb), "url": str(fb)}
                fallback_items.append({
                    "title": item.get("title", ""),
                    "url": item.get("url", ""),
                    "snippet": item.get("snippet", ""),
                    "query_origin": "fallback",
                })
            evidence_table = _merge_evidence_table(evidence_table, fallback_items)
            sources = [dict(item) for item in evidence_table]
        else:
            msg = (
                "Search returned fewer than 3 unique sources. "
                "Check adapter keys in .env and fallback_sources in project.yaml."
            )
            logger.log_event("search_aggregate", "warning", error=msg)
            diagnostics.append({
                "error": msg,
                "fallback_sources": 0,
                "evidence_count": len(evidence_table),
            })

    return {
        "sources": sources,
        "search_diagnostics": diagnostics,
        "evidence_table": evidence_table,
    }
