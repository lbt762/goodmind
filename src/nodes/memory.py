"""Memory node — vector upsert, query, and evidence merge with provenance."""

from __future__ import annotations

import asyncio
import math
import os
from typing import Any

from langchain_core.runnables import RunnableConfig

import httpx

from src.logger import RunLogger
from src.ports.memory import MemoryPort
from src.utils import await_with_hard_timeout, parse_evidence_items, stable_hash


def _memory_stage_timeout_seconds() -> float:
    raw = os.getenv("MEMORY_STAGE_TIMEOUT_SECONDS", "45")
    try:
        value = max(0.05, float(raw))
    except (TypeError, ValueError):
        value = 45.0
    if not math.isfinite(value):
        value = 45.0
    if os.getenv("MULTAGENT_ALLOW_LONG_TIMEOUTS", "").strip().lower() not in {
        "1", "true", "yes", "on",
    }:
        try:
            cap = max(0.05, float(os.getenv("MULTAGENT_MAX_MEMORY_STAGE_TIMEOUT_SECONDS", "90")))
        except (TypeError, ValueError):
            cap = 90.0
        if not math.isfinite(cap):
            cap = 90.0
        value = min(value, cap)
    return value


async def memory_node(
    state: dict[str, Any], config: RunnableConfig,
) -> dict[str, Any]:
    if os.getenv("SKIP_MEMORY") == "1":
        return {"memory_hits": []}

    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    configurable = configurable if isinstance(configurable, dict) else {}
    logger: RunLogger | Any = configurable.get("logger")
    memory: MemoryPort | None = configurable.get("memory")
    if logger is None or memory is None:
        return {"memory_hits": []}
    items: list[dict[str, Any]] = []
    raw_sources = state.get("sources", []) if isinstance(state, dict) else []
    raw_sources = raw_sources if isinstance(raw_sources, (list, tuple)) else []
    for s in raw_sources[:20]:
        if not isinstance(s, dict):
            continue
        url = str(s.get("url") or "").strip()
        if not url:
            continue
        title = str(s.get("title") or "Untitled source")
        snippet = str(s.get("snippet") or "")
        items.append({
            "id": f"src-{stable_hash(url)}",
            "text": f"{title}\n{snippet}",
            "metadata": {"url": url, "kind": "source", "scope": "cross_run"},
        })
    raw_reports = state.get("reports", []) if isinstance(state, dict) else []
    raw_reports = raw_reports if isinstance(raw_reports, (list, tuple)) else []
    for i, r in enumerate(raw_reports):
        if isinstance(r, dict) and r.get("text"):
            name = r.get("perspective", f"report_{i}")
            items.append({
                "id": f"report-{stable_hash(name)}",
                "text": r["text"],
                "metadata": {"kind": "report", "perspective": name, "scope": "run_local"},
            })

    from src.rag_enhance import summarize_rag_items
    try:
        items = await await_with_hard_timeout(
            summarize_rag_items(items),
            _memory_stage_timeout_seconds(),
            operation="memory RAG summarization",
            cancel_grace_seconds=0.05,
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.log_event(
            "memory_enrichment",
            "warning",
            message="RAG summarization failed; using original memory items",
            error=f"{type(exc).__name__}: {exc}"[:500],
        )

    # Upsert and query memory
    try:
        await await_with_hard_timeout(
            memory.upsert(items),
            _memory_stage_timeout_seconds(),
            operation="memory upsert",
            cancel_grace_seconds=0.05,
        )
        logger.log_event("memory_upsert", "ok", item_count=len(items))
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        # Memory is an optional enrichment layer; search/report state remains
        # valid when the local vector store is unavailable or locked.
        logger.log_event(
            "memory_upsert",
            "warning",
            message="memory upsert failed; continuing without persistent memory",
            error=f"{type(exc).__name__}: {exc}"[:500],
        )

    signals = state.get("routing_signals") if isinstance(state, dict) else {}
    signals = signals if isinstance(signals, dict) else {}
    try:
        rag_top_k = max(1, min(50, int(signals.get("rag_top_k", 5) or 5)))
    except (TypeError, ValueError, OverflowError):
        rag_top_k = 5
    try:
        hits = await await_with_hard_timeout(
            memory.query_enhanced(
                f"{state.get('topic', '')} {state.get('constraints', '')}",
                rag_top_k,
            ),
            _memory_stage_timeout_seconds(),
            operation="enhanced memory query",
            cancel_grace_seconds=0.05,
        )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.log_event(
            "memory_query",
            "warning",
            message="enhanced memory query failed; using empty memory hits",
            error=f"{type(exc).__name__}: {exc}"[:500],
        )
        hits = []
    if not isinstance(hits, (list, tuple)):
        hits = []
    hits = [item for item in hits if isinstance(item, dict)]
    try:
        logger.save_json("memory_hits.json", hits)
    except Exception:
        pass
    try:
        logger.log_event("memory_query", "ok", hit_count=len(hits))
    except Exception:
        pass

    # Reports may contain EVIDENCE_ITEM: lines with NEW evidence discovered
    # during report writing (e.g. from web_search models). Parse these and
    # merge into the evidence table, deduplicating by URL.
    raw_evidence = state.get("evidence_table", []) if isinstance(state, dict) else []
    evidence_table = (
        [item for item in raw_evidence if isinstance(item, dict)]
        if isinstance(raw_evidence, (list, tuple))
        else []
    )
    existing_urls = {
        item.get("url", "")
        for item in evidence_table
        if isinstance(item, dict) and item.get("url")
    }
    search_count = len(evidence_table)
    next_eid = search_count + 1
    report_added = 0
    new_items: list[dict[str, Any]] = []
    report_texts: dict[str, str] = {}
    for r in raw_reports:
        if isinstance(r, dict) and r.get("text"):
            report_texts[r.get("perspective", "report")] = r["text"]
    for key, report_text in report_texts.items():
        parsed = parse_evidence_items(report_text)
        for item in parsed:
            url = item.get("url", "")
            if url and url in existing_urls:
                continue  # skip duplicate URLs
            item["eid"] = f"E{next_eid:03d}"
            item["query_origin"] = key
            evidence_table.append(item)
            new_items.append(item)
            if url:
                existing_urls.add(url)
            next_eid += 1
            report_added += 1

    # Verify URLs and classify source tiers for report-discovered evidence
    if new_items:
        from src.agents.url_verify import _classify_source
        from src.security import is_safe_url

        # Classify source tiers (CPU-bound, no network)
        for item in new_items:
            item["source_tier"] = _classify_source(item.get("url", ""))

        # Parallel URL verification (network-bound)
        async def _verify_url(item: dict[str, Any], client: httpx.AsyncClient) -> None:
            url = item.get("url", "")
            if not url:
                item["url_verified"] = False
                return
            # SSRF protection
            if not is_safe_url(url):
                item["url_verified"] = False
                item["http_status"] = 0
                item["error"] = "URL blocked by SSRF protection"
                return
            try:
                resp = await client.head(url, follow_redirects=True)
                item["url_verified"] = 200 <= resp.status_code < 400
                item["http_status"] = resp.status_code
            except Exception as e:
                logger.log_event(
                    "memory_url_verify",
                    "warning",
                    url=str(url)[:200],
                    error=f"{type(e).__name__}: {e}"[:300],
                )
                item["url_verified"] = False
                item["http_status"] = 0

        try:
            async with httpx.AsyncClient(
                timeout=8,
                headers={"User-Agent": "ResearchPlanner/2.0 (+verify)"},
            ) as vc:
                await await_with_hard_timeout(
                    asyncio.gather(*[_verify_url(item, vc) for item in new_items]),
                    _memory_stage_timeout_seconds(),
                    operation="memory evidence URL verification",
                    cancel_grace_seconds=0.05,
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.log_event(
                "evidence_filter",
                "warning",
                message="report-evidence URL verification failed; dropping new items",
                error=f"{type(exc).__name__}: {exc}"[:500],
            )
            for item in new_items:
                item["url_verified"] = False

        # Remove unverified items from evidence_table
        verified_count = sum(1 for item in new_items if item.get("url_verified", False))
        if verified_count < len(new_items):
            logger.log_event("evidence_filter", "warning",
                           total=len(new_items), verified=verified_count,
                           filtered=len(new_items) - verified_count)
            evidence_table = [item for item in evidence_table
                            if item not in new_items or item.get("url_verified", False)]
            report_added = verified_count

    logger.log_event("evidence_merge", "ok",
                      search_evidence=search_count,
                      report_evidence=report_added,
                      total_evidence=len(evidence_table))
    logger.save_json("evidence_table.json", evidence_table)

    return {"memory_hits": hits, "evidence_table": evidence_table}
