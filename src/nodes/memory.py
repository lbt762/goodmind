"""Memory node — vector upsert, query, and evidence merge with provenance."""

from __future__ import annotations

import asyncio
from typing import Any

from langchain_core.runnables import RunnableConfig

import httpx

from src.logger import RunLogger
from src.ports.memory import MemoryPort
from src.utils import parse_evidence_items, stable_hash


async def memory_node(
    state: dict[str, Any], config: RunnableConfig,
) -> dict[str, Any]:
    import os
    if os.getenv("SKIP_MEMORY") == "1":
        return {"memory_hits": []}

    logger: RunLogger = config["configurable"]["logger"]
    memory: MemoryPort = config["configurable"]["memory"]
    items: list[dict[str, Any]] = []
    for s in state["sources"][:20]:
        items.append({
            "id": f"src-{stable_hash(s['url'])}",
            "text": f"{s['title']}\n{s['snippet']}",
            "metadata": {"url": s["url"], "kind": "source", "scope": "cross_run"},
        })
    for i, r in enumerate(state.get("reports", [])):
        if isinstance(r, dict) and r.get("text"):
            name = r.get("perspective", f"report_{i}")
            items.append({
                "id": f"report-{stable_hash(name)}",
                "text": r["text"],
                "metadata": {"kind": "report", "perspective": name, "scope": "run_local"},
            })

    from src.rag_enhance import summarize_rag_items
    items = await summarize_rag_items(items)

    # Upsert and query memory
    await memory.upsert(items)
    logger.log_event("memory_upsert", "ok", item_count=len(items))

    signals = state.get("routing_signals") or {}
    rag_top_k = signals.get("rag_top_k", 5)
    hits = await memory.query_enhanced(
        f"{state['topic']} {state['constraints']}",
        rag_top_k
    )
    logger.save_json("memory_hits.json", hits)
    logger.log_event("memory_query", "ok", hit_count=len(hits))

    # Reports may contain EVIDENCE_ITEM: lines with NEW evidence discovered
    # during report writing (e.g. from web_search models). Parse these and
    # merge into the evidence table, deduplicating by URL.
    evidence_table = list(state.get("evidence_table", []))
    existing_urls = {item.get("url", "") for item in evidence_table if item.get("url")}
    search_count = len(evidence_table)
    next_eid = search_count + 1
    report_added = 0
    new_items: list[dict[str, Any]] = []
    report_texts: dict[str, str] = {}
    for r in state.get("reports", []):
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
                logger.debug(f"URL verification failed for {url}: {type(e).__name__}: {e}")
                item["url_verified"] = False
                item["http_status"] = 0

        async with httpx.AsyncClient(
            timeout=8,
            headers={"User-Agent": "ResearchPlanner/2.0 (+verify)"},
        ) as vc:
            await asyncio.gather(*[_verify_url(item, vc) for item in new_items])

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
