"""Memory node — vector upsert, query, and evidence merge with provenance."""

from __future__ import annotations

from typing import Any

import httpx

from src.logger import RunLogger
from src.memory import memory_query_enhanced, memory_upsert
from src.utils import parse_evidence_items, stable_hash


async def memory_node(
    state: dict[str, Any], logger: RunLogger,
) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    for s in state["sources"][:20]:
        items.append({
            "id": f"src-{stable_hash(s['url'])}",
            "text": f"{s['title']}\n{s['snippet']}",
            "metadata": {"url": s["url"], "kind": "source", "scope": "cross_run"},
        })
    for key, kind in [
        ("engineering_report", "report"),
        ("product_report", "report"),
        ("trend_report", "report"),
        ("risk_report", "report"),
    ]:
        val = state.get(key, "")
        if val:
            items.append({"id": key, "text": val, "metadata": {"kind": kind, "scope": "run_local"}})

    from src.rag_enhance import summarize_rag_items
    items = await summarize_rag_items(items)
    memory_upsert(items)
    logger.log_event("memory_upsert", "ok", item_count=len(items))

    signals = state.get("routing_signals") or {}
    rag_top_k = signals.get("rag_top_k", 5)
    hits = await memory_query_enhanced(f"{state['topic']} {state['constraints']}", top_k=rag_top_k)
    logger.save_json("memory_hits.json", hits)
    logger.log_event("memory_query", "ok", hit_count=len(hits))

    # Parse EVIDENCE_ITEM lines from reports and merge into evidence_table
    # Only add items whose URL is not already in the table (dedup)
    evidence_table = list(state.get("evidence_table", []))
    existing_urls = {item.get("url", "") for item in evidence_table if item.get("url")}
    search_count = len(evidence_table)
    next_eid = search_count + 1
    report_added = 0
    new_items: list[dict[str, Any]] = []
    for key in ("engineering_report", "product_report", "trend_report", "risk_report"):
        report_text = state.get(key, "")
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
        async with httpx.AsyncClient(
            timeout=8,
            headers={"User-Agent": "ResearchPlanner/2.0 (+verify)"},
        ) as vc:
            for item in new_items:
                url = item.get("url", "")
                item["source_tier"] = _classify_source(url)
                if not url:
                    item["url_verified"] = False
                    continue
                try:
                    resp = await vc.head(url, follow_redirects=True)
                    item["url_verified"] = 200 <= resp.status_code < 400
                    item["http_status"] = resp.status_code
                except Exception:
                    item["url_verified"] = False
                    item["http_status"] = 0

    logger.log_event("evidence_merge", "ok",
                      search_evidence=search_count,
                      report_evidence=report_added,
                      total_evidence=len(evidence_table))
    logger.save_json("evidence_table.json", evidence_table)

    return {"memory_hits": hits, "evidence_table": evidence_table}
