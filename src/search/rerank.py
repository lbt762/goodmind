import asyncio
from typing import Any

import httpx

from src.config import URL_CHECK_PROBE_MULTIPLIER, URL_CHECK_TIMEOUT_SECONDS
from src.search.adapters import SearchAdapter, build_search_adapters
from src.utils import clean_text, json_safe, query_tokens, rrf_fusion

_SEARCH_ADAPTERS: list[SearchAdapter] | None = None


def _get_adapters() -> list[SearchAdapter]:
    global _SEARCH_ADAPTERS
    if _SEARCH_ADAPTERS is None:
        _SEARCH_ADAPTERS = build_search_adapters()
    return _SEARCH_ADAPTERS


async def _safe_adapter_search(
    adapter: SearchAdapter, query: str, top_k: int,
    client: httpx.AsyncClient,
) -> dict[str, Any]:
    try:
        results = await adapter.search(query=query, top_k=top_k, client=client)
        return {"adapter": adapter.name, "results": results, "error": None}
    except Exception as ex:
        return {"adapter": adapter.name, "results": [], "error": f"{type(ex).__name__}: {ex}"}


def merge_search_results(
    adapter_runs: list[dict[str, Any]],
    query_origin: str = "",
) -> list[dict[str, Any]]:
    """Merge adapter results using Reciprocal Rank Fusion (RRF).

    Each adapter's results form a ranked list. RRF merges them into a
    single ranked list that rewards items appearing in multiple adapters
    and at higher ranks.
    """
    ranked_lists: list[list[dict[str, Any]]] = []
    for run in adapter_runs:
        adapter_name = str(run.get("adapter"))
        cleaned: list[dict[str, Any]] = []
        for source in run.get("results", []):
            url = clean_text(str(source.get("url", "")), limit=500)
            title = clean_text(str(source.get("title", "")))
            snippet = clean_text(str(source.get("snippet", "")))
            if not (url and title and snippet):
                continue
            entry: dict[str, Any] = {
                "title": title,
                "url": url,
                "snippet": snippet,
                "providers": {adapter_name},
            }
            if query_origin:
                entry["query_origin"] = query_origin
            cleaned.append(entry)
        if cleaned:
            ranked_lists.append(cleaned)
    if not ranked_lists:
        return []
    return json_safe(rrf_fusion(ranked_lists, key="url"))


def score_candidate(query: str, source: dict[str, Any], qtok: list[str] | None = None) -> float:
    # Filter single-char tokens: Chinese single chars are too common to be
    # meaningful relevance signals (e.g. '因' matches unrelated news).
    if qtok is None:
        qtok = [t for t in query_tokens(query) if len(t) >= 2]
    if not qtok:
        return 0.0

    title = str(source.get("title", "")).lower()
    snippet = str(source.get("snippet", "")).lower()
    providers = source.get("providers", set())
    pcount = len(providers) if isinstance(providers, set) else len(list(providers))

    # Optimize: use set intersection instead of O(n*m) string search
    qtok_set = set(qtok)
    title_words = set(title.split())
    snippet_words = set(snippet.split())
    title_hits = len(qtok_set & title_words)
    snippet_hits = len(qtok_set & snippet_words)

    phrase = " ".join(qtok[:3]).strip()
    phrase_boost = 2.0 if phrase and phrase in f"{title} {snippet}" else 0.0
    provider_boost = 0.5 * pcount
    brevity_penalty = min(len(snippet), 500) / 2000.0
    return (2.5 * title_hits) + (1.2 * snippet_hits) + phrase_boost + provider_boost - brevity_penalty


def rerank(query: str, merged: list[dict[str, Any]]) -> list[dict[str, Any]]:
    qtok = [t for t in query_tokens(query) if len(t) >= 2]
    ranked = [{**s, "rank_score": round(score_candidate(query, s, qtok), 6)} for s in merged]
    ranked.sort(key=lambda x: x["rank_score"], reverse=True)
    # Drop results with zero relevance (no query token overlap at all)
    ranked = [r for r in ranked if r["rank_score"] > 0]
    return ranked


def _is_not_server_error(status: int | None) -> bool:
    """Check if HTTP status is not a server error (5xx).

    Returns True for: 2xx, 3xx, 4xx (except auth errors which indicate unreachable content).
    Returns False for: None, 5xx, or auth errors (401, 403, 405).
    """
    if status is None:
        return False
    # Treat auth errors as unreachable (content exists but inaccessible)
    if status in (401, 403, 405):
        return False
    return status < 500


async def _check_url(client: httpx.AsyncClient, url: str) -> dict[str, Any]:
    errors: list[str] = []
    head_status: int | None = None
    timeout = httpx.Timeout(URL_CHECK_TIMEOUT_SECONDS)
    try:
        head = await client.head(url, follow_redirects=True, timeout=timeout)
        head_status = head.status_code
        if _is_not_server_error(head_status):
            return {"reachable": True, "status_code": head_status, "error": None}
    except Exception as ex:
        errors.append(f"HEAD {type(ex).__name__}: {ex}")

    try:
        async with client.stream("GET", url, follow_redirects=True, timeout=timeout) as resp:
            code = resp.status_code
        if _is_not_server_error(code):
            return {"reachable": True, "status_code": code, "error": None}
        errors.append(f"GET HTTP {code}")
        return {"reachable": False, "status_code": code, "error": "; ".join(errors)}
    except Exception as ex:
        errors.append(f"GET {type(ex).__name__}: {ex}")
        return {"reachable": False, "status_code": head_status, "error": "; ".join(errors)}


async def apply_reachability(
    ranked: list[dict[str, Any]], top_k: int,
    client: httpx.AsyncClient,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not ranked:
        return [], {"probe_count": 0, "reachable_count": 0, "unreachable_count": 0, "dropped_unreachable": 0}

    probe_count = min(len(ranked), max(top_k * URL_CHECK_PROBE_MULTIPLIER, top_k))
    to_probe = ranked[:probe_count]
    tail = ranked[probe_count:]

    checks = await asyncio.gather(*[_check_url(client, item["url"]) for item in to_probe])

    for source, check in zip(to_probe, checks):
        source["reachable"] = bool(check["reachable"])
        source["status_code"] = check["status_code"]

    reachable = [i for i in to_probe if i.get("reachable")]
    unreachable = [i for i in to_probe if not i.get("reachable")]
    ordered = reachable + tail + unreachable

    diagnostics = {
        "probe_count": probe_count,
        "reachable_count": len(reachable),
        "unreachable_count": len(unreachable),
        "dropped_unreachable": max(0, len(unreachable) - max(0, top_k - len(reachable) - len(tail))),
    }
    return ordered, diagnostics


async def search_with_diagnostics(
    query: str, top_k: int = 5,
    client: httpx.AsyncClient | None = None,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    adapters = _get_adapters()

    own_client = client is None
    c = client or httpx.AsyncClient(
        timeout=30,
        headers={"User-Agent": "ResearchPlanner/2.0 (+langgraph)"},
    )
    try:
        runs = await asyncio.gather(
            *[_safe_adapter_search(a, query, max(top_k * 2, top_k), c) for a in adapters],
        )
        merged = merge_search_results(runs, query_origin=query)
        ranked = rerank(query, merged)
        ordered, reach_diag = await apply_reachability(ranked, top_k, c)
    finally:
        if own_client:
            await c.aclose()

    final = []
    for i in ordered[: max(1, top_k)]:
        item: dict[str, Any] = {
            "title": i["title"], "url": i["url"], "snippet": i["snippet"],
        }
        if i.get("query_origin"):
            item["query_origin"] = i["query_origin"]
        final.append(item)
    diagnostics = {
        "query": query,
        "adapters": [
            {"adapter": r["adapter"], "error": r["error"], "result_count": len(r["results"])}
            for r in runs
        ],
        "merged_count": len(merged),
        "reranked_count": len(ranked),
        "returned_count": len(final),
        **reach_diag,
    }
    return final, diagnostics
