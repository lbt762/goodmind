"""Web search tool — wraps search adapters for agent use."""

from __future__ import annotations

from langchain_core.tools import tool

# Lazy-cached adapters (built once on first tool call)
_adapters = None


def _get_adapters():
    global _adapters
    if _adapters is None:
        from src.search.adapters import build_adapters
        _adapters = build_adapters()
    return _adapters


@tool
async def search_web(query: str) -> str:
    """Search the web for research papers, benchmarks, and technical reports.

    Use this when you need additional evidence beyond what's in the evidence table.
    Returns formatted search results with titles, URLs, and snippets.
    """
    adapters = _get_adapters()
    all_results: list[dict] = []
    for adapter in adapters:
        try:
            results = await adapter.search(query, max_results=5)
            all_results.extend(results)
        except Exception:
            continue

    if not all_results:
        return "No results found."

    # Deduplicate by URL
    seen: set[str] = set()
    unique: list[dict] = []
    for r in all_results:
        url = r.get("url", "")
        if url and url not in seen:
            seen.add(url)
            unique.append(r)

    lines: list[str] = []
    for r in unique[:10]:
        title = r.get("title", "Untitled")
        url = r.get("url", "")
        snippet = r.get("snippet", "")[:200]
        lines.append(f"- {title}\n  URL: {url}\n  {snippet}")
    return "\n\n".join(lines)
