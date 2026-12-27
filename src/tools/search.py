"""Search adapters for model-selected research queries."""

from __future__ import annotations

from langchain_core.tools import tool

from src.search.adapters import SearchMode
from src.search.rerank import search_with_diagnostics
from src.utils import sanitize_search_query


@tool
async def search_web(query: str, mode: SearchMode = "auto") -> str:
    """Search for public sources. Use academic for papers or web for general pages."""
    query = sanitize_search_query(query)
    if not query:
        return "Invalid search query. Use a single, specific query."
    results, diagnostics = await search_with_diagnostics(query, mode=mode, probe_urls=False)
    if not results:
        adapters = diagnostics["adapters"]
        if not adapters:
            return "No general web search adapter is configured. Use academic mode for papers."
        if all(adapter["error"] for adapter in adapters):
            return "Search failed. No search adapter returned a response."
        return "No results found."
    return "\n\n".join(
        f"- {item['title']}\n  URL: {item['url']}\n  {item['snippet'][:200]}"
        for item in results
    )
