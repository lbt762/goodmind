"""URL verification tool — check reachability and extract content for agents."""

from __future__ import annotations

import re

from langchain_core.tools import tool

from src.security import is_safe_url

_HTML_TAG_RE = re.compile(r"<[^>]+>")


@tool
async def verify_url(url: str) -> str:
    """Check if a URL is reachable and extract a content summary.

    Use this to verify that a cited source actually exists and contains
    relevant content. Returns HTTP status, content excerpt, and source tier.
    """
    import httpx
    from src.agents.url_verify import _classify_source

    if not url or not url.startswith("http"):
        return f"Invalid URL: {url}"

    # SSRF protection
    if not is_safe_url(url):
        return f"URL: {url}\nStatus: BLOCKED (SSRF protection)\nReason: Private IP, localhost, or non-HTTP scheme"

    tier = _classify_source(url)
    try:
        async with httpx.AsyncClient(
            timeout=10,
            headers={"User-Agent": "ResearchPlanner/2.0 (+verify)"},
        ) as client:
            resp = await client.get(url, follow_redirects=True)
            status = resp.status_code
            reachable = 200 <= status < 400

            excerpt = ""
            if reachable and resp.headers.get("content-type", "").startswith("text"):
                # Strip HTML tags for a rough text excerpt
                clean = _HTML_TAG_RE.sub(" ", resp.text[:2000])
                excerpt = " ".join(clean.split())[:500]

            return (
                f"URL: {url}\n"
                f"Status: {status} ({'REACHABLE' if reachable else 'UNREACHABLE'})\n"
                f"Source tier: {tier}\n"
                f"Content excerpt: {excerpt or '(no text content)'}"
            )
    except Exception as e:
        return f"URL: {url}\nStatus: FAILED ({type(e).__name__}: {e})\nSource tier: {tier}"
