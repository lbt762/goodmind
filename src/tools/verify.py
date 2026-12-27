"""URL verification tool — check reachability and extract content for agents."""

from __future__ import annotations

import asyncio

from langchain_core.tools import tool

from src.security import is_safe_url


@tool
async def verify_url(url: str) -> str:
    """Check if a URL is reachable and extract a content summary.

    Use this to verify that a cited source actually exists and contains
    relevant content. Returns HTTP status, content excerpt, and source tier.
    """
    import httpx
    from src.agents.url_verify import (
        MAX_DOWNLOAD_BYTES,
        _classify_source,
        _extract_html_text,
        _extract_pdf_text,
        _is_pdf,
    )
    from src.document_text import clean_document_text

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
            if reachable:
                content_type = resp.headers.get("content-type", "").lower()
                if _is_pdf(resp):
                    excerpt = await asyncio.to_thread(_extract_pdf_text, resp.content[:MAX_DOWNLOAD_BYTES]) or ""
                elif content_type.startswith("text/html"):
                    excerpt = await asyncio.to_thread(_extract_html_text, resp.text[:MAX_DOWNLOAD_BYTES])
                elif content_type.startswith("text/"):
                    excerpt = clean_document_text(resp.text[:2000])

            return (
                f"URL: {url}\n"
                f"Status: {status} ({'REACHABLE' if reachable else 'UNREACHABLE'})\n"
                f"Source tier: {tier}\n"
                f"Content excerpt: {excerpt[:500].strip() or '(no text content)'}"
            )
    except Exception as e:
        return f"URL: {url}\nStatus: FAILED ({type(e).__name__}: {e})\nSource tier: {tier}"
