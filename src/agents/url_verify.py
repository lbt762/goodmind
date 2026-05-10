"""URL verification node — checks reachability, content extraction, and source classification."""

from __future__ import annotations

import asyncio
import io
from typing import TYPE_CHECKING, Any

import httpx

if TYPE_CHECKING:
    from src.graph import PipelineState

from langchain_core.runnables import RunnableConfig
from src.logger import RunLogger
from src.security import is_safe_url
from src.utils import stable_hash

MAX_CONCURRENT = 20
TIMEOUT_SECONDS = 15
MAX_DOWNLOAD_BYTES = 5 * 1024 * 1024  # 5MB max download for content extraction
MAX_EXTRACT_CHARS = 8000  # GPT summarizer (rag_enhance.py) handles length control; keep enough context

# Domain-based source quality classification
_ACADEMIC_DOMAINS = {
    "arxiv.org", "aclanthology.org", "aclweb.org",
    "nature.com", "springer.com", "ieee.org", "ieeexplore.ieee.org",
    "sciencedirect.com", "acm.org", "dl.acm.org",
    "openreview.net", "aaai.org", "ojs.aaai.org",
    "aip.org", "aps.org", "pnas.org", "cell.com",
    "wiley.com", "onlinelibrary.wiley.com",
    "jstor.org", "pubmed.ncbi.nlm.nih.gov",
    "semanticscholar.org", "researchsquare.com",
    "biorxiv.org", "medrxiv.org", "ssrn.com",
    "mdpi.com", "frontiersin.org", "plos.org",
    "eudl.eu", "preprints.org",
}
_BLOG_DOMAINS = {
    "medium.com", "towardsdatascience.com",
    "reddit.com", "linkedin.com",
    "dev.to", "substack.com",
    "techcommunity.microsoft.com",
    "refine.dev", "emergentmind.com",
    "coreprose.com",
}
# News, entertainment, social media — dropped before entering evidence table
_NOISE_DOMAINS = {
    # Chinese news & portals
    "weibo.com", "weixin.qq.com", "mp.weixin.qq.com",
    "toutiao.com", "news.qq.com", "news.163.com", "news.sina.com.cn",
    "sohu.com", "ifeng.com", "xinhuanet.com", "people.com.cn",
    "thepaper.cn", "jiemian.com", "36kr.com", "lieyunwang.com",
    "huxiu.com", "pingwest.com", "geekpark.net",
    "bilibili.com", "zhihu.com",
    # Global entertainment & general news
    "tmz.com", "buzzfeed.com", "dailymail.co.uk",
    "huffpost.com", "thesun.co.uk", "nypost.com",
}


def _classify_source(url: str) -> str:
    """Classify a URL as 'academic', 'blog', 'noise', or 'other'."""
    if not url:
        return "other"
    url_lower = url.lower()
    for domain in _NOISE_DOMAINS:
        if domain in url_lower:
            return "noise"
    for domain in _ACADEMIC_DOMAINS:
        if domain in url_lower:
            return "academic"
    for domain in _BLOG_DOMAINS:
        if domain in url_lower:
            return "blog"
    if "researchgate.net" in url_lower:
        return "semi-academic"
    return "other"


def _is_pdf(resp: httpx.Response) -> bool:
    """Check if response is a PDF by content-type or URL."""
    ct = (resp.headers.get("content-type") or "").lower()
    if "application/pdf" in ct:
        return True
    return str(resp.url).lower().endswith(".pdf")


def _extract_pdf_text(raw: bytes) -> str | None:
    """Extract text from PDF bytes. Returns None if extraction fails."""
    try:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(raw))
        parts: list[str] = []
        for page in reader.pages[:10]:  # first 10 pages max
            text = page.extract_text()
            if text:
                parts.append(text)
        return "\n".join(parts) if parts else ""
    except Exception as e:
        import logging
        logging.getLogger(__name__).debug("PDF extraction failed: %s", e)
        return None


def _extract_html_text(html: str) -> str:
    """Extract main content from HTML using trafilatura."""
    try:
        import trafilatura
        text = trafilatura.extract(html, include_comments=False, include_tables=True)
        return text or ""
    except Exception as e:
        import logging
        logging.getLogger(__name__).debug("HTML extraction failed: %s", e)
        return ""


# Minimum chars to consider extraction "successful" — below this, try playwright
_MIN_EXTRACT_CHARS = 100


async def _extract_with_playwright(url: str) -> str:
    """Fallback: render JS page with playwright and extract text."""
    try:
        from playwright.async_api import async_playwright
    except ImportError:
        return ""
    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            page = await browser.new_page()
            await page.goto(url, timeout=20000, wait_until="domcontentloaded")
            # Wait briefly for JS to render
            await page.wait_for_timeout(2000)
            text = await page.inner_text("body")
            await browser.close()
            return text.strip() if text else ""
    except Exception as e:
        import logging
        logging.getLogger(__name__).debug("Playwright extraction failed for %s: %s", url, e)
        return ""


async def _check_url(
    item: dict[str, Any], client: httpx.AsyncClient,
) -> dict[str, Any]:
    """Check a single URL for reachability, title match, and content extraction."""
    url = item.get("url", "")
    result = dict(item)
    result["source_tier"] = _classify_source(url)
    if not url or url == "none":
        result["url_verified"] = False
        result["http_status"] = 0
        result["title_match"] = False
        result["citable"] = False
        return result

    # SSRF protection: block private IPs, localhost, and non-HTTP schemes
    if not is_safe_url(url):
        result["url_verified"] = False
        result["http_status"] = 0
        result["title_match"] = False
        result["citable"] = False
        result["error"] = "URL blocked by SSRF protection"
        return result

    try:
        resp = await client.get(url, follow_redirects=True)
        result["http_status"] = resp.status_code
        result["final_url"] = str(resp.url)
        result["url_verified"] = 200 <= resp.status_code < 400

        if result["url_verified"]:
            # Content extraction
            if _is_pdf(resp):
                raw = resp.content[:MAX_DOWNLOAD_BYTES]
                extracted = await asyncio.to_thread(_extract_pdf_text, raw)
                if extracted is None:
                    result["url_verified"] = False
                    result["content_type"] = "pdf_extraction_failed"
                    return result
                result["content_type"] = "pdf"
            else:
                html = resp.text[:MAX_DOWNLOAD_BYTES]
                extracted = await asyncio.to_thread(_extract_html_text, html)
                result["content_type"] = "html"

                # Fallback: if trafilatura got too little, page is likely JS-rendered
                if len(extracted) < _MIN_EXTRACT_CHARS:
                    pw_text = await _extract_with_playwright(url)
                    if len(pw_text) > len(extracted):
                        extracted = pw_text
                        result["content_type"] = "html+playwright"

            if extracted:
                result["extracted_text"] = extracted[:MAX_EXTRACT_CHARS]

            # Title match: verify the page content corresponds to the claimed title.
            # >50% word overlap = match. This gates whether extracted_text is trusted
            # downstream (see _format_evidence_item_full in utils.py).
            if item.get("title"):
                match_text = (extracted or resp.text[:8192]).lower()
                title_words = item["title"].lower().split()
                matches = sum(1 for w in title_words if w in match_text)
                result["title_match"] = (
                    len(title_words) > 0
                    and matches / len(title_words) > 0.5
                )
            else:
                result["title_match"] = False
        else:
            result["title_match"] = False
    except (httpx.HTTPError, httpx.InvalidURL, ValueError):
        result["url_verified"] = False
        result["http_status"] = 0
        result["title_match"] = False

    # Citable = reachable AND not blog-tier (blogs may lack editorial review)
    result["citable"] = bool(
        result.get("url_verified")
        and result.get("source_tier") != "blog"
    )
    return result


async def url_verify_node(
    state: PipelineState, config: RunnableConfig,
) -> dict[str, Any]:
    logger: RunLogger = config["configurable"]["logger"]
    evidence_table = list(state.get("evidence_table", []))
    if not evidence_table:
        return {"evidence_table": evidence_table}

    # Pre-filter: drop noise-tier sources before any network requests
    noise_dropped = [e for e in evidence_table if _classify_source(e.get("url", "")) == "noise"]
    evidence_table = [e for e in evidence_table if _classify_source(e.get("url", "")) != "noise"]
    if noise_dropped:
        logger.log_event(
            "url_verify_prefilter", "ok",
            dropped=len(noise_dropped),
            urls=[e.get("url", "")[:80] for e in noise_dropped],
        )

    sem = asyncio.Semaphore(MAX_CONCURRENT)

    async def _bounded_check(
        item: dict, client: httpx.AsyncClient,
    ) -> dict:
        async with sem:
            return await _check_url(item, client)

    async with httpx.AsyncClient(
        timeout=TIMEOUT_SECONDS,
        headers={"User-Agent": "ResearchPlanner/2.0 (+verify)"},
    ) as client:
        results = await asyncio.gather(
            *[_bounded_check(item, client) for item in evidence_table],
            return_exceptions=True,
        )

    verified_table = []
    reachable = 0
    title_matched = 0
    extracted_count = 0
    for i, r in enumerate(results):
        if isinstance(r, Exception):
            entry = dict(evidence_table[i])
            entry["url_verified"] = False
            entry["http_status"] = 0
            entry["title_match"] = False
            verified_table.append(entry)
        else:
            verified_table.append(r)
            if r.get("url_verified"):
                reachable += 1
            if r.get("title_match"):
                title_matched += 1
            if r.get("extracted_text"):
                extracted_count += 1

    # Drop entries that are low-quality AND have no useful content:
    # source_tier=other with no verified URL and no extracted text.
    before_filter = len(verified_table)
    verified_table = [
        e for e in verified_table
        if not (
            e.get("source_tier") == "other"
            and not e.get("url_verified")
            and not e.get("extracted_text")
        )
    ]

    # For verified "other" tier entries, require the title to share at least
    # one token with the research topic. This drops entertainment/gossip that
    # happens to contain a technical keyword (e.g. "DeepSeek明星八卦").
    from src.utils import query_tokens
    topic_tokens = set(query_tokens(state.get("topic", "")))
    if topic_tokens:
        def _title_relevant(entry: dict) -> bool:
            # Basic content validation for all tiers (domain classification alone is insufficient)
            title = entry.get("title", "")
            extracted = entry.get("extracted_text", "")
            if len(title) < 10 and len(extracted) < 100:
                return False  # Too short to be meaningful
            # Relaxed relevance check for trusted tiers
            if entry.get("source_tier") in ("academic", "semi-academic"):
                return True
            # Strict relevance check for other tiers (cache query_tokens call)
            title_tokens = set(query_tokens(title))
            return bool(title_tokens & topic_tokens)

        verified_table = [e for e in verified_table if _title_relevant(e)]

    if len(verified_table) < before_filter:
        logger.log_event(
            "url_verify_filter", "ok",
            dropped=before_filter - len(verified_table),
            reason="other-tier low-relevance or unreachable no-content",
        )

    # Source quality tier counts
    tier_counts: dict[str, int] = {}
    for entry in verified_table:
        tier = entry.get("source_tier", "other")
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
    academic_count = tier_counts.get("academic", 0)
    academic_ratio = round(academic_count / len(verified_table), 3) if verified_table else 0.0

    logger.log_event(
        "url_verify", "ok",
        total=len(verified_table),
        reachable=reachable,
        title_matched=title_matched,
        extracted=extracted_count,
        source_tiers=tier_counts,
        academic_ratio=academic_ratio,
    )
    logger.save_json("url_verify.json", verified_table)

    # Upsert verified evidence into RAG store for cross-run knowledge reuse.
    # RAG items include extracted page text so future queries can match content.
    from src.ports.memory import MemoryPort
    memory: MemoryPort = config["configurable"]["memory"]
    rag_items = []
    for entry in verified_table:
        extracted = entry.get("extracted_text", "")
        snippet = entry.get("snippet", "")
        title = entry.get("title", "")
        url = entry.get("url", "")
        body = extracted or snippet
        if not body:
            continue
        text = f"{title}\n{body}"
        if url:
            text += f"\nURL: {url}"
        rag_items.append({
            "id": f"evidence-{stable_hash(url)}" if url else f"evidence-{stable_hash(title)}",
            "text": text,
            "metadata": {
                "source": "pipeline_search",
                "url": url,
                "source_tier": entry.get("source_tier", "other"),
                "url_verified": entry.get("url_verified", False),
                "kind": "evidence",
            },
        })
    if rag_items:
        from src.adapters.base import normalize_upsert_items
        from src.rag_enhance import summarize_rag_items
        rag_items = normalize_upsert_items(rag_items)
        rag_items = await summarize_rag_items(rag_items)
        await memory.upsert(rag_items)
        logger.log_event("rag_upsert", "ok", count=len(rag_items))

    return {"sources": verified_table, "evidence_table": verified_table}
