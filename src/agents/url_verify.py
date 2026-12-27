"""URL verification node — checks reachability, content extraction, and source classification."""

from __future__ import annotations

import asyncio
import logging
import math
import os
import shutil
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

import httpx

if TYPE_CHECKING:
    from src.graph import PipelineState

from langchain_core.runnables import RunnableConfig
from src.constants import (
    URL_VERIFY_MAX_CONCURRENT,
    URL_VERIFY_MAX_DOWNLOAD_BYTES,
    URL_VERIFY_MAX_EXTRACT_CHARS,
    URL_VERIFY_MIN_EXTRACT_CHARS,
    URL_VERIFY_TIMEOUT_SECONDS,
)
from src.logger import RunLogger
from src.document_chunks import chunk_web_items
from src.document_fingerprints import (
    FingerprintIndex,
    document_fingerprint,
    unique_web_items,
    web_document_metadata,
)
from src.document_html import extract_html_document, web_image_sources
from src.document_pdf import extract_pdf_document
from src.document_text import clean_document_text
from src.security import is_safe_url
from src.utils import (
    await_with_hard_timeout,
    sanitize_search_query,
    stable_hash,
)

MAX_CONCURRENT = URL_VERIFY_MAX_CONCURRENT
try:
    _configured_url_timeout = max(
        0.1,
        float(os.getenv("URL_CHECK_TIMEOUT_SECONDS", URL_VERIFY_TIMEOUT_SECONDS)),
    )
except (TypeError, ValueError):
    _configured_url_timeout = float(URL_VERIFY_TIMEOUT_SECONDS)
if not math.isfinite(_configured_url_timeout):
    _configured_url_timeout = float(URL_VERIFY_TIMEOUT_SECONDS)
if os.getenv("MULTAGENT_ALLOW_LONG_TIMEOUTS", "").strip().lower() not in {
    "1", "true", "yes", "on",
}:
    try:
        _url_timeout_cap = max(
            1.0,
            float(os.getenv("MULTAGENT_MAX_URL_TIMEOUT_SECONDS", "60")),
        )
    except (TypeError, ValueError):
        _url_timeout_cap = 60.0
    if not math.isfinite(_url_timeout_cap):
        _url_timeout_cap = 60.0
    _configured_url_timeout = min(_configured_url_timeout, _url_timeout_cap)
TIMEOUT_SECONDS = _configured_url_timeout
MAX_DOWNLOAD_BYTES = URL_VERIFY_MAX_DOWNLOAD_BYTES
MAX_EXTRACT_CHARS = URL_VERIFY_MAX_EXTRACT_CHARS


def _rag_side_effect_timeout_seconds() -> float:
    raw = os.getenv("RAG_SIDE_EFFECT_TIMEOUT_SECONDS", "45")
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
            cap = max(0.05, float(os.getenv("MULTAGENT_MAX_RAG_SIDE_EFFECT_TIMEOUT_SECONDS", "90")))
        except (TypeError, ValueError):
            cap = 90.0
        if not math.isfinite(cap):
            cap = 90.0
        value = min(value, cap)
    return value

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
    "youtube.com", "youtu.be",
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
    url = str(url or "")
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


def _is_search_redirect_url(url: str) -> bool:
    """Reject search-engine redirect wrappers as evidence URLs."""
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    host = parsed.netloc.lower().split(":", 1)[0]
    return (
        (host == "google.com" or host.endswith(".google.com"))
        and parsed.path.lower() in {"/url", "/goto"}
    )


def _is_trusted_local_source(item: dict[str, Any]) -> bool:
    """Recognize evidence promoted from the user-import collection."""
    return bool(
        item.get("local_source") is True
        and item.get("memory_kind") == "user_import"
        and str(item.get("memory_id") or "").strip()
        and str(item.get("url") or "").startswith("urn:goodmind:local:")
        and str(item.get("extracted_text") or "").strip()
    )


def _is_pdf(resp: httpx.Response) -> bool:
    """Check if response is a PDF by content-type or URL."""
    ct = (resp.headers.get("content-type") or "").lower()
    if "application/pdf" in ct:
        return True
    return str(resp.url).lower().endswith(".pdf")


def _extract_pdf_text(raw: bytes) -> str | None:
    """Extract text from PDF bytes. Returns None if extraction fails."""
    if not bytes(raw or b"").lstrip().startswith(b"%PDF-"):
        return None
    try:
        return extract_pdf_document(raw, max_pages=10)
    except Exception as e:
        logging.getLogger(__name__).debug("PDF extraction failed: %s", e)
        return None


def _extract_html_text(html: str, *, linked_images: dict[str, bytes] | None = None) -> str:
    """Extract cleaned article content and preserve tables and figures."""
    try:
        return extract_html_document(html, linked_images=linked_images)
    except Exception as e:
        logging.getLogger(__name__).debug("HTML extraction failed: %s", e)
        return ""


async def _fetch_ocr_image(page_url: httpx.URL, source: str, client: httpx.AsyncClient) -> bytes:
    max_bytes = 2 * 1024 * 1024
    try:
        url = page_url.join(source)
        if (url.scheme, url.host, url.port) != (page_url.scheme, page_url.host, page_url.port):
            return b""
        if url.userinfo or not is_safe_url(str(url)):
            return b""
        async with client.stream(
            "GET", url, follow_redirects=False, headers={"Accept-Encoding": "identity"}, timeout=5.0,
        ) as response:
            content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
            if response.status_code != 200 or content_type not in {"image/png", "image/jpeg", "image/webp"}:
                return b""
            if response.headers.get("content-encoding", "identity").strip().lower() != "identity":
                return b""
            data = bytearray()
            async for block in response.aiter_bytes(chunk_size=64 * 1024):
                if len(data) + len(block) > max_bytes:
                    return b""
                data.extend(block)
            return bytes(data)
    except (httpx.HTTPError, httpx.InvalidURL, ValueError):
        return b""


async def _extract_web_document(html: str, url: httpx.URL, client: httpx.AsyncClient) -> str:
    linked_images = {}
    if shutil.which("tesseract"):
        try:
            sources = await asyncio.to_thread(web_image_sources, html)
            images = await asyncio.gather(*(
                await_with_hard_timeout(
                    _fetch_ocr_image(url, src, client), 6.0,
                    operation="web image download", cancel_grace_seconds=0.05,
                )
                for src in sources
            ), return_exceptions=True)
            linked_images = {
                src: image for src, image in zip(sources, images) if isinstance(image, bytes) and image
            }
        except (ValueError, RuntimeError):
            logging.getLogger(__name__).debug("Web image extraction failed", exc_info=True)
    return await asyncio.to_thread(_extract_html_text, html, linked_images=linked_images)


# Minimum chars to consider extraction "successful" — below this, try playwright
_MIN_EXTRACT_CHARS = URL_VERIFY_MIN_EXTRACT_CHARS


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
            html = await page.content()
            await browser.close()
            return await asyncio.to_thread(_extract_html_text, html[:MAX_DOWNLOAD_BYTES])
    except Exception as e:
        logging.getLogger(__name__).debug("Playwright extraction failed for %s: %s", url, e)
        return ""


async def _fetch_bounded_source(url: str, client: httpx.AsyncClient) -> httpx.Response:
    async with client.stream("GET", url, follow_redirects=True) as response:
        content = bytearray()
        if response.is_success:
            async for chunk in response.aiter_bytes(chunk_size=65536):
                if len(content) + len(chunk) > MAX_DOWNLOAD_BYTES:
                    raise ValueError("Research source exceeds the download limit")
                content.extend(chunk)
        headers = dict(response.headers)
        headers.pop("content-encoding", None)
        headers.pop("content-length", None)
        return httpx.Response(
            response.status_code, headers=headers, content=bytes(content), request=response.request,
        )


async def _check_url(
    item: dict[str, Any], client: httpx.AsyncClient,
    *,
    allow_browser_fallback: bool = True,
) -> dict[str, Any]:
    """Check a single URL for reachability, title match, and content extraction."""
    if not isinstance(item, dict):
        return {
            "title": "",
            "url": "",
            "snippet": "",
            "url_verified": False,
            "title_match": False,
            "citable": False,
            "http_status": 0,
            "error": "invalid evidence item",
        }
    url = item.get("url", "")
    url = str(url or "").strip()
    result = dict(item)
    result["snippet"] = clean_document_text(str(item.get("snippet") or ""))
    result["source_tier"] = _classify_source(url)
    result["citable"] = False
    if not url or url == "none":
        result["url_verified"] = False
        result["http_status"] = 0
        result["title_match"] = False
        result["citable"] = False
        return result

    if _is_search_redirect_url(url):
        result["url_verified"] = False
        result["http_status"] = 0
        result["title_match"] = False
        result["citable"] = False
        result["error"] = "search redirect URL is not a stable source"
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
        if allow_browser_fallback:
            resp = await client.get(url, follow_redirects=True)
        else:
            resp = await _fetch_bounded_source(url, client)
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
                if allow_browser_fallback:
                    extracted = await _extract_web_document(html, resp.url, client)
                else:
                    extracted = await asyncio.to_thread(_extract_html_text, html)
                result["content_type"] = "html"

                # Fallback: if trafilatura got too little, page is likely JS-rendered
                if allow_browser_fallback and len(extracted) < _MIN_EXTRACT_CHARS:
                    pw_text = await await_with_hard_timeout(
                        _extract_with_playwright(url),
                        max(1.0, min(30.0, TIMEOUT_SECONDS * 2.0)),
                        operation=f"playwright extraction {url[:120]}",
                        cancel_grace_seconds=0.05,
                    )
                    if len(pw_text) > len(extracted):
                        extracted = pw_text
                        result["content_type"] = "html+playwright"

            if extracted:
                result["document_fingerprint"] = document_fingerprint(extracted)
                result["extracted_text"] = extracted[:MAX_EXTRACT_CHARS]

            # Title match: verify the page content corresponds to the claimed title.
            # >50% word overlap = match. This gates whether extracted_text is trusted
            # downstream (see _format_evidence_item_full in utils.py).
            title = str(item.get("title") or "")
            if title:
                match_text = (extracted or resp.text[:8192]).lower()
                title_words = title.lower().split()
                matches = sum(1 for w in title_words if w in match_text)
                result["title_match"] = (
                    len(title_words) > 0
                    and matches / len(title_words) > 0.5
                )
            else:
                result["title_match"] = False
        else:
            result["title_match"] = False
    except (httpx.HTTPError, httpx.InvalidURL, ValueError) as error:
        if not allow_browser_fallback:
            result["retryable"] = isinstance(error, (httpx.TimeoutException, httpx.NetworkError))
        result["url_verified"] = False
        result["http_status"] = 0
        result["title_match"] = False

    # A source is citable only when the URL is reachable and the fetched page
    # matches the claimed result title. This prevents reachable redirect/search
    # pages from being mistaken for the source described by the result snippet.
    result["citable"] = bool(
        result.get("url_verified")
        and result.get("title_match")
        and result.get("source_tier") not in {"blog", "noise"}
    )
    return result


async def url_verify_node(
    state: PipelineState, config: RunnableConfig,
) -> dict[str, Any]:
    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    configurable = configurable if isinstance(configurable, dict) else {}
    logger: RunLogger | Any = configurable.get("logger")
    if logger is None:
        # Direct/library callers may omit a logger; verification itself should
        # remain usable and must not fail before it can return evidence.
        class _NullLogger:
            def log_event(self, *args: Any, **kwargs: Any) -> None:
                return None

            def save_json(self, *args: Any, **kwargs: Any) -> None:
                return None

        logger = _NullLogger()
    state = state if isinstance(state, dict) else {}  # type: ignore[assignment]
    raw_evidence = state.get("evidence_table", [])
    evidence_table = [
        dict(item) for item in raw_evidence
        if isinstance(item, dict)
    ] if isinstance(raw_evidence, (list, tuple)) else []
    # Dataify's Google response can persist a highlighted title fragment after
    # a valid link (for example ``.../2310.06770:Q<b>SWE</b>``).  Normalize
    # those links again at the verification boundary so resumed runs repair
    # already-persisted evidence instead of re-checking a guaranteed 404.
    try:
        from src.search.adapters import _clean_dataify_url
        normalized_url_count = 0
        for entry in evidence_table:
            original_url = str(entry.get("url") or "")
            cleaned_url = _clean_dataify_url(original_url)
            if cleaned_url and cleaned_url != original_url:
                entry.setdefault("raw_url", original_url)
                entry["url"] = cleaned_url
                normalized_url_count += 1
        if normalized_url_count:
            logger.log_event(
                "url_verify_normalize",
                "ok",
                normalized=normalized_url_count,
                message="Repaired highlighted search-result URLs before verification.",
            )
    except Exception:
        # URL cleanup is an adapter nicety; a missing optional helper must not
        # prevent the core verifier from processing otherwise valid evidence.
        pass
    # Re-read explicit user imports here as well as in search. This makes a
    # resumed run pick up a canonical document imported after the snapshot was
    # created, without requiring citation IDs from the snapshot to be rebuilt.
    from src.nodes.search import _merge_evidence_table, _query_local_primary_evidence

    local_imports = await _query_local_primary_evidence(
        config,
        str(state.get("topic") or ""),
    )
    if local_imports:
        evidence_table = _merge_evidence_table(evidence_table, local_imports)
    if not evidence_table:
        return {"evidence_table": evidence_table}

    invalid_query_sources = []
    admissible_query_sources = []
    for entry in evidence_table:
        origin = str(entry.get("query_origin") or "").strip()
        if origin and origin != "fallback" and not sanitize_search_query(origin):
            invalid_query_sources.append(entry)
        else:
            admissible_query_sources.append(entry)
    evidence_table = admissible_query_sources
    if invalid_query_sources:
        logger.log_event(
            "url_verify_query_origin_filter",
            "warning",
            dropped=len(invalid_query_sources),
            dropped_eids=[entry.get("eid", "") for entry in invalid_query_sources[:30]],
        )

    local_evidence = []
    remote_evidence = []
    for entry in evidence_table:
        if _is_trusted_local_source(entry):
            local_evidence.append({
                **entry,
                "source_tier": "primary_local",
                "url_verified": True,
                "title_match": True,
                "citable": True,
                "http_status": 0,
                "content_type": "local_document",
            })
        else:
            remote_evidence.append(entry)
    evidence_table = remote_evidence
    if local_evidence:
        logger.log_event(
            "url_verify_local_sources",
            "ok",
            count=len(local_evidence),
            eids=[entry.get("eid", "") for entry in local_evidence[:30]],
        )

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
            # HTTPX has per-read timeouts, but JS rendering and custom
            # transports can keep a coroutine alive after those timers fire.
            return await await_with_hard_timeout(
                _check_url(item, client),
                max(1.0, TIMEOUT_SECONDS + 2.0),
                operation=f"URL verification {str(item.get('url') or '')[:120]}",
                cancel_grace_seconds=0.05,
            )

    try:
        async with httpx.AsyncClient(
            timeout=TIMEOUT_SECONDS,
            headers={"User-Agent": "ResearchPlanner/2.0 (+verify)"},
        ) as client:
            results = await asyncio.gather(
                *[_bounded_check(item, client) for item in evidence_table],
                return_exceptions=True,
            )
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        # A client/concurrency setup failure should downgrade sources to
        # unverified rather than aborting the entire research graph.
        results = [exc for _ in evidence_table]
        if logger and hasattr(logger, "log_event"):
            try:
                logger.log_event(
                    "url_verify",
                    "warning",
                    message="URL verification client failed; retaining unverified entries",
                    error=f"{type(exc).__name__}: {exc}"[:500],
                )
            except Exception:
                pass
    verified_table = list(local_evidence)
    reachable = len(local_evidence)
    title_matched = len(local_evidence)
    extracted_count = len(local_evidence)
    for i, r in enumerate(results):
        if isinstance(r, asyncio.CancelledError):
            raise r
        if isinstance(r, BaseException):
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
    topic_tokens = set(query_tokens(str(state.get("topic", "") or "")))
    if topic_tokens:
        def _title_relevant(entry: dict) -> bool:
            # Basic content validation for all tiers (domain classification alone is insufficient)
            title = str(entry.get("title", "") or "")
            extracted = str(entry.get("extracted_text", "") or "")
            if len(title) < 10 and len(extracted) < 100:
                return False  # Too short to be meaningful
            # Relaxed relevance check for trusted tiers
            if entry.get("source_tier") in (
                "academic",
                "semi-academic",
                "primary_local",
            ):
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

    # Only citable entries enter synthesis or cross-run memory. Rejected entries
    # remain available in url_verify.json for audit/debugging.
    rejected_table = [e for e in verified_table if not e.get("citable")]
    citable_table = []
    fingerprints = FingerprintIndex()
    for entry in verified_table:
        if not entry.get("citable"):
            continue
        metadata = {} if entry.get("local_source") is True else web_document_metadata(
            entry, str(entry.get("extracted_text") or ""),
        )
        fingerprint = metadata.get("document_fingerprint", "")
        if fingerprints.contains(fingerprint):
            entry["duplicate_document"] = True
            continue
        fingerprints.add(fingerprint)
        citable_table.append(entry)
    if rejected_table:
        logger.log_event(
            "url_verify_citation_filter", "ok",
            kept=len(citable_table),
            dropped=len(rejected_table),
            dropped_eids=[e.get("eid", "") for e in rejected_table[:30]],
        )

    # Source quality tier counts
    tier_counts: dict[str, int] = {}
    for entry in citable_table:
        tier = entry.get("source_tier", "other")
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
    academic_count = tier_counts.get("academic", 0)
    academic_ratio = round(academic_count / len(citable_table), 3) if citable_table else 0.0

    logger.log_event(
        "url_verify", "ok",
        total=len(citable_table),
        checked=len(verified_table),
        reachable=reachable,
        title_matched=title_matched,
        extracted=extracted_count,
        source_tiers=tier_counts,
        academic_ratio=academic_ratio,
    )
    logger.save_json("url_verify.json", verified_table)
    await remember_verified_sources(citable_table, config, logger)
    return {"sources": citable_table, "evidence_table": citable_table}


async def remember_verified_sources(
    citable_table: list[dict[str, Any]], config: RunnableConfig, logger: Any = None,
) -> None:
    """Reuse admitted web documents across runs without fetching them again."""
    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    configurable = configurable if isinstance(configurable, dict) else {}
    memory = configurable.get("memory")
    if memory is None:
        # Vector memory is an optional enrichment layer.  URL verification and
        # the evidence table remain fully usable when the memory adapter was
        # not injected (for example in a lightweight/offline smoke run).
        try:
            logger.log_event(
                "rag_upsert",
                "warning",
                message="memory adapter unavailable; skipping RAG upsert",
            )
        except Exception:
            pass
        return
    rag_items = []
    for entry in citable_table:
        if entry.get("local_source") is True:
            continue
        extracted = entry.get("extracted_text", "")
        snippet = entry.get("snippet", "")
        title = entry.get("title", "")
        url = entry.get("url", "")
        body = extracted or clean_document_text(snippet)
        if not body:
            continue
        rag_items.append({
            "id": f"evidence-{stable_hash(url)}" if url else f"evidence-{stable_hash(title)}",
            "text": body,
            "metadata": {
                "source": "pipeline_search",
                "title": title,
                "url": url,
                "source_tier": entry.get("source_tier", "other"),
                "url_verified": entry.get("url_verified", False),
                "kind": "evidence",
                **web_document_metadata(entry, extracted),
            },
        })
    if rag_items:
        from src.adapters.base import normalize_upsert_items
        try:
            lookup = getattr(memory, "document_fingerprints", None)
            known = []
            if callable(lookup):
                try:
                    known = await await_with_hard_timeout(
                        lookup("web"), _rag_side_effect_timeout_seconds(),
                        operation="URL verification fingerprint lookup", cancel_grace_seconds=0.05,
                    )
                except Exception as exc:
                    logging.getLogger(__name__).warning("Document fingerprint lookup failed: %s", exc)
            rag_items = unique_web_items(normalize_upsert_items(rag_items), known)
            if not rag_items:
                return
            rag_items = await await_with_hard_timeout(
                asyncio.to_thread(chunk_web_items, rag_items, getattr(memory, "embed_document_units", None)),
                _rag_side_effect_timeout_seconds(),
                operation="URL verification RAG document chunking",
                cancel_grace_seconds=0.05,
            )
            await await_with_hard_timeout(
                memory.upsert(rag_items),
                _rag_side_effect_timeout_seconds(),
                operation="URL verification RAG upsert",
                cancel_grace_seconds=0.05,
            )
            if logger is not None:
                logger.log_event("rag_upsert", "ok", count=len(rag_items))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # RAG is an enrichment side effect; verified evidence remains
            # usable when embeddings or the vector store are down.
            try:
                logger.log_event(
                    "rag_upsert",
                    "warning",
                    message="RAG enrichment failed; continuing with verified evidence",
                    error=f"{type(exc).__name__}: {exc}"[:500],
                )
            except Exception:
                pass
