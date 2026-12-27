import asyncio
import json
import os
import re
from html import unescape
from threading import Lock
from time import monotonic
from typing import Any, Literal, Protocol
from urllib.parse import parse_qs, quote, unquote, urlparse
from xml.etree import ElementTree

import httpx

from src.config import DEFAULT_GROK_SEARCH_MODEL
from src.constants import DDGS_SEARCH_TIMEOUT_SECONDS
from src.project import load_project_config
from src.security import is_safe_url
from src.utils import clean_text, normalize_openai_base_url, query_tokens


SearchMode = Literal["auto", "academic", "web"]


class SearchAdapter(Protocol):
    name: str

    async def search(self, query: str, top_k: int, client: httpx.AsyncClient | None = None) -> list[dict[str, str]]: ...


class BraveSearchAdapter:
    name = "brave"
    endpoint = "https://api.search.brave.com/res/v1/web/search"

    def __init__(self, api_key: str) -> None:
        self.api_key = api_key

    async def search(self, query: str, top_k: int, client: httpx.AsyncClient | None = None) -> list[dict[str, str]]:
        count = max(1, min(top_k, 20))
        c = client or httpx.AsyncClient(timeout=15)
        try:
            response = await c.get(
                self.endpoint,
                params={"q": query, "count": count, "text_decorations": "false", "extra_snippets": "false"},
                headers={"X-Subscription-Token": self.api_key}, follow_redirects=False,
            )
            response.raise_for_status()
            results = parse_search_payload(response.json().get("web", {}).get("results", []))
            return [item for item in results if is_safe_url(item["url"]) and "@" not in urlparse(item["url"]).netloc][:count]
        finally:
            if client is None:
                await c.aclose()


_ATOM = {"atom": "http://www.w3.org/2005/Atom"}
_ARXIV_ID = re.compile(r"(\d{4}\.\d{4,5}|[a-z.-]+/\d{7})(v\d+)?", re.IGNORECASE)


class ArxivSearchAdapter:
    name = "arxiv"
    endpoint = "https://export.arxiv.org/api/query"
    _request_lock = Lock()
    _next_request_at = 0.0

    async def search(self, query: str, top_k: int, client: httpx.AsyncClient | None = None) -> list[dict[str, str]]:
        count = max(1, min(top_k, 20))
        explicit_id = re.search(rf"\barxiv\s*:?\s*({_ARXIV_ID.pattern})\b", query, flags=re.IGNORECASE)
        identifier = _ARXIV_ID.fullmatch(explicit_id.group(1) if explicit_id else query)
        params: dict[str, str | int] = {"max_results": count}
        if identifier:
            params["id_list"] = identifier.group()
        else:
            terms = re.findall(r"[^\W_]+", re.sub(r"\barxiv\b", " ", query, flags=re.IGNORECASE))
            if not terms:
                return []
            phrase = " ".join(terms)
            expression = f'ti:"{phrase}"'
            if len(terms) >= 4:
                title = " ".join(terms[:-1])
                expression += f' OR (ti:"{title}" AND au:"{terms[-1]}")'
            params["search_query"] = expression
        c = client or httpx.AsyncClient(timeout=15)
        try:
            # arXiv permits one connection and one request per three seconds.
            # Share the limit across adapters used by graph, ingest and Agent calls.
            while not self._request_lock.acquire(blocking=False):
                await asyncio.sleep(0.1)
            try:
                await asyncio.sleep(max(0.0, self._next_request_at - monotonic()))
                ArxivSearchAdapter._next_request_at = monotonic() + 3
                response = await c.get(self.endpoint, params=params, follow_redirects=False)
            finally:
                self._request_lock.release()
            response.raise_for_status()
            results = []
            for entry in ElementTree.fromstring(response.content).findall("atom:entry", _ATOM):
                source = entry.findtext("atom:id", default="", namespaces=_ATOM).strip()
                path = urlparse(source).path
                if path == "/api/errors":
                    raise ValueError("arXiv returned an API error.")
                article = _ARXIV_ID.fullmatch(path.removeprefix("/abs/"))
                title = clean_text(entry.findtext("atom:title", namespaces=_ATOM))
                abstract = clean_text(entry.findtext("atom:summary", namespaces=_ATOM))
                if article and title:
                    article_id = article.group() if identifier and identifier.group(2) else article.group(1)
                    authors = ", ".join(
                        clean_text(author.findtext("atom:name", namespaces=_ATOM))
                        for author in entry.findall("atom:author", _ATOM)[:3]
                    )
                    metadata = f"arXiv {article_id}. {authors}." if authors else f"arXiv {article_id}."
                    results.append({
                        "title": title,
                        "url": f"https://arxiv.org/abs/{article_id}",
                        "snippet": f"{metadata} {abstract}".strip(),
                    })
            return results[:count]
        finally:
            if client is None:
                await c.aclose()


class CrossrefSearchAdapter:
    name = "crossref"
    endpoint = "https://api.crossref.org/works"
    _doi_pattern = re.compile(r"10\.\d{4,9}/\S+")

    async def search(self, query: str, top_k: int, client: httpx.AsyncClient | None = None) -> list[dict[str, str]]:
        count = max(1, min(top_k, 20))
        identifier = re.sub(r"^(?:doi:\s*|https?://(?:dx\.)?doi\.org/)", "", query, flags=re.IGNORECASE)
        by_doi = self._doi_pattern.fullmatch(identifier)
        c = client or httpx.AsyncClient(timeout=15)
        try:
            if by_doi:
                response = await c.get(f"{self.endpoint}/{quote(identifier, safe='/')}", follow_redirects=False)
                if response.status_code == 404:
                    return []
                response.raise_for_status()
                records = [response.json()["message"]]
            else:
                response = await c.get(
                    self.endpoint,
                    params={"query.bibliographic": query, "rows": count,
                            "select": "title,DOI,abstract,container-title,publisher"},
                    follow_redirects=False,
                )
                response.raise_for_status()
                records = response.json()["message"]["items"]
            results = []
            for item in records:
                doi = str(item.get("DOI") or "").strip().lower()
                title = clean_text(next(iter(item.get("title") or []), ""))
                if not title or not self._doi_pattern.fullmatch(doi):
                    continue
                abstract = clean_text(unescape(re.sub(r"<[^>]*>", " ", item.get("abstract") or "")))
                venue = clean_text(next(iter(item.get("container-title") or []), "") or item.get("publisher"))
                metadata = f"Published in {venue}. DOI {doi}." if venue else f"DOI {doi}."
                results.append({"title": title, "url": f"https://doi.org/{quote(doi, safe='/')}",
                                "snippet": abstract or metadata})
            return results[:count]
        finally:
            if client is None:
                await c.aclose()


# ---------------------------------------------------------------------------
# Bing
# ---------------------------------------------------------------------------
class BingSearchAdapter:
    name = "bing"

    def __init__(self, api_key: str, endpoint: str | None = None) -> None:
        self.api_key = api_key
        self.endpoint = endpoint or "https://api.bing.microsoft.com/v7.0/search"

    async def search(self, query: str, top_k: int, client: httpx.AsyncClient | None = None) -> list[dict[str, str]]:
        headers = {"Ocp-Apim-Subscription-Key": self.api_key}
        params = {
            "q": query,
            "count": max(1, min(top_k, 20)),
            "responseFilter": "Webpages",
        }
        c = client or httpx.AsyncClient(timeout=30)
        try:
            resp = await c.get(self.endpoint, headers=headers, params=params)
            resp.raise_for_status()
            return _extract_bing_results(resp.json())
        finally:
            if client is None:
                await c.aclose()


def _extract_bing_results(payload: dict) -> list[dict[str, str]]:
    values = payload.get("webPages", {}).get("value", [])
    sources: list[dict[str, str]] = []
    for item in values:
        src = {
            "title": clean_text(item.get("name")),
            "url": clean_text(item.get("url"), limit=500),
            "snippet": clean_text(item.get("snippet")),
        }
        if src["title"] and src["url"] and src["snippet"]:
            sources.append(src)
    return sources


# ---------------------------------------------------------------------------
# Generic HTTP
# ---------------------------------------------------------------------------
class HttpSearchAdapter:
    name = "http"

    def __init__(self, endpoint: str) -> None:
        self.endpoint = endpoint

    async def search(self, query: str, top_k: int, client: httpx.AsyncClient | None = None) -> list[dict[str, str]]:
        params = {"q": query, "query": query, "top_k": top_k, "k": top_k}
        c = client or httpx.AsyncClient(timeout=30)
        try:
            resp = await c.get(self.endpoint, params=params)
            resp.raise_for_status()
            return parse_search_payload(resp.json())
        finally:
            if client is None:
                await c.aclose()


# ---------------------------------------------------------------------------
# Grok (LLM-powered search)
# ---------------------------------------------------------------------------
class GrokSearchAdapter:
    name = "grok"

    def __init__(self, api_key: str, base_url: str, model_id: str) -> None:
        self.api_key = api_key
        self.base_url = base_url
        self.model_id = model_id

    def _fallback_results(self, query: str, top_k: int) -> list[dict[str, str]]:
        tokens = set(query_tokens(query))
        search_cfg = load_project_config().get("search", {})
        fallback = search_cfg.get("fallback_sources", [])

        def score(item: dict[str, str]) -> float:
            text = f"{item.get('title', '')} {item.get('snippet', '')}".lower()
            return float(sum(1 for t in tokens if t in text))

        ranked = sorted(fallback, key=score, reverse=True)
        return [dict(item) for item in ranked[: max(1, min(top_k, len(ranked)))]]

    async def search(self, query: str, top_k: int, client: httpx.AsyncClient | None = None) -> list[dict[str, str]]:
        normalized = normalize_openai_base_url(self.base_url).rstrip("/")
        endpoint = f"{normalized}/chat/completions"
        count = max(1, min(top_k, 20))
        prompt = (
            f"Search the web for: {query}\n"
            f"Return up to {count} results as JSON only.\n"
            "Schema:\n"
            '{\n  "results": [{"title":"...", "url":"https://...", "snippet":"..."}]\n}'
        )
        payload: dict[str, Any] = {
            "model": self.model_id,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": (
                    "You are a research assistant. Use your search tool to find real, current results. "
                    "Prioritize academic papers, technical documentation, official reports, and research blogs. "
                    "Exclude celebrity news, entertainment, social media gossip, and unrelated trending content. "
                    "Respond with strict JSON only, no markdown."
                )},
                {"role": "user", "content": prompt},
            ],
            "tools": [{"type": "web_search"}],
        }
        try:
            content = await _non_streaming_search(
                endpoint, payload, self.api_key, client,
            )
        except Exception:
            return self._fallback_results(query, top_k)

        if not content:
            return self._fallback_results(query, top_k)
        try:
            parsed = _parse_json_object(content)
        except Exception:
            return self._fallback_results(query, top_k)

        sources = parse_search_payload(parsed)
        if not sources and isinstance(parsed.get("sources"), list):
            sources = parse_search_payload({"results": parsed["sources"]})
        return sources[: max(1, min(top_k, 20))] or self._fallback_results(query, top_k)


# ---------------------------------------------------------------------------
# Dataify Google Search
# ---------------------------------------------------------------------------
_DATAIFY_ENDPOINT = "https://scraperapi.dataify.com/request"
_DATAIFY_RESULT_KEYS = (
    "organic_results",
    "scholar_results",
    "organic",
    "results",
)


class DataifyGoogleSearchAdapter:
    name = "dataify_google"

    def __init__(self, api_key: str, endpoint: str | None = None) -> None:
        self.api_key = api_key
        self.endpoint = endpoint or _DATAIFY_ENDPOINT

    async def search(
        self,
        query: str,
        top_k: int,
        client: httpx.AsyncClient | None = None,
    ) -> list[dict[str, str]]:
        count = max(1, min(top_k, 20))
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/x-www-form-urlencoded",
        }
        data = {
            "engine": "google",
            "q": query,
            "json": "1",
            "google_domain": "google.com",
            "device": "desktop",
        }
        c = client or httpx.AsyncClient(timeout=45)
        try:
            resp = await c.post(
                self.endpoint,
                headers=headers,
                data=data,
            )
            resp.raise_for_status()
            return _extract_dataify_results(resp.json())[:count]
        finally:
            if client is None:
                await c.aclose()


def _decode_dataify_json(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if not stripped:
        return value
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        return value


def _unwrap_dataify_payload(payload: Any) -> Any:
    current = _decode_dataify_json(payload)
    if not isinstance(current, dict) or "code" not in current:
        return current

    code = str(current.get("code", "")).strip()
    if code not in {"0", "200"}:
        detail_value = (
            current.get("message")
            or current.get("msg")
            or current.get("data")
            or "unknown error"
        )
        if not isinstance(detail_value, str):
            detail_value = json.dumps(detail_value, ensure_ascii=False)
        detail = clean_text(detail_value)
        raise RuntimeError(
            f"Dataify Google request failed (code={code}): {detail}"
        )
    return _decode_dataify_json(current.get("data", current))


def _find_dataify_result_items(payload: Any) -> list[dict[str, Any]]:
    current = _unwrap_dataify_payload(payload)
    if isinstance(current, list):
        return [item for item in current if isinstance(item, dict)]
    if not isinstance(current, dict):
        return []

    for key in _DATAIFY_RESULT_KEYS:
        items = _decode_dataify_json(current.get(key))
        if isinstance(items, list):
            return [item for item in items if isinstance(item, dict)]

    for key in ("result", "data", "response"):
        nested = current.get(key)
        if nested is not None and nested is not current:
            items = _find_dataify_result_items(nested)
            if items:
                return items
    return []


def _is_google_redirect_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    host = parsed.netloc.lower().split(":", 1)[0]
    return (
        (host == "google.com" or host.endswith(".google.com"))
        and parsed.path.lower() in {"/url", "/goto"}
    )


def _unwrap_plain_google_redirect(url: str) -> str:
    """Extract a direct URL only when Google exposes it as a plain parameter."""
    if not _is_google_redirect_url(url):
        return url
    try:
        params = parse_qs(urlparse(url).query)
    except ValueError:
        return ""
    for key in ("q", "url"):
        for value in params.get(key, []):
            candidate = clean_text(unquote(value), limit=500)
            if candidate.startswith(("https://", "http://")):
                return candidate
    return ""


def _dataify_result_url(item: dict[str, Any]) -> str:
    candidates: list[str] = []
    for value in (item.get("link"), item.get("url")):
        candidate = clean_text(value, limit=500)
        if candidate:
            candidates.append(candidate)
    resources = item.get("resources")
    if isinstance(resources, list):
        for resource in resources:
            if not isinstance(resource, dict):
                continue
            link = resource.get("link") or resource.get("url")
            if link:
                candidates.append(clean_text(link, limit=500))
    redirect = clean_text(item.get("redirect_link"), limit=500)
    if redirect:
        candidates.append(redirect)

    for candidate in candidates:
        candidate = _clean_dataify_url(candidate)
        if candidate.startswith("/"):
            candidate = f"https://www.google.com{candidate}"
        if not candidate.startswith(("https://", "http://")):
            continue
        direct = _unwrap_plain_google_redirect(candidate)
        if direct and not _is_google_redirect_url(direct):
            return direct
    return ""


_DATAIFY_HIGHLIGHT_MARKER_RE = re.compile(
    r"(?:<[^>]+>|\[|\]|\(|\)|=|\?|;|@|::|:[A-Z0-9])",
    re.IGNORECASE,
)


def _clean_dataify_url(value: Any) -> str:
    """Recover the canonical URL from Dataify's highlighted-link format.

    Dataify/Google occasionally serializes a result link as
    ``https://arxiv.org/abs/2310.06770:Q<b>SWE</b>-bench``: the text after the
    colon is a highlighted title fragment, not part of the URL.  Passing that
    string to URL verification turns a valid paper into a 404 and can remove
    nearly the entire evidence pool.  Keep normal ports/query strings intact,
    while trimming the known result-id/path forms and obvious highlight
    suffixes.
    """
    candidate = unescape(str(value or "")).strip()
    if not candidate:
        return ""

    # Remove whitespace/HTML tails first.  ``clean_text`` is deliberately not
    # used here because it converts internal whitespace and can hide the
    # separator we need to identify.
    candidate = re.split(r"[\s\"'<>]", candidate, maxsplit=1)[0]
    candidate = candidate.rstrip(".,;)")
    if not candidate.startswith(("https://", "http://", "/")):
        return candidate

    if candidate.startswith("/"):
        return candidate

    # A Google redirect may still be present; leave its query intact for the
    # existing redirect un-wrapper to process.
    try:
        parsed = urlparse(candidate)
    except ValueError:
        return candidate
    if not parsed.netloc:
        return candidate

    # Never split the scheme or a host port.  Only inspect colons in the path,
    # query, or fragment after the authority has ended.
    authority_end = candidate.find("/", len(parsed.scheme) + 3)
    if authority_end < 0:
        authority_end = len(candidate)
    split_start = authority_end

    # Known academic/search result URL shapes have stable terminal IDs.  This
    # handles suffixes such as ``:FSecurity`` that contain no HTML delimiter.
    known_prefixes = (
        r"https?://(?:www\.)?arxiv\.org/(?:abs|pdf|html)/"
        r"\d{4}\.\d{4,5}(?:v\d+)?(?:\.pdf)?",
        r"https?://(?:www\.)?researchgate\.net/publication/\d+_[^:]+",
        r"https?://(?:www\.)?sciencedirect\.com/article/pii/[A-Za-z0-9]+",
        r"https?://(?:www\.)?preprints\.org/manuscript/[0-9.]+",
        r"https?://(?:www\.)?openreview\.net/forum\?id=[^:&]+",
    )
    for pattern in known_prefixes:
        match = re.match(pattern, candidate, flags=re.IGNORECASE)
        if match:
            return match.group(0).rstrip(".,;)")

    # Generic highlighted suffix: if a colon occurs after the authority and
    # the prefix is a plausible URL ending in an identifier/file extension,
    # trim only when the tail looks like Dataify markup.  This preserves
    # ordinary ``:8080`` ports and query values such as ``?label=a:b``.
    for index in range(split_start, len(candidate)):
        if candidate[index] != ":":
            continue
        prefix = candidate[:index]
        suffix = candidate[index + 1:]
        if not suffix or suffix.startswith(("/", "\\")):
            continue
        # A colon in the query/fragment is data, not the result separator.
        query_pos = min(
            [p for p in (candidate.find("?"), candidate.find("#")) if p >= 0]
            or [len(candidate)]
        )
        if index >= query_pos:
            continue
        try:
            prefix_parsed = urlparse(prefix)
        except ValueError:
            continue
        if not prefix_parsed.netloc or not prefix_parsed.path:
            continue
        tail_is_marker = bool(_DATAIFY_HIGHLIGHT_MARKER_RE.search(":" + suffix))
        prefix_looks_terminal = bool(
            prefix_parsed.path.lower().endswith((".pdf", ".html"))
            or re.search(r"(?:\d{4,}|v\d+)$", prefix_parsed.path)
            or "/publication/" in prefix_parsed.path.lower()
            or "/article/pii/" in prefix_parsed.path.lower()
        )
        if tail_is_marker and prefix_looks_terminal:
            return prefix.rstrip(".,;)")

    return candidate


def _dataify_result_snippet(item: dict[str, Any]) -> str:
    snippet = item.get("snippet") or item.get("description")
    if snippet:
        return clean_text(snippet)
    publication = item.get("publication_info")
    if isinstance(publication, dict):
        summary = publication.get("summary") or publication.get("description")
        if summary:
            return clean_text(summary)
        authors = publication.get("authors")
        if isinstance(authors, list):
            names = [
                author.get("name", "") if isinstance(author, dict) else str(author)
                for author in authors
            ]
            return clean_text(", ".join(name for name in names if name))
    publication_text = item.get("publication")
    if not isinstance(publication_text, str):
        publication_text = str(publication_text or "")
    return clean_text(publication_text)


def _extract_dataify_results(payload: Any) -> list[dict[str, str]]:
    sources: list[dict[str, str]] = []
    for item in _find_dataify_result_items(payload):
        src = {
            "title": clean_text(item.get("title")),
            "url": _dataify_result_url(item),
            "snippet": _dataify_result_snippet(item),
        }
        if src["title"] and src["url"] and src["snippet"]:
            sources.append(src)
    return sources


# Backward-compatible names for callers that imported the initial Scholar-only
# implementation before the adapter switched to Dataify's working Google engine.
DataifyGoogleScholarAdapter = DataifyGoogleSearchAdapter
_extract_dataify_scholar_results = _extract_dataify_results


# ---------------------------------------------------------------------------
# Semantic Scholar (free academic paper search, no API key required)
# ---------------------------------------------------------------------------
_S2_API = "https://api.semanticscholar.org/graph/v1/paper/search"


class SemanticScholarAdapter:
    name = "semantic_scholar"

    async def search(self, query: str, top_k: int, client: httpx.AsyncClient | None = None) -> list[dict[str, str]]:
        import asyncio
        count = max(1, min(top_k, 20))
        params = {
            "query": query,
            "limit": count,
            "fields": "title,url,abstract,year",
        }
        headers = {}
        s2_key = os.getenv("S2_API_KEY")
        if s2_key:
            headers["x-api-key"] = s2_key
        c = client or httpx.AsyncClient(timeout=15)
        try:
            for attempt in range(3):
                resp = await c.get(_S2_API, params=params, headers=headers)
                if resp.status_code == 429:
                    await asyncio.sleep(2 * (attempt + 1))
                    continue
                resp.raise_for_status()
                return _extract_s2_results(resp.json(), count)
            return []
        except Exception:
            return []
        finally:
            if client is None:
                await c.aclose()


def _extract_s2_results(payload: dict, top_k: int) -> list[dict[str, str]]:
    papers = payload.get("data", [])
    sources: list[dict[str, str]] = []
    for paper in papers[:top_k]:
        title = clean_text(paper.get("title"))
        abstract = clean_text(paper.get("abstract"))
        url = paper.get("url") or ""
        paper_id = paper.get("paperId", "")
        if not url and paper_id:
            url = f"https://www.semanticscholar.org/paper/{paper_id}"
        year = paper.get("year")
        snippet = abstract or ""
        if year and snippet:
            snippet = f"({year}) {snippet}"
        if title and url and snippet:
            sources.append({"title": title, "url": url, "snippet": snippet})
    return sources


# ---------------------------------------------------------------------------
# DuckDuckGo (free, no API key required)
# ---------------------------------------------------------------------------
def _ddgs_worker(
    send_conn: Any,
    query: str,
    count: int,
    timeout_seconds: float,
) -> None:
    """Run DDGS in a disposable process so stuck native threads can be killed."""
    try:
        from ddgs import DDGS

        raw = list(
            DDGS(timeout=max(1, int(timeout_seconds))).text(
                query,
                max_results=count,
                backend="duckduckgo",
            )
        )
        send_conn.send(("ok", raw))
    except BaseException as exc:  # process boundary: serialize only safe text
        try:
            send_conn.send(("error", f"{type(exc).__name__}: {exc}"))
        except Exception:
            pass
    finally:
        send_conn.close()


def _stop_process(process: Any) -> None:
    """Terminate a disposable worker without waiting on its stuck threads."""
    process.join(timeout=0.2)
    if not process.is_alive():
        return
    process.terminate()
    process.join(timeout=2)
    if process.is_alive() and hasattr(process, "kill"):
        process.kill()
        process.join(timeout=2)


def _run_ddgs_isolated(
    query: str,
    count: int,
    timeout_seconds: float,
) -> list[dict[str, Any]]:
    """Return DDGS results or raise after a real, process-enforced deadline."""
    import multiprocessing

    context = multiprocessing.get_context("spawn")
    recv_conn, send_conn = context.Pipe(duplex=False)
    process = context.Process(
        target=_ddgs_worker,
        args=(send_conn, query, count, timeout_seconds),
        name="ddgs-search",
        daemon=True,
    )
    started = False
    try:
        process.start()
        started = True
        send_conn.close()
        if not recv_conn.poll(timeout_seconds):
            raise TimeoutError(
                f"DuckDuckGo search exceeded {timeout_seconds:g}s hard timeout"
            )
        status, payload = recv_conn.recv()
        if status != "ok":
            raise RuntimeError(str(payload))
        if not isinstance(payload, list):
            return []
        return [item for item in payload if isinstance(item, dict)]
    finally:
        try:
            send_conn.close()
        except OSError:
            pass
        recv_conn.close()
        if started:
            _stop_process(process)


class DuckDuckGoAdapter:
    name = "duckduckgo"

    def __init__(
        self,
        timeout_seconds: float = DDGS_SEARCH_TIMEOUT_SECONDS,
    ) -> None:
        self._available = True
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        try:
            from ddgs import DDGS  # noqa: F401
        except ImportError:
            self._available = False

    def _sync_search(self, query: str, count: int) -> list[dict[str, str]]:
        raw = _run_ddgs_isolated(
            query,
            count,
            self.timeout_seconds,
        )
        sources: list[dict[str, str]] = []
        for item in raw:
            src = {
                "title": clean_text(item.get("title")),
                "url": clean_text(item.get("href"), limit=500),
                "snippet": clean_text(item.get("body")),
            }
            if src["title"] and src["url"] and src["snippet"]:
                sources.append(src)
        return sources

    async def search(self, query: str, top_k: int, client: httpx.AsyncClient | None = None) -> list[dict[str, str]]:
        if not self._available:
            return []
        import asyncio
        count = max(1, min(top_k, 20))
        return await asyncio.to_thread(self._sync_search, query, count)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def parse_search_payload(payload: Any) -> list[dict[str, str]]:
    if isinstance(payload, list):
        raw_items = payload
    elif isinstance(payload, dict):
        for key in ("results", "items"):
            if isinstance(payload.get(key), list):
                raw_items = payload[key]
                break
        else:
            values = payload.get("webPages", {})
            raw_items = values.get("value", []) if isinstance(values, dict) else []
    else:
        raw_items = []

    sources: list[dict[str, str]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        src = {
            "title": clean_text(item.get("title") or item.get("name")),
            "url": clean_text(item.get("url") or item.get("link"), limit=500),
            "snippet": clean_text(
                item.get("snippet") or item.get("body") or item.get("description"),
            ),
        }
        if src["title"] and src["url"] and src["snippet"]:
            sources.append(src)
    return sources


def build_search_adapters(mode: SearchMode = "auto") -> list[SearchAdapter]:
    academic: list[SearchAdapter] = [ArxivSearchAdapter(), CrossrefSearchAdapter()]
    if mode == "academic":
        return academic

    adapters: list[SearchAdapter] = []
    brave_key = os.getenv("BRAVE_SEARCH_API_KEY", "").strip()
    bing_key = os.getenv("BING_API_KEY")
    search_ep = os.getenv("SEARCH_ENDPOINT")
    grok_key = os.getenv("GROK_API_KEY")
    dataify_key = os.getenv("DATAIFY_API_KEY")

    if bing_key:
        adapters.append(BingSearchAdapter(api_key=bing_key, endpoint=os.getenv("BING_ENDPOINT")))
    if search_ep:
        adapters.append(HttpSearchAdapter(endpoint=search_ep))
    if grok_key:
        adapters.append(GrokSearchAdapter(
            api_key=grok_key,
            base_url=os.getenv("GROK_BASE_URL", "https://api.x.ai/v1"),
            model_id=os.getenv("GROK_SEARCH_MODEL") or os.getenv("GROK_MODEL_ID", DEFAULT_GROK_SEARCH_MODEL),
        ))
    if dataify_key:
        adapters.append(DataifyGoogleSearchAdapter(
            api_key=dataify_key,
            endpoint=os.getenv("DATAIFY_ENDPOINT"),
        ))

    include_free = os.getenv("SEARCH_INCLUDE_FREE_ADAPTERS", "").strip().lower() in {"1", "true", "yes", "on"}
    if mode == "web":
        primary = [BraveSearchAdapter(brave_key)] if brave_key else adapters
        return [*primary, DuckDuckGoAdapter()] if include_free else primary

    if brave_key:
        adapters.insert(0, BraveSearchAdapter(brave_key))
    if include_free:
        return [*adapters, *academic, DuckDuckGoAdapter(), SemanticScholarAdapter()]
    return adapters or academic


# ---------------------------------------------------------------------------
# Internal: streaming + JSON extraction for Grok adapter
# ---------------------------------------------------------------------------
def _extract_stream_piece(chunk: dict[str, Any]) -> str:
    choices = chunk.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    choice = choices[0] if isinstance(choices[0], dict) else {}
    delta = choice.get("delta") if isinstance(choice, dict) else {}
    if not isinstance(delta, dict):
        delta = {}

    content = delta.get("content")
    if content is None and isinstance(choice, dict):
        msg = choice.get("message")
        if isinstance(msg, dict):
            content = msg.get("content")

    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text") or item.get("content")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""


async def _collect_streaming_content(
    endpoint: str,
    payload: dict[str, Any],
    api_key: str,
    client: httpx.AsyncClient | None = None,
) -> str:
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    timeout = httpx.Timeout(connect=15.0, read=20.0, write=20.0, pool=20.0)
    content_parts: list[str] = []
    c = client or httpx.AsyncClient(timeout=timeout)
    try:
        async with c.stream("POST", endpoint, headers=headers, json=payload) as resp:
            resp.raise_for_status()
            ct = (resp.headers.get("content-type") or "").lower()
            if "text/event-stream" in ct:
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        continue
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    piece = _extract_stream_piece(chunk)
                    if piece:
                        content_parts.append(piece)
                return "".join(content_parts).strip()

            body = (await resp.aread()).decode("utf-8", errors="ignore").strip()
            if not body:
                return ""
            try:
                obj = json.loads(body)
            except json.JSONDecodeError:
                return body
            if isinstance(obj, dict):
                piece = _extract_stream_piece(obj)
                if piece:
                    return piece
            return body
    finally:
        if client is None:
            await c.aclose()


async def _non_streaming_search(
    endpoint: str,
    payload: dict[str, Any],
    api_key: str,
    client: httpx.AsyncClient | None = None,
) -> str:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    timeout = httpx.Timeout(30.0)
    c = client or httpx.AsyncClient(timeout=timeout)
    try:
        resp = await c.post(endpoint, headers=headers, json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        choices = data.get("choices", [])
        if choices:
            msg = choices[0].get("message", {})
            return msg.get("content", "")
        return ""
    finally:
        if client is None:
            await c.aclose()


def _parse_json_object(text: str) -> dict[str, Any]:
    content = (text or "").strip()
    if not content:
        raise ValueError("Empty content")
    try:
        parsed = json.loads(content)
        if isinstance(parsed, dict):
            return parsed
        if isinstance(parsed, list):
            return {"results": parsed}
    except json.JSONDecodeError:
        pass
    fence = re.search(r"```(?:json)?\s*([\[{].*?[\]}])\s*```", content, flags=re.DOTALL)
    if fence:
        parsed = json.loads(fence.group(1))
        if isinstance(parsed, list):
            return {"results": parsed}
        return parsed
    first_obj, last_obj = content.find("{"), content.rfind("}")
    first_arr, last_arr = content.find("["), content.rfind("]")
    if first_arr >= 0 and last_arr > first_arr and (first_obj < 0 or first_arr < first_obj):
        parsed = json.loads(content[first_arr : last_arr + 1])
        return {"results": parsed} if isinstance(parsed, list) else parsed
    if first_obj >= 0 and last_obj > first_obj:
        return json.loads(content[first_obj : last_obj + 1])
    raise ValueError("No JSON object found")
