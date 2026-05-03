import json
import os
import re
from typing import Any, Protocol

import httpx

from src.config import DEFAULT_GROK_SEARCH_MODEL
from src.project import load_project_config
from src.utils import clean_text, normalize_openai_base_url, query_tokens


class SearchAdapter(Protocol):
    name: str

    async def search(self, query: str, top_k: int, client: httpx.AsyncClient | None = None) -> list[dict[str, str]]: ...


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
class DuckDuckGoAdapter:
    name = "duckduckgo"

    def __init__(self) -> None:
        self._available = True
        try:
            from ddgs import DDGS  # noqa: F401
        except ImportError:
            self._available = False

    def _sync_search(self, query: str, count: int) -> list[dict[str, str]]:
        from ddgs import DDGS
        with DDGS() as ddgs:
            raw = list(ddgs.text(query, max_results=count))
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
        try:
            return await asyncio.to_thread(self._sync_search, query, count)
        except Exception:
            return []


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


def build_search_adapters() -> list[SearchAdapter]:
    adapters: list[SearchAdapter] = []
    bing_key = os.getenv("BING_API_KEY")
    search_ep = os.getenv("SEARCH_ENDPOINT")
    grok_key = os.getenv("GROK_API_KEY")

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
    # Free adapters: always enabled, no key needed
    adapters.append(DuckDuckGoAdapter())
    adapters.append(SemanticScholarAdapter())
    if not adapters:
        raise RuntimeError(
            "Set BING_API_KEY or SEARCH_ENDPOINT or GROK_API_KEY before running search."
        )
    return adapters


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
