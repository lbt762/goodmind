"""Offline regression checks for search deadlines and concurrency limits."""

import asyncio
import os
import sys
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ingest  # noqa: E402
import src.rag_enhance as rag_enhance  # noqa: E402
from src.search.adapters import BraveSearchAdapter  # noqa: E402
from src.search.rerank import _safe_adapter_search, search_with_diagnostics  # noqa: E402


class _SlowAdapter:
    name = "slow"

    async def search(self, query, top_k, client=None):
        await asyncio.sleep(60)
        return []


class _ConcurrencyProbeAdapter:
    name = "probe"

    def __init__(self) -> None:
        self.active = 0
        self.peak = 0

    async def search(self, query, top_k, client=None):
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            await asyncio.sleep(0.03)
            return [{
                "title": query,
                "url": f"https://example.test/{query}",
                "snippet": "probe result",
            }]
        finally:
            self.active -= 1


class _HeartbeatRagLLM:
    async def astream(self, messages, **kwargs):
        from langchain_core.messages import AIMessageChunk

        while True:
            await asyncio.sleep(0.005)
            yield AIMessageChunk(content="")


async def test_adapter_deadline() -> None:
    started = time.monotonic()
    run = await _safe_adapter_search(
        _SlowAdapter(),
        "deadline",
        1,
        None,  # type: ignore[arg-type]
        timeout_seconds=0.03,
    )
    elapsed = time.monotonic() - started

    assert run["results"] == []
    assert run["error"].startswith("TimeoutError:")
    assert elapsed < 0.5, elapsed


async def test_adapter_concurrency_limit() -> None:
    adapter = _ConcurrencyProbeAdapter()
    semaphore = asyncio.Semaphore(2)
    runs = await asyncio.gather(*(
        _safe_adapter_search(
            adapter,
            f"q{i}",
            1,
            None,  # type: ignore[arg-type]
            semaphore=semaphore,
            timeout_seconds=1,
        )
        for i in range(7)
    ))

    assert adapter.peak == 2
    assert all(run["error"] is None for run in runs)


async def test_brave_web_fallback_respects_request_budget() -> None:
    fallback = _ConcurrencyProbeAdapter()
    fallback.name = "duckduckgo"
    query = "Python programming"
    reserved: list[str] = []
    http_status = 200
    budget = 2

    async def reserve(adapter: str) -> bool:
        if len(reserved) >= budget:
            return False
        reserved.append(adapter)
        return True

    def response(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "api.search.brave.com"
        assert request.headers["X-Subscription-Token"] == "test-token"
        assert request.url.params["q"] == query
        return httpx.Response(http_status, json={"web": {"results": [
            {"title": query, "url": "https://python.example/tutorial", "description": "A programming tutorial."},
            {"title": query, "url": "http://127.0.0.1/", "description": "A non-public result."},
        ]}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(response)) as client:
        with patch("src.search.rerank._get_adapters", return_value=[BraveSearchAdapter("test-token"), fallback]):
            options = {"client": client, "mode": "web", "probe_urls": False, "reserve_request": reserve}
            results, diagnostics = await search_with_diagnostics(query, **options)
            assert [item["url"] for item in results] == ["https://python.example/tutorial"]
            assert reserved == ["brave"]
            assert diagnostics["adapters"][0]["result_count"] == 1

            http_status = 429
            reserved.clear()
            results, diagnostics = await search_with_diagnostics(query, **options)
            assert len(results) == 1 and reserved == ["brave", "duckduckgo"]
            assert diagnostics["adapters"][0]["retryable"]

            budget = 1
            reserved.clear()
            results, diagnostics = await search_with_diagnostics(query, **options)
            assert not results and reserved == ["brave"]
            assert diagnostics["adapters"][1]["budget_exhausted"]


async def test_seed_query_concurrency_limit() -> None:
    original_search_raw = ingest._search_raw
    active = 0
    peak = 0
    forwarded_timeouts: list[float] = []

    async def fake_search_raw(
        query: str,
        top_k: int,
        *,
        adapter_timeout_seconds: float,
    ) -> list[dict[str, Any]]:
        nonlocal active, peak
        forwarded_timeouts.append(adapter_timeout_seconds)
        active += 1
        peak = max(peak, active)
        try:
            await asyncio.sleep(0.03)
            return [{"url": f"https://example.test/{query}"}]
        finally:
            active -= 1

    try:
        ingest._search_raw = fake_search_raw
        batches = await ingest._run_seed_searches(
            [f"q{i}" for i in range(9)],
            3,
            max_concurrent=3,
            adapter_timeout_seconds=0.75,
        )
    finally:
        ingest._search_raw = original_search_raw

    assert peak == 3
    assert len(batches) == 9
    assert forwarded_timeouts == [0.75] * 9


async def test_rag_call_has_wall_clock_timeout() -> None:
    original_llm = rag_enhance._llm
    original_timeout = os.environ.get("RAG_LLM_TIMEOUT_SECONDS")
    query = "bounded RAG helper call"
    started = time.monotonic()
    try:
        rag_enhance._llm = _HeartbeatRagLLM()
        os.environ["RAG_LLM_TIMEOUT_SECONDS"] = "0.04"
        result = await rag_enhance.generate_hyde_document(query)
    finally:
        rag_enhance._llm = original_llm
        if original_timeout is None:
            os.environ.pop("RAG_LLM_TIMEOUT_SECONDS", None)
        else:
            os.environ["RAG_LLM_TIMEOUT_SECONDS"] = original_timeout

    assert result == query
    assert time.monotonic() - started < 0.5


async def run_tests() -> None:
    await test_adapter_deadline()
    await test_adapter_concurrency_limit()
    await test_brave_web_fallback_respects_request_budget()
    await test_seed_query_concurrency_limit()
    await test_rag_call_has_wall_clock_timeout()
    print("Search deadline and concurrency-limit tests passed")


if __name__ == "__main__":
    asyncio.run(run_tests())
