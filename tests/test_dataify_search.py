"""Offline checks for the Dataify Google search adapter."""

import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.search.adapters import (  # noqa: E402
    DataifyGoogleSearchAdapter,
    DataifyGoogleScholarAdapter,
    _extract_dataify_results,
    _extract_dataify_scholar_results,
    build_search_adapters,
)


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self):
        return self._payload


class _FakeClient:
    def __init__(self, payload):
        self.payload = payload
        self.requests = []

    async def post(self, url, *, headers, data):
        self.requests.append({
            "url": url,
            "headers": headers,
            "data": data,
        })
        return _FakeResponse(self.payload)


def test_extracts_wrapped_google_results() -> None:
    inner = {
        "organic": [
            {
                "title": "Paper with snippet",
                "link": "https://example.com/paper",
                "snippet": "A direct abstract excerpt.",
            },
            {
                "title": "Paper with publication metadata",
                "resources": [{"link": "https://example.com/paper.pdf"}],
                "publication_info": {
                    "summary": "A. Researcher - Example Journal, 2026",
                },
            },
            {
                "title": "Relative Google redirect",
                "link": "/goto?url=opaque-token",
                "snippet": "A result using Dataify's relative Google link.",
            },
            {"title": "Missing URL", "snippet": "Ignored"},
        ],
    }
    payload = {"code": 200, "data": json.dumps({"result": inner})}

    results = _extract_dataify_results(payload)

    assert results == [
        {
            "title": "Paper with snippet",
            "url": "https://example.com/paper",
            "snippet": "A direct abstract excerpt.",
        },
        {
            "title": "Paper with publication metadata",
            "url": "https://example.com/paper.pdf",
            "snippet": "A. Researcher - Example Journal, 2026",
        },
    ]


def test_prefers_direct_link_over_google_redirect_url() -> None:
    results = _extract_dataify_results({
        "organic": [{
            "title": "Direct paper",
            "url": "https://www.google.com/url?url=opaque-token",
            "link": "https://arxiv.org/abs/2501.00001",
            "redirect_link": "https://www.google.com/url?url=another-token",
            "snippet": "A directly addressable academic paper.",
        }],
    })

    assert results == [{
        "title": "Direct paper",
        "url": "https://arxiv.org/abs/2501.00001",
        "snippet": "A directly addressable academic paper.",
    }]


def test_strips_dataify_highlight_suffix_from_result_links() -> None:
    # Dataify has returned Google-highlighted links with the title fragment
    # appended after a colon.  That suffix makes a valid arXiv URL look like a
    # 404 during source verification unless it is removed at ingestion time.
    results = _extract_dataify_results({
        "organic": [
            {
                "title": "SWE-bench",
                "link": "https://arxiv.org/abs/2310.06770:Q<b>SWE</b>-<b>bench</b>",
                "snippet": "A benchmark paper.",
            },
            {
                "title": "Agent isolation",
                "link": "https://arxiv.org/html/2603.09002v2:FSecurity",
                "snippet": "A systems paper.",
            },
            {
                "title": "OpenReview paper",
                "link": "https://openreview.net/forum?id=t8Okk2PRWU:8MLRC-Bench",
                "snippet": "A reviewed paper.",
            },
        ],
    })
    assert [item["url"] for item in results] == [
        "https://arxiv.org/abs/2310.06770",
        "https://arxiv.org/html/2603.09002v2",
        "https://openreview.net/forum?id=t8Okk2PRWU",
    ]


def test_business_error_is_not_treated_as_empty_results() -> None:
    try:
        _extract_dataify_results({
            "code": 400,
            "data": "validation failed",
        })
    except RuntimeError as exc:
        assert "code=400" in str(exc)
        assert "validation failed" in str(exc)
    else:
        raise AssertionError("Expected a Dataify business error")


async def test_adapter_sends_google_form() -> None:
    client = _FakeClient({
        "organic": [{
            "title": "Temporal Graph Networks",
            "link": "https://example.com/tgn",
            "snippet": "A temporal graph learning paper.",
        }],
    })
    adapter = DataifyGoogleSearchAdapter(
        api_key="test-token",
        endpoint="https://example.test/request",
    )

    results = await adapter.search(
        "temporal graph learning",
        7,
        client=client,
    )

    assert len(results) == 1
    assert len(client.requests) == 1
    request = client.requests[0]
    assert request["url"] == "https://example.test/request"
    assert request["headers"]["Authorization"] == "Bearer test-token"
    assert request["data"] == {
        "engine": "google",
        "q": "temporal graph learning",
        "json": "1",
        "google_domain": "google.com",
        "device": "desktop",
    }


def test_legacy_scholar_names_remain_compatible() -> None:
    assert DataifyGoogleScholarAdapter is DataifyGoogleSearchAdapter
    assert _extract_dataify_scholar_results is _extract_dataify_results


def test_configured_dataify_does_not_implicitly_enable_free_adapters() -> None:
    env_keys = (
        "BRAVE_SEARCH_API_KEY",
        "BING_API_KEY",
        "SEARCH_ENDPOINT",
        "GROK_API_KEY",
        "DATAIFY_API_KEY",
        "SEARCH_INCLUDE_FREE_ADAPTERS",
    )
    original = {key: os.environ.get(key) for key in env_keys}
    try:
        for key in env_keys:
            os.environ.pop(key, None)
        os.environ["DATAIFY_API_KEY"] = "test-token"

        assert [adapter.name for adapter in build_search_adapters()] == [
            "dataify_google",
        ]

        os.environ["SEARCH_INCLUDE_FREE_ADAPTERS"] = "1"
        assert [adapter.name for adapter in build_search_adapters()] == [
            "dataify_google",
            "arxiv",
            "crossref",
            "duckduckgo",
            "semantic_scholar",
        ]
    finally:
        for key, value in original.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


if __name__ == "__main__":
    test_extracts_wrapped_google_results()
    test_prefers_direct_link_over_google_redirect_url()
    test_business_error_is_not_treated_as_empty_results()
    asyncio.run(test_adapter_sends_google_form())
    test_legacy_scholar_names_remain_compatible()
    test_configured_dataify_does_not_implicitly_enable_free_adapters()
    print("Dataify Google adapter tests passed")
