from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.search.adapters import build_search_adapters


def test_build_search_adapters_routes_by_mode() -> None:
    with patch.dict("os.environ", {}, clear=True):
        assert [adapter.name for adapter in build_search_adapters()] == ["arxiv", "crossref"]
        assert build_search_adapters("web") == []
        with patch.dict("os.environ", {
            "BRAVE_SEARCH_API_KEY": "test-token", "SEARCH_ENDPOINT": "https://example.test/search",
            "SEARCH_INCLUDE_FREE_ADAPTERS": "1",
        }):
            assert [adapter.name for adapter in build_search_adapters("academic")] == ["arxiv", "crossref"]
            assert [adapter.name for adapter in build_search_adapters("web")] == ["brave", "duckduckgo"]


def test_pg_memory_sync_wrapper_rejects_running_event_loop() -> None:
    from src.adapters.pg.memory import _run_sync

    async def _noop() -> None:
        return None

    async def _run() -> None:
        coro = _noop()
        try:
            try:
                _run_sync(coro)
            except RuntimeError as exc:
                assert "active event loop" in str(exc)
            else:
                raise AssertionError("expected RuntimeError")
        finally:
            coro.close()

    asyncio.run(_run())
