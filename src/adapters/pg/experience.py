"""PostgreSQL experience adapter for run-outcome learning per user."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Coroutine
from typing import Any

from src.adapters.experience_common import (
    analyze_run as analyze_experience_run,
    build_provider_failure_entry,
    build_run_entry,
    build_thin_report_entry,
    min_evidence_for_quality,
    provider_reliability,
    recent_failures,
)
from src.constants import MAX_RECENT_RUNS

_MAX_CACHE_ITEMS = 200


class PgExperience:
    """ExperiencePort implementation backed by PostgreSQL.

    The public ExperiencePort is synchronous because policy/model-selection
    code calls it from both sync and async paths. To avoid nested event-loop
    failures, async construction preloads a small cache; runtime reads use the
    cache, and writes are available as explicit async methods for CLI use.
    """

    def __init__(self, pool, user_id: str) -> None:
        self._pool = pool
        self._user_id = user_id
        self._cache: dict[str, list[dict[str, Any]]] = {
            "run": [],
            "provider_failure": [],
            "thin_report": [],
        }

    async def load_cache(self) -> None:
        """Preload recent experience rows for synchronous policy lookups."""
        for kind, limit in (
            ("run", MAX_RECENT_RUNS),
            ("provider_failure", _MAX_CACHE_ITEMS),
            ("thin_report", _MAX_CACHE_ITEMS),
        ):
            self._cache[kind] = await self._fetch(kind, limit=limit)

    async def _insert(self, kind: str, data: dict[str, Any]) -> None:
        async with self._pool.acquire() as conn:
            await conn.execute(
                "INSERT INTO experience(user_id, run_id, kind, data) "
                "VALUES($1, $2, $3, $4::jsonb)",
                self._user_id,
                data.get("run_id", ""),
                kind,
                json.dumps(data, ensure_ascii=False),
            )

    async def _fetch(self, kind: str, limit: int = 200) -> list[dict[str, Any]]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT data FROM experience WHERE user_id=$1 AND kind=$2 "
                "ORDER BY recorded_at DESC LIMIT $3",
                self._user_id,
                kind,
                limit,
            )
        return [json.loads(r["data"]) if isinstance(r["data"], str) else dict(r["data"]) for r in rows]

    def _remember(self, kind: str, data: dict[str, Any]) -> None:
        history = self._cache.setdefault(kind, [])
        history.insert(0, data)
        del history[_MAX_CACHE_ITEMS:]

    def _run_sync_or_schedule(self, coro: Coroutine[Any, Any, Any]) -> Any:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)
        loop.create_task(coro)
        return None

    def _cached(self, kind: str, limit: int = 200) -> list[dict[str, Any]]:
        return list(self._cache.get(kind, []))[:limit]

    async def arecord_run(
        self,
        run_id: str,
        perspectives: list[dict],
        reports: list[dict],
        evidence_count: int,
        success: bool,
        error: str = "",
    ) -> None:
        entry = build_run_entry(
            run_id,
            perspectives,
            reports,
            evidence_count,
            success,
            error,
        )
        self._remember("run", entry)
        await self._insert("run", entry)

    def record_run(
        self,
        run_id: str,
        perspectives: list[dict],
        reports: list[dict],
        evidence_count: int,
        success: bool,
        error: str = "",
    ) -> None:
        entry = build_run_entry(
            run_id,
            perspectives,
            reports,
            evidence_count,
            success,
            error,
        )
        self._remember("run", entry)
        self._run_sync_or_schedule(self._insert("run", entry))

    async def arecord_provider_failure(
        self,
        provider: str,
        node: str,
        error_type: str,
    ) -> None:
        entry = build_provider_failure_entry(provider, node, error_type)
        self._remember("provider_failure", entry)
        await self._insert("provider_failure", entry)

    def record_provider_failure(
        self,
        provider: str,
        node: str,
        error_type: str,
    ) -> None:
        entry = build_provider_failure_entry(provider, node, error_type)
        self._remember("provider_failure", entry)
        self._run_sync_or_schedule(self._insert("provider_failure", entry))

    async def arecord_thin_report(
        self,
        perspective: str,
        provider: str,
        evidence_count: int,
    ) -> None:
        entry = build_thin_report_entry(perspective, provider, evidence_count)
        self._remember("thin_report", entry)
        await self._insert("thin_report", entry)

    def record_thin_report(
        self,
        perspective: str,
        provider: str,
        evidence_count: int,
    ) -> None:
        entry = build_thin_report_entry(perspective, provider, evidence_count)
        self._remember("thin_report", entry)
        self._run_sync_or_schedule(self._insert("thin_report", entry))

    def get_provider_reliability(self, provider: str) -> float:
        return provider_reliability(
            self._cached("provider_failure", limit=100),
            provider=provider,
        )

    def get_min_evidence_for_quality(self) -> int:
        return min_evidence_for_quality(self._cached("thin_report", limit=100))

    def analyze_run(self, run_id: str) -> list[str]:
        return analyze_experience_run(
            self._cached("run", limit=MAX_RECENT_RUNS),
            run_id=run_id,
            recent_provider_failures=recent_failures(
                self._cached("provider_failure", limit=200),
            ),
        )

    def get_unreliable_providers(self, threshold: float = 0.5) -> list[str]:
        failures = self._cached("provider_failure", limit=200)
        providers = {
            failure.get("provider")
            for failure in failures
            if failure.get("provider")
        }
        return [
            str(provider)
            for provider in providers
            if self.get_provider_reliability(str(provider)) < threshold
        ]
