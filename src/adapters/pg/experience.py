"""PostgreSQL experience adapter — run-outcome learning per user."""

from __future__ import annotations

import json
import time
from typing import Any

from src.constants import MAX_RECENT_RUNS, EXPECTED_DAILY_PROVIDER_CALLS

MIN_RUNS_FOR_RULES = 3
_RECENT_WINDOW_SECS = 86400


class PgExperience:
    def __init__(self, pool, user_id: str) -> None:
        self._pool = pool
        self._user_id = user_id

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
                self._user_id, kind, limit,
            )
        return [json.loads(r["data"]) for r in rows]

    # Sync wrappers — experience methods are called synchronously from policy
    def _run_sync(self, coro):
        import asyncio
        loop = asyncio.get_event_loop()
        return loop.run_until_complete(coro)

    def record_run(
        self,
        run_id: str,
        perspectives: list[dict],
        reports: list[dict],
        evidence_count: int,
        success: bool,
        error: str = "",
    ) -> None:
        entry = {
            "run_id": run_id,
            "timestamp": time.time(),
            "success": success,
            "error": error,
            "evidence_count": evidence_count,
            "perspective_count": len(perspectives),
            "report_quality": [
                {
                    "perspective": r.get("perspective", ""),
                    "provider": next(
                        (p.get("provider", "gpt") for p in perspectives
                         if p.get("name") == r.get("perspective")), "gpt",
                    ),
                    "word_count": r.get("word_count", 0),
                    "eid_count": r.get("eid_count", 0),
                    "is_thin": r.get("is_thin", False),
                }
                for r in reports
            ],
        }
        self._run_sync(self._insert("run", entry))

    def record_provider_failure(
        self, provider: str, node: str, error_type: str,
    ) -> None:
        self._run_sync(self._insert("provider_failure", {
            "provider": provider,
            "node": node,
            "error_type": error_type,
            "timestamp": time.time(),
        }))

    def record_thin_report(
        self, perspective: str, provider: str, evidence_count: int,
    ) -> None:
        self._run_sync(self._insert("thin_report", {
            "perspective": perspective,
            "provider": provider,
            "evidence_count": evidence_count,
            "timestamp": time.time(),
        }))

    def get_provider_reliability(self, provider: str) -> float:
        failures = self._run_sync(self._fetch("provider_failure", limit=100))
        cutoff = time.time() - _RECENT_WINDOW_SECS
        recent = [
            f for f in failures
            if f.get("provider") == provider and f.get("timestamp", 0) > cutoff
        ]
        if not recent:
            return 1.0
        return max(0.1, 1.0 - len(recent) / EXPECTED_DAILY_PROVIDER_CALLS)

    def get_min_evidence_for_quality(self) -> int:
        patterns = self._run_sync(self._fetch("thin_report", limit=100))
        if len(patterns) < MIN_RUNS_FOR_RULES:
            return 0
        counts = sorted(p.get("evidence_count", 0) for p in patterns)
        idx = int(len(counts) * 0.75)
        return counts[idx] if idx < len(counts) else 0

    def analyze_run(self, run_id: str) -> list[str]:
        all_runs = self._run_sync(self._fetch("run", limit=MAX_RECENT_RUNS))
        target = next((r for r in all_runs if r.get("run_id") == run_id), None)
        if target is None:
            return []
        prior = [r for r in all_runs if r.get("run_id") != run_id and r.get("success")]
        if len(prior) < 2:
            return []

        suggestions: list[str] = []
        avg_evidence = sum(r["evidence_count"] for r in prior) / len(prior)
        if target["evidence_count"] < avg_evidence * 0.7:
            pct = int((1 - target["evidence_count"] / avg_evidence) * 100)
            suggestions.append(
                f"Evidence count ({target['evidence_count']}) is {pct}% below average "
                f"({avg_evidence:.0f}). Consider adding more search adapters."
            )
        return suggestions

    def get_unreliable_providers(self, threshold: float = 0.5) -> list[str]:
        failures = self._run_sync(self._fetch("provider_failure", limit=200))
        providers = {f.get("provider") for f in failures if f.get("provider")}
        return [p for p in providers if self.get_provider_reliability(p) < threshold]
