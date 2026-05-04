"""File-based experience adapter — JSON file per user.

user_id="default" → experience.json at project root (backward compat).
Other users → data/users/{user_id}/experience.json
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from src.constants import (
    MAX_PROVIDER_FAILURES,
    MAX_RECENT_RUNS,
    MAX_RETAINED_RUNS,
    MAX_THIN_REPORT_PATTERNS,
    MIN_REPORT_WORD_COUNT,
    EXPECTED_DAILY_PROVIDER_CALLS,
)

_PROJECT_ROOT = Path(__file__).resolve().parents[3]

MIN_RUNS_FOR_RULES = 3


def _resolve_path(user_id: str) -> Path:
    if user_id == "default":
        return _PROJECT_ROOT / "experience.json"
    return _PROJECT_ROOT / "data" / "users" / user_id / "experience.json"


class FileExperience:
    """Persistent run-outcome store backed by a local JSON file."""

    def __init__(self, user_id: str = "default") -> None:
        self.path = _resolve_path(user_id)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.data: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        if self.path.exists():
            try:
                return json.loads(self.path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                pass
        return {"runs": [], "provider_failures": {}, "thin_report_patterns": []}

    def _save(self) -> None:
        self.data["runs"] = self.data["runs"][-MAX_RETAINED_RUNS:]
        self.path.write_text(
            json.dumps(self.data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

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
                         if p.get("name") == r.get("perspective")),
                        "gpt",
                    ),
                    "word_count": r.get("word_count", 0),
                    "eid_count": r.get("eid_count", 0),
                    "is_thin": r.get("is_thin", False),
                }
                for r in reports
            ],
        }
        self.data["runs"].append(entry)
        self._save()

    def record_provider_failure(
        self, provider: str, node: str, error_type: str,
    ) -> None:
        failures = self.data.setdefault("provider_failures", {})
        history = failures.setdefault(provider, [])
        history.append({
            "timestamp": time.time(),
            "node": node,
            "error_type": error_type,
        })
        failures[provider] = history[-MAX_PROVIDER_FAILURES:]
        self._save()

    def record_thin_report(
        self, perspective: str, provider: str, evidence_count: int,
    ) -> None:
        self.data.setdefault("thin_report_patterns", []).append({
            "timestamp": time.time(),
            "perspective": perspective,
            "provider": provider,
            "evidence_count": evidence_count,
        })
        self.data["thin_report_patterns"] = self.data["thin_report_patterns"][-MAX_THIN_REPORT_PATTERNS:]
        self._save()

    def get_provider_reliability(self, provider: str) -> float:
        failures = self.data.get("provider_failures", {}).get(provider, [])
        if not failures:
            return 1.0
        cutoff = time.time() - 86400
        recent = [f for f in failures if f.get("timestamp", 0) > cutoff]
        if not recent:
            return 1.0
        return max(0.1, 1.0 - len(recent) / EXPECTED_DAILY_PROVIDER_CALLS)

    def get_min_evidence_for_quality(self) -> int:
        patterns = self.data.get("thin_report_patterns", [])
        if len(patterns) < MIN_RUNS_FOR_RULES:
            return 0
        evidence_counts = sorted(p.get("evidence_count", 0) for p in patterns)
        idx = int(len(evidence_counts) * 0.75)
        return evidence_counts[idx] if idx < len(evidence_counts) else 0

    def analyze_run(self, run_id: str) -> list[str]:
        runs = self.data.get("runs", [])
        target = next((r for r in runs if r["run_id"] == run_id), None)
        if target is None:
            return []
        prior = [r for r in runs if r["run_id"] != run_id and r["success"]]
        if len(prior) < 2:
            return []

        suggestions: list[str] = []
        avg_evidence = sum(r["evidence_count"] for r in prior) / len(prior)
        if target["evidence_count"] < avg_evidence * 0.7:
            pct = int((1 - target["evidence_count"] / avg_evidence) * 100)
            suggestions.append(
                f"Evidence count ({target['evidence_count']}) is {pct}% below "
                f"average ({avg_evidence:.0f}). Consider adding more search adapters."
            )

        report_quality = target.get("report_quality", [])
        thin_count = sum(1 for r in report_quality if r.get("is_thin"))
        if thin_count > 0:
            avg_thin = sum(
                sum(1 for rr in r.get("report_quality", []) if rr.get("is_thin"))
                for r in prior
            ) / len(prior)
            if thin_count > avg_thin + 0.5:
                pct = thin_count / max(1, len(report_quality)) * 100
                suggestions.append(
                    f"{thin_count}/{len(report_quality)} reports flagged thin ({pct:.0f}%). "
                    "Topic may need more specific search queries."
                )

        if not target["success"]:
            suggestions.append(self._failure_suggestion(target))

        for rq in report_quality:
            if rq.get("is_thin") and rq.get("word_count", 0) < MIN_REPORT_WORD_COUNT:
                suggestions.append(
                    f"Provider '{rq.get('provider')}' produced very short report for "
                    f"'{rq['perspective']}' ({rq['word_count']} words)."
                )

        return suggestions

    def get_unreliable_providers(self, threshold: float = 0.5) -> list[str]:
        return [
            p for p in self.data.get("provider_failures", {})
            if self.get_provider_reliability(p) < threshold
        ]

    def _failure_suggestion(self, target: dict[str, Any]) -> str:
        error = str(target.get("error") or "unknown")
        if _looks_like_provider_error(error) or self._has_recent_provider_failures():
            return (
                f"Run failed: {error}. "
                "Check provider reliability and API limits."
            )
        if error == "no final_plan":
            return (
                "Run failed: no final_plan. Check workspace convergence logs, "
                "open quality blockers, and controller routing before changing "
                "provider/API settings."
            )
        return f"Run failed: {error}."

    def _has_recent_provider_failures(self) -> bool:
        cutoff = time.time() - 86400
        return any(
            failure.get("timestamp", 0) > cutoff
            for history in self.data.get("provider_failures", {}).values()
            for failure in history
        )


def _looks_like_provider_error(error: str) -> bool:
    lowered = error.lower()
    return any(
        marker in lowered
        for marker in (
            "api",
            "quota",
            "rate limit",
            "429",
            "timeout",
            "connection error",
            "overloaded",
            "provider",
        )
    )
