"""Experience store — learn from historical runs to improve future behavior.

Records per-run outcomes (provider reliability, report quality, failure patterns)
and derives dynamic rules for the policy runtime.

Storage: JSON file at project root (experience.json), survives across runs.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

_DEFAULT_PATH = Path(__file__).resolve().parent.parent / "experience.json"

# Minimum runs before deriving dynamic rules
MIN_RUNS_FOR_RULES = 3


class ExperienceStore:
    """Persistent store for run outcomes and derived patterns."""

    def __init__(self, path: Path = _DEFAULT_PATH) -> None:
        self.path = path
        self.data: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        if self.path.exists():
            try:
                return json.loads(self.path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                pass
        return {
            "runs": [],
            "provider_failures": {},
            "thin_report_patterns": [],
        }

    def _save(self) -> None:
        # Keep last 50 runs to avoid unbounded growth
        self.data["runs"] = self.data["runs"][-50:]
        self.path.write_text(
            json.dumps(self.data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def record_run(
        self,
        run_id: str,
        perspectives: list[dict],
        reports: list[dict],
        evidence_count: int,
        success: bool,
        error: str = "",
    ) -> None:
        """Record a completed (or failed) run's key metrics."""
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
        """Record a provider failure (timeout, 500, rate limit, etc.)."""
        key = provider
        failures = self.data.setdefault("provider_failures", {})
        history = failures.setdefault(key, [])
        history.append({
            "timestamp": time.time(),
            "node": node,
            "error_type": error_type,
        })
        # Keep last 20 failures per provider
        failures[key] = history[-20:]
        self._save()

    def record_thin_report(
        self, perspective: str, provider: str, evidence_count: int,
    ) -> None:
        """Record a thin report pattern for dynamic rule derivation."""
        self.data.setdefault("thin_report_patterns", []).append({
            "timestamp": time.time(),
            "perspective": perspective,
            "provider": provider,
            "evidence_count": evidence_count,
        })
        self.data["thin_report_patterns"] = self.data["thin_report_patterns"][-100:]
        self._save()

    # ------------------------------------------------------------------
    # Querying — derive patterns from accumulated data
    # ------------------------------------------------------------------

    def get_provider_reliability(self, provider: str) -> float:
        """Return success rate (0.0 - 1.0) for a provider based on recent history.

        Counts failures in the last 24 hours. Returns 1.0 if no data.
        """
        failures = self.data.get("provider_failures", {}).get(provider, [])
        if not failures:
            return 1.0
        cutoff = time.time() - 86400  # last 24 hours
        recent = [f for f in failures if f.get("timestamp", 0) > cutoff]
        if not recent:
            return 1.0
        # Baseline: assume ~10 provider calls per 24h window.
        # 3 failures in 10 calls → 0.7 reliability; 10+ → clamped at 0.1.
        EXPECTED_DAILY_CALLS = 10
        return max(0.1, 1.0 - len(recent) / EXPECTED_DAILY_CALLS)

    def get_min_evidence_for_quality(self) -> int:
        """Derive minimum evidence count needed to avoid thin reports.

        Looks at historical thin_report_patterns to find the threshold.
        """
        patterns = self.data.get("thin_report_patterns", [])
        if len(patterns) < MIN_RUNS_FOR_RULES:
            return 0  # not enough data, no dynamic rule
        evidence_counts = [p.get("evidence_count", 0) for p in patterns]
        if not evidence_counts:
            return 0
        # If thin reports correlate with low evidence, return the 75th percentile
        evidence_counts.sort()
        idx = int(len(evidence_counts) * 0.75)
        return evidence_counts[idx] if idx < len(evidence_counts) else 0

    def analyze_run(self, run_id: str) -> list[str]:
        """Compare a run's metrics against historical averages.

        Returns a list of actionable improvement suggestions (plain text).
        Pure rule-based comparison, no LLM needed.
        """
        runs = self.data.get("runs", [])
        target = next((r for r in runs if r["run_id"] == run_id), None)
        if target is None:
            return []

        # Need at least 2 prior runs to compute averages
        prior = [r for r in runs if r["run_id"] != run_id and r["success"]]
        if len(prior) < 2:
            return []

        suggestions: list[str] = []

        # Compare evidence count
        avg_evidence = sum(r["evidence_count"] for r in prior) / len(prior)
        if target["evidence_count"] < avg_evidence * 0.7:
            suggestions.append(
                f"Evidence count ({target['evidence_count']}) is {int((1 - target['evidence_count']/avg_evidence) * 100)}% "
                f"below average ({avg_evidence:.0f}). Consider adding more search adapters or seed queries."
            )

        # Compare thin report rate
        report_quality = target.get("report_quality", [])
        thin_count = sum(1 for r in report_quality if r.get("is_thin"))
        if thin_count > 0:
            thin_pct = thin_count / max(1, len(report_quality)) * 100
            avg_thin = sum(
                sum(1 for rr in r.get("report_quality", []) if rr.get("is_thin"))
                for r in prior
            ) / len(prior)
            if thin_count > avg_thin + 0.5:
                suggestions.append(
                    f"{thin_count}/{len(report_quality)} reports flagged thin ({thin_pct:.0f}%). "
                    "Augmentation may help, or the topic needs more specific search queries."
                )

        # Check for failed run
        if not target["success"]:
            suggestions.append(self._failure_suggestion(target))

        # Provider-specific issues
        for rq in report_quality:
            provider = rq.get("provider", "gpt")
            if rq.get("is_thin") and rq.get("word_count", 0) < 500:
                suggestions.append(
                    f"Provider '{provider}' produced very short report for "
                    f"'{rq['perspective']}' ({rq['word_count']} words). "
                    "Consider switching to a stronger model for this perspective."
                )

        return suggestions

    def get_unreliable_providers(self, threshold: float = 0.5) -> list[str]:
        """Return providers with reliability below threshold."""
        result = []
        for provider in self.data.get("provider_failures", {}):
            if self.get_provider_reliability(provider) < threshold:
                result.append(provider)
        return result

    def _failure_suggestion(self, target: dict[str, Any]) -> str:
        error = str(target.get("error") or "unknown")
        if error.startswith("unpublished_final_plan"):
            reason = error.split(":", 1)[1] if ":" in error else "quality_gate"
            return (
                "Run completed with an unpublished final-plan candidate ("
                f"{reason}). Resolve the remaining quality blockers in the run "
                "audit before promoting it to final_plan.md."
            )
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


# Singleton
_STORE: ExperienceStore | None = None


def get_experience() -> ExperienceStore:
    global _STORE
    if _STORE is None:
        _STORE = ExperienceStore()
    return _STORE
