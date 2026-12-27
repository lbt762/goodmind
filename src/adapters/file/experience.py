"""File-based experience adapter — JSON file per user.

user_id="default" → experience.json at project root (backward compat).
Other users → data/users/{user_id}/experience.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.adapters.experience_common import (
    build_provider_failure_entry,
    build_run_entry,
    build_thin_report_entry,
    analyze_run as analyze_experience_run,
    min_evidence_for_quality,
    provider_reliability,
    recent_failures,
)
from src.constants import (
    MAX_PROVIDER_FAILURES,
    MAX_RETAINED_RUNS,
    MAX_THIN_REPORT_PATTERNS,
)

_PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _empty_data() -> dict[str, Any]:
    """Return the on-disk shape used by the experience adapter."""

    return {"runs": [], "provider_failures": {}, "thin_report_patterns": []}


def _normalise_data(value: Any) -> dict[str, Any]:
    """Repair a syntactically valid but structurally corrupt JSON document.

    ``experience.json`` is a cache/learning aid, so a partial manual edit or a
    process interrupted during a write must never prevent the next pipeline
    run from starting.  Keep unknown top-level fields for forward
    compatibility, while making the collections consumed by this adapter
    predictable.
    """

    if not isinstance(value, dict):
        return _empty_data()

    data = dict(value)
    runs = data.get("runs")
    data["runs"] = [item for item in runs if isinstance(item, dict)] if isinstance(runs, list) else []

    raw_failures = data.get("provider_failures")
    failures: dict[str, list[dict[str, Any]]] = {}
    if isinstance(raw_failures, dict):
        for provider, history in raw_failures.items():
            if not isinstance(history, list):
                continue
            provider_name = str(provider)
            failures[provider_name] = [
                item for item in history if isinstance(item, dict)
            ][-MAX_PROVIDER_FAILURES:]
    data["provider_failures"] = failures

    patterns = data.get("thin_report_patterns")
    data["thin_report_patterns"] = (
        [item for item in patterns if isinstance(item, dict)][-MAX_THIN_REPORT_PATTERNS:]
        if isinstance(patterns, list)
        else []
    )
    return data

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
                return _normalise_data(json.loads(self.path.read_text(encoding="utf-8")))
            except (json.JSONDecodeError, OSError):
                pass
        return _empty_data()

    def _save(self) -> None:
        self.data = _normalise_data(self.data)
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
        self.data = _normalise_data(self.data)
        entry = build_run_entry(
            run_id,
            perspectives,
            reports,
            evidence_count,
            success,
            error,
        )
        self.data["runs"].append(entry)
        self._save()

    def record_provider_failure(
        self, provider: str, node: str, error_type: str,
    ) -> None:
        self.data = _normalise_data(self.data)
        failures = self.data.setdefault("provider_failures", {})
        history = failures.setdefault(provider, [])
        history.append(build_provider_failure_entry(provider, node, error_type))
        failures[provider] = history[-MAX_PROVIDER_FAILURES:]
        self._save()

    def record_thin_report(
        self, perspective: str, provider: str, evidence_count: int,
    ) -> None:
        self.data = _normalise_data(self.data)
        self.data.setdefault("thin_report_patterns", []).append(
            build_thin_report_entry(perspective, provider, evidence_count)
        )
        self.data["thin_report_patterns"] = self.data["thin_report_patterns"][-MAX_THIN_REPORT_PATTERNS:]
        self._save()

    def get_provider_reliability(self, provider: str) -> float:
        self.data = _normalise_data(self.data)
        return provider_reliability(
            self.data.get("provider_failures", {}).get(provider, []),
        )

    def get_min_evidence_for_quality(self) -> int:
        self.data = _normalise_data(self.data)
        return min_evidence_for_quality(self.data.get("thin_report_patterns", []))

    def analyze_run(self, run_id: str) -> list[str]:
        self.data = _normalise_data(self.data)
        return analyze_experience_run(
            self.data.get("runs", []),
            run_id=run_id,
            recent_provider_failures=recent_failures([
                failure
                for history in self.data.get("provider_failures", {}).values()
                for failure in history
            ]),
        )

    def get_unreliable_providers(self, threshold: float = 0.5) -> list[str]:
        self.data = _normalise_data(self.data)
        return [
            p for p in self.data.get("provider_failures", {})
            if self.get_provider_reliability(p) < threshold
        ]
