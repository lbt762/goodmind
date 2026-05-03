"""ExperiencePort — abstract interface for run-outcome learning.

Records per-run outcomes and derives dynamic routing rules (e.g. which
providers are unreliable, what evidence count prevents thin reports).
Inject implementations via config["configurable"]["experience"].
"""

from __future__ import annotations

from typing import Protocol


class ExperiencePort(Protocol):
    def record_run(
        self,
        run_id: str,
        perspectives: list[dict],
        reports: list[dict],
        evidence_count: int,
        success: bool,
        error: str = "",
    ) -> None: ...

    def record_provider_failure(
        self, provider: str, node: str, error_type: str,
    ) -> None: ...

    def record_thin_report(
        self, perspective: str, provider: str, evidence_count: int,
    ) -> None: ...

    def get_provider_reliability(self, provider: str) -> float:
        """Return 0.0–1.0 reliability score based on recent failure rate."""
        ...

    def get_min_evidence_for_quality(self) -> int:
        """Return minimum evidence count derived from thin-report history.

        Returns 0 if not enough historical data to derive a rule.
        """
        ...

    def analyze_run(self, run_id: str) -> list[str]:
        """Return improvement suggestions by comparing run to historical avg."""
        ...

    def get_unreliable_providers(self, threshold: float = 0.5) -> list[str]: ...
