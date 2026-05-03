"""Policy runtime — routing and gating decisions decoupled from graph topology.

Three rule layers (matching the article's "风险门控层"):
- Hard rules: always enforced, cannot be bypassed
- Soft rules: trigger warnings or augmentation
- Dynamic rules: derived from experience data, evolve over time

Usage:
    policy = PolicyRuntime(experience)   # inject ExperiencePort
    policy.is_report_thin(words, eids)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.ports.experience import ExperiencePort

# ---------------------------------------------------------------------------
# Hard rules — non-negotiable constraints
# ---------------------------------------------------------------------------

# Reports with fewer words than this are always flagged thin
HARD_MIN_REPORT_WORDS = 500

# Reports with zero evidence citations are always rejected
HARD_MIN_REPORT_EIDS = 1

# Maximum augment rounds before giving up
HARD_MAX_AUGMENT_ROUNDS = 3

# ---------------------------------------------------------------------------
# Soft rules — configurable thresholds (can be adjusted by dynamic rules)
# ---------------------------------------------------------------------------

SOFT_MIN_REPORT_WORDS = 800
SOFT_MIN_REPORT_EIDS = 3


class PolicyRuntime:
    """Evaluates routing and gating decisions using static + dynamic rules.

    experience is optional. Methods that need historical data (adjust_match_score)
    are no-ops when experience is None. Static threshold methods (is_report_thin)
    always work.
    """

    def __init__(self, experience: "ExperiencePort | None" = None) -> None:
        self.experience = experience

    # ------------------------------------------------------------------
    # Report quality gate
    # ------------------------------------------------------------------

    def is_report_thin(self, word_count: int, eid_count: int) -> bool:
        """Determine if a report should be flagged as thin (needs augmentation)."""
        # Hard rules: always reject
        if word_count < HARD_MIN_REPORT_WORDS or eid_count < HARD_MIN_REPORT_EIDS:
            return True
        # Soft rules: configurable threshold
        return word_count < SOFT_MIN_REPORT_WORDS or eid_count < SOFT_MIN_REPORT_EIDS

    # ------------------------------------------------------------------
    # Depth gate routing — dynamic rules
    # ------------------------------------------------------------------

    def should_force_augment_by_evidence(
        self, total_evidence: int,
    ) -> bool:
        """Dynamic rule: force augment if evidence count is below learned threshold.

        Requires experience to be set. Returns False if no experience available.
        """
        if self.experience is None:
            return False
        min_evidence = self.experience.get_min_evidence_for_quality()
        if min_evidence <= 0:
            return False
        return total_evidence < min_evidence

    # ------------------------------------------------------------------
    # Provider selection adjustment
    # ------------------------------------------------------------------

    def adjust_match_score(self, provider: str, base_score: int) -> float:
        """Adjust provider match score based on historical reliability.

        Multiplies raw tag-overlap score by reliability (0.1–1.0).
        Effect: a provider with 3 recent failures gets ~0.7× penalty,
        making the system gradually prefer alternatives that succeed.
        Returns base_score unchanged if no experience available.
        """
        if self.experience is None:
            return float(base_score)
        reliability = self.experience.get_provider_reliability(provider)
        return base_score * reliability


_POLICY: PolicyRuntime | None = None


def get_policy() -> PolicyRuntime:
    """Get or create the singleton PolicyRuntime instance."""
    global _POLICY
    if _POLICY is None:
        _POLICY = PolicyRuntime()
    return _POLICY


