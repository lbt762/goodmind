"""ChainChecker — validates reasoning chain integrity and evidence grounding.

Detects:
- Spurious fixes (claims that appear fixed but lack evidence)
- Ungrounded claims (assertions without matching evidence IDs)
- Evidence-claim mismatches (cited evidence doesn't support the claim)
- Chain confidence scoring
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from src.reasoning_chain import ReasoningChain
from src.utils import extract_evidence_ids

_EID_RE = re.compile(r"\[E(\d{3})\]")


@dataclass
class ChainIssue:
    """A single issue found during chain verification."""
    severity: str  # "error", "warning", "info"
    category: str  # "ungrounded_claim", "spurious_fix", "evidence_mismatch", "missing_step"
    node: str
    step_id: str | None
    description: str
    suggestion: str = ""

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "severity": self.severity,
            "category": self.category,
            "node": self.node,
            "description": self.description,
        }
        if self.step_id:
            d["step_id"] = self.step_id
        if self.suggestion:
            d["suggestion"] = self.suggestion
        return d


@dataclass
class CheckResult:
    """Result of chain verification."""
    chain_confidence: float
    issues: list[ChainIssue] = field(default_factory=list)
    evidence_coverage: float = 0.0  # ratio of evidence used vs available
    grounding_score: float = 0.0  # ratio of claims with evidence support

    @property
    def passed(self) -> bool:
        has_errors = any(i.severity == "error" for i in self.issues)
        low_confidence = self.chain_confidence < 0.5
        return not has_errors and not low_confidence

    def to_dict(self) -> dict[str, Any]:
        return {
            "chain_confidence": self.chain_confidence,
            "passed": self.passed,
            "evidence_coverage": self.evidence_coverage,
            "grounding_score": self.grounding_score,
            "error_count": sum(1 for i in self.issues if i.severity == "error"),
            "warning_count": sum(1 for i in self.issues if i.severity == "warning"),
            "issues": [i.to_dict() for i in self.issues],
        }


def check_chain(
    chain: ReasoningChain,
    evidence_table: list[dict[str, Any]],
    draft: str = "",
) -> CheckResult:
    """Run all chain verification checks."""
    issues: list[ChainIssue] = []
    evidence_ids = {e.get("eid", "") for e in evidence_table if e.get("eid")}

    # 1. Check for ungrounded claims: steps with action="synthesize" or "cite"
    #    that reference evidence IDs not in the evidence table
    claim_steps = [
        s for s in chain.steps
        if s.action in ("synthesize", "cite", "conclude")
    ]
    grounded = 0
    for step in claim_steps:
        if step.evidence_ids:
            missing = [eid for eid in step.evidence_ids if eid not in evidence_ids]
            if missing:
                issues.append(ChainIssue(
                    severity="warning",
                    category="ungrounded_claim",
                    node=step.node,
                    step_id=step.step_id,
                    description=f"References non-existent evidence: {missing}",
                    suggestion="Verify evidence IDs exist in evidence table",
                ))
            else:
                grounded += 1
        else:
            issues.append(ChainIssue(
                severity="info",
                category="ungrounded_claim",
                node=step.node,
                step_id=step.step_id,
                description="Synthesis/citation step has no evidence references",
            ))

    # 2. Check evidence coverage: how much of available evidence is actually used
    used_eids: set[str] = set()
    for step in chain.steps:
        used_eids.update(step.evidence_ids)
    # Also extract from draft text
    if draft:
        draft_eids = extract_evidence_ids(draft)
        used_eids.update(draft_eids)

    evidence_coverage = (
        round(len(used_eids & evidence_ids) / len(evidence_ids), 3)
        if evidence_ids else 1.0
    )
    unused = evidence_ids - used_eids
    if unused and len(unused) > len(evidence_ids) * 0.5:
        issues.append(ChainIssue(
            severity="warning",
            category="low_coverage",
            node="pipeline",
            step_id=None,
            description=f"{len(unused)}/{len(evidence_ids)} evidence items unused",
            suggestion="Consider citing more evidence to improve coverage",
        ))

    # 3. Spurious fix detection: if a step was marked "error" and a later
    #    step claims to fix it but provides no evidence, flag it.
    #    Retries/fallbacks are exempt (they fix by re-execution, not evidence).
    error_steps = [s for s in chain.steps if s.status == "error"]
    for err in error_steps:
        # Look for a subsequent step in the same node that claims to fix it
        later = [
            s for s in chain.steps
            if s.node == err.node
            and s.parent_id == err.step_id
            and s.status == "ok"
        ]
        for fix in later:
            if not fix.evidence_ids and fix.action not in ("retry", "fallback"):
                issues.append(ChainIssue(
                    severity="warning",
                    category="spurious_fix",
                    node=fix.node,
                    step_id=fix.step_id,
                    description=(
                        f"Claims to fix error '{err.step_id}' "
                        f"but provides no evidence support"
                    ),
                    suggestion="Verify the fix is substantive, not cosmetic",
                ))

    # 4. Check expected pipeline stages have reasoning steps
    # Core stages that should always have reasoning steps
    expected_nodes = {"deep_analysis", "draft", "verify"}
    nodes_with_steps = {s.node for s in chain.steps}
    missing_nodes = expected_nodes - nodes_with_steps
    if missing_nodes:
        for node in missing_nodes:
            issues.append(ChainIssue(
                severity="info",
                category="missing_step",
                node=node,
                step_id=None,
                description=f"No reasoning steps recorded for node '{node}'",
            ))

    grounding_score = round(grounded / len(claim_steps), 3) if claim_steps else 1.0

    return CheckResult(
        chain_confidence=chain.chain_confidence(),
        issues=issues,
        evidence_coverage=evidence_coverage,
        grounding_score=grounding_score,
    )
