"""Shared workspace state for the self-converging research graph.

The graph still uses LangGraph StateGraph, but the state is now a shared
blackboard instead of a fixed DAG payload. Nodes may inspect the full workspace;
prompt construction should use context packets so large artifacts are summarized
before they reach an LLM.
"""

from __future__ import annotations

from operator import add
from typing import Annotated, Any, Literal, TypedDict


_MIN_PROJECT_MAX_ITERATIONS = 9


ControllerAction = Literal[
    "plan_research",
    "revise_configuration",
    "generate_queries",
    "search",
    "verify_sources",
    "write_reports",
    "analyze",
    "draft",
    "verify_draft",
    "review",
    "finalize",
    "stop",
    "fail",
]

ArtifactStatus = Literal["draft", "active", "superseded", "failed"]
SectionStatus = Literal["draft", "active", "needs_revision", "accepted"]
IssueSeverity = Literal["blocker", "warning", "info"]
IssueStatus = Literal["open", "assigned", "resolved", "waived"]
WorkspaceSessionStatus = Literal["active", "completed", "failed", "cancelled"]
PatchOpName = Literal[
    "create_query",
    "update_query_status",
    "replace_evidence_set",
    "upsert_evidence_source",
    "upsert_evidence_item",
    "append_evidence_diagnostic",
    "update_plan",
    "update_control",
    "append_message",
    "create_artifact",
    "create_section",
    "update_artifact",
    "update_section_content",
    "replace_section_evidence_links",
    "create_issue",
    "resolve_issue",
    "create_work_item",
    "supersede_artifact",
]


class Artifact(TypedDict, total=False):
    id: str
    type: str
    title: str
    content: str
    summary: str
    status: ArtifactStatus
    created_by: str
    iteration: int
    evidence_ids: list[str]
    metadata: dict[str, Any]
    section_ids: list[str]
    revision: int
    last_session_id: str
    last_patch_id: str
    last_sequence: int
    provenance: dict[str, Any]


class Section(TypedDict, total=False):
    id: str
    artifact_id: str
    title: str
    content: str
    role: str
    status: SectionStatus
    evidence_ids: list[str]
    issue_ids: list[str]
    revision: int
    last_session_id: str
    last_patch_id: str
    last_sequence: int
    created_by: str
    iteration: int
    metadata: dict[str, Any]


class EvidenceLink(TypedDict, total=False):
    id: str
    evidence_id: str
    target_type: str
    target_id: str
    relation: str
    confidence: float
    cited_in_body: bool
    created_by: str
    metadata: dict[str, Any]


class Query(TypedDict, total=False):
    id: str
    perspective_id: str
    text: str
    status: str
    created_by: str
    iteration: int
    metadata: dict[str, Any]


class Issue(TypedDict, total=False):
    id: str
    type: str
    severity: IssueSeverity
    target_type: str
    target_id: str
    status: IssueStatus
    rationale: str
    created_by: str
    resolved_by: str
    metadata: dict[str, Any]


class PatchOp(TypedDict, total=False):
    op: PatchOpName
    target_type: str
    target_id: str
    value: Any
    rationale: str


class WorkspacePatch(TypedDict, total=False):
    patch_id: str
    author: str
    session_id: str
    sequence: int
    base_version: int
    lock_scope: str
    session_update: dict[str, Any]
    base_revisions: dict[str, int]
    ops: list[PatchOp]
    resolves_issue_ids: list[str]
    creates_issue_ids: list[str]
    rationale: str


class WorkspaceSession(TypedDict, total=False):
    session_id: str
    run_id: str
    agent: str
    stage: str
    lock_scope: str
    status: WorkspaceSessionStatus
    base_version: int
    last_seen_version: int
    last_sequence: int
    task_brief: str
    working_memory: dict[str, Any]
    read_count: int
    write_count: int
    max_reads: int
    max_writes: int
    created_at: str
    updated_at: str
    ended_at: str


class PatchResult(TypedDict, total=False):
    patch_id: str
    author: str
    session_id: str
    sequence: int
    base_version: int
    lock_scope: str
    applied_ops: list[dict[str, Any]]
    rejected_ops: list[dict[str, Any]]
    created_issue_ids: list[str]
    resolved_issue_ids: list[str]
    status: str


class WorkItem(TypedDict, total=False):
    id: str
    type: str
    target_type: str
    target: str
    target_id: str
    objective: str
    acceptance_criteria: list[str]
    status: str
    priority: int
    rationale: str
    depends_on: list[str]


class ControllerDecision(TypedDict, total=False):
    action: ControllerAction
    targets: list[dict[str, Any]]
    rationale: str
    expected_output: str
    budget: dict[str, Any]
    stop_reason: str


class ConfigPatch(TypedDict, total=False):
    reason: str
    target: str
    operation: str
    path: str
    value: Any
    expected_effect: str


class QualitySnapshot(TypedDict, total=False):
    total_evidence: int
    source_count: int
    report_count: int
    thin_reports: list[str]
    has_deep_analysis: bool
    has_draft: bool
    has_verification: bool
    verification_complete: bool
    verification_progress: dict[str, Any]
    review_count: int
    has_final_plan: bool
    coverage_pct: float
    citation_relevance: dict[str, Any]
    coverage_audit: dict[str, Any]
    final_plan_section_quality: dict[str, Any]
    blockers: list[str]
    missing_perspectives: list[str]


class WorkspaceState(TypedDict):
    version: int
    run: dict[str, Any]
    goal: dict[str, Any]
    plan: dict[str, Any]
    queries: dict[str, Query]
    artifacts: dict[str, Artifact]
    sections: dict[str, Section]
    evidence_links: dict[str, EvidenceLink]
    issues: dict[str, Issue]
    evidence: dict[str, Any]
    quality: QualitySnapshot
    control: dict[str, Any]
    configuration: dict[str, Any]
    messages: Annotated[list[dict[str, Any]], add]
    work_items: Annotated[list[WorkItem], add]
    patch_history: Annotated[list[PatchResult], add]


def create_initial_workspace(
    *,
    run_id: str,
    topic: str,
    constraints: str,
    direction_context: str = "",
    max_iterations: int = 12,
    coverage_threshold: float = 70.0,
    project_config: dict[str, Any] | None = None,
) -> WorkspaceState:
    """Build the initial shared workspace for a research run."""
    project_config = project_config or {}
    success_criteria = {
        "min_sources": 3,
        "coverage_threshold": coverage_threshold,
        **(project_config.get("success_criteria") or {}),
    }
    convergence_policy = {
        "max_iterations": max_iterations,
        "max_search_rounds": 3,
        "max_draft_rounds": 3,
        "allow_backtrack_to_search": True,
        "allow_backtrack_to_reports": True,
        **(project_config.get("convergence_policy") or {}),
    }
    planning_policy = {
        "min_perspectives": 3,
        "max_perspectives": 6,
        "min_review_angles": 2,
        "adaptive": True,
        **(project_config.get("planning_policy") or {}),
    }
    prompt_overrides = project_config.get("prompt_overrides") or {}
    model_policy = project_config.get("model_policy") or {}
    max_iteration_budget = _resolve_max_iterations(
        explicit_default=max_iterations,
        convergence_policy=convergence_policy,
        project_config=project_config,
    )
    active_config = {
        "topic": topic,
        "constraints": constraints,
        "query_guidance": project_config.get("query_guidance", ""),
        "controller_guidance": project_config.get("controller_guidance", ""),
        "success_criteria": success_criteria,
        "convergence_policy": convergence_policy,
        "planning_policy": planning_policy,
        "prompt_overrides": prompt_overrides,
        "search": project_config.get("search", {}),
        "model_policy": {
            "stage_requirements": model_policy.get("stage_requirements", {}),
            "score_adjustments": model_policy.get("score_adjustments", {}),
            "selection_history": [],
        },
    }
    return {
        "version": 0,
        "run": {
            "run_id": run_id,
            "iteration": 0,
            "status": "initialized",
        },
        "goal": {
            "topic": topic,
            "constraints": constraints,
            "direction_context": direction_context,
            "success_criteria": success_criteria,
        },
        "plan": {
            "perspectives": [],
            "review_angles": [],
            "interactions": [],
            "perspective_insights": [],
            "insight_ledger": [],
            "interaction_brief": [],
            "open_questions": [],
            "current_strategy": "",
            "routing_signals": {},
            "memory_hits": [],
            "verification_state": {},
            "chain_check_result": {},
            "_draft_retries": 0,
            "_draft_feedback": "",
        },
        "queries": {},
        "artifacts": {},
        "sections": {},
        "evidence_links": {},
        "issues": {},
        "evidence": {
            "sources": [],
            "table": [],
            "diagnostics": [],
        },
        "quality": {
            "total_evidence": 0,
            "source_count": 0,
            "report_count": 0,
            "thin_reports": [],
            "has_deep_analysis": False,
            "has_draft": False,
            "has_verification": False,
            "verification_complete": False,
            "verification_progress": {},
            "review_count": 0,
            "has_final_plan": False,
            "coverage_pct": 0.0,
            "citation_relevance": {},
            "coverage_audit": {},
            "final_plan_section_quality": {},
            "blockers": [],
            "missing_perspectives": [],
        },
        "control": {
            "next_action": "plan_research",
            "last_action": "",
            "decision_history": [],
            "max_iterations": max_iteration_budget,
            "coverage_threshold": float(success_criteria.get("coverage_threshold", coverage_threshold)),
            "stop_reason": "",
            "budget": {
                "search_rounds": 0,
                "max_search_rounds": int(convergence_policy.get("max_search_rounds", 3)),
                "draft_rounds": 0,
                "max_draft_rounds": int(convergence_policy.get("max_draft_rounds", 3)),
                "verification_batches": 0,
                "max_verification_batches": int(
                    convergence_policy.get("max_verification_batches", 12)
                ),
            },
        },
        "configuration": {
            "source_project": project_config,
            "active": active_config,
            "patch_history": [],
            "diagnostics": [],
        },
        "messages": [],
        "work_items": [],
        "patch_history": [],
    }


def _resolve_max_iterations(
    *,
    explicit_default: int,
    convergence_policy: dict[str, Any],
    project_config: dict[str, Any],
) -> int:
    configured = int(convergence_policy.get("max_iterations", explicit_default))
    if "max_iterations" in (project_config.get("convergence_policy") or {}):
        return max(configured, _MIN_PROJECT_MAX_ITERATIONS)
    return configured


def extract_evidence_ids(text: str) -> list[str]:
    """Extract [E###] references without importing the heavier utils module."""
    import re
    return sorted({f"E{m}" for m in re.findall(r"\[E(\d{3})\]", text or "")})


def artifact_id(kind: str, name: str, iteration: int) -> str:
    safe = "".join(ch.lower() if ch.isalnum() else "-" for ch in name).strip("-")
    safe = "-".join(part for part in safe.split("-") if part)
    return f"{iteration:03d}-{kind}-{safe or 'item'}"


def query_id(perspective_id: str, index: int, iteration: int) -> str:
    safe = "".join(ch.lower() if ch.isalnum() else "-" for ch in perspective_id).strip("-")
    safe = "-".join(part for part in safe.split("-") if part)
    return f"{iteration:03d}-query-{safe or 'perspective'}-{index:03d}"


def section_id(artifact_id_value: str, title: str, index: int) -> str:
    safe = "".join(ch.lower() if ch.isalnum() else "-" for ch in title).strip("-")
    safe = "-".join(part for part in safe.split("-") if part)
    return f"{artifact_id_value}--s{index:03d}-{safe or 'section'}"


def evidence_link_id(target_id: str, evidence_id: str, relation: str = "supports") -> str:
    return f"elink--{target_id}--{evidence_id}--{relation}"


def issue_id(issue_type: str, target_id: str) -> str:
    return f"issue--{issue_type}--{target_id}"


def work_item_id(work_type: str, target_id: str) -> str:
    return f"work--{work_type}--{target_id}"
