import argparse
import asyncio
import copy
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from src.config import (
    DEFAULT_RESEARCH_CONSTRAINTS,
    DEFAULT_RESEARCH_TOPIC,
    build_direction_context,
    get_research_direction_config,
)
from src.constants import (
    EXPERIENCE_HARD_TIMEOUT_SECONDS,
    LLM_CALL_HARD_TIMEOUT_SECONDS,
    PRIVATE_COT_HARD_TIMEOUT_SECONDS,
    REPORT_AUGMENT_HARD_TIMEOUT_SECONDS,
    REPORT_AUGMENT_STAGE_HARD_TIMEOUT_SECONDS,
    REVIEW_WORKER_HARD_TIMEOUT_SECONDS,
    WORKSPACE_PERSIST_HARD_TIMEOUT_SECONDS,
    WORKSPACE_SETUP_HARD_TIMEOUT_SECONDS,
    WORKSPACE_STEP_HARD_TIMEOUT_SECONDS,
)
from src.container import build_async as build_container_async
from src.graph import build_graph
from src.llm_rate_limit import is_model_rate_limit
from src.logger import RunLogger
from src.output import plan_to_markdown_fallback
from src.security import sanitize_error
from src.utils import await_with_hard_timeout
from src.workspace.runtime import node_input_state
from src.workspace.state import WorkspaceState, create_initial_workspace, merge_patch_history, merge_work_items

SEP = "=" * 60

_NODE_LABELS = {
    "controller": "Controller",
    "plan_research": "Research Planning",
    "research": "Research Agent",
    "revise_configuration": "Configuration Revision",
    "generate_queries": "Query Generation",
    "search": "Search",
    "verify_sources": "Source Verification",
    "write_reports": "Report Writing",
    "analyze": "Deep Analysis",
    "draft": "Draft",
    "verify_draft": "Draft Verification",
    "review": "Review",
    "finalize": "Finalize",
    "stop": "Stop",
    "fail": "Fail",
}


def _find_latest_run() -> str | None:
    from src.config import DEFAULT_RUN_LOG_DIR
    try:
        if not DEFAULT_RUN_LOG_DIR.exists():
            return None
        runs = sorted(
            (d.name for d in DEFAULT_RUN_LOG_DIR.iterdir()
             if d.is_dir() and d.name.startswith("run-")),
            reverse=True,
        )
    except OSError:
        # A missing/temporarily unavailable run directory should produce the
        # normal "nothing to resume" message, not an unhandled filesystem
        # traceback from argument dispatch.
        return None
    return runs[0] if runs else None


def _load_latest_snapshot(run_id: str) -> WorkspaceState | None:
    from src.config import DEFAULT_RUN_LOG_DIR
    snap_dir = DEFAULT_RUN_LOG_DIR / run_id / "snapshots"
    try:
        if not snap_dir.exists():
            return None
        snapshot_paths = list(snap_dir.glob("*.json"))
    except OSError:
        return None
    def _snapshot_sort_key(path: Path) -> tuple[float, str]:
        try:
            return (path.stat().st_mtime, path.name)
        except OSError:
            # A file can disappear between globbing and sorting (or be
            # unreadable on a networked workspace).  Keep it at the end so a
            # healthy older snapshot can still be selected.
            return (float("-inf"), path.name)

    try:
        snapshots = sorted(snapshot_paths, key=_snapshot_sort_key, reverse=True)
    except OSError:
        return None
    for path in snapshots:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        # Accept both current nested snapshots and older flat payloads.  The
        # normalizer supplies the missing run/goal/collection envelopes; a
        # single corrupt JSON object is simply skipped.
        if isinstance(value, dict):
            normalized = _normalize_workspace_snapshot(value, run_id=run_id)
            if normalized is not None:
                return normalized
    return None


def _load_latest_resumable_snapshot(run_id: str) -> WorkspaceState | None:
    """Return the newest non-terminal checkpoint for an interrupted run.

    A terminal ``fail`` snapshot is useful for audit, but it is not a useful
    starting point for ``--resume``: the controller has already recorded the
    one permitted terminal recovery pass and will deliberately choose ``fail``
    again.  Looking for the newest active checkpoint lets an explicit resume
    retry continue from the last real piece of work without deleting the
    terminal audit record.
    """
    from src.config import DEFAULT_RUN_LOG_DIR

    snap_dir = DEFAULT_RUN_LOG_DIR / run_id / "snapshots"
    try:
        paths = list(snap_dir.glob("*.json")) if snap_dir.exists() else []
    except OSError:
        return None

    def _sort_key(path: Path) -> tuple[float, str]:
        try:
            return (path.stat().st_mtime, path.name)
        except OSError:
            return (float("-inf"), path.name)

    for path in sorted(paths, key=_sort_key, reverse=True):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(value, dict):
            continue
        normalized = _normalize_workspace_snapshot(value, run_id=run_id)
        if normalized is None:
            continue
        status = str((normalized.get("run") or {}).get("status") or "").lower()
        if status in {"initialized", "running", "active"}:
            return normalized
    return None


def _reopen_failed_resume(state: WorkspaceState) -> WorkspaceState:
    """Reopen one explicitly resumed failed/cancelled run safely.

    This is intentionally different from changing the controller's terminal
    guards.  A normal graph turn still gets only one terminal retry; the user
    explicitly asking for ``--resume`` starts a new bounded attempt from a
    persisted checkpoint.  Terminal decisions from the previous attempt are
    removed from the active history so they cannot immediately trip the same
    guard again.
    """
    resumed: WorkspaceState = copy.deepcopy(state)
    raw_run = resumed.get("run", {})
    run = dict(raw_run) if isinstance(raw_run, dict) else {}
    raw_control = resumed.get("control", {})
    control = dict(raw_control) if isinstance(raw_control, dict) else {}
    old_error = str(run.get("error") or control.get("last_error") or "").strip()

    def _safe_int(value: Any, default: int = 0) -> int:
        try:
            return int(value)
        except (TypeError, ValueError, OverflowError):
            return default

    max_iterations = max(1, _safe_int(control.get("max_iterations", 12), 12))
    iteration = max(0, _safe_int(run.get("iteration", 0), 0))
    if iteration >= max_iterations:
        # Leave room for one ordinary controller turn before the terminal
        # recovery rules are evaluated again.
        run["iteration"] = max_iterations - 1

    history = control.get("decision_history", [])
    history = list(history) if isinstance(history, (list, tuple)) else []
    terminal_actions = {"verify_sources", "write_reports", "review", "finalize"}
    control["decision_history"] = [
        item for item in history
        if not (
            isinstance(item, dict)
            and str(item.get("action") or "") in terminal_actions
            and _safe_int(item.get("iteration", -1), -1) >= max_iterations
        )
    ]
    try:
        control["resume_attempts"] = max(
            0, _safe_int(control.get("resume_attempts", 0), 0)
        ) + 1
    except Exception:
        control["resume_attempts"] = 1
    control["next_action"] = "controller"
    control["stop_reason"] = ""
    control["last_error"] = old_error
    control["resume_reason"] = "explicit_resume_after_terminal_failure"
    # An explicit resume is a new bounded attempt.  Do not carry the prior
    # terminal-recovery counter into it, otherwise the first controller turn
    # would immediately fail even though the user deliberately requested a
    # retry from a real checkpoint.
    control["terminal_recovery_attempts"] = {}
    run["status"] = "running"
    run.pop("error", None)
    if old_error:
        run["previous_error"] = old_error[:1000]
    resumed["run"] = run
    resumed["control"] = control
    return resumed


def _next_snapshot_index(logger: Any) -> int:
    """Choose a snapshot number after existing files, including on resume."""
    snapshot_dir = getattr(logger, "snapshot_dir", None)
    if snapshot_dir is None:
        return 0
    try:
        paths = list(Path(snapshot_dir).glob("*.json"))
    except (OSError, TypeError, ValueError):
        return 0
    maximum = -1
    for path in paths:
        match = re.match(r"^(\d+)_", path.name)
        if not match:
            continue
        try:
            maximum = max(maximum, int(match.group(1)))
        except (TypeError, ValueError, OverflowError):
            continue
    return maximum + 1


def _normalize_workspace_snapshot(
    value: Any,
    *,
    run_id: str | None = None,
) -> WorkspaceState | None:
    """Repair older/partial snapshots before handing them to LangGraph.

    Runs created by earlier versions used a flatter payload and a failed
    shutdown can leave only part of the blackboard on disk.  The resume path
    must treat that as a migration problem, not as an ``AttributeError`` or
    ``KeyError`` that aborts the next invocation.
    """
    if not isinstance(value, dict):
        return None

    state: dict[str, Any] = dict(value)

    def _mapping(key: str) -> dict[str, Any]:
        raw = state.get(key)
        return dict(raw) if isinstance(raw, dict) else {}

    def _list(key: str) -> list[Any]:
        raw = state.get(key)
        if isinstance(raw, list):
            return list(raw)
        if isinstance(raw, tuple):
            return list(raw)
        return []

    def _dict_list(key: str) -> list[dict[str, Any]]:
        """Read a list field while dropping values no node can consume."""
        return [item for item in _list(key) if isinstance(item, dict)]

    def _collection(key: str) -> dict[str, Any]:
        raw = state.get(key)
        if isinstance(raw, dict):
            # Collection values are consumed as mappings throughout the
            # reducer/runtime.  A process killed during a JSON write (or an
            # old adapter) can leave one scalar/list entry behind; retaining
            # it merely moves the failure to a later ``item.get(...)`` call
            # during resume.  Drop malformed entries and restore a stable id
            # from the map key when a legacy record omitted one.
            result: dict[str, Any] = {}
            for raw_id, item in raw.items():
                if not isinstance(item, dict):
                    continue
                clean = dict(item)
                item_id = str(clean.get("id") or clean.get("eid") or raw_id)
                if item_id:
                    clean.setdefault("id", item_id)
                    result[item_id] = clean
            return result
        if isinstance(raw, list):
            result: dict[str, Any] = {}
            for index, item in enumerate(raw, start=1):
                if not isinstance(item, dict):
                    continue
                item_id = str(item.get("id") or item.get("eid") or index)
                result[item_id] = dict(item)
            return result
        return {}

    run = _mapping("run")
    goal = _mapping("goal")
    # A few legacy snapshots kept these fields at the root level.
    topic = str(
        goal.get("topic")
        or state.get("topic")
        or DEFAULT_RESEARCH_TOPIC
        or "General research topic"
    ).strip()
    constraints = str(
        goal.get("constraints")
        or state.get("constraints")
        or DEFAULT_RESEARCH_CONSTRAINTS
        or "No additional constraints."
    ).strip()
    goal.setdefault("topic", topic)
    goal.setdefault("constraints", constraints)
    goal.setdefault("direction_context", str(state.get("direction_context") or ""))
    if not isinstance(goal.get("success_criteria"), dict):
        goal["success_criteria"] = {}

    run["run_id"] = str(run_id or run.get("run_id") or state.get("run_id") or "")
    try:
        run["iteration"] = max(0, int(run.get("iteration", 0) or 0))
    except (TypeError, ValueError, OverflowError):
        run["iteration"] = 0
    status = str(run.get("status") or "initialized").strip().lower()
    if status not in {"initialized", "running", "active", "completed", "failed", "cancelled"}:
        status = "initialized"
    run["status"] = status

    plan = _mapping("plan")
    list_plan_keys = {
        "perspectives", "review_angles", "interactions",
        "perspective_insights", "insight_ledger", "interaction_brief",
        "memory_hits", "augmented_reports",
    }
    dict_plan_keys = {"verification_state", "chain_check_result", "routing_signals"}
    for key in list_plan_keys:
        if not isinstance(plan.get(key), list):
            plan[key] = []
    # These fields are read directly by prompt/context builders.  Supplying
    # the defaults here avoids a malformed older snapshot turning a later
    # ``.get``/slice into the next failure.
    if not isinstance(plan.get("open_questions"), list):
        plan["open_questions"] = []
    if not isinstance(plan.get("current_strategy"), str):
        plan["current_strategy"] = str(plan.get("current_strategy") or "")
    for key in dict_plan_keys:
        if not isinstance(plan.get(key), dict):
            plan[key] = {}
    plan["_draft_feedback"] = str(plan.get("_draft_feedback") or "")
    plan["_draft_retries"] = _safe_nonnegative_int(plan.get("_draft_retries", 0), 0)

    evidence = _mapping("evidence")
    # Migrate the old flat names when present.
    if not isinstance(evidence.get("table"), list):
        evidence["table"] = _list("evidence_table")
    if not isinstance(evidence.get("sources"), list):
        evidence["sources"] = _list("sources")
    if not isinstance(evidence.get("diagnostics"), list):
        evidence["diagnostics"] = _list("search_diagnostics")
    for key in ("table", "sources", "diagnostics"):
        if not isinstance(evidence.get(key), list):
            evidence[key] = []
    # Evidence is persisted as JSON and can contain a partially written scalar
    # or a list entry from an interrupted adapter.  Keep only mappings; all
    # downstream evidence formatters are intentionally mapping-oriented.
    evidence["table"] = [item for item in evidence["table"] if isinstance(item, dict)]
    evidence["sources"] = [item for item in evidence["sources"] if isinstance(item, dict)]
    evidence["diagnostics"] = [item for item in evidence["diagnostics"] if isinstance(item, dict)]

    quality = _mapping("quality")
    for key, default in (
        ("total_evidence", 0), ("source_count", 0), ("report_count", 0),
        ("thin_reports", []), ("has_deep_analysis", False),
        ("has_draft", False), ("has_verification", False),
        ("verification_complete", False), ("verification_progress", {}),
        ("review_count", 0), ("has_final_plan", False),
        ("coverage_pct", 0.0), ("citation_relevance", {}),
        ("coverage_audit", {}), ("final_plan_section_quality", {}),
        ("blockers", []), ("missing_perspectives", []),
    ):
        if key not in quality or quality[key] is None:
            quality[key] = default.copy() if isinstance(default, (list, dict)) else default
    for key in ("thin_reports", "blockers", "missing_perspectives"):
        if not isinstance(quality.get(key), list):
            quality[key] = []
        else:
            quality[key] = [str(item) for item in quality[key] if item is not None]
    for key in ("verification_progress", "citation_relevance", "coverage_audit", "final_plan_section_quality"):
        if not isinstance(quality.get(key), dict):
            quality[key] = {}
    for key in ("total_evidence", "source_count", "report_count", "review_count"):
        quality[key] = _safe_nonnegative_int(quality.get(key), 0)
    for key in ("has_deep_analysis", "has_draft", "has_verification", "verification_complete", "has_final_plan"):
        quality[key] = bool(quality.get(key))
    try:
        coverage = float(quality.get("coverage_pct", 0.0) or 0.0)
        quality["coverage_pct"] = coverage if math.isfinite(coverage) else 0.0
    except (TypeError, ValueError, OverflowError):
        quality["coverage_pct"] = 0.0

    control = _mapping("control")
    control.setdefault("next_action", "plan_research")
    control.setdefault("last_action", "")
    recovery_attempts = control.get("terminal_recovery_attempts")
    recovery_attempts = (
        dict(recovery_attempts) if isinstance(recovery_attempts, dict) else {}
    )
    control["terminal_recovery_attempts"] = {
        str(action): _safe_nonnegative_int(count, 0)
        for action, count in recovery_attempts.items()
        if str(action).strip()
    }
    if not isinstance(control.get("decision_history"), list):
        control["decision_history"] = []
    else:
        control["decision_history"] = [
            item for item in control["decision_history"] if isinstance(item, dict)
        ]
    control["next_action"] = str(control.get("next_action") or "plan_research")
    control["last_action"] = str(control.get("last_action") or "")
    control["max_iterations"] = max(
        1, _safe_nonnegative_int(control.get("max_iterations", 12), 12)
    )
    try:
        control["coverage_threshold"] = float(
            control.get("coverage_threshold", 70.0) or 70.0
        )
    except (TypeError, ValueError, OverflowError):
        control["coverage_threshold"] = 70.0
    if not math.isfinite(control["coverage_threshold"]):
        control["coverage_threshold"] = 70.0
    control["stop_reason"] = str(control.get("stop_reason") or "")
    budget = control.get("budget")
    budget = dict(budget) if isinstance(budget, dict) else {}
    for key, default in (
        ("search_rounds", 0), ("max_search_rounds", 3),
        ("draft_rounds", 0), ("max_draft_rounds", 3),
        ("verification_batches", 0), ("max_verification_batches", 12),
        ("verification_fingerprint", ""),
    ):
        budget.setdefault(key, default)
    for key in (
        "search_rounds", "max_search_rounds", "draft_rounds",
        "max_draft_rounds", "verification_batches", "max_verification_batches",
    ):
        budget[key] = _safe_nonnegative_int(budget.get(key), 0)
    budget["verification_fingerprint"] = str(
        budget.get("verification_fingerprint") or ""
    )
    control["budget"] = budget

    configuration = _mapping("configuration")
    active = configuration.get("active")
    active = dict(active) if isinstance(active, dict) else {}
    active.setdefault("topic", topic)
    active.setdefault("constraints", constraints)
    active.setdefault("success_criteria", goal.get("success_criteria", {}))
    for key in (
        "success_criteria", "convergence_policy", "planning_policy",
        "prompt_overrides", "search", "source_policy", "output_policy",
        "model_policy", "research_react",
    ):
        if not isinstance(active.get(key), dict):
            active[key] = {}
    configuration["active"] = active
    for key in ("patch_history", "diagnostics"):
        raw = configuration.get(key)
        configuration[key] = (
            [item for item in raw if isinstance(item, dict)]
            if isinstance(raw, list)
            else []
        )
    if not isinstance(configuration.get("source_project"), dict):
        configuration["source_project"] = {}

    state.update({
        "version": _safe_nonnegative_int(state.get("version", 0), 0),
        "run": run,
        "goal": goal,
        "plan": plan,
        "queries": _collection("queries"),
        "artifacts": _collection("artifacts"),
        "sections": _collection("sections"),
        "evidence_links": _collection("evidence_links"),
        "issues": _collection("issues"),
        "evidence": evidence,
        "quality": quality,
        "control": control,
        "configuration": configuration,
        "messages": _dict_list("messages"),
        "work_items": merge_work_items([], _dict_list("work_items")),
        "patch_history": merge_patch_history([], _dict_list("patch_history")),
    })
    return state  # type: ignore[return-value]


def _safe_nonnegative_int(value: Any, default: int = 0) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError, OverflowError):
        return default


def build_initial_state(
    *,
    run_id: str,
    topic: str | None = None,
    constraints: str | None = None,
    direction: str | None = None,
) -> WorkspaceState:
    from src.project import load_project_config
    project_config = load_project_config()
    research = project_config.get("research_react")
    project_config = {**project_config, "research_react": {"enabled": True, **(research if isinstance(research, dict) else {})}}
    direction_cfg = get_research_direction_config(direction or os.getenv("RESEARCH_DIRECTION"))
    direction_context = build_direction_context(direction_cfg)
    return create_initial_workspace(
        run_id=run_id,
        topic=(topic or DEFAULT_RESEARCH_TOPIC or "General research topic").strip(),
        constraints=(
            constraints or DEFAULT_RESEARCH_CONSTRAINTS or "No additional constraints."
        ).strip(),
        direction_context=direction_context,
        project_config=project_config,
    )


def _merge_stream_update(
    state: WorkspaceState,
    update: dict[str, Any],
) -> WorkspaceState:
    merged: WorkspaceState = {**state, **update}  # type: ignore[assignment]

    def _appendable(value: Any) -> list[Any]:
        # LangGraph reducers normally provide lists, but a malformed custom
        # node/model response can persist a scalar or mapping here.  Treat
        # those as an empty append rather than iterating characters/keys (or
        # raising ``TypeError`` on an integer) while handling the stream.
        if isinstance(value, list):
            return list(value)
        if isinstance(value, tuple):
            return list(value)
        return []

    if "messages" in update:
        merged["messages"] = [*_appendable(state.get("messages", [])), *_appendable(update["messages"])]
    if "work_items" in update:
        merged["work_items"] = merge_work_items(state.get("work_items", []), update["work_items"])
    if "patch_history" in update:
        merged["patch_history"] = merge_patch_history([], update["patch_history"])
    return merged


def _recursion_limit_for_workspace(state: WorkspaceState) -> int:
    """Size LangGraph's step cap from the configured workspace budgets."""
    raw_control = state.get("control", {}) if isinstance(state, dict) else {}
    control = raw_control if isinstance(raw_control, dict) else {}
    raw_budget = control.get("budget", {})
    budget = raw_budget if isinstance(raw_budget, dict) else {}
    def _safe_int(value: Any, default: int) -> int:
        try:
            return max(0, int(value or default))
        except (TypeError, ValueError):
            return default

    max_iterations = _safe_int(control.get("max_iterations", 12), 12)
    max_search_rounds = _safe_int(budget.get("max_search_rounds", 3), 3)
    max_verification_batches = _safe_int(
        budget.get("max_verification_batches", 12), 12,
    )
    # Most expert actions are followed by a controller turn. Verification can
    # legitimately add many extra turns because it is batched independently.
    estimated_steps = 2 * (
        max_iterations
        + max_search_rounds
        + max_verification_batches
        + 12
    )
    # A real graph turn also contains controller/commit/checkpoint work that
    # is not represented by the three explicit budgets above.  Keep a safety
    # margin above the historical floor of 100 so a valid, heavily batched
    # run cannot hit LangGraph's recursion guard before the deterministic
    # terminal rules execute.  The controller still owns the semantic stop
    # condition; this is only a last-resort execution ceiling.
    return min(1000, max(128, estimated_steps + 48))


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _runtime_timeout(
    env_name: str,
    default: float,
    cap_env_name: str,
    cap_default: float,
) -> float:
    """Resolve a CLI timeout while preventing stale, multi-minute hangs."""
    try:
        value = float(os.getenv(env_name, str(default)))
    except (TypeError, ValueError):
        value = default
    if not math.isfinite(value):
        value = default
    try:
        cap = float(os.getenv(cap_env_name, str(cap_default)))
    except (TypeError, ValueError):
        cap = cap_default
    if not math.isfinite(cap):
        cap = cap_default
    if not _env_flag("MULTAGENT_ALLOW_LONG_TIMEOUTS"):
        value = min(value, max(0.01, cap))
    return max(0.01, value)


def _cli_runtime_config() -> dict[str, Any]:
    """Return bounded runtime controls injected into every graph node."""
    return {
        "cli_mode": True,
        "llm_call_timeout_seconds": _runtime_timeout(
            "LLM_CALL_TIMEOUT_SECONDS",
            LLM_CALL_HARD_TIMEOUT_SECONDS,
            "MULTAGENT_MAX_LLM_TIMEOUT_SECONDS",
            180.0,
        ),
        "private_cot_timeout_seconds": _runtime_timeout(
            "PRIVATE_COT_TIMEOUT_SECONDS",
            PRIVATE_COT_HARD_TIMEOUT_SECONDS,
            "MULTAGENT_MAX_PRIVATE_COT_TIMEOUT_SECONDS",
            45.0,
        ),
        # Review is a parallel fan-out.  Keep each angle shorter than the
        # composite review deadline so a provider outage can be converted to
        # a deterministic degraded artifact before the controller resumes.
        "review_worker_timeout_seconds": _runtime_timeout(
            "REVIEW_WORKER_TIMEOUT_SECONDS",
            REVIEW_WORKER_HARD_TIMEOUT_SECONDS,
            "MULTAGENT_MAX_REVIEW_WORKER_TIMEOUT_SECONDS",
            REVIEW_WORKER_HARD_TIMEOUT_SECONDS,
        ),
        # Review prompts are large and fan out in parallel.  Prefer a
        # responsive model by default so a slow high-reasoning gateway cannot
        # consume the whole worker deadline; operators can restore intrinsic
        # capability routing with MULTAGENT_ALLOW_SLOW_REVIEW=1.
        "review_fast_path": not _env_flag("MULTAGENT_ALLOW_SLOW_REVIEW"),
        # Verification is also batched over a large evidence prompt. Prefer a
        # responsive structured model for the CLI path; set
        # MULTAGENT_ALLOW_SLOW_VERIFY=1 to restore intrinsic capability
        # routing.
        "verify_fast_path": not _env_flag("MULTAGENT_ALLOW_SLOW_VERIFY"),
        # Ignore stale provider-reliability bias for the two bounded fan-out
        # stages; choose the alias with the highest declared/observed speed.
        "latency_first": not _env_flag("MULTAGENT_DISABLE_LATENCY_FIRST"),
        "latency_first_stages": ["review", "verify"],
        # If strict convergence budgets are exhausted after a verified draft,
        # preserve one clearly marked candidate in the run directory. This
        # keeps an operational run from ending with no plan at all while the
        # publication gate still prevents writing a blocker-bearing plan to
        # the project root. Set MULTAGENT_DISABLE_DEGRADED_FINAL_PLAN=1 to
        # retain the old hard-fail behavior.
        "allow_degraded_final_plan": not _env_flag(
            "MULTAGENT_DISABLE_DEGRADED_FINAL_PLAN"
        ),
        # Report depth augmentation is optional and runs after the report
        # fan-out.  Keep both its per-report and aggregate budgets explicit so
        # a long provider response cannot consume the parent graph turn.
        "report_augment_timeout_seconds": _runtime_timeout(
            "REPORT_AUGMENT_TIMEOUT_SECONDS",
            REPORT_AUGMENT_HARD_TIMEOUT_SECONDS,
            "MULTAGENT_MAX_REPORT_AUGMENT_TIMEOUT_SECONDS",
            REPORT_AUGMENT_HARD_TIMEOUT_SECONDS,
        ),
        "report_augment_stage_timeout_seconds": _runtime_timeout(
            "REPORT_AUGMENT_STAGE_TIMEOUT_SECONDS",
            REPORT_AUGMENT_STAGE_HARD_TIMEOUT_SECONDS,
            "MULTAGENT_MAX_REPORT_AUGMENT_STAGE_TIMEOUT_SECONDS",
            REPORT_AUGMENT_STAGE_HARD_TIMEOUT_SECONDS,
        ),
        # Bound non-LLM setup, persistence, and each LangGraph turn as well.
        # These controls are deliberately separate from the provider request
        # timeout: a database lock or a custom adapter can stall without ever
        # reaching an LLM transport timeout.
        "workspace_setup_timeout_seconds": _runtime_timeout(
            "WORKSPACE_SETUP_TIMEOUT_SECONDS",
            WORKSPACE_SETUP_HARD_TIMEOUT_SECONDS,
            "MULTAGENT_MAX_WORKSPACE_SETUP_TIMEOUT_SECONDS",
            WORKSPACE_SETUP_HARD_TIMEOUT_SECONDS,
        ),
        "workspace_persist_timeout_seconds": _runtime_timeout(
            "WORKSPACE_PERSIST_TIMEOUT_SECONDS",
            WORKSPACE_PERSIST_HARD_TIMEOUT_SECONDS,
            "MULTAGENT_MAX_WORKSPACE_PERSIST_TIMEOUT_SECONDS",
            WORKSPACE_PERSIST_HARD_TIMEOUT_SECONDS,
        ),
        "workspace_step_timeout_seconds": _runtime_timeout(
            "WORKSPACE_STEP_TIMEOUT_SECONDS",
            WORKSPACE_STEP_HARD_TIMEOUT_SECONDS,
            "MULTAGENT_MAX_WORKSPACE_STEP_TIMEOUT_SECONDS",
            WORKSPACE_STEP_HARD_TIMEOUT_SECONDS,
        ),
        "experience_timeout_seconds": _runtime_timeout(
            "EXPERIENCE_TIMEOUT_SECONDS",
            EXPERIENCE_HARD_TIMEOUT_SECONDS,
            "MULTAGENT_MAX_EXPERIENCE_TIMEOUT_SECONDS",
            EXPERIENCE_HARD_TIMEOUT_SECONDS,
        ),
        # Thinking aliases are useful when explicitly requested, but several
        # compatible gateways expose them as a slow/nonexistent endpoint.  A
        # normal CLI run should prefer a responsive base model and fall back
        # to thinking only when the operator opts in.
        "disable_thinking": not _env_flag("MULTAGENT_ENABLE_THINKING"),
        # Private deliberation is intentionally opt-in for the CLI.  It is a
        # best-effort diagnostic and otherwise doubles every provider call.
        "disable_private_cot": not _env_flag("MULTAGENT_ENABLE_PRIVATE_COT"),
    }


def _safe_log_event(logger: Any, stage: str, status: str, **payload: Any) -> None:
    """Logging must never turn a recoverable provider error into a crash."""
    if not logger or not hasattr(logger, "log_event"):
        return
    try:
        logger.log_event(stage, status, **payload)
    except Exception:
        return


def _safe_save_snapshot(
    logger: Any,
    index: int,
    node_name: str,
    state: WorkspaceState,
) -> None:
    if not logger or not hasattr(logger, "save_snapshot"):
        return
    try:
        logger.save_snapshot(index, node_name, state)
    except Exception as exc:
        _safe_log_event(
            logger,
            "snapshot",
            "warning",
            message="failed to save run snapshot",
            node=node_name,
            error=f"{type(exc).__name__}: {sanitize_error(exc)}"[:500],
        )


def _mark_failed_state(
    state: WorkspaceState,
    exc: BaseException,
    *,
    status: str = "failed",
) -> WorkspaceState:
    """Add a sanitized terminal diagnostic while preserving all prior work."""
    failed: WorkspaceState = {**state}  # type: ignore[assignment]
    run = dict(state.get("run", {}) or {})
    control = dict(state.get("control", {}) or {})
    quality = dict(state.get("quality", {}) or {})
    message = f"{type(exc).__name__}: {sanitize_error(exc)}"[:1000]
    run["status"] = status
    run["error"] = message
    marker = "pipeline_interrupted" if status == "cancelled" else "pipeline_error"
    if isinstance(exc, Exception) and is_model_rate_limit(exc):
        marker = "gateway_rate_limited"
    control["stop_reason"] = marker
    control["last_error"] = message
    blockers = list(quality.get("blockers", []) or [])
    if marker not in blockers:
        blockers.append(marker)
    quality["blockers"] = blockers
    failed["run"] = run
    failed["control"] = control
    failed["quality"] = quality
    return failed


async def _persist_terminal_state(
    container: Any,
    run_id: str,
    state: WorkspaceState,
    *,
    logger: Any | None = None,
) -> None:
    store = getattr(container, "workspace_store", None) if container else None
    if not store:
        return
    status = str((state.get("run") or {}).get("status") or "failed")
    try:
        durable = await store.get_snapshot(run_id)
        if _newer_research_progress(durable, state):
            state = {**durable, "run": {**durable["run"], **{
                key: value for key, value in state.get("run", {}).items()
                if key in {"status", "error", "previous_error"}
            }}}
        await store.update_snapshot(run_id, state, status=status)
        return
    except KeyError:
        # Setup may have failed before the run row was created.  Initializing
        # here makes the failed run resumable/diagnosable on the next command.
        pass
    except Exception as exc:
        _safe_log_event(
            logger,
            "workspace_store",
            "warning",
            message="failed to persist terminal workspace state",
            error=f"{type(exc).__name__}: {sanitize_error(exc)}"[:500],
        )
        return
    try:
        await store.init_run(
            run_id,
            str(getattr(container, "user_id", "default") or "default"),
            state,
        )
        await store.update_snapshot(run_id, state, status=status)
    except Exception as exc:
        _safe_log_event(
            logger,
            "workspace_store",
            "warning",
            message="failed to initialize terminal workspace state",
            error=f"{type(exc).__name__}: {sanitize_error(exc)}"[:500],
        )


def _newer_research_progress(stored: WorkspaceState, checkpoint: WorkspaceState) -> bool:
    if _safe_nonnegative_int(stored.get("version"), 0) <= _safe_nonnegative_int(checkpoint.get("version"), 0):
        return False
    plan = stored.get("plan") or {}
    durable = plan.get("research_execution")
    return bool(durable) and (
        durable != (checkpoint.get("plan") or {}).get("research_execution") or bool(plan.get("research_evidence_pending"))
    )


async def _research_resume_snapshot(store: Any, run_id: str, checkpoint: WorkspaceState) -> WorkspaceState:
    """A research task can commit progress between two CLI graph checkpoints."""
    try:
        stored = await store.get_snapshot(run_id)
    except KeyError:
        return checkpoint
    persisted = _normalize_workspace_snapshot(stored, run_id=run_id)
    if persisted is None or not _newer_research_progress(persisted, checkpoint):
        return checkpoint
    if persisted["run"].get("status") in {"cancelled", "failed"}:
        return _reopen_failed_resume(persisted)
    return persisted


async def run_workspace(
    *,
    initial_state: WorkspaceState,
    logger: RunLogger,
    resume: bool = False,
) -> WorkspaceState:
    from src.agents.providers import build_providers
    from src.context import set_current_run_logger

    set_current_run_logger(logger)
    normalized_initial = _normalize_workspace_snapshot(
        initial_state,
        run_id=str(getattr(logger, "run_id", "") or ""),
    )
    if normalized_initial is not None:
        initial_state = normalized_initial
    result: WorkspaceState = dict(initial_state)  # type: ignore[assignment]
    # A resumed invocation shares the same run directory.  Continue numbering
    # after existing checkpoints so a retry never overwrites the original
    # initial/partial snapshots that are needed for recovery and audit.
    snapshot_idx = _next_snapshot_index(logger)
    container: Any | None = None
    failure: BaseException | None = None
    store_ready = not resume
    runtime: dict[str, Any] = {}
    _safe_save_snapshot(logger, snapshot_idx, "initial", result)

    try:
        runtime = _cli_runtime_config()
        # Runtime-only controls are not part of the persisted blackboard
        # schema, so copy the degraded-candidate policy into control state for
        # deterministic controller routing (including explicit resumes).
        runtime_allow_degraded = bool(
            runtime.get("allow_degraded_final_plan")
        )
        raw_control = result.get("control", {})
        control = dict(raw_control) if isinstance(raw_control, dict) else {}
        control["allow_degraded_final_plan"] = runtime_allow_degraded
        result["control"] = control
        initial_state = result
        providers = build_providers()
        container = await await_with_hard_timeout(
            build_container_async("default"),
            runtime["workspace_setup_timeout_seconds"],
            operation="workspace container setup",
        )
        if resume:
            persisted = await await_with_hard_timeout(
                _research_resume_snapshot(container.workspace_store, logger.run_id, initial_state),
                runtime["workspace_setup_timeout_seconds"], operation="research checkpoint recovery",
            )
            if persisted is not initial_state:
                result = initial_state = persisted
                result["control"]["allow_degraded_final_plan"] = runtime_allow_degraded
            initial_state["version"] = await await_with_hard_timeout(
                container.workspace_store.resume_run(logger.run_id, container.user_id, initial_state),
                runtime["workspace_setup_timeout_seconds"],
                operation="workspace store resume",
            )
            store_ready = True
        else:
            await await_with_hard_timeout(
                container.workspace_store.init_run(logger.run_id, container.user_id, initial_state),
                runtime["workspace_setup_timeout_seconds"],
                operation="workspace store initialization",
            )
        config = {
            "configurable": {
                "thread_id": logger.run_id,
                "user_id": container.user_id,
                "providers": providers,
                "logger": logger,
                "memory": container.memory,
                "experience": container.experience,
                "workspace_store": container.workspace_store,
                **runtime,
            },
            "recursion_limit": _recursion_limit_for_workspace(initial_state),
        }
        if runtime.get("disable_private_cot"):
            print(
                "  [INFO] Private deliberation disabled for CLI reliability "
                "(set MULTAGENT_ENABLE_PRIVATE_COT=1 to enable).",
                flush=True,
            )

        graph = build_graph()

        async def _bounded_graph_chunks():
            """Yield graph updates while bounding every node turn."""
            stream = graph.astream(
                initial_state,
                config=config,
                stream_mode="updates",
            )
            iterator = stream.__aiter__()
            try:
                while True:
                    try:
                        yield await await_with_hard_timeout(
                            iterator.__anext__(),
                            runtime["workspace_step_timeout_seconds"],
                            operation="workspace graph step",
                        )
                    except StopAsyncIteration:
                        return
            finally:
                close = getattr(iterator, "aclose", None)
                if callable(close):
                    try:
                        # Some transports wait for a remote stream to finish
                        # even after ``__anext__`` was cancelled.  Cleanup is
                        # best effort and must not defeat the per-step hard
                        # deadline that triggered this path.
                        await await_with_hard_timeout(
                            close(),
                            min(
                                runtime.get(
                                    "workspace_persist_timeout_seconds",
                                    WORKSPACE_PERSIST_HARD_TIMEOUT_SECONDS,
                                ),
                                2.0,
                            ),
                            operation="workspace graph iterator cleanup",
                            cancel_grace_seconds=0.05,
                        )
                    except BaseException:
                        # A cancelled/failed graph is already being recorded
                        # by the outer handler; cleanup must not mask it.
                        pass

        try:
            async for chunk in _bounded_graph_chunks():
                if not isinstance(chunk, dict):
                    continue
                for node_name, update in chunk.items():
                    if str(node_name).startswith("__"):
                        continue
                    if isinstance(update, dict) and update:
                        result = _merge_stream_update(result, update)
                    label = _NODE_LABELS.get(str(node_name), str(node_name))
                    print(f"  [OK] {label}", flush=True)
                    _safe_log_event(logger, "node_complete", "ok", node=node_name)
                    snapshot_idx += 1
                    _safe_save_snapshot(logger, snapshot_idx, str(node_name), result)
                    try:
                        logger.save_artifacts(result.get("artifacts", {}))
                    except Exception as exc:
                        _safe_log_event(
                            logger,
                            "artifacts",
                            "warning",
                            message="failed to save node artifacts",
                            node=str(node_name),
                            error=f"{type(exc).__name__}: {sanitize_error(exc)}"[:500],
                        )
        except (KeyboardInterrupt, asyncio.CancelledError) as exc:
            failure = exc
            result = _mark_failed_state(result, exc, status="cancelled")
            _safe_log_event(
                logger,
                "pipeline",
                "warning",
                message="run interrupted by cancellation",
                error=f"{type(exc).__name__}: {sanitize_error(exc)}"[:500],
            )
            # Cancellation should still release the caller's task; terminal
            # persistence is handled below before re-raising.
            if isinstance(exc, asyncio.CancelledError):
                raise
        except Exception as exc:
            failure = exc
            result = _mark_failed_state(result, exc)
            message = f"{type(exc).__name__}: {sanitize_error(exc)}"[:1000]
            _safe_log_event(logger, "pipeline", "error", message=message)
            try:
                logger.save_failure_sample(
                    "pipeline",
                    {
                        "error_type": type(exc).__name__,
                        "error": sanitize_error(exc)[:1000],
                        "last_node": result.get("control", {}).get("last_action", ""),
                        "workspace_version": result.get("version", 0),
                    },
                )
            except Exception:
                pass

        # A stream that ends without stop/fail is an incomplete run, not a
        # successful result.  Mark it explicitly so it can be resumed.
        if failure is None:
            status = str((result.get("run") or {}).get("status") or "")
            if status not in {"completed", "failed", "cancelled"}:
                failure = RuntimeError("graph ended without a terminal stop/fail node")
                result = _mark_failed_state(result, failure)
                _safe_log_event(
                    logger,
                    "pipeline",
                    "error",
                    message=str(failure),
                )
    except (KeyboardInterrupt, asyncio.CancelledError) as exc:
        # Setup can also be interrupted before the graph starts.
        failure = exc
        result = _mark_failed_state(result, exc, status="cancelled")
        if isinstance(exc, asyncio.CancelledError):
            raise
    except Exception as exc:
        failure = exc
        result = _mark_failed_state(result, exc)
        message = f"{type(exc).__name__}: {sanitize_error(exc)}"[:1000]
        _safe_log_event(logger, "pipeline", "error", message=message)
        try:
            logger.save_failure_sample(
                "pipeline_setup",
                {"error_type": type(exc).__name__, "error": sanitize_error(exc)[:1000]},
            )
        except Exception:
            pass
    finally:
        if failure is not None and store_ready:
            persist_timeout = runtime.get(
                "workspace_persist_timeout_seconds",
                WORKSPACE_PERSIST_HARD_TIMEOUT_SECONDS,
            )
            try:
                await await_with_hard_timeout(
                    _persist_terminal_state(container, logger.run_id, result, logger=logger),
                    persist_timeout,
                    operation="terminal workspace persistence",
                    cancel_grace_seconds=0.05,
                )
            except asyncio.CancelledError:
                # Preserve the caller's cancellation semantics; the local
                # terminal snapshot below is still attempted in this finally.
                if not isinstance(failure, asyncio.CancelledError):
                    _safe_log_event(
                        logger,
                        "workspace_store",
                        "warning",
                        message="terminal persistence was cancelled",
                    )
            except Exception as exc:
                _safe_log_event(
                    logger,
                    "workspace_store",
                    "warning",
                    message="terminal persistence exceeded its deadline",
                    error=f"{type(exc).__name__}: {sanitize_error(exc)}"[:500],
                )

        # Keep a local terminal snapshot even when container setup failed (or
        # the backing workspace store is temporarily unavailable).  The CLI
        # resume path reads these snapshots first, so an interrupted run must
        # never be left looking perpetually ``active`` just because persistence
        # could not be reached during error handling.
        snapshot_idx += 1
        _safe_save_snapshot(logger, snapshot_idx, "terminal", result)

        # Prefer the persisted snapshot only when it is a valid workspace.  A
        # failed read must not replace a useful in-memory partial result.
        if container is not None and store_ready:
            try:
                persisted = await await_with_hard_timeout(
                    container.workspace_store.get_snapshot(logger.run_id),
                    runtime.get(
                        "workspace_persist_timeout_seconds",
                        WORKSPACE_PERSIST_HARD_TIMEOUT_SECONDS,
                    ),
                    operation="terminal workspace readback",
                    cancel_grace_seconds=0.05,
                )
                if isinstance(persisted, dict) and isinstance(persisted.get("run"), dict):
                    persisted_status = str(
                        persisted.get("run", {}).get("status") or ""
                    )
                    # A store can still return the pre-failure ``active``
                    # snapshot when terminal persistence was unavailable or
                    # eventually consistent.  Never replace the richer
                    # in-memory failure state with that stale value.
                    if (
                        failure is None
                        or persisted_status in {"completed", "failed", "cancelled"}
                    ):
                        result = persisted  # type: ignore[assignment]
            except Exception:
                pass

        try:
            _save_outputs(logger, result)
        except Exception as exc:
            _safe_log_event(
                logger,
                "pipeline",
                "warning",
                message="failed to save final outputs",
                error=f"{type(exc).__name__}: {sanitize_error(exc)}"[:500],
            )
        try:
            await await_with_hard_timeout(
                _record_experience(logger.run_id, result, container=container),
                runtime.get(
                    "experience_timeout_seconds",
                    EXPERIENCE_HARD_TIMEOUT_SECONDS,
                ),
                operation="run experience recording",
                cancel_grace_seconds=0.05,
            )
        except asyncio.CancelledError:
            if not isinstance(failure, asyncio.CancelledError):
                _safe_log_event(
                    logger,
                    "experience",
                    "warning",
                    message="experience recording was cancelled",
                )
        except Exception as exc:
            _safe_log_event(
                logger,
                "experience",
                "warning",
                message="experience recording exceeded its deadline",
                error=f"{type(exc).__name__}: {sanitize_error(exc)}"[:500],
            )

    if failure is not None and not isinstance(failure, asyncio.CancelledError):
        print(
            f"\n[ERROR] Pipeline stopped safely: "
            f"{type(failure).__name__}: {sanitize_error(failure)}",
            file=sys.stderr,
            flush=True,
        )
        print(
            f"  Run saved at {logger.run_dir}. You can retry with: "
            f"python main.py --resume {logger.run_id}",
            file=sys.stderr,
            flush=True,
        )
    return result


async def main() -> None:
    logger = RunLogger()
    try:
        state = build_initial_state(run_id=logger.run_id)
    except Exception as exc:
        message = f"{type(exc).__name__}: {sanitize_error(exc)}"
        _safe_log_event(logger, "pipeline_setup", "error", message=message)
        try:
            logger.save_failure_sample(
                "pipeline_setup",
                {"error_type": type(exc).__name__, "error": sanitize_error(exc)[:1000]},
            )
        except Exception:
            pass
        print(f"[ERROR] Unable to build initial workspace: {message}", file=sys.stderr)
        print(f"  Run diagnostics: {logger.run_dir}", file=sys.stderr)
        return
    print(f"\n{SEP}")
    print(f"  GoodMind Workspace Agent - {logger.run_id}")
    print(f"{SEP}\n")
    await run_workspace(initial_state=state, logger=logger)


async def resume_pipeline(run_id: str) -> None:
    state = _load_latest_snapshot(run_id)
    if state is None:
        print(f"Error: no workspace snapshot found for {run_id}")
        return
    current_status = str((state.get("run") or {}).get("status") or "").lower()
    if current_status in {"failed", "cancelled"}:
        checkpoint = _load_latest_resumable_snapshot(run_id)
        if checkpoint is not None:
            state = checkpoint
        state = _reopen_failed_resume(state)
        print(
            "  [INFO] Reopening the latest non-terminal checkpoint for an explicit retry; "
            "the prior terminal result remains in the run audit.",
            flush=True,
        )
    elif current_status == "completed":
        print(
            "  [INFO] This run is already completed; use `python main.py` to start a new run.",
            flush=True,
        )
        return
    logger = RunLogger(run_id=run_id)
    print(f"\n{SEP}")
    print(f"  Resume GoodMind Workspace - {run_id}")
    print(f"{SEP}\n")
    await run_workspace(initial_state=state, logger=logger, resume=True)


def _save_outputs(logger: RunLogger, state: WorkspaceState) -> None:
    flat = node_input_state(state)
    plan = flat.get("final_plan")
    if not isinstance(plan, dict):
        # Malformed model output is an incomplete run, not a reason for the
        # cleanup/reporting path to raise another ``AttributeError``.
        plan = None
    markdown = flat.get("final_markdown")
    # A few integrations (and the lightweight test logger) only expose a
    # ``run_id``.  Keep output persistence/reporting useful for those logger
    # implementations instead of turning a completed run into an
    # AttributeError while printing diagnostics.
    logger_run_dir = getattr(logger, "run_dir", None)
    if logger_run_dir is None:
        logger_run_dir = Path("runs") / str(getattr(logger, "run_id", "unknown"))
    else:
        logger_run_dir = Path(logger_run_dir)
    if plan:
        logger.save_json("final_plan.json", plan)
        md = markdown or plan_to_markdown_fallback(plan)
        logger.save_text("final_plan.md", md)
        sources = plan.get("sources", [])
        source_count = len(sources) if isinstance(sources, (list, tuple)) else 0
        if _is_publishable_result(state):
            Path("final_plan.md").write_text(md, encoding="utf-8")
            logger.log_event("pipeline", "ok", final_source_count=source_count)
            print(f"\n{SEP}")
            print(f"  Workspace complete - {source_count} sources")
            print(f"  Output: final_plan.md, runs/{logger.run_id}/")
            print(f"{SEP}\n")
        else:
            quality = state.get("quality") if isinstance(state, dict) else {}
            quality = quality if isinstance(quality, dict) else {}
            blockers_raw = quality.get("blockers") or []
            blockers = (
                list(blockers_raw)
                if isinstance(blockers_raw, (list, tuple, set))
                else []
            )
            status = str((state.get("run") or {}).get("status") or "unknown")
            logger.log_event(
                "pipeline",
                "warning",
                message="candidate final plan was not published",
                run_status=status,
                blockers=blockers,
                final_source_count=source_count,
            )
            print(f"\n{SEP}")
            print("  Workspace ended with an unpublished candidate")
            print(f"  Status: {status}; blockers: {', '.join(blockers) or 'unknown'}")
            print(f"  Candidate: {logger_run_dir / 'final_plan.md'}")
            print(f"{SEP}\n")
    else:
        logger.log_event("pipeline", "warning", message="completed without final_plan")
        print(f"\n{SEP}")
        print(f"  Workspace ended without final_plan")
        print(f"  Run data: {logger_run_dir}")
        print(f"{SEP}\n")


async def _record_experience(run_id: str, state: dict[str, Any], container=None) -> None:
    try:
        if container is None:
            # Do not construct a second (possibly PostgreSQL) container while
            # handling a setup failure.  That would mask the original error or
            # keep a failed CLI invocation hanging on another connection
            # attempt.  The run-local snapshot/log is already preserved.
            return
        flat = node_input_state(state)  # type: ignore[arg-type]
        exp = container.experience
        success = _is_publishable_result(state)
        evidence_table = flat.get("evidence_table", [])
        record_kwargs = {
            "run_id": run_id,
            "perspectives": flat.get("perspectives", []),
            "reports": flat.get("reports", []),
            "evidence_count": (
                len(evidence_table)
                if isinstance(evidence_table, (list, tuple))
                else 0
            ),
            "success": success,
            "error": _run_error_summary(state, success),
        }
        if hasattr(exp, "arecord_run"):
            await exp.arecord_run(**record_kwargs)
        else:
            exp.record_run(**record_kwargs)
        suggestions = exp.analyze_run(run_id)
        if suggestions:
            print(f"\n{SEP}")
            print("  Trace Analysis - Improvement Suggestions")
            print(f"{SEP}")
            for s in suggestions:
                print(f"  - {s}")
            print()
    except Exception as exc:
        try:
            from src.context import get_current_run_logger
            _safe_log_event(
                get_current_run_logger(),
                "experience",
                "warning",
                message="failed to record run experience",
                error=f"{type(exc).__name__}: {sanitize_error(exc)}"[:500],
            )
        except Exception:
            pass


def _run_error_summary(state: dict[str, Any], success: bool) -> str:
    if success:
        return ""
    has_candidate = bool(node_input_state(state).get("final_plan"))  # type: ignore[arg-type]
    label = "unpublished_final_plan" if has_candidate else "no final_plan"
    stop_reason = str((state.get("control") or {}).get("stop_reason") or "")
    if stop_reason:
        return f"{label}:{stop_reason}"
    return label


def _is_publishable_result(state: dict[str, Any]) -> bool:
    """Only completed, blocker-free workspaces may replace final_plan.md."""
    flat = node_input_state(state)  # type: ignore[arg-type]
    status = str((state.get("run") or {}).get("status") or "")
    quality = state.get("quality") if isinstance(state, dict) else {}
    quality = quality if isinstance(quality, dict) else {}
    blockers_raw = quality.get("blockers") or []
    blockers = (
        list(blockers_raw)
        if isinstance(blockers_raw, (list, tuple, set))
        else []
    )
    return status == "completed" and bool(flat.get("final_plan")) and not blockers


def _run_cli(awaitable: Any) -> None:
    """Keep an operator interrupt from producing a second traceback.

    ``asyncio.run`` can surface a keyboard interrupt after it has already
    cancelled the active task.  ``run_workspace`` has a finally block that
    persists the partial/terminal snapshot; this outer guard only keeps the
    console exit clean and returns control to the shell.
    """
    try:
        asyncio.run(awaitable)
    except (KeyboardInterrupt, asyncio.CancelledError):
        print(
            "[WARN] Pipeline interrupted. The latest local snapshot was kept; "
            "resume it with `python main.py --resume <RUN_ID>`. ",
            file=sys.stderr,
            flush=True,
        )
    except Exception as exc:
        # All expected graph/provider failures are handled inside
        # ``run_workspace``.  This final boundary is for unexpected setup or
        # integration errors and must still avoid an opaque Python traceback.
        print(
            f"[ERROR] Pipeline exited safely: {type(exc).__name__}: "
            f"{sanitize_error(exc)}",
            file=sys.stderr,
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GoodMind self-converging workspace")
    parser.add_argument(
        "--resume",
        nargs="?",
        const="__latest__",
        metavar="RUN_ID",
        help="Resume from the latest workspace snapshot",
    )
    args = parser.parse_args()

    if args.resume:
        rid = args.resume
        if rid == "__latest__":
            rid = _find_latest_run()
            if rid is None:
                parser.error("No previous runs found to resume from")
        _run_cli(resume_pipeline(rid))
    else:
        _run_cli(main())
