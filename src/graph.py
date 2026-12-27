"""Self-converging LangGraph workspace assembly.

The graph module now focuses on orchestration. Workspace projection, patch
commit, sessions, and snapshot synchronization live under src.workspace.
"""

from __future__ import annotations

import asyncio
import inspect
import math
import os
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from src.agents.controller import controller_node, controller_router
from src.agents.finalizer import finalize_node
from src.agents.react_research import ResearchLedger, run_research_task
from src.agents.researcher import (
    _deterministic_report_text,
    deterministic_query_record,
    generate_query_node,
    write_report_node,
)
from src.agents.reviewer import run_review_node, _deterministic_review_fallback
from src.agents.url_verify import remember_verified_sources
from src.agents.verifier import verify_node
from src.configurator.agent import configuration_patch_node
from src.constants import (
    REPORT_WORKER_HARD_TIMEOUT_SECONDS,
    REVIEW_WORKER_HARD_TIMEOUT_SECONDS,
)
from src.llm_rate_limit import is_model_rate_limit
from src.model_selection import consume_pending_selections
from src.nodes.coverage_audit import coverage_audit_node
from src.nodes.depth_gate import (
    chain_check_node,
    depth_gate_router,
    report_augment_node,
    report_depth_gate_node,
    _score_report,
)
from src.orchestration.registry import flat_stage_specs
from src.orchestration.runner import make_flat_stage_runner
from src.output import markdown_node
from src.security import sanitize_error
from src.utils import (
    await_with_hard_timeout,
    count_words,
    extract_evidence_ids,
    is_provider_fallback_error,
    stage_fallback_timeout_seconds,
)
from src.workspace.adapters import (
    extract_workspace_patches,
    native_update_for_explicit_patches,
    strip_workspace_patch_field,
)
from src.workspace.commit import (
    apply_workspace_patches,
    attach_workspace,
    commit_patches,
    commit_update,
    content_index_from_value,
    format_patch_rejection,
    latest_model_selection_for_node,
    latest_state,
    log_model_write_trace,
    merge_for_snapshot,
    selection_stage_aliases,
    session_task_brief,
    summarize_patch_write,
    sync_runtime_update,
)
from src.workspace.runtime import complete_action, compute_quality, node_input_state
from src.workspace.research import RESEARCH_TERMINAL, research_execution, research_policy, research_result_id
from src.workspace.state import WorkspacePatch, WorkspaceState

# Compatibility alias for nodes that import PipelineState for type checking.
PipelineState = WorkspaceState

# Compatibility aliases for existing tests and callers that imported graph
# internals before these helpers moved to src.workspace.
_extract_workspace_patches = extract_workspace_patches
_strip_workspace_patch_field = strip_workspace_patch_field
_native_update_for_explicit_patches = native_update_for_explicit_patches
_apply_workspace_patches = apply_workspace_patches
_latest_state = latest_state
_commit_patches = commit_patches
_commit_update = commit_update
_log_model_write_trace = log_model_write_trace
_latest_model_selection_for_node = latest_model_selection_for_node
_selection_stage_aliases = selection_stage_aliases
_summarize_patch_write = summarize_patch_write
_content_index_from_value = content_index_from_value
_format_patch_rejection = format_patch_rejection
_session_task_brief = session_task_brief
_sync_runtime_update = sync_runtime_update
_merge_for_snapshot = merge_for_snapshot
_attach_workspace = attach_workspace
_wrap_flat_node = make_flat_stage_runner


async def _controller_workspace_node(
    state: WorkspaceState,
    config: RunnableConfig,
) -> dict[str, Any]:
    state = await latest_state(state, config)
    attach_workspace(config, state)
    update = await controller_node(state, config)
    return await sync_runtime_update(state, config, update)


async def _configuration_workspace_node(
    state: WorkspaceState,
    config: RunnableConfig,
) -> dict[str, Any]:
    state = await latest_state(state, config)
    attach_workspace(config, state)
    update = await configuration_patch_node(state, config)
    return await sync_runtime_update(state, config, update)


async def _research_workspace_node(state: WorkspaceState, config: RunnableConfig) -> dict[str, Any]:
    state = await latest_state(state, config)
    policy = research_policy(state)
    ledger = ResearchLedger(config, policy)
    specs = state.get("control", {}).get("research_targets", [])[:policy.max_parallel_tasks]
    tasks = research_execution(state)["tasks"]
    ledger.register([spec for spec in specs if tasks.get(spec["id"], {}).get("status") not in RESEARCH_TERMINAL
                     and research_result_id(spec["assignee"], spec["id"]) not in state.get("artifacts", {})])
    io_slots = asyncio.Semaphore(policy.max_parallel_io)
    external_slots = asyncio.Semaphore(policy.max_parallel_io)
    outcomes = await asyncio.gather(
        *(run_research_task(ledger, spec, config, io_slots, external_slots=external_slots) for spec in specs),
        return_exceptions=True,
    )
    for spec, outcome in zip(specs, outcomes):
        if isinstance(outcome, asyncio.CancelledError):
            raise outcome
        if isinstance(outcome, Exception):
            ledger.retire(spec)
            _safe_node_log(config, "research", "error", task_id=spec["id"], error=type(outcome).__name__)
            await ledger.save(spec, status="failed", reason="unexpected_research_error")
    committed = await ledger.snapshot()
    if committed.get("plan", {}).get("research_evidence_pending"):
        for task in research_execution(committed).get("tasks", {}).values():
            spec = task.get("specification")
            if task.get("status") == "running" and isinstance(spec, dict):
                result_id = research_result_id(spec["assignee"], spec["id"])
                if result_id in committed.get("artifacts", {}):
                    artifact = committed["artifacts"][result_id]
                    status = "partial" if artifact.get("metadata", {}).get("unresolved_items") else "completed"
                    await ledger.save(spec, status=status, artifact_id=result_id, pending_finish=None, candidates={})
        committed = await ledger.snapshot()
        pending_ids = set(committed.get("plan", {}).get("research_memory_pending", []))
        if pending_ids:
            configurable = config.get("configurable", {})
            items = [item for item in committed.get("evidence", {}).get("table", []) if item.get("eid") in pending_ids]
            try:
                await await_with_hard_timeout(remember_verified_sources(items, config, configurable.get("logger")),
                                              15, operation="remember research sources", cancel_grace_seconds=0.05)
            except TimeoutError:
                _safe_node_log(config, "research", "warning", message="Evidence indexing reached its deadline.")
        ops = [{"op": "update_plan", "value": {"research_evidence_pending": False, "research_memory_pending": []}}]
        for item in committed.get("artifacts", {}).values():
            if item.get("status") in {"active", "draft"} and item.get("type") in {
                "verification", "verification_batch", "verification_manifest", "review", "final_plan", "markdown",
            }:
                ops.append({"op": "supersede_artifact", "target_id": item["id"]})
        for issue in committed.get("issues", {}).values():
            if issue.get("status", "open") in {"open", "assigned"} and str(issue.get("type", "")).startswith("verification_"):
                ops.append({"op": "resolve_issue", "target_id": issue["id"], "rationale": "Recheck against the updated evidence."})
        # The verifier will start a new manifest for the revised evidence pool.
        ops[0]["value"]["verification_state"] = {}
        budget = {**committed.get("control", {}).get("budget", {}), "verification_batches": 0,
                  "verification_fingerprint": ""}
        ops.append({"op": "update_control", "value": {"budget": budget}})
        committed = await commit_patches(committed, config, [{
            "patch_id": f"research-refresh-{committed['version']}", "author": "research", "ops": ops,
        }], node="research")
    update = complete_action(committed, "research", advance_iteration=bool(specs))
    update["control"]["research_targets"] = []
    return await sync_runtime_update(committed, config, update)


async def _generate_queries_node(
    state: WorkspaceState,
    config: RunnableConfig,
) -> dict[str, Any]:
    state = await latest_state(state, config)
    attach_workspace(config, state)
    flat = node_input_state(state)
    raw_perspectives = flat.get("perspectives", [])
    perspectives = [
        dict(item) for item in raw_perspectives
        if isinstance(item, dict)
    ] if isinstance(raw_perspectives, (list, tuple)) else []
    results = await asyncio.gather(*[
        generate_query_node({**flat, "perspective": p}, config)
        for p in perspectives
    ], return_exceptions=True)
    queries: list[dict[str, Any]] = []
    for idx, result in enumerate(results):
        if isinstance(result, asyncio.CancelledError):
            raise result
        if isinstance(result, BaseException):
            # A malformed perspective/provider response should affect only
            # that Send worker.  Keep a deterministic query record so the
            # search stage can still use the other perspectives and expose a
            # precise diagnostic in the workspace.
            perspective = perspectives[idx] if idx < len(perspectives) else {}
            _log_generate_query_worker_fallback(config, perspective, result)
            queries.append(deterministic_query_record(
                flat,
                perspective,
                selected_provider=str(perspective.get("provider", "")),
                failure=result,
            ))
            continue
        if isinstance(result, dict):
            raw_queries = result.get("queries", [])
            if isinstance(raw_queries, (list, tuple)):
                queries.extend(item for item in raw_queries if isinstance(item, dict))
    committed = await commit_update(state, config, {"queries": queries}, node="generate_queries")
    update = consume_pending_selections(committed, config)
    update.update(complete_action({**committed, **update}, "generate_queries"))
    return await sync_runtime_update(committed, config, update)


def _log_generate_query_worker_fallback(
    config: RunnableConfig,
    perspective: dict[str, Any],
    exc: Exception,
) -> None:
    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    configurable = configurable if isinstance(configurable, dict) else {}
    logger = configurable.get("logger")
    if not logger or not hasattr(logger, "log_event"):
        return
    try:
        logger.log_event(
            "generate_queries",
            "warning",
            perspective=str(perspective.get("name", "")),
            provider=str(perspective.get("provider", "")),
            message=(
                "Query worker failed with a provider-like error; "
                "using deterministic fallback queries."
            ),
            error=f"{type(exc).__name__}: {sanitize_error(exc)}"[:500],
        )
    except Exception:
        return


def _safe_node_log(
    config: RunnableConfig,
    stage: str,
    status: str,
    **payload: Any,
) -> None:
    """Best-effort node diagnostics; logging must never abort the graph."""
    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    configurable = configurable if isinstance(configurable, dict) else {}
    logger = configurable.get("logger")
    if not logger or not hasattr(logger, "log_event"):
        return
    try:
        logger.log_event(stage, status, **payload)
    except Exception:
        return


def _config_with_overrides(
    config: RunnableConfig,
    **overrides: Any,
) -> RunnableConfig:
    """Copy a runnable config without mutating sibling graph tasks."""
    if not isinstance(config, dict):
        return config
    cloned = dict(config)
    raw_configurable = config.get("configurable", {})
    configurable = (
        dict(raw_configurable)
        if isinstance(raw_configurable, dict)
        else {}
    )
    configurable.update(overrides)
    cloned["configurable"] = configurable
    return cloned  # type: ignore[return-value]


def _augmentation_marker_update(
    state: WorkspaceState,
    reason: str,
) -> dict[str, Any]:
    """Mark unfinished augmentation candidates after a bounded failure.

    The original reports were already committed before augmentation starts.
    Keeping them and recording an attempted marker makes the run resumable and
    prevents the depth gate from immediately scheduling the same stalled call
    again on the next controller turn.
    """
    raw_markers = state.get("augmented_reports", []) if isinstance(state, dict) else []
    markers = [
        str(item).strip()
        for item in raw_markers
        if isinstance(item, str) and str(item).strip()
    ] if isinstance(raw_markers, (list, tuple, set)) else []
    marker_set = set(markers)
    routing = state.get("routing_signals", {}) if isinstance(state, dict) else {}
    routing = routing if isinstance(routing, dict) else {}
    raw_candidates = routing.get("thin_reports", [])
    candidates = [
        str(item).strip()
        for item in raw_candidates
        if isinstance(item, str) and str(item).strip()
    ] if isinstance(raw_candidates, (list, tuple, set)) else []
    if not candidates:
        reports = state.get("reports", []) if isinstance(state, dict) else []
        if isinstance(reports, (list, tuple)):
            candidates = [
                str(item.get("perspective") or "").strip()
                for item in reports
                if isinstance(item, dict)
                and str(item.get("perspective") or "").strip()
                and not item.get("failure")
                and _score_report(str(item.get("text") or "")).get("is_thin", False)
            ]
    for name in candidates:
        if name not in marker_set:
            markers.append(name)
            marker_set.add(name)
    return {
        "augmented_reports": markers,
        "messages": [{
            "role": "stage",
            "stage": "report_augment",
            "content": (
                "Report augmentation was bounded and the original reports were kept: "
                f"{str(reason)[:500]}"
            ),
            "degraded": True,
        }],
    }


def _custom_stage_timeout_seconds(
    stage: str,
    config: RunnableConfig,
) -> float:
    """Resolve one bounded deadline for a composite graph node.

    Composite nodes (controller, review, finalize, and report orchestration)
    contain several provider/adapter calls.  They need a boundary of their
    own when the graph is used outside ``main.py``; the CLI adds an additional
    per-iterator deadline around every turn.
    """
    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    configurable = configurable if isinstance(configurable, dict) else {}
    overrides = configurable.get("stage_timeout_seconds")
    explicit: Any | None = None
    if isinstance(overrides, dict):
        explicit = overrides.get(stage)
    elif overrides is not None:
        explicit = overrides
    timeout = stage_fallback_timeout_seconds(stage, explicit)
    try:
        step_timeout = float(configurable.get("workspace_step_timeout_seconds", timeout))
        if math.isfinite(step_timeout):
            # ``main.py`` wraps each graph iterator turn with the same step
            # deadline.  Leave a tail for the composite wrapper to catch the
            # timeout, persist its degraded update, and yield a resumable
            # chunk; otherwise the outer iterator cancels the node first and
            # reports a bare ``workspace graph step exceeded ...`` error.
            safe_step_timeout = max(0.05, step_timeout * 0.90)
            timeout = min(timeout, safe_step_timeout)
    except (TypeError, ValueError, OverflowError):
        pass
    return timeout


async def _safe_custom_stage(
    state: WorkspaceState,
    config: RunnableConfig,
    stage: str,
    fn: Any,
) -> dict[str, Any]:
    """Run a composite node without allowing one exception to kill the graph.

    Flat stages already use ``make_flat_stage_runner``.  Historically the
    composite nodes bypassed that guard, so a malformed review/finalizer
    response or a persistence hiccup escaped to LangGraph and terminated the
    whole run.  This boundary records the error and returns a conservative
    update that the controller can retry or route to a terminal quality gate.
    """
    state = state if isinstance(state, dict) else {}  # type: ignore[assignment]
    try:
        result = fn(state, config)
        if inspect.isawaitable(result):
            result = await await_with_hard_timeout(
                result,
                _custom_stage_timeout_seconds(stage, config),
                operation=f"{stage} composite stage",
            )
        if not isinstance(result, dict):
            raise TypeError(
                f"composite stage '{stage}' returned "
                f"{type(result).__name__}; expected a mapping"
            )
        return result
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        if stage in {"verify_draft", "review"} and is_model_rate_limit(exc):
            raise
        reason = f"{type(exc).__name__}: {sanitize_error(exc)}"[:700]
        _safe_node_log(
            config,
            stage,
            "error",
            message="composite stage failed; continuing with a resumable degraded update",
            error=reason,
        )
        return await _degraded_custom_stage(state, config, stage, reason)


async def _degraded_custom_stage(
    state: WorkspaceState,
    config: RunnableConfig,
    stage: str,
    reason: str,
) -> dict[str, Any]:
    """Create a safe update after a composite-node failure."""
    if stage in {"research", "controller"}:
        state = await latest_state(state, config)
    flat = node_input_state(state)

    if stage == "controller":
        # Controller failure must still produce a legal route.  Reuse its
        # deterministic quality-aware fallback rather than guessing a node.
        from src.agents.controller import (
            _fallback_decision,
            _forced_decision,
            _normalize_decision,
        )
        quality = compute_quality(
            state,
            state.get("quality", {}) if isinstance(state.get("quality", {}), dict) else {},
            issues=state.get("issues", {}) if isinstance(state.get("issues", {}), dict) else {},
            sections=state.get("sections", {}) if isinstance(state.get("sections", {}), dict) else {},
            evidence_links=state.get("evidence_links", {}) if isinstance(state.get("evidence_links", {}), dict) else {},
        )
        # Apply the same terminal/budget guards used by the normal controller
        # before falling back to an ordinary quality-based action.  Otherwise
        # a controller exception at the iteration boundary could repeatedly
        # choose the same action (for example ``review``) and consume the
        # graph recursion limit through the degraded path itself.
        forced = _forced_decision(state, quality)
        decision = _normalize_decision(
            forced or _fallback_decision(state, quality),
            fallback={"action": "fail", "rationale": "controller fallback"},
        )
        run = dict(state.get("run", {})) if isinstance(state.get("run", {}), dict) else {}
        control = dict(state.get("control", {})) if isinstance(state.get("control", {}), dict) else {}
        # A controller failure bypasses ``complete_action`` (the normal
        # expert-node iteration increment).  Advance the counter here so a
        # repeatedly broken custom controller cannot consume the graph's full
        # recursion limit without ever reaching a terminal decision.
        try:
            run["iteration"] = max(0, int(run.get("iteration", 0) or 0)) + 1
        except (TypeError, ValueError, OverflowError):
            run["iteration"] = 1
        history = control.get("decision_history", [])
        history = list(history) if isinstance(history, (list, tuple)) else []
        action = decision.get("action", "fail")
        if action == "research":
            control["research_targets"] = decision.get("targets", [])
        control.update({
            "next_action": action,
            "stop_reason": decision.get("stop_reason", ""),
            "last_error": reason,
            "decision_history": [
                *history,
                {
                    "iteration": run.get("iteration", 0),
                    "action": action,
                    "rationale": decision.get("rationale", ""),
                    "degraded": True,
                },
            ],
        })
        run["status"] = "completed" if action == "stop" else "failed" if action == "fail" else "running"
        if action == "stop":
            run.pop("error", None)
        elif action == "fail":
            run["error"] = (
                "Controller degraded fallback stopped safely: "
                f"{str(decision.get('stop_reason') or 'controller_failure')}: "
                f"{str(decision.get('rationale') or reason)}"
            )[:1000]
        update: dict[str, Any] = {
            "run": run,
            "control": control,
            "quality": quality,
            "messages": [{
                "role": "controller",
                "content": f"Controller degraded fallback: {reason}",
                "decision": decision,
                "degraded": True,
            }],
        }
    elif stage == "finalize":
        # A minimal plan is useful for diagnosis, but publication is still
        # blocked by quality/source gates until the candidate is valid.
        try:
            from src.agents.finalizer import _finalize_minimal_fallback
            update = _finalize_minimal_fallback(flat)
        except Exception:
            update = {"final_plan": None}
        update["messages"] = [{
            "role": "stage",
            "stage": stage,
            "content": f"{stage} failed; a conservative candidate was recorded: {reason}",
            "degraded": True,
        }]
    elif stage == "review":
        # Leave review artifacts absent so the controller cannot mistake a
        # failed review for approval.  It may retry within its bounded budget.
        update = {
            "reviews": [],
            "messages": [{
                "role": "stage",
                "stage": stage,
                "content": f"{stage} failed; review approval is still required: {reason}",
                "degraded": True,
            }],
        }
    elif stage == "verify_draft":
        update = {
            "verification_state": {},
            "verification_report": "",
            "messages": [{
                "role": "stage",
                "stage": stage,
                "content": f"{stage} failed; claims remain unverified: {reason}",
                "degraded": True,
            }],
        }
    elif stage == "write_reports":
        # If the composite deadline fires after report workers have started,
        # their in-memory results may never reach the graph reducer.  Create a
        # deterministic, explicitly degraded artifact for each still-missing
        # perspective so the run remains useful and resumable instead of
        # falling back to an empty report set.
        existing_reports = flat.get("reports", [])
        existing_reports = (
            [item for item in existing_reports if isinstance(item, dict)]
            if isinstance(existing_reports, (list, tuple)) else []
        )
        existing_names = {
            str(item.get("perspective") or "").strip()
            for item in existing_reports
            if str(item.get("perspective") or "").strip()
        }
        fallback_reports: list[dict[str, Any]] = []
        raw_perspectives = flat.get("perspectives", [])
        if isinstance(raw_perspectives, (list, tuple)):
            for perspective in raw_perspectives:
                if not isinstance(perspective, dict):
                    continue
                name = str(perspective.get("name") or "unknown").strip()
                if not name or name in existing_names:
                    continue
                fallback_text = _deterministic_report_text(
                    flat,
                    perspective,
                    failure_reason=reason,
                )
                fallback_reports.append({
                    "perspective": name,
                    "text": fallback_text,
                    "word_count": count_words(fallback_text),
                    "eid_count": len(extract_evidence_ids(fallback_text)),
                    "is_thin": False,
                    "provider": "deterministic_fallback",
                    "selected_provider": str(perspective.get("provider") or ""),
                    "degraded": True,
                    "provider_diagnostics": {
                        "fallback_used": True,
                        "error": reason[:500],
                    },
                })
        update = {
            "reports": fallback_reports,
            "messages": [{
                "role": "stage",
                "stage": stage,
                "content": (
                    f"{stage} exceeded its deadline; deterministic degraded reports were recorded: {reason}"
                ),
                "degraded": True,
            }],
        }
    else:
        update = {
            "messages": [{
                "role": "stage",
                "stage": stage,
                "content": f"{stage} failed and was recorded for retry: {reason}",
                "degraded": True,
            }],
        }

    # Composite nodes normally complete an action themselves.  Do the same
    # for degraded paths so the controller gets another legal turn instead of
    # seeing a stale action forever.  Verification only advances after a
    # successful complete pass.
    if stage != "controller":
        complete_name = {
            "configuration": "revise_configuration",
            "revise_configuration": "revise_configuration",
            "generate_queries": "generate_queries",
            "write_reports": "write_reports",
            "review": "review",
            "verify_draft": "verify_draft",
            "finalize": "finalize",
        }.get(stage, stage)
        try:
            update.update(complete_action(
                {**state, **update},
                complete_name,
                advance_iteration=stage != "verify_draft",
            ))
        except Exception:
            pass
    try:
        return await sync_runtime_update(state, config, update)
    except Exception:
        return update


def _safe_composite_node(stage: str, fn: Any) -> Any:
    async def _node(state: WorkspaceState, config: RunnableConfig) -> dict[str, Any]:
        return await _safe_custom_stage(state, config, stage, fn)

    _node.__name__ = f"{stage}_safe_workspace_node"
    return _node


async def _write_reports_node(
    state: WorkspaceState,
    config: RunnableConfig,
) -> dict[str, Any]:
    # Start the local clock before even the optional store read.  The safe
    # composite wrapper's deadline covers that read too; starting later could
    # accidentally grant workers a second full budget after a slow resume
    # lookup and let the outer graph iterator cancel the node first.
    stage_started_at = asyncio.get_running_loop().time()
    stage_timeout = _custom_stage_timeout_seconds("write_reports", config)
    stage_deadline = stage_started_at + stage_timeout
    state = await latest_state(state, config)
    attach_workspace(config, state)
    flat = node_input_state(state)
    # All report workers, the depth gate, augmentation, and their persistence
    # share one composite deadline.  The clock above ensures optional
    # augmentation cannot start a fresh multi-provider timeout after a slow
    # resume lookup has already consumed part of the turn.
    raw_perspectives = flat.get("perspectives", [])
    perspectives = [
        dict(item) for item in raw_perspectives
        if isinstance(item, dict)
    ] if isinstance(raw_perspectives, (list, tuple)) else []
    max_concurrency = _write_report_max_concurrency(flat)
    remaining_before_workers = max(
        0.05,
        stage_deadline - asyncio.get_running_loop().time(),
    )
    worker_timeout = _write_report_timeout_seconds(
        flat,
        config,
        worker_count=len(perspectives),
        max_concurrency=max_concurrency,
        parent_timeout_seconds=remaining_before_workers,
    )
    sem = asyncio.Semaphore(max_concurrency)

    async def _limited_write_report(perspective: dict[str, Any]) -> dict[str, Any]:
        async with sem:
            try:
                return await await_with_hard_timeout(
                    write_report_node({**flat, "perspective": perspective}, config),
                    worker_timeout,
                    operation=(
                        "write_report worker "
                        f"{str(perspective.get('name') or 'unknown')[:120]}"
                    ),
                )
            except Exception as exc:
                _log_write_report_worker_failure(config, perspective, exc)
                configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
                configurable = configurable if isinstance(configurable, dict) else {}
                if configurable.get("cli_mode"):
                    # The outer worker deadline can fire while the provider
                    # fallback chain is still unwinding.  Keep the CLI
                    # resumable by committing the same conservative report
                    # fallback used by the node itself.
                    fallback_text = _deterministic_report_text(
                        flat,
                        perspective,
                        failure_reason=f"{type(exc).__name__}: {exc}",
                    )
                    return {
                        "reports": [{
                            "perspective": str(perspective.get("name") or "unknown"),
                            "text": fallback_text,
                            "word_count": count_words(fallback_text),
                            "eid_count": len(extract_evidence_ids(fallback_text)),
                            "is_thin": False,
                            "provider": "deterministic_fallback",
                            "selected_provider": str(perspective.get("provider") or ""),
                            "degraded": True,
                            "provider_diagnostics": {
                                "fallback_used": True,
                                "events": [{
                                    "event": "worker_timeout_fallback",
                                    "error_type": type(exc).__name__,
                                    "error": sanitize_error(exc)[:500],
                                }],
                            },
                        }],
                    }
                return {
                    "reports": [{
                        "perspective": str(perspective.get("name") or "unknown"),
                        "text": "",
                        "word_count": 0,
                        "eid_count": 0,
                        "is_thin": True,
                        "provider": str(perspective.get("provider") or ""),
                        "failure": {
                            "type": type(exc).__name__,
                            "message": sanitize_error(exc)[:500],
                        },
                    }],
                }

    results = await asyncio.gather(*[
        _limited_write_report(p)
        for p in perspectives
    ])
    reports: list[dict[str, Any]] = []
    for result in results:
        if not isinstance(result, dict):
            continue
        raw_reports = result.get("reports", [])
        if isinstance(raw_reports, (list, tuple)):
            reports.extend(item for item in raw_reports if isinstance(item, dict))
    _log_write_reports_summary(
        config,
        reports,
        max_concurrency=max_concurrency,
        worker_timeout_seconds=worker_timeout,
    )

    committed = await commit_update(state, config, {"reports": reports}, node="write_reports")
    gate_input = node_input_state(committed)
    gate_result = await report_depth_gate_node(gate_input, config)
    committed = await commit_update(committed, config, gate_result, node="report_depth_gate")
    gate_state = node_input_state(committed)

    augment_rounds = 0
    while depth_gate_router(gate_state) == "report_augment" and augment_rounds < 2:
        remaining = stage_deadline - asyncio.get_running_loop().time()
        # Leave a short tail for the second depth-gate pass, patch commit, and
        # ``complete_action``.  If the report workers used the whole budget,
        # record an attempted augmentation and continue immediately.
        reserve = min(5.0, max(0.25, stage_timeout * 0.05))
        augment_budget = remaining - reserve
        if augment_budget <= 0.05:
            reason = "write_reports composite deadline left no augmentation budget"
            _safe_node_log(
                config,
                "report_augment",
                "warning",
                message="skipping augmentation after report-worker budget was exhausted",
                error=reason,
                remaining_seconds=round(max(0.0, remaining), 3),
            )
            augment_result = _augmentation_marker_update(gate_state, reason)
        else:
            augment_config = _config_with_overrides(
                config,
                # ``report_augment_node`` divides this aggregate slice across
                # all thin reports and applies a per-provider hard timeout.
                report_augment_budget_seconds=augment_budget,
            )
            try:
                augment_result = await await_with_hard_timeout(
                    report_augment_node(gate_state, augment_config),
                    augment_budget,
                    operation="report_augment composite pass",
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                reason = f"{type(exc).__name__}: {sanitize_error(exc)}"[:700]
                _safe_node_log(
                    config,
                    "report_augment",
                    "error",
                    message=(
                        "augmentation pass exceeded its remaining budget; "
                        "original reports were retained"
                    ),
                    error=reason,
                )
                augment_result = _augmentation_marker_update(gate_state, reason)
        committed = await commit_update(committed, config, augment_result, node="report_augment")
        gate_state = node_input_state(committed)
        gate_result = await report_depth_gate_node(gate_state, config)
        committed = await commit_update(committed, config, gate_result, node="report_depth_gate")
        gate_state = node_input_state(committed)
        augment_rounds += 1

    update = consume_pending_selections(committed, config)
    update.update(complete_action({**committed, **update}, "write_reports"))
    return await sync_runtime_update(committed, config, update)


def _write_report_max_concurrency(flat_state: dict[str, Any]) -> int:
    model_policy = flat_state.get("model_policy", {}) if isinstance(flat_state, dict) else {}
    raw = model_policy.get("write_report_max_concurrency", 2) if isinstance(model_policy, dict) else 2
    try:
        value = int(raw)
    except (TypeError, ValueError):
        value = 2
    return max(1, value)


def _review_worker_timeout_seconds(
    flat_state: dict[str, Any],
    config: RunnableConfig | None = None,
    *,
    parent_timeout_seconds: float | None = None,
) -> float:
    """Resolve a bounded timeout for one review fan-out worker.

    The review node is a composite stage: all angle workers must return before
    its own deadline.  This helper accepts project/config overrides for local
    diagnostics, but always leaves a margin below the composite deadline so
    the parent can collect exceptions, commit deterministic fallbacks, and
    hand control back to the supervisor.
    """
    flat_state = flat_state if isinstance(flat_state, dict) else {}
    model_policy = flat_state.get("model_policy", {})
    model_policy = model_policy if isinstance(model_policy, dict) else {}
    configurable = (
        config.get("configurable", {})
        if isinstance(config, dict) else {}
    )
    configurable = configurable if isinstance(configurable, dict) else {}

    default = os.getenv(
        "REVIEW_WORKER_TIMEOUT_SECONDS",
        str(REVIEW_WORKER_HARD_TIMEOUT_SECONDS),
    )
    if "review_worker_timeout_seconds" in model_policy:
        raw: Any = model_policy.get("review_worker_timeout_seconds")
    elif "review_worker_timeout_seconds" in configurable:
        raw = configurable.get("review_worker_timeout_seconds")
    else:
        raw = default
    try:
        value = max(0.01, float(raw))
    except (TypeError, ValueError, OverflowError):
        value = REVIEW_WORKER_HARD_TIMEOUT_SECONDS
    if not math.isfinite(value):
        value = REVIEW_WORKER_HARD_TIMEOUT_SECONDS

    if os.getenv("MULTAGENT_ALLOW_LONG_TIMEOUTS", "0").strip().lower() not in {
        "1", "true", "yes", "on",
    }:
        try:
            cap = max(
                0.01,
                float(os.getenv(
                    "MULTAGENT_MAX_REVIEW_WORKER_TIMEOUT_SECONDS",
                    str(REVIEW_WORKER_HARD_TIMEOUT_SECONDS),
                )),
            )
        except (TypeError, ValueError, OverflowError):
            cap = REVIEW_WORKER_HARD_TIMEOUT_SECONDS
        if not math.isfinite(cap):
            cap = REVIEW_WORKER_HARD_TIMEOUT_SECONDS
        value = min(value, cap)

    # Reserve roughly a quarter of the parent deadline for gather/commit and
    # cancellation cleanup.  The floor keeps tiny test/diagnostic deadlines
    # meaningful while avoiding a zero-second timeout.  A caller that has
    # already spent time in a store read can provide the actual remaining
    # budget; otherwise resolve the configured composite deadline here.
    if parent_timeout_seconds is not None:
        try:
            parent_timeout = float(parent_timeout_seconds)
        except (TypeError, ValueError, OverflowError):
            parent_timeout = float("inf")
        if not math.isfinite(parent_timeout):
            parent_timeout = float("inf")
    else:
        try:
            parent_timeout = _custom_stage_timeout_seconds("review", config or {})
        except Exception:
            parent_timeout = float("inf")
    if math.isfinite(parent_timeout):
        value = min(value, max(0.01, parent_timeout * 0.75))
    return max(0.01, value)


def _review_max_concurrency(
    flat_state: dict[str, Any],
    config: RunnableConfig | None = None,
    *,
    worker_count: int | None = None,
) -> int:
    """Resolve review fan-out concurrency without overwhelming gateways.

    Review prompts contain the complete draft and evidence split.  Sending
    several such requests at once can trigger gateway queueing/rate limits and
    make every request miss its deadline.  The unattended CLI therefore uses
    one worker by default; library callers retain the historical two-worker
    fan-out unless they configure a value explicitly.
    """
    flat_state = flat_state if isinstance(flat_state, dict) else {}
    model_policy = flat_state.get("model_policy", {})
    model_policy = model_policy if isinstance(model_policy, dict) else {}
    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    configurable = configurable if isinstance(configurable, dict) else {}
    raw = model_policy.get("review_max_concurrency")
    if raw is None:
        raw = configurable.get("review_max_concurrency")
    if raw is None:
        raw = 1 if (
            configurable.get("cli_mode")
            or configurable.get("review_fast_path")
        ) else 2
    try:
        value = int(raw)
    except (TypeError, ValueError, OverflowError):
        value = 1
    value = max(1, value)
    if worker_count is not None:
        try:
            value = min(value, max(1, int(worker_count)))
        except (TypeError, ValueError, OverflowError):
            pass
    return value


def _write_report_timeout_seconds(
    flat_state: dict[str, Any],
    config: RunnableConfig | None = None,
    *,
    worker_count: int | None = None,
    max_concurrency: int | None = None,
    parent_timeout_seconds: float | None = None,
) -> float:
    model_policy = flat_state.get("model_policy", {}) if isinstance(flat_state, dict) else {}
    default = os.getenv(
        "REPORT_WORKER_TIMEOUT_SECONDS",
        str(REPORT_WORKER_HARD_TIMEOUT_SECONDS),
    )
    raw = (
        model_policy.get("write_report_timeout_seconds", default)
        if isinstance(model_policy, dict)
        else default
    )
    try:
        value = max(0.01, float(raw))
    except (TypeError, ValueError):
        value = REPORT_WORKER_HARD_TIMEOUT_SECONDS
    if not math.isfinite(value):
        value = REPORT_WORKER_HARD_TIMEOUT_SECONDS

    # A stale `.env` value must not turn every perspective into a ten-minute
    # worker.  Keep deliberately tiny values useful for tests and local
    # diagnostics, while bounding the unattended CLI path.  The escape hatch
    # is explicit because long-running providers are occasionally useful.
    if os.getenv("MULTAGENT_ALLOW_LONG_TIMEOUTS", "0").strip().lower() not in {
        "1", "true", "yes", "on",
    }:
        try:
            cap = max(
                1.0,
                float(os.getenv(
                    "MULTAGENT_MAX_REPORT_WORKER_TIMEOUT_SECONDS",
                    str(REPORT_WORKER_HARD_TIMEOUT_SECONDS),
                )),
            )
        except (TypeError, ValueError):
            cap = REPORT_WORKER_HARD_TIMEOUT_SECONDS
        if not math.isfinite(cap):
            cap = REPORT_WORKER_HARD_TIMEOUT_SECONDS
        value = min(value, cap)
    # A report batch may contain more perspectives than the semaphore can run
    # at once.  Bound each worker by the number of sequential batches and keep
    # a margin for the depth gate, optional augmentation, and patch commit
    # which all share the parent ``write_reports`` deadline.  Without this
    # aggregate cap, four timed-out workers at concurrency two can consume
    # 4 * 180 seconds while the composite node is cancelled at 300 seconds,
    # discarding every fallback report.
    if worker_count is not None:
        try:
            count = max(0, min(int(worker_count), 10000))
        except (TypeError, ValueError, OverflowError):
            count = 0
        try:
            concurrency = max(1, min(int(max_concurrency or 1), 1000))
        except (TypeError, ValueError, OverflowError):
            concurrency = 1
        batches = max(1, math.ceil(max(1, count) / concurrency))
        if parent_timeout_seconds is not None:
            try:
                parent_timeout = float(parent_timeout_seconds)
            except (TypeError, ValueError, OverflowError):
                parent_timeout = float("inf")
            if not math.isfinite(parent_timeout):
                parent_timeout = float("inf")
        else:
            try:
                parent_timeout = _custom_stage_timeout_seconds(
                    "write_reports",
                    config or {},
                )
            except Exception:
                parent_timeout = float("inf")
        if math.isfinite(parent_timeout):
            aggregate_budget = max(0.01, parent_timeout * 0.75)
            value = min(value, max(0.01, aggregate_budget / batches))
    return max(0.01, value)


def _log_write_report_worker_failure(
    config: RunnableConfig,
    perspective: dict[str, Any],
    exc: Exception,
) -> None:
    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    configurable = configurable if isinstance(configurable, dict) else {}
    logger = configurable.get("logger")
    if not logger or not hasattr(logger, "log_event"):
        return
    try:
        logger.log_event(
            "write_report_worker",
            "error",
            perspective=str(perspective.get("name") or "unknown"),
            provider=str(perspective.get("provider") or ""),
            error=f"{type(exc).__name__}: {sanitize_error(exc)}"[:500],
        )
    except Exception:
        return


def _log_write_reports_summary(
    config: RunnableConfig,
    reports: list[dict[str, Any]],
    *,
    max_concurrency: int,
    worker_timeout_seconds: float,
) -> None:
    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    configurable = configurable if isinstance(configurable, dict) else {}
    logger = configurable.get("logger")
    if not logger or not hasattr(logger, "log_event"):
        return
    provider_attempts: dict[str, int] = {}
    fallback_successes = 0
    primary_retry_events = 0
    failed_reports: list[str] = []
    fallback_reports: list[str] = []
    for report in reports:
        if not isinstance(report, dict):
            continue
        perspective = str(report.get("perspective") or "")
        if report.get("failure") or not str(report.get("text") or "").strip():
            failed_reports.append(perspective)
        diagnostics = report.get("provider_diagnostics") or {}
        if isinstance(diagnostics, dict):
            if diagnostics.get("fallback_used"):
                fallback_reports.append(perspective)
            for event in diagnostics.get("events", []) or []:
                if not isinstance(event, dict):
                    continue
                provider = str(event.get("provider") or "unknown")
                provider_attempts[provider] = provider_attempts.get(provider, 0) + 1
                if event.get("event") == "fallback_success":
                    fallback_successes += 1
                if str(event.get("event") or "").startswith("primary_"):
                    primary_retry_events += 1
    status = "warning" if failed_reports else "info" if primary_retry_events or fallback_successes else "ok"
    try:
        logger.log_event(
            "write_reports",
            status,
            total_reports=len(reports),
            failed_reports=failed_reports,
            fallback_reports=fallback_reports,
            primary_retry_events=primary_retry_events,
            fallback_successes=fallback_successes,
            provider_attempts=provider_attempts,
            max_concurrency=max_concurrency,
            worker_timeout_seconds=worker_timeout_seconds,
        )
    except Exception:
        return


async def _verify_draft_node(
    state: WorkspaceState,
    config: RunnableConfig,
) -> dict[str, Any]:
    state = await latest_state(state, config)
    attach_workspace(config, state)
    flat = node_input_state(state)
    raw_configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    configurable = raw_configurable if isinstance(raw_configurable, dict) else {}
    fallback_timeout = min(
        stage_fallback_timeout_seconds("verify", configurable.get("verify_fallback_timeout_seconds")),
        _custom_stage_timeout_seconds("verify_draft", config) * 0.8,
    )
    verify_config = _config_with_overrides(config, verify_fallback_timeout_seconds=fallback_timeout)
    if configurable.get("cli_mode") or configurable.get("verify_fast_path"):
        try:
            configured_llm_timeout = float(
                configurable.get("llm_call_timeout_seconds", 180.0)
            )
        except (TypeError, ValueError, OverflowError):
            configured_llm_timeout = 180.0
        if not math.isfinite(configured_llm_timeout):
            configured_llm_timeout = 180.0
        # Verification is batched, so keep each provider attempt short enough
        # for the fallback chain and the graph-step deadline to retain control.
        provider_timeout = min(configured_llm_timeout, 35.0)
        try:
            configured_private_timeout = float(
                configurable.get("private_cot_timeout_seconds", 45.0)
            )
        except (TypeError, ValueError, OverflowError):
            configured_private_timeout = 45.0
        if not math.isfinite(configured_private_timeout):
            configured_private_timeout = 45.0
        verify_config = _config_with_overrides(
            config,
            llm_call_timeout_seconds=max(8.0, provider_timeout),
            private_cot_timeout_seconds=min(
                max(2.0, configured_private_timeout),
                5.0,
            ),
            verify_fallback_timeout_seconds=min(fallback_timeout, max(20.0, provider_timeout * 2.0)),
        )
    verify_result = await verify_node(flat, verify_config)
    if not isinstance(verify_result, dict):
        verify_result = {}
    merged = await commit_update(state, config, verify_result, node="verify")
    verification_state = verify_result.get("verification_state")
    verification_state = verification_state if isinstance(verification_state, dict) else {}
    if verification_state.get("complete"):
        chain_result = chain_check_node(node_input_state(merged), config)
        merged = await commit_update(merged, config, chain_result, node="chain_check")
    update = consume_pending_selections(merged, verify_config)
    update.update(complete_action(
        {**merged, **update},
        "verify_draft",
        advance_iteration=bool(verification_state.get("complete")),
    ))
    return await sync_runtime_update(merged, config, update)


async def _review_node(
    state: WorkspaceState,
    config: RunnableConfig,
) -> dict[str, Any]:
    review_started_at = asyncio.get_running_loop().time()
    review_timeout = _custom_stage_timeout_seconds("review", config)
    review_deadline = review_started_at + review_timeout
    state = await latest_state(state, config)
    attach_workspace(config, state)
    flat = node_input_state(state)
    raw_angles = flat.get("review_angles", [])
    angles = [
        dict(item) for item in raw_angles
        if isinstance(item, dict)
    ] if isinstance(raw_angles, (list, tuple)) else []
    angles = angles or [
        {"name": "Evidence Review", "focus": "citation quality", "provider": "gpt"},
        {"name": "Completeness Review", "focus": "coverage gaps", "provider": "gpt"},
    ]
    shared = {
        "topic": str(flat.get("topic") or "Research topic"),
        "draft": flat.get("draft", ""),
        "verification_report": flat.get("verification_report", ""),
        "evidence_table": flat.get("evidence_table", []),
        "interaction_brief": flat.get("interaction_brief", []),
        "insight_ledger": flat.get("insight_ledger", []),
        # Internal-only fallback for executors that strip custom
        # ``configurable`` keys from nested worker calls. ``run_review_node``
        # consumes it only for model selection/workspace patch construction;
        # it is never written to the shared blackboard.
        "_workspace": state,
    }

    # ``run_review_node`` has its own provider-fallback deadline, but the
    # composite review stage used to wait for that full deadline as well.  A
    # timeout at the composite boundary then cancelled the whole fan-out just
    # before the worker-level exception handlers could commit their degraded
    # review artifacts.  Keep each worker strictly inside the composite
    # deadline so a provider outage becomes an explicit, bounded review
    # result instead of an unchanged state that the controller retries
    # indefinitely.
    max_review_concurrency = _review_max_concurrency(
        flat,
        config,
        worker_count=len(angles),
    )
    remaining_before_workers = max(
        0.05,
        review_deadline - asyncio.get_running_loop().time(),
    )
    # A semaphore can make the fan-out run in several sequential waves.  Size
    # each worker against one wave (rather than the whole composite deadline)
    # so two stalled angles at CLI concurrency=1 cannot overrun the parent and
    # lose all degraded artifacts when the outer timeout fires.
    review_waves = max(
        1,
        math.ceil(max(1, len(angles)) / max(1, max_review_concurrency)),
    )
    worker_timeout = _review_worker_timeout_seconds(
        flat,
        config,
        parent_timeout_seconds=remaining_before_workers / review_waves,
    )

    # The worker deadline is intentionally shorter than the composite review
    # deadline.  Also give each provider call a slice of that budget so a
    # stalled primary endpoint can fall through to the registry's fallback
    # chain before the worker itself is cancelled.  Without this inner cap a
    # 180-second provider timeout was always cut off at 90 seconds, meaning
    # fallbacks never got a chance to run.
    raw_configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    configurable = raw_configurable if isinstance(raw_configurable, dict) else {}
    # Leave time for the worker to surface a remaining cooldown before the
    # enclosing graph timeout would turn it into a generic review failure.
    fallback_timeout = min(
        stage_fallback_timeout_seconds("review", configurable.get("review_fallback_timeout_seconds")),
        max(0.05, worker_timeout * 0.8),
    )
    worker_config = _config_with_overrides(config, review_fallback_timeout_seconds=fallback_timeout)
    if configurable.get("cli_mode") or configurable.get("review_fast_path"):
        try:
            configured_llm_timeout = float(
                configurable.get("llm_call_timeout_seconds", 180.0)
            )
        except (TypeError, ValueError, OverflowError):
            configured_llm_timeout = 180.0
        if not math.isfinite(configured_llm_timeout):
            configured_llm_timeout = 180.0
        provider_timeout = min(
            configured_llm_timeout,
            max(8.0, worker_timeout * 0.35),
        )
        try:
            configured_private_timeout = float(
                configurable.get("private_cot_timeout_seconds", 45.0)
            )
        except (TypeError, ValueError, OverflowError):
            configured_private_timeout = 45.0
        if not math.isfinite(configured_private_timeout):
            configured_private_timeout = 45.0
        worker_config = _config_with_overrides(
            worker_config,
            llm_call_timeout_seconds=provider_timeout,
            private_cot_timeout_seconds=min(
                configured_private_timeout,
                max(2.0, worker_timeout * 0.1),
            ),
        )

    review_semaphore = asyncio.Semaphore(max_review_concurrency)

    async def _bounded_review_worker(angle: dict[str, Any]) -> dict[str, Any]:
        # Give every fan-out worker an independent config.  Provider
        # selection appends audit metadata to ``configurable``; sharing that
        # mutable list between parallel tasks made selections disappear (or
        # race) and made it difficult to diagnose a slow review route.
        async with review_semaphore:
            task_config = _config_with_overrides(worker_config)
            try:
                return await await_with_hard_timeout(
                    run_review_node({**shared, "review_angle": angle}, task_config),
                    worker_timeout,
                    operation=(
                        "review worker "
                        f"{str(angle.get('name') or 'unknown')[:120]}"
                    ),
                )
            finally:
                # ``append_selection_to_config`` records the selected model on
                # the task-local config. Fold it back into the parent config
                # after the worker exits so review choices remain visible in
                # the workspace audit and on the next resume.
                task_cfg = task_config.get("configurable", {})
                task_cfg = task_cfg if isinstance(task_cfg, dict) else {}
                pending = task_cfg.pop("_workspace_model_selections", [])
                if isinstance(pending, (list, tuple)):
                    parent_cfg = (
                        config.get("configurable", {})
                        if isinstance(config, dict) else {}
                    )
                    parent_cfg = parent_cfg if isinstance(parent_cfg, dict) else {}
                    parent_pending = parent_cfg.get("_workspace_model_selections")
                    if not isinstance(parent_pending, list):
                        parent_pending = []
                        parent_cfg["_workspace_model_selections"] = parent_pending
                    parent_pending.extend(
                        item for item in pending if isinstance(item, dict)
                    )

    results = await asyncio.gather(*[
        _bounded_review_worker(angle)
        for angle in angles
    ], return_exceptions=True)
    patches: list[WorkspacePatch] = []
    for index, result in enumerate(results):
        if isinstance(result, asyncio.CancelledError):
            raise result
        if isinstance(result, Exception) and is_model_rate_limit(result):
            raise result
        if isinstance(result, BaseException):
            # One Send worker must not cancel the other reviews.  Preserve a
            # deterministic, clearly degraded artifact and a blocker so the
            # candidate is not published as if the review had succeeded.
            angle = angles[index] if index < len(angles) else {
                "name": f"Review {index + 1}",
                "focus": "evidence and completeness",
            }
            reason = f"{type(result).__name__}: {sanitize_error(result)}"
            fallback_text = _deterministic_review_fallback(
                {**shared, "review_angle": angle}, angle, reason,
            )
            from src.workspace.patches import build_review_patch
            raw_run = state.get("run", {})
            raw_run = raw_run if isinstance(raw_run, dict) else {}
            try:
                iteration = max(0, int(raw_run.get("iteration", 0) or 0))
            except (TypeError, ValueError, OverflowError):
                iteration = 0
            patches.append(build_review_patch(
                state,
                angle=str(angle.get("name") or f"Review {index + 1}"),
                text=fallback_text,
                iteration=iteration,
                degraded=True,
                failure_reason=reason,
            ))
            _safe_node_log(
                config,
                "review",
                "warning",
                message="review worker failed; deterministic review committed",
                angle=str(angle.get("name") or f"Review {index + 1}"),
                error=reason[:500],
            )
            continue
        patches.extend(extract_workspace_patches(result))

    committed = await commit_patches(state, config, patches, node="review")
    update = consume_pending_selections(committed, config)
    update.update(complete_action({**committed, **update}, "review"))
    _safe_node_log(
        config,
        "review",
        "warning" if any(isinstance(result, BaseException) for result in results) else "ok",
        worker_timeout_seconds=worker_timeout,
        total_workers=len(angles),
        max_concurrency=max_review_concurrency,
        failed_workers=sum(
            1 for result in results if isinstance(result, BaseException)
        ),
    )
    return await sync_runtime_update(committed, config, update)


async def _finalize_workspace_node(
    state: WorkspaceState,
    config: RunnableConfig,
) -> dict[str, Any]:
    state = await latest_state(state, config)
    attach_workspace(config, state)
    flat = node_input_state(state)
    final_result = await finalize_node(flat, config)
    merged = await commit_update(state, config, final_result, node="finalize")
    audit_result = await coverage_audit_node(node_input_state(merged), config)
    merged = await commit_update(merged, config, audit_result, node="coverage_audit")
    md_result = await markdown_node(node_input_state(merged), config)
    merged = await commit_update(merged, config, md_result, node="markdown")
    update = consume_pending_selections(merged, config)
    update.update(complete_action({**merged, **update}, "finalize"))
    return await sync_runtime_update(merged, config, update)


def _stop_node(state: WorkspaceState) -> dict[str, Any]:
    run = dict(state.get("run", {}))
    run["status"] = "completed"
    return {"run": run}


def _fail_node(state: WorkspaceState) -> dict[str, Any]:
    run = dict(state.get("run", {}))
    run["status"] = "failed"
    return {"run": run}


async def _stop_workspace_node(
    state: WorkspaceState,
    config: RunnableConfig,
) -> dict[str, Any]:
    state = await latest_state(state, config)
    update = _stop_node(state)
    return await sync_runtime_update(state, config, update)


async def _fail_workspace_node(
    state: WorkspaceState,
    config: RunnableConfig,
) -> dict[str, Any]:
    state = await latest_state(state, config)
    update = _fail_node(state)
    return await sync_runtime_update(state, config, update)


def build_graph() -> Any:
    builder = StateGraph(WorkspaceState)

    builder.add_node("controller", _safe_composite_node("controller", _controller_workspace_node))
    for spec in flat_stage_specs():
        builder.add_node(
            spec.graph_name,
            make_flat_stage_runner(
                spec.runner_name,
                spec.agent,
                complete_as=spec.complete_as,
            ),
        )
    builder.add_node(
        "revise_configuration",
        _safe_composite_node("revise_configuration", _configuration_workspace_node),
    )
    builder.add_node(
        "generate_queries",
        _safe_composite_node("generate_queries", _generate_queries_node),
    )
    builder.add_node("research", _safe_composite_node("research", _research_workspace_node))
    builder.add_node("write_reports", _safe_composite_node("write_reports", _write_reports_node))
    builder.add_node("verify_draft", _safe_composite_node("verify_draft", _verify_draft_node))
    builder.add_node("review", _safe_composite_node("review", _review_node))
    builder.add_node("finalize", _safe_composite_node("finalize", _finalize_workspace_node))
    builder.add_node("stop", _stop_workspace_node)
    builder.add_node("fail", _fail_workspace_node)

    builder.add_edge(START, "controller")
    builder.add_conditional_edges(
        "controller",
        controller_router,
        {
            "plan_research": "plan_research",
            "research": "research",
            "revise_configuration": "revise_configuration",
            "generate_queries": "generate_queries",
            "search": "search",
            "verify_sources": "verify_sources",
            "write_reports": "write_reports",
            "analyze": "analyze",
            "draft": "draft",
            "verify_draft": "verify_draft",
            "review": "review",
            "finalize": "finalize",
            "stop": "stop",
            "fail": "fail",
        },
    )

    for node in (
        "plan_research",
        "research",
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
    ):
        builder.add_edge(node, "controller")

    builder.add_edge("stop", END)
    builder.add_edge("fail", END)

    return builder.compile(checkpointer=InMemorySaver())
