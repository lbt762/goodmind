"""Supervisor/controller node for the self-converging workspace graph."""

from __future__ import annotations

import json
import math
from typing import Any

from langchain_core.runnables import RunnableConfig

from src.attribution import build_attribution_audit, compact_attribution_audit, preferred_action
from src.context import ContextPacketBuilder
from src.cot import ainvoke_with_private_cot
from src.error_handling import safe_json_loads
from src.utils import build_messages, extract_json_from_response, extract_text_from_response
from src.workspace.research import research_policy, research_targets
from src.workspace.runtime import compute_quality, node_input_state
from src.workspace.state import ControllerAction, ControllerDecision, WorkspaceState


_VALID_ACTIONS: set[str] = {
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
    "stop",
    "fail",
}


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        parsed = float(value)
        return parsed if math.isfinite(parsed) else default
    except (TypeError, ValueError, OverflowError):
        return default


def _safe_mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {}


def _safe_sequence(value: Any) -> list[Any]:
    return list(value) if isinstance(value, (list, tuple)) else []


async def controller_node(
    state: WorkspaceState,
    config: RunnableConfig,
) -> dict[str, Any]:
    """Pick the next expert action from shared workspace state."""
    state = state if isinstance(state, dict) else {}  # type: ignore[assignment]
    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    configurable = configurable if isinstance(configurable, dict) else {}
    logger = configurable.get("logger")
    quality = compute_quality(
        state,
        state.get("quality", {}),
        issues=state.get("issues", {}) if isinstance(state.get("issues", {}), dict) else {},
        sections=state.get("sections", {}) if isinstance(state.get("sections", {}), dict) else {},
        evidence_links=state.get("evidence_links", {}) if isinstance(state.get("evidence_links", {}), dict) else {},
    )
    control = _safe_mapping(state.get("control", {}))
    run = _safe_mapping(state.get("run", {}))
    attribution_audit = build_attribution_audit(state, quality)

    forced = _forced_decision(state, quality)
    decision = forced or await _llm_decision(state, quality, config, attribution_audit)
    decision = _normalize_decision(
        decision,
        fallback=_fallback_decision(state, quality, attribution_audit),
    )

    action = decision["action"]
    control["next_action"] = action
    control["stop_reason"] = decision.get("stop_reason", "")
    if action == "research":
        control["research_targets"] = decision.get("targets", [])
    history = _safe_sequence(control.get("decision_history", []))
    control["decision_history"] = history + [{
        "iteration": run.get("iteration", 0),
        "action": action,
        "rationale": decision.get("rationale", ""),
        "quality": quality,
        "attribution": compact_attribution_audit(attribution_audit),
    }]

    if action in ("stop", "fail"):
        run["status"] = "completed" if action == "stop" else "failed"
        if action == "stop":
            # A resumed run can carry a stale transport/recursion error from
            # an earlier attempt.  Once the controller reaches a clean stop,
            # do not expose that historical failure as the active result.
            run.pop("error", None)
        else:
            # Terminal quality-gate failures are expected control flow, not a
            # new Python exception.  Replace a stale prior-attempt error with
            # a concise, actionable diagnostic while retaining the original
            # text for forensic inspection.
            rationale = str(
                decision.get("rationale")
                or "The workspace did not satisfy its convergence gates."
            )
            stop_reason = str(
                decision.get("stop_reason") or "controller_failure"
            )
            terminal_error = (
                f"Controller stopped safely ({stop_reason}): {rationale}"
            )[:1000]
            previous_error = str(run.get("error") or "")
            if previous_error and previous_error != terminal_error:
                run["previous_error"] = previous_error[:1000]
            run["error"] = terminal_error
            control["last_error"] = run["error"]
    else:
        run["status"] = "running"

    if logger:
        logger.log_event(
            "controller",
            "ok",
            iteration=run.get("iteration", 0),
            action=action,
            rationale=decision.get("rationale", ""),
            stop_reason=decision.get("stop_reason", ""),
            attribution=compact_attribution_audit(attribution_audit),
        )
        if hasattr(logger, "save_decision"):
            logger.save_decision(decision)
        if hasattr(logger, "save_attribution_audit") and attribution_audit.get("item_count"):
            logger.save_attribution_audit({
                "stage": "controller",
                "workspace_version": attribution_audit.get("workspace_version", 0),
                "audit": attribution_audit,
            })

    update = {
        "run": run,
        "quality": quality,
        "control": control,
        "messages": [{
            "role": "controller",
            "iteration": run.get("iteration", 0),
            "content": decision.get("rationale", ""),
            "decision": decision,
            "attribution": compact_attribution_audit(attribution_audit),
        }],
    }
    try:
        from src.model_selection import consume_pending_selections
        update.update(consume_pending_selections({**state, **update}, config))
    except Exception:
        pass
    return update


def controller_router(state: WorkspaceState) -> str:
    control = state.get("control", {}) if isinstance(state, dict) else {}
    return str(control.get("next_action", "fail")) if isinstance(control, dict) else "fail"


def _forced_decision(
    state: WorkspaceState,
    quality: dict[str, Any],
) -> ControllerDecision | None:
    control = _safe_mapping(state.get("control", {}))
    run = _safe_mapping(state.get("run", {}))
    iteration = max(0, _safe_int(run.get("iteration", 0), 0))
    max_iterations = max(1, _safe_int(control.get("max_iterations", 12), 12))
    budget = _safe_mapping(control.get("budget", {}))
    verification_budget_exhausted = _verification_budget_exhausted(quality, budget)
    enabled = research_policy(state).enabled
    primary_source_decision = (
        _react_decision(state, quality, can_dispatch=iteration < max_iterations)
        if enabled else _required_primary_source_decision(state, quality)
    )
    if primary_source_decision is not None:
        return primary_source_decision
    if iteration >= max_iterations:
        # A degraded terminal-finalize pass is intentionally allowed to leave
        # an unpublished candidate when the quality budget is exhausted.  Once
        # that pass has already run, however, prerequisite predicates such as
        # ``_needs_terminal_review`` may remain true (for example when every
        # review worker degraded).  Check the finalize recovery counter before
        # those predicates so the controller cannot select finalize forever
        # and consume LangGraph's recursion limit one no-op turn at a time.
        if (
            quality.get("has_final_plan")
            and _allow_degraded_final_plan(state)
            and _terminal_action_already_attempted(state, "finalize")
        ):
            return {
                "action": "stop",
                "rationale": (
                    "A terminal finalization pass has already produced a final-"
                    "plan candidate. Stopping now so unresolved quality blockers "
                    "remain visible without repeating finalize."
                ),
                "stop_reason": "degraded_final_plan_candidate",
            }
        if not enabled and _needs_source_verification(state):
            if _terminal_action_already_attempted(state, "verify_sources"):
                return _terminal_retry_exhausted_decision(
                    "verify_sources",
                    "Source verification was already attempted after the iteration budget was exhausted, but the evidence pool is still unverified.",
                    stop_reason="source_verification_budget_exhausted",
                )
            return {
                "action": "verify_sources",
                "rationale": (
                    "Maximum iterations reached with unverified evidence still in "
                    "the active citation pool. Verifying and pruning sources before "
                    "any further draft verification or synthesis."
                ),
                "stop_reason": "",
            }
        if _verification_stale_or_incomplete(quality):
            if verification_budget_exhausted:
                return _verification_budget_exhausted_decision()
            return {
                "action": "verify_draft",
                "rationale": (
                    "Maximum iterations reached, but the draft has changed "
                    "since the last verification. Running one bounded "
                    "verification pass before terminal routing."
                ),
                "stop_reason": "",
            }
        if _needs_terminal_report_generation(state, quality):
            if _terminal_action_already_attempted(state, "write_reports"):
                return _terminal_retry_exhausted_decision(
                    "write_reports",
                    "Report generation was already attempted after the iteration budget was exhausted, but required perspectives are still missing.",
                    stop_reason="report_generation_budget_exhausted",
                )
            return {
                "action": "write_reports",
                "rationale": (
                    "Maximum iterations reached with missing perspective reports. "
                    "Running one bounded report-generation pass before terminal "
                    "review or failure routing."
                ),
                "stop_reason": "",
            }
        if _needs_terminal_review(state, quality):
            if _terminal_action_already_attempted(state, "review"):
                if _can_emit_degraded_final_plan(state, quality):
                    return {
                        "action": "finalize",
                        "rationale": (
                            "The terminal review budget was exhausted. A verified "
                            "draft and evidence-backed reports are available, so "
                            "one bounded degraded finalization will preserve an "
                            "auditable candidate instead of terminating without "
                            "a plan."
                        ),
                        "stop_reason": "review_budget_exhausted_degraded_finalize",
                    }
                return _terminal_retry_exhausted_decision(
                    "review",
                    "A terminal review pass already ran after the iteration budget was exhausted, but the required review set is still incomplete.",
                    stop_reason="review_budget_exhausted",
                )
            return {
                "action": "review",
                "rationale": (
                    "Maximum iterations reached after draft verification, but "
                    "the current draft has not received its required review set. "
                    "Running one bounded review pass before terminal routing."
                ),
                "stop_reason": "",
            }
        if _can_revise_draft_after_budget(state, quality):
            return {
                "action": "draft",
                "rationale": (
                    "Verification and review found blocking draft claims. A bounded "
                    "draft revision remains available, so the claims must be removed, "
                    "narrowed, caveated, or supported before another verification pass."
                ),
                "stop_reason": "",
            }
        if _can_run_terminal_finalize_after_budget(state, quality):
            return {
                "action": "finalize",
                "rationale": (
                    "Maximum iterations reached after the workspace completed "
                    "the required draft, verification, review, and source "
                    "checks. Running one terminal finalize pass before deciding whether "
                    "the workspace converged."
                ),
                "stop_reason": "",
            }
        if _can_repair_short_final_plan_after_budget(state, quality):
            return {
                "action": "finalize",
                "rationale": (
                    "Maximum iterations reached after a final plan was produced, "
                    "but the only active blocker is a short final-plan section. "
                    "Running one finalizer repair pass before terminal routing."
                ),
                "stop_reason": "",
            }
        if (
            quality.get("has_final_plan")
            and _allow_degraded_final_plan(state)
            and str(_safe_mapping(state.get("control", {})).get("last_action") or "")
            == "finalize"
        ):
            return {
                "action": "stop",
                "rationale": (
                    "A final-plan candidate was produced after the quality "
                    "budget was exhausted. Stopping with the candidate marked "
                    "unpublished so its remaining blockers stay visible."
                ),
                "stop_reason": "degraded_final_plan_candidate",
            }
        if quality.get("has_final_plan") and not quality.get("blockers"):
            return {
                "action": "stop",
                "rationale": (
                    "Maximum iterations reached after producing a final plan "
                    "with no active quality blockers."
                ),
                "stop_reason": "max_iterations_with_result",
            }
        if _verification_claim_blockers(state):
            draft_rounds = max(0, _safe_int(budget.get("draft_rounds", 0), 0))
            max_draft_rounds = max(1, _safe_int(budget.get("max_draft_rounds", 3), 3))
            if draft_rounds >= max_draft_rounds:
                if _can_emit_degraded_final_plan(state, quality):
                    return {
                        "action": "finalize",
                        "rationale": (
                            "Draft revision budget was exhausted with a verified "
                            "draft still available. Producing one conservative "
                            "unpublished final-plan candidate with the unresolved "
                            "claim blockers attached."
                        ),
                        "stop_reason": "draft_revision_budget_exhausted_degraded_finalize",
                    }
                return {
                    "action": "fail",
                    "rationale": (
                        "Draft revision budget was exhausted while verified claim "
                        "blockers remain. Remove unsupported claims or ingest the "
                        "missing primary material before starting a new run."
                    ),
                    "stop_reason": "draft_revision_budget_exhausted",
                }
        if _can_emit_degraded_final_plan(state, quality):
            return {
                "action": "finalize",
                "rationale": (
                    "The workspace could not satisfy every quality gate within "
                    "its bounded budgets, but it has enough verified material "
                    "for one conservative unpublished final-plan candidate."
                ),
                "stop_reason": "max_iterations_degraded_finalize",
            }
        return {
            "action": "fail",
            "rationale": (
                "Maximum iterations reached before the workspace converged."
            ),
            "stop_reason": "max_iterations",
        }

    if _safe_int(budget.get("search_rounds", 0), 0) >= max(1, _safe_int(budget.get("max_search_rounds", 3), 3)):
        if quality.get("total_evidence", 0) == 0:
            return {
                "action": "fail",
                "rationale": "Search budget is exhausted and no evidence was collected.",
                "stop_reason": "search_budget_exhausted",
            }
    if verification_budget_exhausted:
        return _verification_budget_exhausted_decision()

    return None


def _allow_degraded_final_plan(state: WorkspaceState) -> bool:
    """Return whether the CLI may preserve an auditable failed candidate."""
    control = _safe_mapping(state.get("control", {}))
    if "allow_degraded_final_plan" in control:
        return bool(control.get("allow_degraded_final_plan"))
    configuration = _safe_mapping(state.get("configuration", {}))
    active = _safe_mapping(configuration.get("active", {}))
    output_policy = _safe_mapping(active.get("output_policy", {}))
    return bool(output_policy.get("allow_degraded_final_plan"))


def _can_emit_degraded_final_plan(
    state: WorkspaceState,
    quality: dict[str, Any],
) -> bool:
    """Require a meaningful verified substrate before degraded finalization."""
    if not _allow_degraded_final_plan(state):
        return False
    quality = _safe_mapping(quality)
    flat = node_input_state(state)
    if not (
        quality.get("has_deep_analysis")
        and quality.get("has_draft")
        and quality.get("verification_complete")
        and not quality.get("verification_stale")
        and _evidence_has_verification(flat)
    ):
        return False
    evidence = _safe_sequence(flat.get("evidence_table", []))
    reports = _safe_sequence(flat.get("reports", []))
    return len(evidence) >= 3 and bool(reports)


def _can_run_terminal_finalize_after_budget(
    state: WorkspaceState,
    quality: dict[str, Any],
) -> bool:
    control = _safe_mapping(state.get("control", {}))
    if control.get("last_action") not in {
        "draft",
        "review",
        "verify_draft",
        "verify_sources",
        "write_reports",
    }:
        return False
    if _terminal_finalize_already_attempted(state):
        return False
    return _ready_to_finalize(state, quality)


def _terminal_finalize_already_attempted(state: WorkspaceState) -> bool:
    control = _safe_mapping(state.get("control", {}))
    history = _safe_sequence(control.get("decision_history", []))
    return any(
        isinstance(item, dict)
        and item.get("action") == "finalize"
        and "terminal finalize pass" in str(item.get("rationale") or "")
        for item in history[-5:]
    )


def _terminal_action_already_attempted(
    state: WorkspaceState,
    action: str,
) -> bool:
    """Prevent a failed terminal recovery pass from becoming an infinite loop.

    ``max_iterations`` is the normal expert-action budget, but a few actions
    are intentionally allowed one final pass (source verification and review
    are the important examples).  If that pass times out or returns no usable
    artifacts, the old controller kept selecting the same action forever: the
    action itself incremented ``run.iteration`` while the quality predicate
    remained unchanged.  Count a recovery action from the decision history and
    also honor ``last_action`` for legacy/partially persisted snapshots.
    """
    state = state if isinstance(state, dict) else {}  # type: ignore[assignment]
    control = _safe_mapping(state.get("control", {}))
    run = _safe_mapping(state.get("run", {}))
    iteration = max(0, _safe_int(run.get("iteration", 0), 0))
    max_iterations = max(1, _safe_int(control.get("max_iterations", 12), 12))
    action = str(action or "")
    raw_attempts = control.get("terminal_recovery_attempts", {})
    if isinstance(raw_attempts, dict) and _safe_int(raw_attempts.get(action, 0), 0) > 0:
        return True
    if iteration >= max_iterations and str(control.get("last_action") or "") == action:
        return True
    history = _safe_sequence(control.get("decision_history", []))
    for item in history:
        if not isinstance(item, dict) or str(item.get("action") or "") != action:
            continue
        decision_iteration = _safe_int(item.get("iteration", -1), -1)
        if decision_iteration >= max_iterations:
            return True
    return False


def _terminal_retry_exhausted_decision(
    action: str,
    rationale: str,
    *,
    stop_reason: str = "terminal_retry_exhausted",
) -> ControllerDecision:
    """Return a deterministic terminal failure after one recovery attempt."""
    return {
        "action": "fail",
        "targets": [],
        "rationale": rationale,
        "stop_reason": stop_reason,
    }


def _needs_source_verification(state: WorkspaceState) -> bool:
    """Require source admission before evidence reaches any synthesis stage."""
    flat = node_input_state(state)
    table = _safe_sequence(flat.get("evidence_table", []))
    return bool(table) and not _evidence_has_verification(flat)


def _needs_terminal_report_generation(
    state: WorkspaceState,
    quality: dict[str, Any],
) -> bool:
    """Detect a missing report prerequisite before spending a review pass.

    A controller model can legally choose analysis/draft/review while report
    workers are still absent.  At the iteration boundary, review cannot repair
    that prerequisite; route one bounded report pass first and then fail
    deterministically if it still cannot produce the required perspectives.
    """
    flat = node_input_state(state)
    perspectives = _safe_sequence(flat.get("perspectives", []))
    reports = _safe_sequence(flat.get("reports", []))
    missing = _safe_sequence(_safe_mapping(quality).get("missing_perspectives", []))
    return bool(perspectives) and (not reports or bool(missing))


def _required_primary_source_decision(
    state: WorkspaceState,
    quality: dict[str, Any],
) -> ControllerDecision | None:
    state = state if isinstance(state, dict) else {}  # type: ignore[assignment]
    quality = _safe_mapping(quality)
    configuration = _safe_mapping(state.get("configuration", {}))
    active = _safe_mapping(configuration.get("active", {}))
    policy = _safe_mapping(active.get("source_policy", {}))
    if not isinstance(policy, dict) or not bool(policy.get("require_local_primary")):
        return None

    flat = node_input_state(state)
    if any(
        isinstance(item, dict)
        and (
            item.get("local_source") is True
            or str(item.get("source_tier") or "") == "primary_local"
        )
        for item in _safe_sequence(flat.get("evidence_table", []))
    ):
        return None

    last_action = str(_safe_mapping(state.get("control", {})).get("last_action") or "")
    research_started = bool(quality.get("total_evidence", 0)) or last_action in {
        "search",
        "verify_sources",
        "write_reports",
        "analyze",
        "draft",
        "verify_draft",
        "review",
        "finalize",
        "fail",
    }
    if not research_started:
        return None
    if last_action != "verify_sources":
        return {
            "action": "verify_sources",
            "rationale": (
                "This project requires a user-imported primary document, but none "
                "is present in the active evidence table. Refreshing source "
                "verification once so a newly imported document can be promoted."
            ),
            "stop_reason": "",
        }
    return {
        "action": "fail",
        "rationale": (
            "The configured document-review task requires a local primary source, "
            "but source verification found none. Import the target document with "
            "ingest.py --file before starting or resuming the run."
        ),
        "stop_reason": "missing_primary_source",
    }


def _react_decision(state: WorkspaceState, quality: dict[str, Any], *, can_dispatch: bool) -> ControllerDecision | None:
    policy = research_policy(state)
    flat = node_input_state(state)
    if state.get("plan", {}).get("research_evidence_pending"):
        return {"action": "research", "targets": [], "rationale": "Reconcile newly committed research evidence."}
    if not flat.get("perspectives") or quality.get("has_final_plan") and not quality.get("blockers"):
        return None
    if can_dispatch:
        targets = research_targets(state, policy, gaps=bool(quality.get("has_draft")))
        if targets and (not quality.get("has_draft") or quality.get("verification_complete")):
            return {"action": "research", "targets": targets, "rationale": "Assign research objectives to the research Agents."}
    source_policy = state.get("configuration", {}).get("active", {}).get("source_policy", {})
    evidence = _safe_sequence(flat.get("evidence_table"))
    if source_policy.get("require_local_primary") and not any(
        item.get("local_source") or item.get("source_tier") == "primary_local" for item in evidence
    ):
        if can_dispatch and state.get("control", {}).get("resume_attempts"):
            targets = research_targets(state, policy, local_primary=True)
            if targets:
                return {"action": "research", "targets": targets, "rationale": "Check imported primary material after resume."}
        return {"action": "fail", "rationale": "The required local primary document is missing. Import it before continuing.",
                "stop_reason": "missing_required_local_primary"}
    if len(evidence) < 3 or not _evidence_has_verification(flat):
        return {"action": "fail", "rationale": "Research completed without enough verified sources for synthesis.",
                "stop_reason": "research_evidence_insufficient"}
    return None


def _can_repair_short_final_plan_after_budget(
    state: WorkspaceState,
    quality: dict[str, Any],
) -> bool:
    if not quality.get("has_final_plan"):
        return False
    blockers = set(quality.get("blockers") or [])
    if blockers != {"short_final_plan_sections"}:
        return False
    section_quality = _safe_mapping(quality.get("final_plan_section_quality", {}))
    short_count = _safe_int(section_quality.get("short_section_count", 0), 0)
    if short_count <= 0:
        return False
    control = _safe_mapping(state.get("control", {}))
    if control.get("last_action") != "finalize":
        return False
    history = _safe_sequence(control.get("decision_history", []))
    recent_repairs = [
        item for item in history[-3:]
        if isinstance(item, dict)
        and item.get("action") == "finalize"
        and "short final-plan section" in str(item.get("rationale") or "")
    ]
    return not recent_repairs


def _verification_budget_exhausted(
    quality: dict[str, Any],
    budget: dict[str, Any],
) -> bool:
    verification_progress = _safe_mapping(quality.get("verification_progress", {}))
    if quality.get("verification_stale"):
        return False
    current_fingerprint = str(verification_progress.get("draft_fingerprint") or "")
    source_fingerprint = verification_progress.get("evidence_fingerprint")
    if source_fingerprint:
        current_fingerprint = f"{current_fingerprint}:{source_fingerprint}"
    budget_fingerprint = str(budget.get("verification_fingerprint") or "")
    if current_fingerprint and current_fingerprint != budget_fingerprint:
        return False
    return (
        bool(verification_progress)
        and not verification_progress.get("complete")
        and _safe_int(budget.get("verification_batches", 0), 0)
        >= max(1, _safe_int(budget.get("max_verification_batches", 12), 12))
    )


def _verification_budget_exhausted_decision() -> ControllerDecision:
    return {
        "action": "fail",
        "rationale": (
            "Verification batch budget is exhausted before all draft "
            "claims were checked."
        ),
        "stop_reason": "verification_budget_exhausted",
    }


def _ready_to_finalize(
    state: WorkspaceState,
    quality: dict[str, Any],
) -> bool:
    quality = _safe_mapping(quality)
    flat = node_input_state(state)
    min_reviews = _min_review_count(flat)
    return (
        not quality.get("blockers")
        and _safe_int(quality.get("open_blocker_count", 0), 0) == 0
        and _safe_int(quality.get("total_evidence", 0), 0) >= 3
        and _evidence_has_verification(flat)
        and not _safe_sequence(quality.get("missing_perspectives"))
        and not _safe_sequence(quality.get("thin_reports"))
        and quality.get("has_deep_analysis")
        and quality.get("has_draft")
        and quality.get("has_verification")
        and quality.get("verification_complete")
        and not quality.get("verification_stale")
        and _safe_int(quality.get("review_count", 0), 0) >= min_reviews
    )


async def _llm_decision(
    state: WorkspaceState,
    quality: dict[str, Any],
    config: RunnableConfig,
    attribution_audit: dict[str, Any] | None = None,
) -> ControllerDecision:
    """Ask the controller LLM to choose among allowed actions.

    This is deliberately bounded by deterministic context and a deterministic
    fallback. The LLM cannot invent graph node names.
    """
    allowed = _allowed_actions(state, quality)
    if len(allowed) == 1:
        action = allowed[0]
        return {
            "action": action,
            "targets": [],
            "rationale": f"Only one valid action is currently allowed: {action}.",
            "expected_output": "",
            "stop_reason": "completed" if action == "stop" else "",
        }
    packet = ContextPacketBuilder(state).build("controller")
    attribution_audit = attribution_audit or build_attribution_audit(state, quality)
    prompt = _controller_prompt(packet, allowed, quality, attribution_audit)
    try:
        from src.model_selection import append_selection_to_config, select_llm_for_stage
        selection = select_llm_for_stage(state, "controller", config)
        llm = selection["llm"]
        append_selection_to_config(config, selection)
    except Exception:
        return _fallback_decision(state, quality, attribution_audit)

    try:
        messages = build_messages(
            "You are the GoodMind supervisor. Return only valid JSON.",
            prompt,
        )
        resp = await ainvoke_with_private_cot(
            llm,
            messages,
            stage="controller",
            agent="controller",
            config=config,
            output_contract="valid JSON controller decision using only allowed actions",
        )
        raw = extract_text_from_response(resp.content)
        data = safe_json_loads(extract_json_from_response(raw), "controller")
        if data.get("action") not in allowed:
            data["action"] = _fallback_decision(state, quality, attribution_audit)["action"]
        return data
    except Exception:
        return _fallback_decision(state, quality, attribution_audit)


def _controller_prompt(
    packet: dict[str, Any],
    allowed: list[ControllerAction],
    quality: dict[str, Any],
    attribution_audit: dict[str, Any] | None = None,
) -> str:
    attribution_audit = attribution_audit or {}
    return (
        "Choose the next action for a self-converging research workspace.\n"
        f"Allowed actions: {', '.join(allowed)}\n\n"
        "Quality snapshot:\n"
        f"{json.dumps(quality, ensure_ascii=False, indent=2)}\n\n"
        "Workspace context packet:\n"
        f"{json.dumps(packet, ensure_ascii=False, indent=2)}\n\n"
        "Actor-observer attribution audit:\n"
        f"{json.dumps(compact_attribution_audit(attribution_audit), ensure_ascii=False, indent=2)}\n\n"
        "Return JSON with this shape:\n"
        '{"action": "...", "targets": [], "rationale": "...", '
        '"expected_output": "...", "stop_reason": ""}\n'
        "Do not select finalize until evidence, reports, draft, verification, "
        "and reviews are adequate."
    )


def _allowed_actions(
    state: WorkspaceState,
    quality: dict[str, Any],
) -> list[ControllerAction]:
    state = state if isinstance(state, dict) else {}  # type: ignore[assignment]
    quality = _safe_mapping(quality)
    flat = node_input_state(state)
    actions: list[ControllerAction] = []

    control = _safe_mapping(state.get("control", {}))
    try:
        coverage_threshold = float(control.get("coverage_threshold", 70.0) or 70.0)
    except (TypeError, ValueError, OverflowError):
        coverage_threshold = 70.0
    if not math.isfinite(coverage_threshold):
        coverage_threshold = 70.0
    blockers = set(_safe_sequence(quality.get("blockers")))
    final_plan_blockers = blockers & {
        "uncited_final_plan_sections",
        "short_final_plan_sections",
        "low_relevance_citations",
        "auto_only_final_plan_citations",
        "invalid_final_plan_citations",
    }
    verification_blockers = _has_open_issue_type(state, {
        "verification_unsupported_claim",
        "verification_unverified_claim",
        "verification_partial_support",
    })
    attribution_audit = build_attribution_audit(state, quality)
    attribution_actions = [
        action for action in attribution_audit.get("recommended_actions", []) or []
        if action in _VALID_ACTIONS
    ]
    min_reviews = _min_review_count(flat)
    if (
        quality.get("has_final_plan")
        and _safe_float(quality.get("coverage_pct", 0.0), 0.0) >= coverage_threshold
        and not quality.get("blockers")
    ):
        return ["stop"]
    if not flat.get("perspectives"):
        return ["plan_research"]
    enabled = research_policy(state).enabled
    if not enabled:
        if not flat.get("queries"):
            return ["generate_queries"]
        if _safe_int(quality.get("total_evidence", 0), 0) < 3:
            if _should_revise_configuration(state, "evidence"):
                return ["revise_configuration", "search"]
            return ["search"]
        if not _evidence_has_verification(flat):
            return ["verify_sources"]
    if _safe_sequence(quality.get("missing_perspectives")) or not _safe_sequence(flat.get("reports")):
        actions.append("write_reports")
    if _safe_sequence(quality.get("thin_reports")):
        if _should_revise_configuration(state, "thin_reports"):
            actions.append("revise_configuration")
        actions.append("write_reports")
    if not quality.get("has_deep_analysis"):
        actions.append("analyze")
    has_draft = bool(quality.get("has_draft"))
    if not has_draft:
        actions.append("draft")
    verification_complete = has_draft and bool(quality.get("verification_complete")) and not quality.get("verification_stale")
    if has_draft and not verification_complete:
        return ["verify_draft"]
    if (
        verification_complete
        and _safe_int(quality.get("review_count", 0), 0) < min_reviews
    ):
        actions.append("review")
        if verification_blockers:
            actions.append("draft")
    if (
        verification_complete
        and verification_blockers
        and _safe_int(quality.get("review_count", 0), 0) >= min_reviews
    ):
        if quality.get("open_blocker_count", 0):
            actions.append("draft")

    for action in attribution_actions:
        if action == "search" and quality.get("has_draft") and not enabled:
            actions.append("search")
        elif action == "revise_configuration" and _should_revise_configuration(state, "attribution"):
            actions.append("revise_configuration")
        elif action == "draft":
            if quality.get("open_blocker_count", 0):
                actions.append("draft")
        elif action == "write_reports" or (action == "review" and verification_complete):
            actions.append(action)

    if (
        quality.get("has_draft")
        and verification_complete
        and _safe_int(quality.get("review_count", 0), 0) >= min_reviews
        and not quality.get("thin_reports")
    ):
        if (
            quality.get("has_final_plan")
            and (
            _safe_float(quality.get("coverage_pct", 0.0), 0.0) < coverage_threshold
                or final_plan_blockers
            )
        ):
            reason = "final_plan" if final_plan_blockers else "coverage"
            if _should_revise_configuration(state, reason):
                actions.append("revise_configuration")
            actions.append("draft")
            actions.append("review")
        elif not blockers:
            actions.append("finalize")

    # Enforce the draft budget before asking the controller model to choose.
    # Previously an explicit resume could reopen at max_iterations - 1 and
    # still select draft even when all draft rounds were consumed. That
    # expensive no-op revision then recreated the same blockers and ended in
    # another terminal failure.
    budget = _safe_mapping(control.get("budget", {}))
    draft_rounds = _safe_int(budget.get("draft_rounds", 0), 0)
    max_draft_rounds = max(0, _safe_int(budget.get("max_draft_rounds", 3), 3))
    if draft_rounds >= max_draft_rounds:
        actions = [action for action in actions if action != "draft"]
        if not actions and _can_emit_degraded_final_plan(state, quality):
            actions.append("finalize")

    seen: list[ControllerAction] = []
    for action in actions or ["fail"]:
        if action not in seen:
            seen.append(action)  # type: ignore[arg-type]
    return seen


def _fallback_decision(
    state: WorkspaceState,
    quality: dict[str, Any],
    attribution_audit: dict[str, Any] | None = None,
) -> ControllerDecision:
    state = state if isinstance(state, dict) else {}  # type: ignore[assignment]
    quality = _safe_mapping(quality)
    allowed = _allowed_actions(state, quality)
    attribution_audit = attribution_audit or build_attribution_audit(state, quality)
    action = preferred_action(attribution_audit, list(allowed)) or (allowed[0] if allowed else "fail")
    return {
        "action": action,
        "targets": [],
        "rationale": _fallback_rationale(action, attribution_audit),
        "expected_output": "",
        "stop_reason": "completed" if action == "stop" else "",
    }


def _fallback_rationale(action: str, attribution_audit: dict[str, Any]) -> str:
    for item in attribution_audit.get("items", []) or []:
        if not isinstance(item, dict):
            continue
        synthesis = item.get("synthesis") if isinstance(item.get("synthesis"), dict) else {}
        if synthesis.get("recommended_action") == action:
            return (
                f"Deterministic controller selected {action} from attribution "
                f"audit: {synthesis.get('public_rationale', '')}"
            ).strip()
    return f"Deterministic controller selected {action} from workspace quality."


def _should_revise_configuration(state: WorkspaceState, reason: str) -> bool:
    control = _safe_mapping(state.get("control", {}))
    if control.get("last_action") == "revise_configuration":
        return False
    configuration = _safe_mapping(state.get("configuration", {}))
    history = _safe_sequence(configuration.get("patch_history", []))
    iteration = _safe_int(_safe_mapping(state.get("run", {})).get("iteration", 0), 0)
    recent = history[-3:]
    for patch in recent:
        if not isinstance(patch, dict):
            continue
        if reason in str(patch.get("reason", "")).lower():
            patch_iteration = _safe_int(patch.get("iteration", -999), -999)
            return iteration - patch_iteration > 2
    return True


def _normalize_decision(
    decision: dict[str, Any],
    *,
    fallback: ControllerDecision,
) -> ControllerDecision:
    decision = decision if isinstance(decision, dict) else {}
    action = decision.get("action")
    if action not in _VALID_ACTIONS:
        return fallback
    targets = decision.get("targets", [])
    targets = list(targets) if isinstance(targets, (list, tuple)) else []
    budget = decision.get("budget", {})
    budget = dict(budget) if isinstance(budget, dict) else {}
    return {
        "action": action,
        "targets": targets,
        "rationale": str(decision.get("rationale") or fallback.get("rationale", "")),
        "expected_output": str(decision.get("expected_output") or ""),
        "budget": budget,
        "stop_reason": str(decision.get("stop_reason") or ""),
    }  # type: ignore[return-value]


def _evidence_has_verification(flat: dict[str, Any]) -> bool:
    table = _safe_sequence(flat.get("evidence_table", []))
    return bool(table) and all(
        isinstance(item, dict)
        and "url_verified" in item
        and "source_tier" in item
        for item in table
    )


def _min_review_count(flat: dict[str, Any]) -> int:
    return max(2, len(_safe_sequence(flat.get("review_angles", []))))


def _verification_stale_or_incomplete(quality: dict[str, Any]) -> bool:
    return bool(quality.get("verification_stale")) or (
        bool(quality.get("verification_progress"))
        and not bool(quality.get("verification_complete"))
    )


def _needs_terminal_review(
    state: WorkspaceState,
    quality: dict[str, Any],
) -> bool:
    flat = node_input_state(state)
    return (
        bool(quality.get("has_draft"))
        and bool(quality.get("has_deep_analysis"))
        and bool(quality.get("verification_complete"))
        and not bool(quality.get("verification_stale"))
        and _safe_int(quality.get("review_count", 0), 0) < _min_review_count(flat)
    )


def _verification_claim_blockers(state: WorkspaceState) -> bool:
    return _has_open_issue_type(state, {
        "verification_unsupported_claim",
        "verification_unverified_claim",
        "verification_partial_support",
    })


def _can_revise_draft_after_budget(
    state: WorkspaceState,
    quality: dict[str, Any],
) -> bool:
    if not (
        quality.get("has_draft")
        and quality.get("verification_complete")
        and not quality.get("verification_stale")
        and _verification_claim_blockers(state)
    ):
        return False
    flat = node_input_state(state)
    if _safe_int(quality.get("review_count", 0), 0) < _min_review_count(flat):
        return False
    budget = _safe_mapping(_safe_mapping(state.get("control", {})).get("budget", {}))
    return _safe_int(budget.get("draft_rounds", 0), 0) < max(
        1, _safe_int(budget.get("max_draft_rounds", 3), 3)
    )


def _has_open_issue_type(state: WorkspaceState, issue_types: set[str]) -> bool:
    issues = state.get("issues", {}) if isinstance(state, dict) else {}
    values = issues.values() if isinstance(issues, dict) else []
    for issue in values:
        if not isinstance(issue, dict):
            continue
        if (
            issue.get("type") in issue_types
            and issue.get("status", "open") in {"open", "assigned"}
        ):
            return True
    return False
