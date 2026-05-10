"""Supervisor/controller node for the self-converging workspace graph."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.runnables import RunnableConfig

from src.attribution import build_attribution_audit, compact_attribution_audit, preferred_action
from src.context import ContextPacketBuilder
from src.cot import ainvoke_with_private_cot
from src.error_handling import safe_json_loads
from src.utils import build_messages, extract_json_from_response, extract_text_from_response
from src.workspace.runtime import compute_quality, node_input_state
from src.workspace.state import ControllerAction, ControllerDecision, WorkspaceState


_VALID_ACTIONS: set[str] = {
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
}


async def controller_node(
    state: WorkspaceState,
    config: RunnableConfig,
) -> dict[str, Any]:
    """Pick the next expert action from shared workspace state."""
    logger = config["configurable"].get("logger")
    quality = compute_quality(
        state,
        state.get("quality", {}),
        issues=state.get("issues", {}),
        sections=state.get("sections", {}),
        evidence_links=state.get("evidence_links", {}),
    )
    control = dict(state.get("control", {}))
    run = dict(state.get("run", {}))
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
    control.setdefault("decision_history", [])
    control["decision_history"] = control["decision_history"] + [{
        "iteration": run.get("iteration", 0),
        "action": action,
        "rationale": decision.get("rationale", ""),
        "quality": quality,
        "attribution": compact_attribution_audit(attribution_audit),
    }]

    if action in ("stop", "fail"):
        run["status"] = "completed" if action == "stop" else "failed"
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
    return state.get("control", {}).get("next_action", "fail")


def _forced_decision(
    state: WorkspaceState,
    quality: dict[str, Any],
) -> ControllerDecision | None:
    control = state.get("control", {})
    iteration = int(state.get("run", {}).get("iteration", 0))
    max_iterations = int(control.get("max_iterations", 12))
    budget = control.get("budget", {})
    verification_budget_exhausted = _verification_budget_exhausted(quality, budget)
    if iteration >= max_iterations:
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
        if _needs_review_for_verification_blockers(state, quality):
            return {
                "action": "review",
                "rationale": (
                    "Maximum iterations reached after verification exposed "
                    "claim blockers, but no review has contextualized them. "
                    "Running review before deciding whether to finalize."
                ),
                "stop_reason": "",
            }
        if _needs_terminal_source_verification(state, quality):
            return {
                "action": "verify_sources",
                "rationale": (
                    "Maximum iterations reached after the draft, verification, "
                    "and review steps completed, but source reachability and "
                    "tier metadata have not been checked. Running one bounded "
                    "source verification pass before terminal routing."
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
        if quality.get("has_final_plan") and not quality.get("blockers"):
            return {
                "action": "stop",
                "rationale": (
                    "Maximum iterations reached after producing a final plan "
                    "with no active quality blockers."
                ),
                "stop_reason": "max_iterations_with_result",
            }
        return {
            "action": "fail",
            "rationale": (
                "Maximum iterations reached before the workspace converged."
            ),
            "stop_reason": "max_iterations",
        }

    if int(budget.get("search_rounds", 0)) >= int(budget.get("max_search_rounds", 3)):
        if quality.get("total_evidence", 0) == 0:
            return {
                "action": "fail",
                "rationale": "Search budget is exhausted and no evidence was collected.",
                "stop_reason": "search_budget_exhausted",
            }
    if verification_budget_exhausted:
        return _verification_budget_exhausted_decision()

    return None


def _can_run_terminal_finalize_after_budget(
    state: WorkspaceState,
    quality: dict[str, Any],
) -> bool:
    control = state.get("control", {})
    if control.get("last_action") not in {
        "draft",
        "review",
        "verify_draft",
        "verify_sources",
        "write_reports",
    }:
        return False
    return _ready_to_finalize(state, quality)


def _needs_terminal_source_verification(
    state: WorkspaceState,
    quality: dict[str, Any],
) -> bool:
    if state.get("control", {}).get("last_action") == "verify_sources":
        return False
    if quality.get("total_evidence", 0) < 3:
        return False
    if not (
        quality.get("has_deep_analysis")
        and quality.get("has_draft")
        and quality.get("verification_complete")
        and not quality.get("verification_stale")
    ):
        return False
    flat = node_input_state(state)
    return (
        len(flat.get("reviews", []) or []) >= _min_review_count(flat)
        and not _evidence_has_verification(flat)
    )


def _can_repair_short_final_plan_after_budget(
    state: WorkspaceState,
    quality: dict[str, Any],
) -> bool:
    if not quality.get("has_final_plan"):
        return False
    blockers = set(quality.get("blockers") or [])
    if blockers != {"short_final_plan_sections"}:
        return False
    short_count = int(
        (quality.get("final_plan_section_quality") or {}).get("short_section_count", 0)
        or 0
    )
    if short_count <= 0:
        return False
    control = state.get("control", {}) or {}
    if control.get("last_action") != "finalize":
        return False
    history = control.get("decision_history", []) or []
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
    verification_progress = quality.get("verification_progress") or {}
    return (
        bool(verification_progress)
        and not verification_progress.get("complete")
        and int(budget.get("verification_batches", 0))
        >= int(budget.get("max_verification_batches", 12))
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
    flat = node_input_state(state)
    min_reviews = _min_review_count(flat)
    return (
        quality.get("total_evidence", 0) >= 3
        and _evidence_has_verification(flat)
        and not quality.get("missing_perspectives")
        and not quality.get("thin_reports")
        and quality.get("has_deep_analysis")
        and quality.get("has_draft")
        and quality.get("has_verification")
        and quality.get("verification_complete")
        and not quality.get("verification_stale")
        and quality.get("review_count", 0) >= min_reviews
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
    flat = node_input_state(state)
    actions: list[ControllerAction] = []

    coverage_threshold = float(state.get("control", {}).get("coverage_threshold", 70.0))
    blockers = set(quality.get("blockers") or [])
    final_plan_blockers = blockers & {
        "uncited_final_plan_sections",
        "short_final_plan_sections",
        "low_relevance_citations",
        "auto_only_final_plan_citations",
    }
    verification_blockers = _has_open_issue_type(state, {
        "verification_unsupported_claim",
        "verification_unverified_claim",
    })
    attribution_audit = build_attribution_audit(state, quality)
    attribution_actions = [
        action for action in attribution_audit.get("recommended_actions", []) or []
        if action in _VALID_ACTIONS
    ]
    min_reviews = _min_review_count(flat)
    if (
        quality.get("has_final_plan")
        and quality.get("coverage_pct", 0.0) >= coverage_threshold
        and not quality.get("blockers")
    ):
        return ["stop"]
    if not flat.get("perspectives"):
        return ["plan_research"]
    if not flat.get("queries"):
        return ["generate_queries"]
    if quality.get("total_evidence", 0) < 3:
        if _should_revise_configuration(state, "evidence"):
            return ["revise_configuration", "search"]
        return ["search"]
    if not _evidence_has_verification(flat):
        actions.append("verify_sources")
    if quality.get("missing_perspectives") or not flat.get("reports"):
        actions.append("write_reports")
    if quality.get("thin_reports"):
        if _should_revise_configuration(state, "thin_reports"):
            actions.append("revise_configuration")
        actions.append("write_reports")
    if not quality.get("has_deep_analysis"):
        actions.append("analyze")
    if not quality.get("has_draft"):
        actions.append("draft")
    verification_complete = bool(quality.get("verification_complete"))
    if quality.get("verification_stale"):
        verification_complete = False
    if not verification_complete:
        actions.append("verify_draft")
    if (
        verification_complete
        and quality.get("review_count", 0) < min_reviews
    ):
        actions.append("review")
        if verification_blockers:
            actions.append("draft")
    if (
        verification_complete
        and verification_blockers
        and quality.get("review_count", 0) >= min_reviews
    ):
        if quality.get("open_blocker_count", 0):
            actions.append("draft")

    for action in attribution_actions:
        if action == "search" and quality.get("has_draft"):
            actions.append("search")
        elif action == "revise_configuration" and _should_revise_configuration(state, "attribution"):
            actions.append("revise_configuration")
        elif action == "draft":
            if quality.get("open_blocker_count", 0):
                actions.append("draft")
        elif action in {"review", "verify_draft", "write_reports"}:
            actions.append(action)

    if (
        quality.get("has_draft")
        and verification_complete
        and quality.get("review_count", 0) >= min_reviews
        and not quality.get("thin_reports")
    ):
        if (
            quality.get("has_final_plan")
            and (
                quality.get("coverage_pct", 0.0) < coverage_threshold
                or final_plan_blockers
            )
        ):
            reason = "final_plan" if final_plan_blockers else "coverage"
            if _should_revise_configuration(state, reason):
                actions.append("revise_configuration")
            actions.append("draft")
            actions.append("review")
            actions.append("finalize")
        else:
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
    control = state.get("control", {})
    if control.get("last_action") == "revise_configuration":
        return False
    history = state.get("configuration", {}).get("patch_history", [])
    iteration = int(state.get("run", {}).get("iteration", 0))
    recent = history[-3:]
    for patch in recent:
        if reason in str(patch.get("reason", "")).lower():
            return iteration - int(patch.get("iteration", -999) or -999) > 2
    return True


def _normalize_decision(
    decision: dict[str, Any],
    *,
    fallback: ControllerDecision,
) -> ControllerDecision:
    action = decision.get("action")
    if action not in _VALID_ACTIONS:
        return fallback
    return {
        "action": action,
        "targets": decision.get("targets", []),
        "rationale": decision.get("rationale", fallback.get("rationale", "")),
        "expected_output": decision.get("expected_output", ""),
        "budget": decision.get("budget", {}),
        "stop_reason": decision.get("stop_reason", ""),
    }  # type: ignore[return-value]


def _evidence_has_verification(flat: dict[str, Any]) -> bool:
    table = flat.get("evidence_table", []) or []
    return bool(table) and any(
        "url_verified" in item or "source_tier" in item for item in table
        if isinstance(item, dict)
    )


def _min_review_count(flat: dict[str, Any]) -> int:
    return max(2, len(flat.get("review_angles", []) or []))


def _verification_stale_or_incomplete(quality: dict[str, Any]) -> bool:
    return bool(quality.get("verification_stale")) or (
        bool(quality.get("verification_progress"))
        and not bool(quality.get("verification_complete"))
    )


def _needs_review_for_verification_blockers(
    state: WorkspaceState,
    quality: dict[str, Any],
) -> bool:
    flat = node_input_state(state)
    return (
        bool(quality.get("verification_complete"))
        and _has_open_issue_type(state, {
            "verification_unsupported_claim",
            "verification_unverified_claim",
        })
        and int(quality.get("review_count", 0) or 0) < _min_review_count(flat)
    )


def _has_open_issue_type(state: WorkspaceState, issue_types: set[str]) -> bool:
    for issue in (state.get("issues", {}) or {}).values():
        if (
            issue.get("type") in issue_types
            and issue.get("status", "open") in {"open", "assigned"}
        ):
            return True
    return False
