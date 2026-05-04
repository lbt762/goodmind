"""Workspace-aware model selection."""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig

from src.agents.providers import get_registry
from src.workspace_state import WorkspaceState


def select_model_for_stage(
    workspace: WorkspaceState,
    stage: str,
    config: RunnableConfig | None = None,
    custom_requirements: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Select a provider using workspace requirements and provider scores."""
    registry = get_registry()
    active = workspace.get("configuration", {}).get("active", {})
    model_policy = active.get("model_policy", {})
    stage_requirements = model_policy.get("stage_requirements", {})
    requirements = (
        custom_requirements
        or stage_requirements.get(stage)
        or registry.stage_requirements.get(stage)
        or {"reasoning": 0.5, "structured_output": 0.5}
    )
    score_adjustments = model_policy.get("score_adjustments", {})
    experience = None
    if config:
        experience = config.get("configurable", {}).get("experience")

    selected = _score_registry(
        registry,
        stage,
        requirements,
        score_adjustments,
        experience,
    )
    selected["llm"] = registry.get(selected["provider"])
    return selected


def select_llm_for_stage(
    workspace: WorkspaceState,
    stage: str,
    config: RunnableConfig | None = None,
    custom_requirements: dict[str, float] | None = None,
) -> dict[str, Any]:
    return select_model_for_stage(workspace, stage, config, custom_requirements)


def record_model_selection(
    workspace: WorkspaceState,
    selection: dict[str, Any],
    logger: Any | None = None,
) -> dict[str, Any]:
    configuration = dict(workspace.get("configuration", {}))
    active = dict(configuration.get("active", {}))
    model_policy = dict(active.get("model_policy", {}))
    history = list(model_policy.get("selection_history", []))
    public = {k: v for k, v in selection.items() if k != "llm"}
    history.append(public)
    model_policy["selection_history"] = history
    active["model_policy"] = model_policy
    configuration["active"] = active
    if logger:
        logger.log_event("model_selection", "ok", **public)
    return_update = {"configuration": configuration}
    return return_update


def append_selection_to_config(config: dict[str, Any], selection: dict[str, Any]) -> None:
    configurable = config.setdefault("configurable", {})
    pending = configurable.setdefault("_workspace_model_selections", [])
    pending.append({k: v for k, v in selection.items() if k != "llm"})


def consume_pending_selections(
    workspace: WorkspaceState,
    config: dict[str, Any],
) -> dict[str, Any]:
    configurable = config.setdefault("configurable", {})
    pending = configurable.pop("_workspace_model_selections", [])
    if not pending:
        return {}
    configuration = dict(workspace.get("configuration", {}))
    active = dict(configuration.get("active", {}))
    model_policy = dict(active.get("model_policy", {}))
    history = list(model_policy.get("selection_history", []))
    history.extend(pending)
    model_policy["selection_history"] = history
    active["model_policy"] = model_policy
    configuration["active"] = active
    return {"configuration": configuration}


def _score_registry(
    registry: Any,
    stage: str,
    requirements: dict[str, float],
    score_adjustments: dict[str, Any],
    experience: Any | None,
) -> dict[str, Any]:
    best_name = "gpt"
    best_score = float("-inf")
    all_scores: dict[str, Any] = {}

    for name in registry.available_names:
        raw = 0.0
        breakdown: dict[str, Any] = {}
        for capability, weight in requirements.items():
            cap_scores = registry._capability_scores.get(capability, {})
            score = float(cap_scores.get(name, 0.0))
            contribution = score * float(weight)
            raw += contribution
            breakdown[capability] = {
                "score": score,
                "weight": weight,
                "contribution": round(contribution, 3),
            }
        reliability = 1.0
        if experience is not None:
            try:
                reliability = float(experience.get_provider_reliability(name))
            except Exception:
                reliability = 1.0
        adjustment = _adjustment_for(score_adjustments, name, stage)
        final = raw * reliability + adjustment
        all_scores[name] = {
            "raw_score": round(raw, 3),
            "reliability": round(reliability, 3),
            "adjustment": round(adjustment, 3),
            "final_score": round(final, 3),
            "breakdown": breakdown,
        }
        if final > best_score:
            best_name = name
            best_score = final

    return {
        "stage": stage,
        "requirements": requirements,
        "provider": best_name,
        "scores": all_scores,
        "final_score": round(best_score, 3),
    }


def _adjustment_for(adjustments: dict[str, Any], provider: str, stage: str) -> float:
    provider_adj = adjustments.get(provider, {})
    if isinstance(provider_adj, dict):
        return float(provider_adj.get(stage, provider_adj.get("*", 0)) or 0)
    return float(provider_adj or 0)
