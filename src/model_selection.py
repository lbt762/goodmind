"""Workspace-aware model selection."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from typing import Any

from langchain_core.runnables import RunnableConfig

from src.agents.providers import get_registry
from src.workspace.state import WorkspaceState


def select_model_for_stage(
    workspace: WorkspaceState,
    stage: str,
    config: RunnableConfig | None = None,
    custom_requirements: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Select a provider using workspace requirements and provider scores."""
    registry = get_registry()
    workspace_map = _mapping(workspace)
    configuration = _mapping(workspace_map.get("configuration"))
    active = _mapping(configuration.get("active"))
    model_policy = _mapping(active.get("model_policy"))
    stage_requirements = _mapping(model_policy.get("stage_requirements"))
    registry_requirements = _mapping(getattr(registry, "stage_requirements", {}))
    candidates = (
        custom_requirements
        if isinstance(custom_requirements, Mapping) and custom_requirements
        else stage_requirements.get(stage)
        or registry_requirements.get(stage)
        or {"reasoning": 0.5, "structured_output": 0.5}
    )
    requirements = _normalise_requirements(candidates)
    if not requirements:
        requirements = {"reasoning": 0.5, "structured_output": 0.5}
    score_adjustments = _mapping(model_policy.get("score_adjustments"))
    experience = None
    if isinstance(config, Mapping):
        configurable = _mapping(config.get("configurable"))
        experience = configurable.get("experience")

    selected = _score_registry(
        registry,
        stage,
        requirements,
        score_adjustments,
        experience,
        disable_thinking=_thinking_disabled(config),
    )
    try:
        selected["llm"] = registry.get(selected["provider"])
    except Exception:
        # Keep the routing metadata even if a custom registry has a broken
        # provider constructor; the caller can take its normal fallback path.
        selected["llm"] = None
    return selected


def select_llm_for_stage(
    workspace: WorkspaceState,
    stage: str,
    config: RunnableConfig | None = None,
    custom_requirements: dict[str, float] | None = None,
) -> dict[str, Any]:
    selection = select_model_for_stage(
        workspace,
        stage,
        config,
        custom_requirements,
    )
    return _apply_latency_first_override(selection, stage, config)


def _apply_latency_first_override(
    selection: dict[str, Any],
    stage: str,
    config: RunnableConfig | None,
) -> dict[str, Any]:
    """Prefer the fastest healthy alias for bounded CLI fan-out stages.

    Experience reliability is useful for long-running quality stages, but a
    stale reliability score can make a known-slow alias win a latency-weighted
    review/verification route. The CLI opts into this narrow override so a
    review worker cannot spend its whole deadline on a high-reasoning gateway.
    """
    if not isinstance(config, Mapping):
        return selection
    configurable = _mapping(config.get("configurable"))
    if not configurable.get("latency_first"):
        return selection
    stages = configurable.get("latency_first_stages")
    if stages is None:
        stages = {"review", "verify"}
    elif isinstance(stages, str):
        stages = {stages}
    else:
        try:
            stages = {str(item) for item in stages}
        except TypeError:
            stages = {"review", "verify"}
    stage_name = str(stage or "")
    if stage_name not in stages:
        return selection

    registry = get_registry()
    try:
        names = [str(name) for name in registry.available_names if name is not None]
    except Exception:
        return selection
    if not names:
        return selection
    if _thinking_disabled(config):
        non_thinking = [name for name in names if "thinking" not in name.lower()]
        if non_thinking:
            names = non_thinking
    try:
        speed_scores = _mapping(_mapping(getattr(registry, "_capability_scores", {})).get("speed"))
    except Exception:
        speed_scores = {}
    ranked = sorted(
        names,
        key=lambda name: _finite_float(speed_scores.get(name), 0.0),
        reverse=True,
    )
    current = str(selection.get("provider") or "")
    if not ranked or ranked[0] == current:
        return selection
    current_speed = _finite_float(speed_scores.get(current), 0.0)
    fastest = ranked[0]
    fastest_speed = _finite_float(speed_scores.get(fastest), 0.0)
    # Only override when the candidate has a meaningful speed advantage. This
    # keeps equal-speed ties under the ordinary capability/reliability route.
    if fastest_speed <= current_speed + 5.0:
        return selection
    try:
        llm = registry.get(fastest)
    except Exception:
        return selection
    updated = dict(selection)
    updated["provider"] = fastest
    updated["llm"] = llm
    updated["routing_override"] = "latency_first"
    return updated


def record_model_selection(
    workspace: WorkspaceState,
    selection: dict[str, Any],
    logger: Any | None = None,
) -> dict[str, Any]:
    workspace_map = _mapping(workspace)
    configuration = dict(_mapping(workspace_map.get("configuration")))
    active = dict(_mapping(configuration.get("active")))
    model_policy = dict(_mapping(active.get("model_policy")))
    raw_history = model_policy.get("selection_history", [])
    history = list(raw_history) if isinstance(raw_history, (list, tuple)) else []
    selection_map = _mapping(selection)
    public = {k: v for k, v in selection_map.items() if k != "llm"}
    history.append(public)
    model_policy["selection_history"] = history
    active["model_policy"] = model_policy
    configuration["active"] = active
    if logger:
        logger.log_event("model_selection", "ok", **public)
    return_update = {"configuration": configuration}
    return return_update


def append_selection_to_config(config: dict[str, Any], selection: dict[str, Any]) -> None:
    if not isinstance(config, dict):
        return
    configurable = config.get("configurable")
    if not isinstance(configurable, dict):
        configurable = {}
        config["configurable"] = configurable
    pending = configurable.get("_workspace_model_selections")
    if not isinstance(pending, list):
        pending = []
        configurable["_workspace_model_selections"] = pending
    selection_map = _mapping(selection)
    pending.append({k: v for k, v in selection_map.items() if k != "llm"})


def consume_pending_selections(
    workspace: WorkspaceState,
    config: dict[str, Any],
) -> dict[str, Any]:
    if not isinstance(config, dict):
        return {}
    configurable = config.get("configurable")
    if not isinstance(configurable, dict):
        configurable = {}
        config["configurable"] = configurable
    pending = configurable.pop("_workspace_model_selections", [])
    if not isinstance(pending, (list, tuple)):
        pending = []
    pending = [item for item in pending if isinstance(item, Mapping)]
    if not pending:
        return {}
    workspace_map = _mapping(workspace)
    configuration = dict(_mapping(workspace_map.get("configuration")))
    active = dict(_mapping(configuration.get("active")))
    model_policy = dict(_mapping(active.get("model_policy")))
    raw_history = model_policy.get("selection_history", [])
    history = list(raw_history) if isinstance(raw_history, (list, tuple)) else []
    history.extend(dict(item) for item in pending)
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
    *,
    disable_thinking: bool = False,
) -> dict[str, Any]:
    requirements = _normalise_requirements(requirements)
    score_adjustments = _mapping(score_adjustments)
    best_name = "gpt"
    best_score = float("-inf")
    all_scores: dict[str, Any] = {}

    try:
        raw_names = registry.available_names
    except Exception:
        raw_names = []
    if isinstance(raw_names, str):
        raw_names = [raw_names]
    names = [str(name) for name in raw_names if name is not None] \
        if isinstance(raw_names, (list, tuple, set, frozenset)) else []
    if names:
        best_name = names[0]
    if disable_thinking:
        non_thinking = [
            name for name in names
            if "thinking" not in str(name).lower()
        ]
        # If a deployment only exposes a thinking alias, do not make the
        # pipeline unusable; retain the available set as a last resort.
        if non_thinking:
            names = non_thinking

    try:
        capability_scores = registry._capability_scores
    except Exception:
        capability_scores = {}
    capability_scores = _mapping(capability_scores)

    for name in names:
        raw = 0.0
        breakdown: dict[str, Any] = {}
        for capability, weight in requirements.items():
            cap_scores = _mapping(capability_scores.get(capability))
            score = _finite_float(cap_scores.get(name), 0.0)
            contribution = _finite_float(
                score * _finite_float(weight, 0.0), 0.0
            )
            raw = _finite_float(raw + contribution, 0.0)
            breakdown[capability] = {
                "score": score,
                "weight": _finite_float(weight, 0.0),
                "contribution": round(contribution, 3),
            }
        reliability = 1.0
        if experience is not None:
            try:
                reliability = _finite_float(
                    experience.get_provider_reliability(name), 1.0
                )
            except Exception:
                reliability = 1.0
        adjustment = _adjustment_for(score_adjustments, name, stage)
        final = _finite_float(raw * reliability + adjustment, 0.0)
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

    final_score = _finite_float(best_score, 0.0)
    return {
        "stage": stage,
        "requirements": requirements,
        "provider": best_name,
        "scores": all_scores,
        "final_score": round(final_score, 3),
    }


def _thinking_disabled(config: RunnableConfig | None) -> bool:
    """Return whether latency-prone thinking aliases are disabled for a run.

    The CLI supplies this flag by default because a number of compatible
    gateways expose a thinking model that either streams indefinitely or is
    not actually deployed.  Library callers that do not provide a runtime
    config retain the historical routing behavior.
    """
    if config:
        configurable = config.get("configurable", {})
        if isinstance(configurable, dict) and "disable_thinking" in configurable:
            return bool(configurable.get("disable_thinking"))
    raw = os.getenv("MULTAGENT_DISABLE_THINKING")
    if raw is None:
        return False
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _adjustment_for(adjustments: dict[str, Any], provider: str, stage: str) -> float:
    adjustments = _mapping(adjustments)
    provider_adj = adjustments.get(provider, {})
    if isinstance(provider_adj, dict):
        return _finite_float(provider_adj.get(stage, provider_adj.get("*", 0)), 0.0)
    return _finite_float(provider_adj, 0.0)


def _mapping(value: Any) -> Mapping[str, Any]:
    """Return a mapping-shaped value without allowing corrupt state to leak."""
    return value if isinstance(value, Mapping) else {}


def _finite_float(value: Any, default: float = 0.0) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return parsed if math.isfinite(parsed) else default


def _normalise_requirements(value: Any) -> dict[str, float]:
    mapping = _mapping(value)
    result: dict[str, float] = {}
    for capability, weight in mapping.items():
        key = str(capability).strip()
        if not key:
            continue
        result[key] = _finite_float(weight, 0.0)
    return result
