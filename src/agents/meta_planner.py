"""Meta-planner node — determines research perspectives and review angles."""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.runnables import RunnableConfig

from src.agents.providers import get_registry
from src.cot import ainvoke_with_private_cot
from src.error_handling import safe_json_loads
from src.project import get_prompt
from src.utils import build_messages, extract_json_from_response, extract_text_from_response

DEFAULT_PLANNING_POLICY = {
    "min_perspectives": 3,
    "max_perspectives": 6,
    "min_review_angles": 2,
    "adaptive": True,
}


def _build_capability_rankings_info(registry: Any) -> str:
    """Build capability rankings description for the prompt."""
    lines = []
    for capability, rankings in registry.capability_rankings.items():
        top3 = rankings[:3]
        ranking_str = ", ".join(f"{r['model']}({r['score']})" for r in top3)
        lines.append(f"  - {capability}: {ranking_str}")
    return "\n".join(lines)


def _validate_requirements(reqs: dict | list) -> dict[str, float]:
    """Validate and normalize requirements dict."""
    if isinstance(reqs, list):
        # Legacy format: convert ["reasoning"] to {"reasoning": 1.0}
        return {reqs[0]: 1.0} if reqs else {"reasoning": 1.0}

    if not isinstance(reqs, dict):
        return {"reasoning": 1.0}

    # Normalize weights to sum to 1.0
    total = sum(reqs.values())
    if total == 0:
        return {"reasoning": 1.0}

    return {k: v / total for k, v in reqs.items()}


def _validate_perspectives(perspectives: list[dict]) -> list[dict]:
    """Validate and fix perspective list."""
    valid = []
    for p in perspectives:
        if not isinstance(p, dict):
            continue
        if not p.get("name") or not p.get("description"):
            continue

        # Convert needs/requirements to normalized requirements dict
        reqs = p.get("requirements") or p.get("needs", {})
        p["requirements"] = _validate_requirements(reqs)

        # Ensure required fields
        p.setdefault("focus", p["description"])
        p.setdefault("query_guidance", "")
        valid.append(p)
    return valid


def _validate_review_angles(angles: list[dict]) -> list[dict]:
    """Validate and fix review angle list."""
    valid = []
    for a in angles:
        if not isinstance(a, dict):
            continue
        if not a.get("name") or not a.get("focus"):
            continue

        reqs = a.get("requirements") or a.get("needs", {})
        a["requirements"] = _validate_requirements(reqs)
        valid.append(a)
    return valid


def _resolve_planning_policy(
    state: dict[str, Any],
    workspace: dict[str, Any] | None,
    project_cfg: dict[str, Any],
) -> dict[str, int | bool]:
    policy = {
        **DEFAULT_PLANNING_POLICY,
        **(project_cfg.get("planning_policy") or {}),
    }
    if workspace:
        active = workspace.get("configuration", {}).get("active", {})
        policy.update(active.get("planning_policy") or {})

    min_p = _coerce_int(policy.get("min_perspectives"), 3)
    max_p = _coerce_int(policy.get("max_perspectives"), 6)
    min_review = _coerce_int(policy.get("min_review_angles"), 2)
    adaptive = bool(policy.get("adaptive", True))

    if adaptive:
        suggested = _suggest_perspective_count(state)
        max_p = max(max_p, suggested)
        max_p = min(max_p, 10)
        min_p = max(1, min(max(min_p, suggested), max_p))
    else:
        max_p = max(min_p, max_p)

    return {
        "min_perspectives": min_p,
        "max_perspectives": max_p,
        "min_review_angles": max(1, min_review),
        "adaptive": adaptive,
    }


def _coerce_int(value: Any, fallback: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return fallback


def _suggest_perspective_count(state: dict[str, Any]) -> int:
    text = "\n".join(
        str(state.get(key, "") or "")
        for key in ("topic", "constraints", "direction_context")
    )
    chars = len(text)
    explicit_decisions = len(
        set(re.findall(r"(?:决策|decision)\s*\d+", text, flags=re.IGNORECASE))
    )
    bullets = len(re.findall(r"(?m)^\s*[-*]\s+", text))
    if explicit_decisions >= 4 or chars > 8000 or bullets > 25:
        return 7
    if explicit_decisions >= 3 or chars > 3500 or bullets > 12:
        return 5
    if explicit_decisions >= 2 or chars > 1500:
        return 4
    return 3


async def meta_planner_node(
    state: dict[str, Any],
    config: RunnableConfig,
) -> dict[str, Any]:
    """Determine research perspectives and review angles based on topic."""
    registry = get_registry()
    workspace = config["configurable"].get("workspace")
    if workspace:
        from src.model_selection import append_selection_to_config, select_llm_for_stage
        selection = select_llm_for_stage(workspace, "meta_planner", config)
        llm = selection["llm"]
        append_selection_to_config(config, selection)
    else:
        llm = registry.get_for_stage("meta_planner")

    capability_info = _build_capability_rankings_info(registry)

    # query_guidance from project.yaml — domain keywords the user configured
    # via configure.py. Gives meta-planner domain context for writing
    # perspective-level search guidance.
    from src.project import load_project_config
    project_cfg = load_project_config()
    query_guidance = project_cfg.get("query_guidance", "")
    if workspace:
        query_guidance = (
            workspace.get("configuration", {})
            .get("active", {})
            .get("query_guidance", query_guidance)
        )
    planning_policy = _resolve_planning_policy(state, workspace, project_cfg)

    variables = {
        "topic": state["topic"],
        "constraints": state["constraints"],
        "query_guidance": query_guidance or "(none provided)",
        "capability_rankings": capability_info,
        "min_perspectives": planning_policy["min_perspectives"],
        "max_perspectives": planning_policy["max_perspectives"],
        "min_review_angles": planning_policy["min_review_angles"],
    }
    if workspace:
        from src.workspace.prompts import build_workspace_prompt
        prompt = build_workspace_prompt(workspace, "meta_planner", variables)
    else:
        prompt = get_prompt("meta_planner").format_map(variables)

    system = (
        "You are a research planning specialist. "
        "Your job is to determine the best research perspectives for a given topic "
        "and assign capability requirements (as weighted scores) for each perspective."
    )
    messages = build_messages(system, prompt)

    resp = await ainvoke_with_private_cot(
        llm,
        messages,
        stage="meta_planner",
        agent="meta_planner",
        config=config,
        output_contract="valid JSON with perspectives, review_angles, and optional interactions",
    )
    raw = extract_text_from_response(resp.content)
    cleaned = extract_json_from_response(raw)
    result = safe_json_loads(cleaned, "meta_planner")

    # Validate
    perspectives = _validate_perspectives(result.get("perspectives", []))
    review_angles = _validate_review_angles(result.get("review_angles", []))

    # Ensure minimums
    min_perspectives = int(planning_policy["min_perspectives"])
    max_perspectives = int(planning_policy["max_perspectives"])
    min_review_angles = int(planning_policy["min_review_angles"])
    if len(perspectives) < min_perspectives:
        raise ValueError(
            f"meta_planner returned {len(perspectives)} perspectives "
            f"(minimum: {min_perspectives})"
        )
    if len(perspectives) > max_perspectives:
        perspectives = perspectives[:max_perspectives]
    if len(review_angles) < min_review_angles:
        raise ValueError(
            f"meta_planner returned {len(review_angles)} review angles "
            f"(minimum: {min_review_angles})"
        )

    # Resolve each perspective's provider via capability matching.
    # meta_planner LLM specifies requirements={capability: weight};
    # registry.match() finds the best available model for those requirements.
    for p in perspectives:
        context = f"perspective: {p['name']}"
        p["provider"] = registry.match(p["requirements"], context=context)
    for a in review_angles:
        context = f"review_angle: {a['name']}"
        a["provider"] = registry.match(a["requirements"], context=context)

    # Log meta_planner decisions
    try:
        from src.context import get_current_run_logger
        logger = get_current_run_logger()
        if logger:
            logger.log_event(
                stage="meta_planner_decision",
                status="ok",
                perspective_count=len(perspectives),
                review_angle_count=len(review_angles),
                planning_policy=planning_policy,
                perspectives=[{
                    "name": p["name"],
                    "requirements": p["requirements"],
                    "provider": p["provider"]
                } for p in perspectives],
                review_angles=[{
                    "name": a["name"],
                    "requirements": a["requirements"],
                    "provider": a["provider"]
                } for a in review_angles]
            )
    except Exception:
        pass

    # Extract and validate interactions (optional — won't break if missing)
    interactions = result.get("interactions", [])
    if not isinstance(interactions, list):
        interactions = []

    return {
        "perspectives": perspectives,
        "review_angles": review_angles,
        "interactions": interactions,
    }
