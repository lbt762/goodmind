"""Meta-planner node — determines research perspectives and review angles."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.runnables import RunnableConfig

from src.agents.providers import get_registry
from src.error_handling import safe_json_loads
from src.project import get_prompt
from src.utils import build_messages, extract_json_from_response, extract_text_from_response

MIN_PERSPECTIVES = 3
MAX_PERSPECTIVES = 6
MIN_REVIEW_ANGLES = 2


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


async def meta_planner_node(
    state: dict[str, Any],
    config: RunnableConfig,
) -> dict[str, Any]:
    """Determine research perspectives and review angles based on topic."""
    registry = get_registry()
    llm = registry.get_for_stage("meta_planner")

    capability_info = _build_capability_rankings_info(registry)

    # query_guidance from project.yaml — domain keywords the user configured
    # via configure.py. Gives meta-planner domain context for writing
    # perspective-level search guidance.
    from src.project import load_project_config
    project_cfg = load_project_config()
    query_guidance = project_cfg.get("query_guidance", "")

    prompt = get_prompt("meta_planner").format_map({
        "topic": state["topic"],
        "constraints": state["constraints"],
        "query_guidance": query_guidance or "(none provided)",
        "capability_rankings": capability_info,
        "min_perspectives": MIN_PERSPECTIVES,
        "max_perspectives": MAX_PERSPECTIVES,
        "min_review_angles": MIN_REVIEW_ANGLES,
    })

    system = (
        "You are a research planning specialist. "
        "Your job is to determine the best research perspectives for a given topic "
        "and assign capability requirements (as weighted scores) for each perspective."
    )
    messages = build_messages(system, prompt)

    resp = await llm.ainvoke(messages)
    raw = extract_text_from_response(resp.content)
    cleaned = extract_json_from_response(raw)
    result = safe_json_loads(cleaned, "meta_planner")

    # Validate
    perspectives = _validate_perspectives(result.get("perspectives", []))
    review_angles = _validate_review_angles(result.get("review_angles", []))

    # Ensure minimums
    if len(perspectives) < MIN_PERSPECTIVES:
        raise ValueError(
            f"meta_planner returned {len(perspectives)} perspectives "
            f"(minimum: {MIN_PERSPECTIVES})"
        )
    if len(review_angles) < MIN_REVIEW_ANGLES:
        raise ValueError(
            f"meta_planner returned {len(review_angles)} review angles "
            f"(minimum: {MIN_REVIEW_ANGLES})"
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
