"""Meta-planner node — determines research perspectives and review angles."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from langchain_core.runnables import RunnableConfig

from src.agents.providers import get_registry
from src.cot import ainvoke_with_private_cot
from src.error_handling import safe_json_loads
from src.project import get_prompt
from src.security import sanitize_error
from src.utils import (
    ainvoke_with_stage_fallbacks,
    build_messages,
    extract_json_from_response,
    extract_text_from_response,
    is_provider_fallback_error,
)

DEFAULT_PLANNING_POLICY = {
    "min_perspectives": 3,
    "max_perspectives": 6,
    "min_review_angles": 2,
    "adaptive": True,
}


_FALLBACK_PERSPECTIVE_TEMPLATES = [
    (
        "Evidence baseline and terminology",
        "Map the public evidence base, core definitions, and current state of the topic.",
        "authoritative sources, terminology, recent surveys, baseline facts, known limitations",
        {"grounding": 0.45, "reasoning": 0.35, "structured_output": 0.20},
    ),
    (
        "Architecture and mechanism options",
        "Analyze the main technical mechanisms, system designs, and implementation options.",
        "architecture patterns, algorithms, data flow, component interfaces, implementation tradeoffs",
        {"reasoning": 0.45, "long_context": 0.25, "structured_output": 0.20, "grounding": 0.10},
    ),
    (
        "Evaluation and benchmark strategy",
        "Identify measurable criteria, benchmarks, datasets, and comparison methods.",
        "evaluation metrics, benchmarks, datasets, ablation studies, acceptance criteria",
        {"reasoning": 0.35, "grounding": 0.35, "structured_output": 0.20, "long_context": 0.10},
    ),
    (
        "Engineering risks and operations",
        "Assess reliability risks, deployment constraints, observability, cost, and maintenance concerns.",
        "failure modes, latency, cost, observability, rollout strategy, operational constraints",
        {"reasoning": 0.40, "grounding": 0.25, "structured_output": 0.20, "cost_efficiency": 0.15},
    ),
    (
        "User workflow and product fit",
        "Study the user workflow, adoption constraints, and practical value delivered by the solution.",
        "user workflow, product requirements, adoption barriers, UX constraints, success metrics",
        {"reasoning": 0.35, "creativity": 0.25, "grounding": 0.25, "structured_output": 0.15},
    ),
    (
        "Decision synthesis and roadmap",
        "Compare alternatives and produce a decision-ready synthesis with staged recommendations.",
        "decision matrix, roadmap, prioritization, tradeoff resolution, MVP scope",
        {"reasoning": 0.50, "structured_output": 0.30, "grounding": 0.20},
    ),
    (
        "Security compliance and governance",
        "Check safety, privacy, compliance, and governance constraints relevant to the topic.",
        "security, privacy, compliance, governance, auditability, risk controls",
        {"reasoning": 0.35, "grounding": 0.35, "structured_output": 0.20, "long_context": 0.10},
    ),
]


_FALLBACK_REVIEW_TEMPLATES = [
    (
        "Evidence Quality Review",
        "Challenge whether claims are supported by reliable, current, and directly relevant evidence.",
        {"grounding": 0.50, "reasoning": 0.30, "structured_output": 0.20},
    ),
    (
        "Coverage and Completeness Review",
        "Check whether the research misses important dimensions, alternatives, or constraints.",
        {"reasoning": 0.45, "long_context": 0.25, "structured_output": 0.20, "grounding": 0.10},
    ),
    (
        "Implementation Risk Review",
        "Stress-test engineering feasibility, rollout risk, cost, observability, and maintainability.",
        {"reasoning": 0.45, "grounding": 0.25, "structured_output": 0.20, "cost_efficiency": 0.10},
    ),
    (
        "Decision Tradeoff Review",
        "Test whether recommendations resolve competing priorities instead of listing options.",
        {"reasoning": 0.50, "structured_output": 0.25, "creativity": 0.15, "grounding": 0.10},
    ),
]


# A scoped project must remain scoped even when the planning provider is
# unavailable and the deterministic fallback is used.  Keep these templates
# separate from the generic defaults so other projects retain their adaptive
# planning behavior.
_EDUCATIONAL_OJ_PERSPECTIVE_TEMPLATES = [
    (
        "Educational OJ assessment validity",
        "Assess whether the protocol measures the intended quality of student-program assessment and what validity or reliability limits remain.",
        "educational OJ, student code assessment, programming assignment validity, reliability, learning feedback",
        {"grounding": 0.45, "reasoning": 0.35, "structured_output": 0.20},
    ),
    (
        "OJ judge security and lineage",
        "Audit problem statements, tests, checkers, sandbox isolation, provenance, exposure, and data-leakage controls in an educational online judge.",
        "online judge checker security, sandbox isolation, test provenance, student submission lineage, academic integrity",
        {"reasoning": 0.45, "long_context": 0.25, "structured_output": 0.20, "grounding": 0.10},
    ),
    (
        "Student feedback, fairness, and governance",
        "Examine how the protocol supports or limits student feedback, fair treatment, privacy, and accountable educational platform operation.",
        "programming education feedback, learning outcomes, assessment fairness, student privacy, educational data governance",
        {"reasoning": 0.40, "grounding": 0.30, "structured_output": 0.20, "long_context": 0.10},
    ),
]


_EDUCATIONAL_OJ_REVIEW_TEMPLATES = [
    (
        "OJ evidence and scope review",
        "Check that every primary claim is directly supported by educational OJ evidence and that generic methods are not presented as domain findings.",
        {"grounding": 0.50, "reasoning": 0.30, "structured_output": 0.20},
    ),
    (
        "Educational impact and risk review",
        "Test student-facing validity, fairness, privacy, operational risks, and unresolved boundaries without presupposing a fatal flaw.",
        {"reasoning": 0.45, "grounding": 0.30, "structured_output": 0.20, "long_context": 0.05},
    ),
]


def _build_capability_rankings_info(registry: Any) -> str:
    """Build capability rankings description for the prompt."""
    lines = []
    rankings_map = getattr(registry, "capability_rankings", {})
    if not isinstance(rankings_map, dict):
        return ""
    for capability, rankings in rankings_map.items():
        if not isinstance(rankings, (list, tuple)):
            continue
        top3 = [item for item in rankings[:3] if isinstance(item, dict)]
        ranking_str = ", ".join(
            f"{item.get('model', '?')}({item.get('score', 0)})"
            for item in top3
        )
        if not ranking_str:
            continue
        lines.append(f"  - {capability}: {ranking_str}")
    return "\n".join(lines)


def _validate_requirements(reqs: Any) -> dict[str, float]:
    """Validate and normalize requirements dict."""
    if isinstance(reqs, list):
        # Legacy format: convert ["reasoning"] to {"reasoning": 1.0}
        names = [str(item).strip() for item in reqs if str(item).strip()]
        return {names[0]: 1.0} if names else {"reasoning": 1.0}

    if not isinstance(reqs, dict):
        return {"reasoning": 1.0}

    # Normalize weights to sum to 1.0.  JSON emitted by a model often uses
    # numeric strings, nulls, or even NaN-like values; reject those entries
    # individually instead of letting ``sum`` abort the whole planning node.
    weights: dict[str, float] = {}
    for key, value in reqs.items():
        name = str(key or "").strip()
        if not name:
            continue
        try:
            weight = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(weight) and weight > 0:
            weights[name] = weight
    total = sum(weights.values())
    if not weights or not math.isfinite(total) or total <= 0:
        return {"reasoning": 1.0}

    return {k: v / total for k, v in weights.items()}


def _validate_perspectives(perspectives: Any) -> list[dict]:
    """Validate and fix perspective list."""
    if not isinstance(perspectives, (list, tuple)):
        return []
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


def _validate_review_angles(angles: Any) -> list[dict]:
    """Validate and fix review angle list."""
    if not isinstance(angles, (list, tuple)):
        return []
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
    project_cfg = project_cfg if isinstance(project_cfg, dict) else {}
    policy = {
        **DEFAULT_PLANNING_POLICY,
        **(
            project_cfg.get("planning_policy")
            if isinstance(project_cfg.get("planning_policy"), dict)
            else {}
        ),
    }
    if workspace:
        configuration = workspace.get("configuration", {})
        active = configuration.get("active", {}) if isinstance(configuration, dict) else {}
        if isinstance(active, dict) and isinstance(active.get("planning_policy"), dict):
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


def _compact_text(value: Any, *, fallback: str, limit: int = 240) -> str:
    text = " ".join(str(value or "").split())
    if not text:
        return fallback
    return text[:limit].rstrip() + ("..." if len(text) > limit else "")


def _fallback_meta_plan(
    state: dict[str, Any],
    planning_policy: dict[str, int | bool],
    query_guidance: str,
    *,
    reason: str = "",
) -> dict[str, Any]:
    """Build a deterministic policy-sized plan when model JSON is unusable."""
    min_perspectives = int(planning_policy["min_perspectives"])
    max_perspectives = int(planning_policy["max_perspectives"])
    perspective_count = max(1, min(min_perspectives, max_perspectives))
    review_count = max(1, int(planning_policy["min_review_angles"]))
    topic = _compact_text(state.get("topic"), fallback="Research topic", limit=320)
    topic_label = _compact_text(state.get("topic"), fallback="Research topic", limit=64)
    constraints = _compact_text(state.get("constraints"), fallback="No explicit constraints", limit=320)
    direction = _compact_text(state.get("direction_context"), fallback="", limit=240)
    guidance = _compact_text(query_guidance, fallback="", limit=240)
    scope_policy = state.get("scope_policy", {})
    scope_policy = scope_policy if isinstance(scope_policy, dict) else {}
    scoped_oj = str(scope_policy.get("primary_domain") or "").strip().lower() == "educational_oj"
    perspective_templates = (
        _EDUCATIONAL_OJ_PERSPECTIVE_TEMPLATES
        if scoped_oj else _FALLBACK_PERSPECTIVE_TEMPLATES
    )
    review_templates = (
        _EDUCATIONAL_OJ_REVIEW_TEMPLATES
        if scoped_oj else _FALLBACK_REVIEW_TEMPLATES
    )

    perspectives: list[dict[str, Any]] = []
    for idx in range(perspective_count):
        suffix, description, focus, requirements = perspective_templates[
            idx % len(perspective_templates)
        ]
        if idx >= len(perspective_templates):
            suffix = f"{suffix} {idx + 1}"
        query_parts = [topic, focus]
        if guidance:
            query_parts.append(guidance)
        if direction:
            query_parts.append(direction)
        perspectives.append({
            "name": f"{topic_label}: {suffix}",
            "description": (
                f"{description} Topic: {topic}. Constraints: {constraints}."
            ),
            "focus": focus,
            "query_guidance": "; ".join(part for part in query_parts if part),
            "requirements": dict(requirements),
        })

    review_angles: list[dict[str, Any]] = []
    for idx in range(review_count):
        name, focus, requirements = review_templates[
            idx % len(review_templates)
        ]
        if idx >= len(review_templates):
            name = f"{name} {idx + 1}"
        review_angles.append({
            "name": name,
            "focus": f"{focus} Topic: {topic_label}.",
            "requirements": dict(requirements),
        })

    interactions = []
    for idx in range(min(3, max(0, len(perspectives) - 1))):
        interactions.append({
            "between": [perspectives[idx]["name"], perspectives[idx + 1]["name"]],
            "type": "INPUT_OUTPUT" if idx % 2 == 0 else "ASSUMPTION_CONFLICT",
            "description": (
                "Use findings from both perspectives to resolve implementation "
                "tradeoffs and evidence gaps in the final synthesis."
            ),
        })

    result: dict[str, Any] = {
        "perspectives": perspectives,
        "review_angles": review_angles,
        "interactions": interactions,
    }
    if reason:
        result["_fallback_reason"] = reason[:500]
    return result


async def meta_planner_node(
    state: dict[str, Any],
    config: RunnableConfig,
) -> dict[str, Any]:
    """Determine research perspectives and review angles based on topic."""
    registry = get_registry()
    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    if not isinstance(configurable, dict):
        configurable = {}
    workspace = configurable.get("workspace")
    if workspace:
        from src.model_selection import append_selection_to_config, select_llm_for_stage
        selection = select_llm_for_stage(workspace, "meta_planner", config)
        llm = selection["llm"]
        provider = selection["provider"]
        append_selection_to_config(config, selection)
    else:
        provider = registry.get_stage_provider_name("meta_planner")
        llm = registry.get(provider)

    capability_info = _build_capability_rankings_info(registry)

    # query_guidance from project.yaml — domain keywords the user configured
    # via configure.py. Gives meta-planner domain context for writing
    # perspective-level search guidance.
    from src.project import load_project_config
    project_cfg = load_project_config()
    query_guidance = project_cfg.get("query_guidance", "")
    configured_scope = project_cfg.get("scope_policy", {})
    configured_scope = configured_scope if isinstance(configured_scope, dict) else {}
    if workspace:
        workspace_cfg = workspace.get("configuration", {})
        workspace_cfg = workspace_cfg if isinstance(workspace_cfg, dict) else {}
        workspace_active = workspace_cfg.get("active", {})
        workspace_active = workspace_active if isinstance(workspace_active, dict) else {}
        query_guidance = workspace_active.get("query_guidance", query_guidance)
        if isinstance(workspace_active.get("scope_policy"), dict):
            configured_scope = workspace_active.get("scope_policy") or configured_scope
    planning_state = dict(state) if isinstance(state, dict) else {}
    if configured_scope and not isinstance(planning_state.get("scope_policy"), dict):
        planning_state["scope_policy"] = configured_scope
    if configured_scope:
        query_guidance = (
            f"{query_guidance}\n"
            "HARD SCOPE: "
            f"{json.dumps(configured_scope, ensure_ascii=False, sort_keys=True)}"
        )
    planning_policy = _resolve_planning_policy(state, workspace, project_cfg)

    variables = {
        "topic": state.get("topic", ""),
        "constraints": state.get("constraints", ""),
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
    if workspace and workspace.get("configuration", {}).get("active", {}).get("research_react", {}).get("enabled"):
        system += (
            " For each research perspective, assign a research_scope object with subject, metric, and scope strings. "
            "Use identical values for identical assignments. Set independent_review to true only when a separate review "
            "is required. Where concrete evidence targets are known, supply research_items, up to six objects with "
            "label and evidence_terms. Evidence terms are alternative phrases expected verbatim in a supporting passage. "
            "Add scope_terms with alternative phrases for a known applicability condition, such as a named evaluation "
            "dataset or reporting period, when the result must be limited to that scope. "
            "Use specific terms and useful aliases. Leave research_items empty for open-ended work."
        )
    messages = build_messages(system, prompt)

    min_perspectives = int(planning_policy["min_perspectives"])
    max_perspectives = int(planning_policy["max_perspectives"])
    min_review_angles = int(planning_policy["min_review_angles"])
    fallback_reason = ""
    try:
        resp = await ainvoke_with_stage_fallbacks(
            primary=lambda: ainvoke_with_private_cot(
                llm,
                messages,
                stage="meta_planner",
                agent="meta_planner",
                config=config,
                output_contract="valid JSON with perspectives, review_angles, and optional interactions",
            ),
            fallback_factory=lambda fb_llm: ainvoke_with_private_cot(
                fb_llm,
                messages,
                stage="meta_planner",
                agent="meta_planner",
                config=config,
                output_contract="valid JSON with perspectives, review_angles, and optional interactions",
            ),
            registry=registry,
            stage="meta_planner",
            provider=provider,
            retry_base_seconds=1,
            log_prefix="meta_planner",
            config=config,
        )
    except Exception as exc:
        # Planning is an advisory stage with a complete deterministic plan
        # available.  Treat malformed gateway payloads, transport protocol
        # errors, and unexpected adapter exceptions alike; re-raising here
        # used to stop the whole graph before search could begin.
        fallback_reason = f"{type(exc).__name__}: {sanitize_error(exc)}"
        result = _fallback_meta_plan(
            planning_state,
            planning_policy,
            query_guidance,
            reason=fallback_reason,
        )
    else:
        raw = extract_text_from_response(resp.content)
        cleaned = extract_json_from_response(raw)
        try:
            result = safe_json_loads(cleaned, "meta_planner")
        except ValueError as exc:
            fallback_reason = str(exc)
            result = _fallback_meta_plan(
                planning_state,
                planning_policy,
                query_guidance,
                reason=fallback_reason,
            )

    # A syntactically valid JSON scalar/list is still not a usable planning
    # response.  Normalize that shape before any ``.get`` access so malformed
    # model output follows the same deterministic fallback path as invalid
    # JSON instead of terminating the graph with AttributeError.
    if not isinstance(result, dict):
        fallback_reason = (
            f"meta_planner returned {type(result).__name__}; expected an object"
        )
        result = _fallback_meta_plan(
            planning_state,
            planning_policy,
            query_guidance,
            reason=fallback_reason,
        )

    # Validate
    perspectives = _validate_perspectives(result.get("perspectives", []))
    review_angles = _validate_review_angles(result.get("review_angles", []))

    # Ensure minimums
    if len(perspectives) < min_perspectives:
        fallback_reason = (
            f"meta_planner returned {len(perspectives)} perspectives "
            f"(minimum: {min_perspectives})"
        )
    elif len(review_angles) < min_review_angles:
        fallback_reason = (
            f"meta_planner returned {len(review_angles)} review angles "
            f"(minimum: {min_review_angles})"
        )
    if fallback_reason:
        result = _fallback_meta_plan(
            planning_state,
            planning_policy,
            query_guidance,
            reason=fallback_reason,
        )
        perspectives = _validate_perspectives(result.get("perspectives", []))
        review_angles = _validate_review_angles(result.get("review_angles", []))
    if len(perspectives) > max_perspectives:
        perspectives = perspectives[:max_perspectives]

    # Resolve each perspective's provider via capability matching.  Keep the
    # same CLI reliability policy used for the planning call itself: otherwise
    # a later perspective can silently re-select the slow thinking alias even
    # though the main stage had disabled it.
    disable_thinking = bool(configurable.get("disable_thinking"))
    for p in perspectives:
        context = f"perspective: {p['name']}"
        p["provider"] = _match_provider_name(
            registry,
            p["requirements"],
            context=context,
            exclude_thinking=disable_thinking,
        )
    for a in review_angles:
        context = f"review_angle: {a['name']}"
        a["provider"] = _match_provider_name(
            registry,
            a["requirements"],
            context=context,
            exclude_thinking=disable_thinking,
        )

    # Log meta_planner decisions
    try:
        from src.context import get_current_run_logger
        logger = get_current_run_logger()
        if logger:
            logger.log_event(
                stage="meta_planner_decision",
                status="fallback" if fallback_reason else "ok",
                perspective_count=len(perspectives),
                review_angle_count=len(review_angles),
                planning_policy=planning_policy,
                fallback_reason=fallback_reason[:500] if fallback_reason else "",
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


def _match_provider_name(
    registry: Any,
    requirements: dict[str, float],
    *,
    context: str,
    exclude_thinking: bool,
) -> str:
    """Call both current and lightweight legacy registry implementations."""
    try:
        return str(
            registry.match(
                requirements,
                context=context,
                exclude_thinking=exclude_thinking,
            )
        )
    except TypeError:
        # Several integrations/tests provide a minimal ``match(req, context)``
        # shim.  Keep those callers working while applying the policy for the
        # built-in ProviderRegistry.
        try:
            return str(registry.match(requirements, context=context))
        except TypeError:
            return str(registry.match(requirements))
