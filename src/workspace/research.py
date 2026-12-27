"""Research task selection and policy for the shared workspace."""

from __future__ import annotations

import json
import re
import unicodedata
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.utils import evidence_is_admissible, stable_hash
from src.workspace.state import WorkspaceState


RESEARCH_TERMINAL = frozenset({"completed", "partial", "exhausted", "failed", "stalled"})
ResearchText = Annotated[str, Field(min_length=1, max_length=160)]


class ResearchItem(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)

    label: ResearchText
    evidence_terms: Annotated[list[ResearchText], Field(min_length=1, max_length=6)]
    scope_terms: Annotated[list[ResearchText], Field(max_length=6)] = Field(default_factory=list)


class ResearchScope(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)

    subject: ResearchText
    metric: ResearchText
    scope: ResearchText
    independent_review: bool = False


class ResearchPolicy(BaseModel):
    enabled: bool = False
    allow_public_network: bool = True
    max_parallel_tasks: int = Field(2, ge=1, le=8)
    max_parallel_io: int = Field(3, ge=1, le=8)
    max_model_calls_per_task: int = Field(6, ge=2, le=32)
    max_model_calls: int = Field(36, ge=1)
    max_tool_calls_per_task: int = Field(16, ge=1)
    max_tool_calls: int = Field(96, ge=1)
    max_external_calls: int = Field(36, ge=0)
    max_external_calls_per_task: int = Field(8, ge=0)
    max_input_tokens: int = Field(9000, ge=512)
    output_tokens: int = Field(1024, ge=128, le=4096)
    max_run_tokens: int = Field(260000, ge=1)
    max_cost_usd: float | None = Field(None, ge=0, allow_inf_nan=False)
    model_prices: dict[str, tuple[float, float]] = Field(default_factory=dict)
    external_request_prices: dict[str, float] = Field(default_factory=dict)
    model_timeout_seconds: float = Field(35, gt=0, le=300)
    task_timeout_seconds: float = Field(120, gt=0, le=600)


def normalize_research_text(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def research_items(perspective: dict) -> list[dict[str, Any]]:
    items = perspective.get("research_items")
    if not isinstance(items, list):
        return []
    validated = []
    try:
        for item in items[:6]:
            row = ResearchItem.model_validate(item).model_dump()
            row["id"] = f"item-{len(validated) + 1}"
            validated.append(row)
    except ValidationError:
        return []
    return validated


def _perspective_scope(perspective: dict, name: str, focus: str, items: list[dict]) -> str:
    item_keys = []
    for item in items:
        key = [normalize_research_text(item["label"]),
               sorted(normalize_research_text(term) for term in item["evidence_terms"])]
        if item.get("scope_terms"):
            key.append(sorted(normalize_research_text(term) for term in item["scope_terms"]))
        item_keys.append(key)
    item_keys.sort()
    try:
        structured = ResearchScope.model_validate(perspective.get("research_scope"))
    except ValidationError:
        return json.dumps(["focus", normalize_research_text(focus) or focus, item_keys], ensure_ascii=False)
    if structured.independent_review:
        return f"review:{name}:{focus}"
    return json.dumps([
        *(normalize_research_text(value) for value in (structured.subject, structured.metric, structured.scope)),
        item_keys,
    ], ensure_ascii=False)


def research_policy(state: WorkspaceState) -> ResearchPolicy:
    return ResearchPolicy.model_validate(state.get("configuration", {}).get("active", {}).get("research_react") or {})


def research_execution(state: WorkspaceState) -> dict[str, Any]:
    return state.get("plan", {}).get("research_execution") or {"tasks": {}, "usage": {}}


def evidence_fingerprint(items: list[dict[str, Any]]) -> str:
    """Identify the actual citable content independently of unrelated workspace writes."""
    evidence = [
        (str(item.get("eid") or ""), *(str(item.get(key) or "") for key in (
            "title", "url", "final_url", "source_tier", "document_fingerprint", "extracted_text", "snippet",
        )))
        for item in items if isinstance(item, dict) and evidence_is_admissible(item)
    ]
    return stable_hash(json.dumps(sorted(evidence), ensure_ascii=False))


def research_targets(
    state: WorkspaceState, policy: ResearchPolicy, *, gaps: bool = False, local_primary: bool = False,
) -> list[dict[str, Any]]:
    execution = research_execution(state)
    used = execution.get("usage", {})
    if (used.get("model_calls", 0) >= policy.max_model_calls or used.get("tokens", 0) >= policy.max_run_tokens
            or used.get("tool_calls", 0) >= policy.max_tool_calls):
        return []
    tasks = execution.get("tasks", {})
    active = state.get("configuration", {}).get("active", {})
    goal = state.get("goal", {})
    criteria = [
        "Report the relevant evidence, its scope and unresolved questions.",
        "For important numerical claims, seek independent original support and preserve limitations.",
    ]
    if active.get("source_policy", {}).get("require_local_primary"):
        criteria.append("Use the user-imported primary document for conclusions about it.")
    targets = []
    if local_primary:
        attempt = state.get("control", {}).get("resume_attempts", 0)
        key = f"imported-primary:{attempt}"
        targets.append((key, key, "local-primary", "Locate and cite the newly imported primary document.", [], {}))
    elif gaps:
        progress = state.get("plan", {}).get("verification_state", {})
        draft = str(progress.get("draft_fingerprint") or "draft")
        for issue in state.get("issues", {}).values():
            if issue.get("status", "open") not in {"open", "assigned"} or not str(issue.get("type", "")).startswith("verification_"):
                continue
            metadata = issue.get("metadata") or {}
            claim = str(metadata.get("claim") or issue.get("rationale") or "")[:480]
            if claim:
                target = str(metadata.get("claim_id") or issue.get("id") or claim)
                key = f"gap:{draft}:{target}"
                targets.append((key, key, target, f"Find evidence to resolve this draft claim: {claim}", [], {}))
    else:
        for perspective in state.get("plan", {}).get("perspectives", []):
            if isinstance(perspective, dict):
                name = str(perspective.get("name") or "Research")
                focus = str(perspective.get("focus") or perspective.get("description") or name)
                items = research_items(perspective)
                scope_key = _perspective_scope(perspective, name, focus, items)
                requirements = perspective.get("requirements")
                targets.append((f"perspective:{name}:{focus}", scope_key, name,
                                f"Collect source evidence for {name}: {focus}", items,
                                requirements if isinstance(requirements, dict) else {}))

    specifications = []
    seen = set()
    existing_by_scope = {
        task["specification"]["scope_key"]: task_id for task_id, task in tasks.items()
        if (task.get("specification") or {}).get("scope_key")
    }
    for key, scope, target, objective, items, requirements in targets:
        scope_key = stable_hash(json.dumps([goal.get("topic"), scope, active.get("scope_policy", {})], sort_keys=True))
        legacy_id = f"research-{stable_hash(json.dumps([goal.get('topic'), key, active.get('scope_policy', {})], sort_keys=True))}"
        legacy_scope = (tasks.get(legacy_id, {}).get("specification") or {}).get("scope_key")
        reuse_legacy = legacy_id in tasks and (legacy_scope == scope_key or not items and legacy_scope is None)
        task_id = existing_by_scope.get(scope_key) or (
            legacy_id if reuse_legacy else f"research-{scope_key}"
        )
        if scope_key in seen:
            continue
        seen.add(scope_key)
        if tasks.get(task_id, {}).get("status") in RESEARCH_TERMINAL:
            continue
        specifications.append({
            "id": task_id, "assignee": f"research:{task_id}", "type": "research_gap" if gaps else "research_perspective",
            "target": target, "objective": objective[:600], "acceptance_criteria": criteria, "local_only": local_primary,
            "scope_key": scope_key, **({"acceptance_items": items} if items else {}),
            **({"provider_requirements": requirements} if requirements else {}),
        })
    return specifications[:min(
        policy.max_parallel_tasks,
        policy.max_model_calls - used.get("model_calls", 0),
        policy.max_tool_calls - used.get("tool_calls", 0),
    )]


def research_result_id(agent: str, task_id: str) -> str:
    return f"research-result-{stable_hash(json.dumps([agent, task_id]))}"
