"""Reviewer node: Send-based single-angle review worker.

Each node handles ONE review angle (received via Send).
LangGraph spawns M instances in parallel, each with independent checkpoint.
"""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig
from tenacity import retry, stop_after_attempt, wait_exponential

from src.agents.providers import get_registry
from src.cot import ainvoke_with_private_cot
from src.project import get_prompt
from src.utils import (
    ainvoke_with_stage_fallbacks,
    build_messages,
    extract_evidence_ids,
    extract_text_from_response,
    format_evidence_split,
)


async def run_review_node(
    state: dict[str, Any], config: RunnableConfig,
) -> dict[str, Any]:
    """Run a single review from a given angle (Send worker).

    Receives: {review_angle, topic, draft, deep_analysis, verification_report,
               evidence_table, reports}
    Returns: {"reviews": [one_review_dict]}
    """
    angle = state["review_angle"]
    workspace = config["configurable"].get("workspace")
    registry = get_registry()
    provider_name = angle.get("provider", "gpt")
    if workspace:
        from src.model_selection import append_selection_to_config, select_llm_for_stage
        selection = select_llm_for_stage(
            workspace, "review", config, angle.get("requirements"),
        )
        llm = selection["llm"]
        provider_name = selection["provider"]
        append_selection_to_config(config, selection)
    else:
        llm = registry.get(provider_name)

    # Split evidence: full detail for cited items, compact for uncited
    draft = state.get("draft", "")
    cited_eids = set(extract_evidence_ids(draft))
    evidence_text = format_evidence_split(
        state.get("evidence_table", []), cited_eids,
    )

    variables = {
        "topic": state["topic"],
        "review_name": angle["name"],
        "review_focus": angle.get("focus", ""),
        "draft": draft,
        "verification_report": state.get("verification_report", ""),
        "evidence_table": evidence_text,
        "interaction_brief": _format_interaction_brief(state.get("interaction_brief", []), angle["name"]),
        "insight_ledger": _format_insight_ledger(state.get("insight_ledger", [])),
    }
    if workspace:
        from src.workspace.prompts import build_workspace_prompt
        prompt = build_workspace_prompt(workspace, "review_v2", variables)
    else:
        prompt = get_prompt("review_v2").format_map(variables)
    if variables["interaction_brief"] or variables["insight_ledger"]:
        prompt += (
            "\n\n--- STRUCTURED CROSS-PERSPECTIVE CHECKS ---\n"
            f"{variables['interaction_brief'] or '(no interaction brief)'}\n\n"
            f"{variables['insight_ledger'] or '(no insight ledger)'}\n\n"
            "Flag any high-confidence insight that is missing, diluted, or "
            "not connected to a concrete draft recommendation.\n"
        )

    system = (
        f"You are a research reviewer with focus: {angle['name']}. "
        f"Your job: {angle.get('focus', 'provide critical review')}. "
        "Be thorough, adversarial, and evidence-based."
    )
    messages = build_messages(system, prompt)

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=2, min=4, max=60),
        reraise=True,
    )
    async def _invoke_with_retry():
        return await ainvoke_with_stage_fallbacks(
            primary=lambda: ainvoke_with_private_cot(
                llm,
                messages,
                stage="review",
                agent=str(angle["name"]),
                config=config,
                output_contract="critical review text with evidence-linked findings",
            ),
            fallback_factory=lambda fb_llm: ainvoke_with_private_cot(
                fb_llm,
                messages,
                stage="review",
                agent=str(angle["name"]),
                config=config,
                output_contract="critical review text with evidence-linked findings",
            ),
            registry=registry,
            stage="review",
            provider=provider_name,
            attempts=1,
        )

    resp = await _invoke_with_retry()
    text = extract_text_from_response(resp.content)
    workspace_patches = []
    if workspace:
        from src.workspace.patches import build_review_patch
        iteration = int(workspace.get("run", {}).get("iteration", 0))
        workspace_patches.append(build_review_patch(
            workspace,
            angle=angle["name"],
            text=text,
            iteration=iteration,
        ))

    # Return the review plus a first-class workspace patch. The flat
    # critique fields used by older prompts are derived from workspace reviews.
    return {
        "reviews": [{"angle": angle["name"], "text": text}],
        "_workspace_patches": workspace_patches,
    }


def _format_interaction_brief(items: Any, angle_name: str) -> str:
    lines: list[str] = []
    angle = str(angle_name or "").lower()
    for item in items or []:
        if not isinstance(item, dict):
            continue
        description = str(item.get("description") or "")
        related = ", ".join(str(v) for v in item.get("related_insight_ids", []) or [] if str(v))
        if angle and angle not in description.lower() and len(lines) >= 12:
            continue
        line = f"- {item.get('id', '')}: {description}"
        if related:
            line += f" Related insights: {related}."
        lines.append(line)
    return "\n".join(lines[:20])


def _format_insight_ledger(items: Any) -> str:
    lines: list[str] = []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        if "review" not in set(item.get("relevant_stages", []) or []):
            continue
        eids = " ".join(f"[{eid}]" for eid in item.get("evidence_ids", []) or [] if str(eid))
        lines.append(
            f"- {item.get('id', '')} ({item.get('confidence', '')}): "
            f"{item.get('summary', '')} {eids}".strip()
        )
    return "\n".join(lines[:40])
