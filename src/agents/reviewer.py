"""Reviewer node — Send-based single-angle review worker.

Each node handles ONE review angle (received via Send).
LangGraph spawns M instances in parallel, each with independent checkpoint.
"""

from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig
from tenacity import retry, stop_after_attempt, wait_exponential

from src.agents.providers import get_registry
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
    }
    if workspace:
        from src.workspace_prompts import build_workspace_prompt
        prompt = build_workspace_prompt(workspace, "review_v2", variables)
    else:
        prompt = get_prompt("review_v2").format_map(variables)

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
            primary=lambda: llm.ainvoke(messages),
            fallback_factory=lambda fb_llm: fb_llm.ainvoke(messages),
            registry=registry,
            stage="review",
            provider=provider_name,
            attempts=1,
        )

    resp = await _invoke_with_retry()
    text = extract_text_from_response(resp.content)
    workspace_patches = []
    if workspace:
        from src.workspace_patches import build_review_patch
        iteration = int(workspace.get("run", {}).get("iteration", 0))
        workspace_patches.append(build_review_patch(
            workspace,
            angle=angle["name"],
            text=text,
            iteration=iteration,
        ))

    # Return only the review via reducer. Legacy critique_technical/product
    # fields are populated by _populate_legacy_critiques() in graph.py
    # after all reviews complete, before finalize runs.
    return {
        "reviews": [{"angle": angle["name"], "text": text}],
        "_workspace_patches": workspace_patches,
    }
