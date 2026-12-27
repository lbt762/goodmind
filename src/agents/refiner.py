"""Draft self-refine node — one round of critique + revision before verification."""

from __future__ import annotations

import asyncio
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from src.agents.providers import get_registry
from src.cot import ainvoke_with_private_cot, astream_to_ai_message
from src.nodes.coverage_audit import _sample_citation_contexts
from src.project import get_prompt, get_role_config
from src.utils import ainvoke_with_stage_fallbacks, build_messages, format_evidence_table


_CFG = get_role_config("planner")

_RELEVANCE_SYSTEM = (
    "You judge whether a cited evidence source actually supports the claim that cites it. "
    "Reply with exactly one word: RELEVANT, MISMATCHED, or WEAK.\n"
    "- RELEVANT: the evidence directly supports the claim's subject matter.\n"
    "- MISMATCHED: the evidence is from a different research domain and only shares "
    "superficial keyword overlap (e.g., a cancer paper cited for an education concept).\n"
    "- WEAK: the evidence is tangentially related but does not substantively support the claim."
)


async def _judge_one(llm: Any, sample: dict[str, str]) -> dict[str, Any]:
    """Ask LLM to judge one citation's relevance."""
    user_msg = (
        f"Claim: {sample['citing_sentence'][:300]}\n"
        f"Evidence title: {sample['evidence_title']}\n"
        f"Evidence snippet: {sample['evidence_snippet'][:300]}"
    )
    try:
        resp = await astream_to_ai_message(llm, [
            SystemMessage(content=_RELEVANCE_SYSTEM),
            HumanMessage(content=user_msg),
        ])
        verdict = resp.content.strip().split()[0].upper()
        if verdict not in ("RELEVANT", "MISMATCHED", "WEAK"):
            verdict = "UNKNOWN"
    except Exception:
        verdict = "UNKNOWN"
    return {**sample, "verdict": verdict}


async def _check_citation_relevance(
    draft: str, evidence_table: list[dict[str, Any]],
) -> str:
    """Use LLM to check all citations in draft, return summary of bad ones."""
    samples = _sample_citation_contexts(draft, evidence_table, sample_size=100)
    if not samples:
        return ""

    registry = get_registry()
    available = set(registry.available_names)
    preferred = "gpt_nano" if "gpt_nano" in available else "gpt_fast"
    llm = registry.get(preferred)

    results = await asyncio.gather(*[_judge_one(llm, s) for s in samples])
    bad = [r for r in results if r["verdict"] in ("MISMATCHED", "WEAK")]
    if not bad:
        return ""

    lines = ["The following citations were flagged as problematic by automated review:"]
    for r in bad:
        tag = "DOMAIN MISMATCH" if r["verdict"] == "MISMATCHED" else "WEAK SUPPORT"
        lines.append(
            f"- [{r['eid']}] ({tag}) claim: \"{r['citing_sentence'][:80]}...\" "
            f"| evidence: \"{r['evidence_title']}\" — consider removing or replacing"
        )
    return "\n".join(lines)


async def self_refine_node(
    state: dict[str, Any], config: RunnableConfig,
) -> dict[str, Any]:
    """One round of self-critique and revision on the draft."""
    registry = get_registry()
    workspace = config["configurable"].get("workspace")
    if workspace:
        from src.model_selection import append_selection_to_config, select_llm_for_stage
        selection = select_llm_for_stage(workspace, "self_refine", config)
        llm = selection["llm"]
        append_selection_to_config(config, selection)
    else:
        llm = registry.get_for_stage("self_refine")

    nli_feedback = await _check_citation_relevance(
        state["draft"], state.get("evidence_table", []),
    )
    variables = {
        "topic": state["topic"],
        "draft": state["draft"],
        "evidence_table": format_evidence_table(state.get("evidence_table", [])),
        "low_relevance_citations": nli_feedback or "None detected.",
    }
    if workspace:
        from src.workspace.prompts import build_workspace_prompt
        prompt = build_workspace_prompt(workspace, "self_refine", variables)
    else:
        prompt = get_prompt("self_refine").format_map(variables)
    messages = build_messages(_CFG["system"], prompt)

    provider = selection["provider"] if workspace else registry.get_stage_provider_name("self_refine")

    async def _invoke_with_retry():
        return await ainvoke_with_stage_fallbacks(
            primary=lambda: ainvoke_with_private_cot(
                llm,
                messages,
                stage="self_refine",
                agent="self_refine",
                config=config,
                output_contract="revised draft text only",
            ),
            fallback_factory=lambda fb_llm: ainvoke_with_private_cot(
                fb_llm,
                messages,
                stage="self_refine",
                agent="self_refine",
                config=config,
                output_contract="revised draft text only",
            ),
            registry=registry,
            stage="self_refine",
            provider=provider,
            config=config,
        )

    resp = await _invoke_with_retry()
    return {"draft": resp.content}
