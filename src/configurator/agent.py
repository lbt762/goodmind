"""Runtime configurator node.

This is the system-integrated successor to the standalone configure.py flow.
It diagnoses why the workspace is not converging and patches the active runtime
configuration held in WorkspaceState.
"""

from __future__ import annotations

import json
from typing import Any

from langchain_core.runnables import RunnableConfig

from src.configurator.schema import apply_config_patches
from src.context import ContextPacketBuilder
from src.cot import ainvoke_with_private_cot
from src.error_handling import safe_json_loads
from src.utils import build_messages, extract_json_from_response, extract_text_from_response
from src.workspace.runtime import complete_action, node_input_state
from src.workspace.state import ConfigPatch, WorkspaceState


async def configuration_patch_node(
    state: WorkspaceState,
    config: RunnableConfig,
) -> dict[str, Any]:
    """Diagnose convergence problems and patch workspace configuration."""
    logger = config["configurable"].get("logger")
    patches = await _propose_patches(state, config)
    update = apply_config_patches(state, patches)
    try:
        from src.model_selection import consume_pending_selections
        update.update(consume_pending_selections({**state, **update}, config))
    except Exception:
        pass
    if logger:
        for patch in patches:
            logger.log_event("configuration_patch", "ok", **patch)
            if hasattr(logger, "save_config_patch"):
                logger.save_config_patch(patch)
    update.update(complete_action({**state, **update}, "revise_configuration"))
    return update


async def _propose_patches(
    state: WorkspaceState,
    config: RunnableConfig,
) -> list[ConfigPatch]:
    fallback = _fallback_patches(state)
    if _should_skip_llm(state):
        return fallback

    try:
        from src.model_selection import append_selection_to_config, select_llm_for_stage
        selection = select_llm_for_stage(state, "configure", config)
        llm = selection["llm"]
        append_selection_to_config(config, selection)
    except Exception:
        return fallback

    packet = ContextPacketBuilder(state).build("configuration_patch")
    prompt = (
        "You are GoodMind's runtime configurator. The workspace is not yet "
        "converged. Propose small JSON config patches that improve the next "
        "iteration. Do not rewrite the whole config.\n\n"
        "The declared research scope is immutable. Never broaden it, remove its "
        "domain guard, or add generic benchmark searches. Any query_guidance or "
        "search patch must remain directly relevant to that primary domain; if "
        "evidence is sparse, report the gap instead of widening the topic.\n\n"
        "Allowed targets: prompt_overrides, query_guidance, controller_guidance, "
        "search, model_policy, success_criteria.\n"
        "Allowed operations: set, append, merge, increase, decrease.\n\n"
        "Return JSON: {\"patches\": [{\"reason\": \"...\", \"target\": \"...\", "
        "\"operation\": \"...\", \"path\": \"...\", \"value\": ..., "
        "\"expected_effect\": \"...\"}]}\n\n"
        f"Workspace packet:\n{json.dumps(packet, ensure_ascii=False, indent=2)}"
    )
    try:
        messages = build_messages(
            "Return only valid JSON configuration patches.",
            prompt,
        )
        resp = await ainvoke_with_private_cot(
            llm,
            messages,
            stage="configuration_patch",
            agent="configuration_patch",
            config=config,
            output_contract="valid JSON with a patches array",
        )
        raw = extract_text_from_response(resp.content)
        data = safe_json_loads(extract_json_from_response(raw), "configuration_patch")
        patches = data.get("patches", [])
        valid = [_normalize_patch(p) for p in patches if isinstance(p, dict)]
        return valid or fallback
    except Exception:
        return fallback


def _should_skip_llm(state: WorkspaceState) -> bool:
    # The initial deterministic patches are good enough when there is no
    # substantive artifact context for an LLM to diagnose.
    flat = node_input_state(state)
    return not any(flat.get(k) for k in ("reports", "draft", "verification_report"))


def _fallback_patches(state: WorkspaceState) -> list[ConfigPatch]:
    flat = node_input_state(state)
    quality = state.get("quality", {})
    scope_policy = flat.get("scope_policy", {})
    scope_policy = scope_policy if isinstance(scope_policy, dict) else {}
    scope_label = str(scope_policy.get("label") or "the declared research domain")
    scope_context = str(scope_policy.get("query_context") or "").strip()
    scoped_topic = " ".join(part for part in (scope_context, str(flat.get("topic") or "")) if part).strip()
    scoped_topic = scoped_topic or str(flat.get("topic") or "Research topic")
    patches: list[ConfigPatch] = []

    if quality.get("total_evidence", 0) < 3:
        patches.append({
            "reason": f"Evidence is below the minimum threshold; sharpen searches within {scope_label}.",
            "target": "query_guidance",
            "operation": "append",
            "path": "",
            "value": f"\nAdditional search focus (stay within {scope_label}): {scoped_topic}; prioritize directly relevant surveys, datasets, and implementation reports.",
            "expected_effect": "Next query generation should produce more concrete in-scope searches.",
        })
        patches.append({
            "reason": f"Search evidence is insufficient; add enrichment queries within {scope_label}.",
            "target": "search",
            "operation": "append",
            "path": "enrichment_queries",
            "value": [
                f"{scoped_topic} benchmark evaluation dataset",
                f"{scoped_topic} survey systematic review",
                f"{scoped_topic} implementation case study",
            ],
            "expected_effect": "Next search round should include more in-scope source classes.",
        })

    if quality.get("thin_reports"):
        patches.append({
            "reason": "One or more perspective reports are thin.",
            "target": "prompt_overrides",
            "operation": "merge",
            "path": "",
            "value": {
                "report_v2": (
                    "Expand thin perspectives with concrete mechanisms, "
                    "comparisons, limitations, and at least five distinct [E###] citations."
                )
            },
            "expected_effect": "Report generation should deepen weak perspectives.",
        })
        patches.append({
            "reason": "Thin reports need stronger reasoning and long-context capability.",
            "target": "model_policy",
            "operation": "merge",
            "path": "stage_requirements.write_report",
            "value": {"reasoning": 0.5, "long_context": 0.3, "structured_output": 0.2},
            "expected_effect": "Model scoring should prefer stronger report writers.",
        })

    if quality.get("has_final_plan") and quality.get("coverage_pct", 0.0) < state.get("control", {}).get("coverage_threshold", 70.0):
        patches.append({
            "reason": "Final plan exists but citation coverage is below threshold.",
            "target": "prompt_overrides",
            "operation": "merge",
            "path": "",
            "value": {
                "draft": "Revise to cite more unused evidence and explicitly allocate evidence across sections.",
                "finalize": "Preserve all draft citations when converting to structured JSON.",
            },
            "expected_effect": "Next draft/finalize pass should improve coverage.",
        })

    blockers = set(quality.get("blockers") or [])
    final_plan_quality = quality.get("final_plan_section_quality", {}) or {}
    if blockers & {
        "uncited_final_plan_sections",
        "short_final_plan_sections",
        "auto_only_final_plan_citations",
    }:
        patches.append({
            "reason": (
                "Final plan sections are not individually converged: "
                f"{final_plan_quality.get('uncited_section_count', 0)} uncited, "
                f"{final_plan_quality.get('short_section_count', 0)} short, "
                f"{final_plan_quality.get('auto_only_section_count', 0)} auto-cited only."
            ),
            "target": "prompt_overrides",
            "operation": "merge",
            "path": "",
            "value": {
                "draft": (
                    "Revise the draft so each main # section is substantive, "
                    "preserves the decision/roadmap hierarchy, and contains "
                    "direct [E###] citations embedded in body argument sentences. "
                    "Rewrite any section that only has citations in key_findings, "
                    "Evidence Accountability, footnotes, or a Section evidence line."
                ),
                "finalize": (
                    "When building final_plan.sections, preserve top-level # "
                    "sections as sections. If a section lacks native body citations, "
                    "rewrite that section body locally using relevant evidence instead "
                    "of appending Section evidence or moving citations to summaries."
                ),
                "finalize_meta": (
                    "Keep metadata brief; do not move evidence citations out of "
                    "section content into recommendations only."
                ),
            },
            "expected_effect": "Next final plan should have cited, substantive sections.",
        })

    if not patches:
        patches.append({
            "reason": "General convergence improvement after controller requested configuration revision.",
            "target": "controller_guidance",
            "operation": "append",
            "path": "",
            "value": "\nPrefer fixing the most specific quality blocker before moving forward.",
            "expected_effect": "Controller should choose more targeted next actions.",
        })
    return patches


def _normalize_patch(patch: dict[str, Any]) -> ConfigPatch:
    return {
        "reason": str(patch.get("reason", ""))[:1000],
        "target": str(patch.get("target", "")),
        "operation": str(patch.get("operation", "merge")),
        "path": str(patch.get("path", "")),
        "value": patch.get("value"),
        "expected_effect": str(patch.get("expected_effect", ""))[:1000],
    }
