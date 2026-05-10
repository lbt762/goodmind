"""Self-converging LangGraph workspace assembly.

The graph module now focuses on orchestration. Workspace projection, patch
commit, sessions, and snapshot synchronization live under src.workspace.
"""

from __future__ import annotations

import asyncio
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from src.agents.controller import controller_node, controller_router
from src.agents.finalizer import finalize_node
from src.agents.researcher import generate_query_node, write_report_node
from src.agents.reviewer import run_review_node
from src.agents.verifier import verify_node
from src.configurator.agent import configuration_patch_node
from src.model_selection import consume_pending_selections
from src.nodes.coverage_audit import coverage_audit_node
from src.nodes.depth_gate import (
    chain_check_node,
    depth_gate_router,
    report_augment_node,
    report_depth_gate_node,
)
from src.orchestration.registry import flat_stage_specs
from src.orchestration.runner import make_flat_stage_runner
from src.output import markdown_node
from src.workspace.adapters import (
    extract_workspace_patches,
    native_update_for_explicit_patches,
    strip_workspace_patch_field,
)
from src.workspace.commit import (
    apply_workspace_patches,
    attach_workspace,
    commit_patches,
    commit_update,
    content_index_from_value,
    format_patch_rejection,
    latest_model_selection_for_node,
    latest_state,
    log_model_write_trace,
    merge_for_snapshot,
    selection_stage_aliases,
    session_task_brief,
    summarize_patch_write,
    sync_runtime_update,
)
from src.workspace.runtime import complete_action, node_input_state
from src.workspace.state import WorkspacePatch, WorkspaceState

# Compatibility alias for nodes that import PipelineState for type checking.
PipelineState = WorkspaceState

# Compatibility aliases for existing tests and callers that imported graph
# internals before these helpers moved to src.workspace.
_extract_workspace_patches = extract_workspace_patches
_strip_workspace_patch_field = strip_workspace_patch_field
_native_update_for_explicit_patches = native_update_for_explicit_patches
_apply_workspace_patches = apply_workspace_patches
_latest_state = latest_state
_commit_patches = commit_patches
_commit_update = commit_update
_log_model_write_trace = log_model_write_trace
_latest_model_selection_for_node = latest_model_selection_for_node
_selection_stage_aliases = selection_stage_aliases
_summarize_patch_write = summarize_patch_write
_content_index_from_value = content_index_from_value
_format_patch_rejection = format_patch_rejection
_session_task_brief = session_task_brief
_sync_runtime_update = sync_runtime_update
_merge_for_snapshot = merge_for_snapshot
_attach_workspace = attach_workspace
_wrap_flat_node = make_flat_stage_runner


async def _controller_workspace_node(
    state: WorkspaceState,
    config: RunnableConfig,
) -> dict[str, Any]:
    state = await latest_state(state, config)
    attach_workspace(config, state)
    update = await controller_node(state, config)
    return await sync_runtime_update(state, config, update)


async def _configuration_workspace_node(
    state: WorkspaceState,
    config: RunnableConfig,
) -> dict[str, Any]:
    state = await latest_state(state, config)
    attach_workspace(config, state)
    update = await configuration_patch_node(state, config)
    return await sync_runtime_update(state, config, update)


async def _generate_queries_node(
    state: WorkspaceState,
    config: RunnableConfig,
) -> dict[str, Any]:
    state = await latest_state(state, config)
    attach_workspace(config, state)
    flat = node_input_state(state)
    results = await asyncio.gather(*[
        generate_query_node({**flat, "perspective": p}, config)
        for p in flat.get("perspectives", [])
    ])
    queries: list[dict[str, Any]] = []
    for result in results:
        queries.extend(result.get("queries", []))
    committed = await commit_update(state, config, {"queries": queries}, node="generate_queries")
    update = consume_pending_selections(committed, config)
    update.update(complete_action({**committed, **update}, "generate_queries"))
    return await sync_runtime_update(committed, config, update)


async def _write_reports_node(
    state: WorkspaceState,
    config: RunnableConfig,
) -> dict[str, Any]:
    state = await latest_state(state, config)
    attach_workspace(config, state)
    flat = node_input_state(state)
    results = await asyncio.gather(*[
        write_report_node({**flat, "perspective": p}, config)
        for p in flat.get("perspectives", [])
    ])
    reports: list[dict[str, Any]] = []
    for result in results:
        reports.extend(result.get("reports", []))

    committed = await commit_update(state, config, {"reports": reports}, node="write_reports")
    gate_input = node_input_state(committed)
    gate_result = await report_depth_gate_node(gate_input, config)
    committed = await commit_update(committed, config, gate_result, node="report_depth_gate")
    gate_state = node_input_state(committed)

    augment_rounds = 0
    while depth_gate_router(gate_state) == "report_augment" and augment_rounds < 2:
        augment_result = await report_augment_node(gate_state, config)
        committed = await commit_update(committed, config, augment_result, node="report_augment")
        gate_state = node_input_state(committed)
        gate_result = await report_depth_gate_node(gate_state, config)
        committed = await commit_update(committed, config, gate_result, node="report_depth_gate")
        gate_state = node_input_state(committed)
        augment_rounds += 1

    update = consume_pending_selections(committed, config)
    update.update(complete_action({**committed, **update}, "write_reports"))
    return await sync_runtime_update(committed, config, update)


async def _verify_draft_node(
    state: WorkspaceState,
    config: RunnableConfig,
) -> dict[str, Any]:
    state = await latest_state(state, config)
    attach_workspace(config, state)
    flat = node_input_state(state)
    verify_result = await verify_node(flat, config)
    merged = await commit_update(state, config, verify_result, node="verify")
    verification_state = verify_result.get("verification_state") or {}
    if verification_state.get("complete"):
        chain_result = chain_check_node(node_input_state(merged), config)
        merged = await commit_update(merged, config, chain_result, node="chain_check")
    update = consume_pending_selections(merged, config)
    update.update(complete_action(
        {**merged, **update},
        "verify_draft",
        advance_iteration=bool(verification_state.get("complete")),
    ))
    return await sync_runtime_update(merged, config, update)


async def _review_node(
    state: WorkspaceState,
    config: RunnableConfig,
) -> dict[str, Any]:
    state = await latest_state(state, config)
    attach_workspace(config, state)
    flat = node_input_state(state)
    angles = flat.get("review_angles", []) or [
        {"name": "Evidence Review", "focus": "citation quality", "provider": "gpt"},
        {"name": "Completeness Review", "focus": "coverage gaps", "provider": "gpt"},
    ]
    shared = {
        "topic": flat["topic"],
        "draft": flat.get("draft", ""),
        "verification_report": flat.get("verification_report", ""),
        "evidence_table": flat.get("evidence_table", []),
        "interaction_brief": flat.get("interaction_brief", []),
        "insight_ledger": flat.get("insight_ledger", []),
    }
    results = await asyncio.gather(*[
        run_review_node({**shared, "review_angle": angle}, config)
        for angle in angles
    ])
    patches: list[WorkspacePatch] = []
    for result in results:
        patches.extend(extract_workspace_patches(result))

    committed = await commit_patches(state, config, patches, node="review")
    update = consume_pending_selections(committed, config)
    update.update(complete_action({**committed, **update}, "review"))
    return await sync_runtime_update(committed, config, update)


async def _finalize_workspace_node(
    state: WorkspaceState,
    config: RunnableConfig,
) -> dict[str, Any]:
    state = await latest_state(state, config)
    attach_workspace(config, state)
    flat = node_input_state(state)
    final_result = await finalize_node(flat, config)
    merged = await commit_update(state, config, final_result, node="finalize")
    audit_result = await coverage_audit_node(node_input_state(merged), config)
    merged = await commit_update(merged, config, audit_result, node="coverage_audit")
    md_result = await markdown_node(node_input_state(merged), config)
    merged = await commit_update(merged, config, md_result, node="markdown")
    update = consume_pending_selections(merged, config)
    update.update(complete_action({**merged, **update}, "finalize"))
    return await sync_runtime_update(merged, config, update)


def _stop_node(state: WorkspaceState) -> dict[str, Any]:
    run = dict(state.get("run", {}))
    run["status"] = "completed"
    return {"run": run}


def _fail_node(state: WorkspaceState) -> dict[str, Any]:
    run = dict(state.get("run", {}))
    run["status"] = "failed"
    return {"run": run}


async def _stop_workspace_node(
    state: WorkspaceState,
    config: RunnableConfig,
) -> dict[str, Any]:
    state = await latest_state(state, config)
    update = _stop_node(state)
    return await sync_runtime_update(state, config, update)


async def _fail_workspace_node(
    state: WorkspaceState,
    config: RunnableConfig,
) -> dict[str, Any]:
    state = await latest_state(state, config)
    update = _fail_node(state)
    return await sync_runtime_update(state, config, update)


def build_graph() -> Any:
    builder = StateGraph(WorkspaceState)

    builder.add_node("controller", _controller_workspace_node)
    for spec in flat_stage_specs():
        builder.add_node(
            spec.graph_name,
            make_flat_stage_runner(
                spec.runner_name,
                spec.agent,
                complete_as=spec.complete_as,
            ),
        )
    builder.add_node("revise_configuration", _configuration_workspace_node)
    builder.add_node("generate_queries", _generate_queries_node)
    builder.add_node("write_reports", _write_reports_node)
    builder.add_node("verify_draft", _verify_draft_node)
    builder.add_node("review", _review_node)
    builder.add_node("finalize", _finalize_workspace_node)
    builder.add_node("stop", _stop_workspace_node)
    builder.add_node("fail", _fail_workspace_node)

    builder.add_edge(START, "controller")
    builder.add_conditional_edges(
        "controller",
        controller_router,
        {
            "plan_research": "plan_research",
            "revise_configuration": "revise_configuration",
            "generate_queries": "generate_queries",
            "search": "search",
            "verify_sources": "verify_sources",
            "write_reports": "write_reports",
            "analyze": "analyze",
            "draft": "draft",
            "verify_draft": "verify_draft",
            "review": "review",
            "finalize": "finalize",
            "stop": "stop",
            "fail": "fail",
        },
    )

    for node in (
        "plan_research",
        "revise_configuration",
        "generate_queries",
        "search",
        "verify_sources",
        "write_reports",
        "analyze",
        "draft",
        "verify_draft",
        "review",
        "finalize",
    ):
        builder.add_edge(node, "controller")

    builder.add_edge("stop", END)
    builder.add_edge("fail", END)

    return builder.compile(checkpointer=InMemorySaver())
