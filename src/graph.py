"""Self-converging LangGraph workspace.

The graph is no longer a fixed research DAG. A controller node inspects the
shared workspace and routes to expert nodes until quality and budget rules say
the run should finalize or stop.
"""

from __future__ import annotations

import asyncio
from typing import Any, Callable

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from src.agents.analyst import deep_analysis_node
from src.agents.controller import controller_node, controller_router
from src.agents.finalizer import finalize_node
from src.agents.meta_planner import meta_planner_node
from src.agents.planner import draft_node
from src.agents.researcher import generate_query_node, write_report_node
from src.agents.reviewer import run_review_node
from src.agents.url_verify import url_verify_node
from src.agents.verifier import verify_node
from src.configurator.agent import configuration_patch_node
from src.nodes.coverage_audit import coverage_audit_node
from src.nodes.depth_gate import (
    chain_check_node,
    depth_gate_router,
    report_augment_node,
    report_depth_gate_node,
)
from src.nodes.memory import memory_node
from src.nodes.search import search_node
from src.output import markdown_node
from src.model_selection import consume_pending_selections
from src.workspace_runtime import complete_action, legacy_state, merge_legacy_update
from src.workspace_state import WorkspaceState

# Compatibility alias for nodes that import PipelineState for type checking.
PipelineState = WorkspaceState


def _wrap_legacy_node(
    name: str,
    fn: Callable[..., Any],
    *,
    complete_as: str | None = None,
) -> Callable[[WorkspaceState, RunnableConfig], Any]:
    async def _node(state: WorkspaceState, config: RunnableConfig) -> dict[str, Any]:
        _attach_workspace(config, state)
        legacy = legacy_state(state)
        result = fn(legacy, config)
        if asyncio.iscoroutine(result):
            result = await result
        update = merge_legacy_update(state, result or {}, node=name)
        update.update(consume_pending_selections({**state, **update}, config))
        update.update(complete_action({**state, **update}, complete_as or name))
        return update

    _node.__name__ = f"{name}_workspace_node"
    return _node


async def _generate_queries_node(
    state: WorkspaceState,
    config: RunnableConfig,
) -> dict[str, Any]:
    _attach_workspace(config, state)
    legacy = legacy_state(state)
    results = await asyncio.gather(*[
        generate_query_node({**legacy, "perspective": p}, config)
        for p in legacy.get("perspectives", [])
    ])
    queries: list[dict[str, Any]] = []
    for result in results:
        queries.extend(result.get("queries", []))
    update = merge_legacy_update(state, {"queries": queries}, node="generate_queries")
    update.update(consume_pending_selections({**state, **update}, config))
    update.update(complete_action({**state, **update}, "generate_queries"))
    return update


async def _write_reports_node(
    state: WorkspaceState,
    config: RunnableConfig,
) -> dict[str, Any]:
    _attach_workspace(config, state)
    legacy = legacy_state(state)
    results = await asyncio.gather(*[
        write_report_node({**legacy, "perspective": p}, config)
        for p in legacy.get("perspectives", [])
    ])
    reports: list[dict[str, Any]] = []
    for result in results:
        reports.extend(result.get("reports", []))

    merged = merge_legacy_update(state, {"reports": reports}, node="write_reports")
    gate_legacy = legacy_state({**state, **merged})
    gate_result = await report_depth_gate_node(gate_legacy, config)
    merged = merge_legacy_update({**state, **merged}, gate_result, node="report_depth_gate")
    gate_state = legacy_state({**state, **merged})

    augment_rounds = 0
    while depth_gate_router(gate_state) == "report_augment" and augment_rounds < 2:
        augment_result = await report_augment_node(gate_state, config)
        merged = merge_legacy_update({**state, **merged}, augment_result, node="report_augment")
        gate_state = legacy_state({**state, **merged})
        gate_result = await report_depth_gate_node(gate_state, config)
        merged = merge_legacy_update({**state, **merged}, gate_result, node="report_depth_gate")
        gate_state = legacy_state({**state, **merged})
        augment_rounds += 1

    update = dict(merged)
    update.update(consume_pending_selections({**state, **update}, config))
    update.update(complete_action({**state, **update}, "write_reports"))
    return update


async def _verify_draft_node(
    state: WorkspaceState,
    config: RunnableConfig,
) -> dict[str, Any]:
    _attach_workspace(config, state)
    legacy = legacy_state(state)
    verify_result = await verify_node(legacy, config)
    merged = merge_legacy_update(state, verify_result, node="verify")
    chain_result = chain_check_node(legacy_state({**state, **merged}), config)
    merged = merge_legacy_update({**state, **merged}, chain_result, node="chain_check")
    update = dict(merged)
    update.update(consume_pending_selections({**state, **update}, config))
    update.update(complete_action({**state, **update}, "verify_draft"))
    return update


async def _review_node(
    state: WorkspaceState,
    config: RunnableConfig,
) -> dict[str, Any]:
    _attach_workspace(config, state)
    legacy = legacy_state(state)
    angles = legacy.get("review_angles", []) or [
        {"name": "Evidence Review", "focus": "citation quality", "provider": "gpt"},
        {"name": "Completeness Review", "focus": "coverage gaps", "provider": "gpt"},
    ]
    shared = {
        "topic": legacy["topic"],
        "draft": legacy.get("draft", ""),
        "verification_report": legacy.get("verification_report", ""),
        "evidence_table": legacy.get("evidence_table", []),
    }
    results = await asyncio.gather(*[
        run_review_node({**shared, "review_angle": angle}, config)
        for angle in angles
    ])
    reviews: list[dict[str, Any]] = []
    for result in results:
        reviews.extend(result.get("reviews", []))
    update_payload = {
        "reviews": reviews,
        "critique_technical": reviews[0]["text"] if len(reviews) >= 1 else "",
        "critique_product": reviews[1]["text"] if len(reviews) >= 2 else "",
    }
    update = merge_legacy_update(state, update_payload, node="review")
    update.update(consume_pending_selections({**state, **update}, config))
    update.update(complete_action({**state, **update}, "review"))
    return update


async def _finalize_workspace_node(
    state: WorkspaceState,
    config: RunnableConfig,
) -> dict[str, Any]:
    _attach_workspace(config, state)
    legacy = legacy_state(state)
    final_result = await finalize_node(legacy, config)
    merged = merge_legacy_update(state, final_result, node="finalize")
    audit_result = await coverage_audit_node(legacy_state({**state, **merged}), config)
    merged = merge_legacy_update({**state, **merged}, audit_result, node="coverage_audit")
    md_result = await markdown_node(legacy_state({**state, **merged}), config)
    merged = merge_legacy_update({**state, **merged}, md_result, node="markdown")
    update = dict(merged)
    update.update(consume_pending_selections({**state, **update}, config))
    update.update(complete_action({**state, **update}, "finalize"))
    return update


def _stop_node(state: WorkspaceState) -> dict[str, Any]:
    run = dict(state.get("run", {}))
    run["status"] = "completed"
    return {"run": run}


def _fail_node(state: WorkspaceState) -> dict[str, Any]:
    run = dict(state.get("run", {}))
    run["status"] = "failed"
    return {"run": run}


def _attach_workspace(config: RunnableConfig, state: WorkspaceState) -> None:
    configurable = config.setdefault("configurable", {})
    configurable["workspace"] = state


def build_graph() -> Any:
    builder = StateGraph(WorkspaceState)

    builder.add_node("controller", controller_node)
    builder.add_node("plan_research", _wrap_legacy_node("meta_planner", meta_planner_node, complete_as="plan_research"))
    builder.add_node("revise_configuration", configuration_patch_node)
    builder.add_node("generate_queries", _generate_queries_node)
    builder.add_node("search", _wrap_legacy_node("search", search_node))
    builder.add_node("verify_sources", _wrap_legacy_node("url_verify", url_verify_node, complete_as="verify_sources"))
    builder.add_node("write_reports", _write_reports_node)
    builder.add_node("analyze", _wrap_legacy_node("deep_analysis", deep_analysis_node, complete_as="analyze"))
    builder.add_node("draft", _wrap_legacy_node("draft", draft_node))
    builder.add_node("verify_draft", _verify_draft_node)
    builder.add_node("review", _review_node)
    builder.add_node("finalize", _finalize_workspace_node)
    builder.add_node("stop", _stop_node)
    builder.add_node("fail", _fail_node)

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
