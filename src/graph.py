"""LangGraph StateGraph — Send-based dynamic fan-out.

Parallel stages (query, report, review) use LangGraph Send API:
each perspective/angle runs as an independent node instance with
its own checkpoint, enabling per-instance retry on failure.

Dependencies injected via RunnableConfig.
"""

from __future__ import annotations

from operator import add
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.constants import Send
from langgraph.graph import END, START, StateGraph

from src.agents.analyst import deep_analysis_node
from src.agents.finalizer import finalize_node
from src.agents.meta_planner import meta_planner_node
from src.agents.planner import draft_node
from src.agents.refiner import self_refine_node
from src.agents.researcher import generate_query_node, write_report_node
from src.agents.reviewer import run_review_node
from src.agents.url_verify import url_verify_node
from src.agents.verifier import verify_node
from src.nodes.coverage_audit import coverage_audit_node
from src.nodes.depth_gate import (
    chain_check_node,
    depth_gate_router,
    report_augment_node,
    report_depth_gate_node,
)
from src.nodes.draft_gate import draft_gate_node, draft_gate_router
from src.nodes.memory import memory_node
from src.nodes.search import search_node
from src.output import markdown_node


class PipelineState(TypedDict):
    # Input
    topic: str
    constraints: str
    direction_context: str
    # Meta-planner output
    perspectives: list[dict[str, Any]]
    review_angles: list[dict[str, Any]]
    interactions: list[dict[str, Any]]
    # Query phase — `add` reducer: each Send worker returns [one_item],
    # LangGraph auto-merges them into the main list via list concatenation.
    queries: Annotated[list[dict[str, Any]], add]
    # Search phase
    sources: list[dict[str, str]]
    search_diagnostics: list[dict[str, Any]]
    # Report phase — Annotated reducer
    reports: Annotated[list[dict[str, Any]], add]
    # Report augmentation
    augmented_reports: list[str]
    routing_signals: dict[str, Any]
    # Memory
    memory_hits: list[dict[str, Any]]
    evidence_table: list[dict[str, Any]]
    # Deep Analysis
    deep_analysis: str
    # Draft + Verification
    draft: str
    verification_report: str
    # Reviews — Annotated reducer
    reviews: Annotated[list[dict[str, Any]], add]
    # Legacy compat: finalizer reads critique_technical/product.
    # Populated by review_sync from reviews[0]/reviews[1].
    critique_technical: str
    critique_product: str
    # Reasoning chain (serialized as list[dict] for checkpoint compatibility)
    reasoning_chain: list[dict[str, Any]]
    chain_check_result: dict[str, Any]
    # Draft retry tracking
    _draft_retries: int
    _draft_feedback: str
    # Output
    final_plan: dict[str, Any] | None
    final_markdown: str


# ---------------------------------------------------------------------------
# Send fan-out functions — return list of Send() for dynamic parallelism
# ---------------------------------------------------------------------------

def _fan_out_queries(state: PipelineState) -> list[Send]:
    """After meta_planner: spawn one generate_query per perspective.

    Send passes a minimal subset of state (not the full dict) to each worker.
    Workers return {"queries": [one_item]} which the `add` reducer merges.
    """
    shared = {
        "topic": state["topic"],
        "constraints": state["constraints"],
        "direction_context": state.get("direction_context", ""),
    }
    return [
        Send("generate_query", {**shared, "perspective": p})
        for p in state["perspectives"]
    ]


def _fan_out_reports(state: PipelineState) -> list[Send]:
    """After url_verify: spawn one write_report per perspective."""
    shared = {
        "topic": state["topic"],
        "constraints": state["constraints"],
        "direction_context": state.get("direction_context", ""),
        "evidence_table": state.get("evidence_table", []),
        "sources": state.get("sources", []),
    }
    return [
        Send("write_report", {**shared, "perspective": p})
        for p in state["perspectives"]
    ]


def _fan_out_reviews(state: PipelineState) -> list[Send]:
    """After chain_check: spawn one run_review per review angle.

    Reviews only receive draft + evidence (not original reports or deep_analysis)
    because the draft already synthesizes those — saves ~60K tokens per review.
    """
    angles = state.get("review_angles", [])
    # Fallback: if meta_planner didn't produce review angles, use defaults
    if not angles:
        angles = [
            {"name": "Technical Review", "focus": "evidence strength and feasibility", "provider": "gpt"},
            {"name": "Completeness Review", "focus": "citation coverage and quality", "provider": "gpt"},
        ]
    shared = {
        "topic": state["topic"],
        "draft": state.get("draft", ""),
        "verification_report": state.get("verification_report", ""),
        "evidence_table": state.get("evidence_table", []),
    }
    return [
        Send("run_review", {**shared, "review_angle": a})
        for a in angles
    ]


def _populate_legacy_critiques(state: PipelineState) -> dict[str, str]:
    """Bridge: fill critique_technical/product from reviews list for finalizer."""
    reviews = state.get("reviews", [])
    return {
        "critique_technical": reviews[0]["text"] if len(reviews) >= 1 else "",
        "critique_product": reviews[1]["text"] if len(reviews) >= 2 else "",
    }


def build_graph() -> Any:
    """Build the StateGraph with Send-based fan-out.

    Usage:
        graph = build_graph()
        config = {"configurable": {"thread_id": id, "providers": p, "logger": l}}
        async for chunk in graph.astream(state, config=config): ...
    """
    builder = StateGraph(PipelineState)

    # -- Register nodes --
    _nodes = {
        "meta_planner":      meta_planner_node,
        # Send worker nodes (one instance per perspective/angle)
        "generate_query":    generate_query_node,
        "write_report":      write_report_node,
        "run_review":        run_review_node,
        # Sequential nodes
        "search":            search_node,
        "url_verify":        url_verify_node,
        "report_depth_gate": report_depth_gate_node,
        "report_augment":    report_augment_node,
        "memory":            memory_node,
        "deep_analysis":     deep_analysis_node,
        "draft":             draft_node,
        "draft_gate":        draft_gate_node,  # programmatic pre-check
        "self_refine":       self_refine_node,
        "verify":            verify_node,
        "chain_check":       chain_check_node,
        "coverage_audit":    coverage_audit_node,
        # Bridge: populate legacy critique_* from reviews list
        "review_sync":       _populate_legacy_critiques,
        "finalize":          finalize_node,
        "markdown":          markdown_node,
    }
    for name, fn in _nodes.items():
        builder.add_node(name, fn)

    # -- Edges --
    builder.add_edge(START, "meta_planner")

    # Send fan-out: meta_planner → generate_query ×N → search
    builder.add_conditional_edges("meta_planner", _fan_out_queries)
    builder.add_edge("generate_query", "search")

    builder.add_edge("search", "url_verify")

    # Send fan-out: url_verify → write_report ×N → report_depth_gate
    builder.add_conditional_edges("url_verify", _fan_out_reports)
    builder.add_edge("write_report", "report_depth_gate")

    # Depth gate conditional routing
    builder.add_conditional_edges(
        "report_depth_gate",
        depth_gate_router,
        {"report_augment": "report_augment", "memory": "memory"},
    )
    builder.add_edge("report_augment", "report_depth_gate")

    # Sequential: memory → ... → chain_check
    builder.add_edge("memory", "deep_analysis")
    builder.add_edge("deep_analysis", "draft")
    builder.add_edge("draft", "draft_gate")

    # Draft gate: retry once if quality checks fail, else proceed
    builder.add_conditional_edges(
        "draft_gate",
        draft_gate_router,
        {"draft_retry": "draft", "self_refine": "self_refine"},
    )

    builder.add_edge("self_refine", "verify")
    builder.add_edge("verify", "chain_check")

    # Send fan-out: chain_check → run_review ×M → review_sync → finalize
    builder.add_conditional_edges("chain_check", _fan_out_reviews)
    builder.add_edge("run_review", "review_sync")
    builder.add_edge("review_sync", "finalize")

    # Final stages
    builder.add_edge("finalize", "coverage_audit")
    builder.add_edge("coverage_audit", "markdown")
    builder.add_edge("markdown", END)

    return builder.compile(checkpointer=InMemorySaver())
