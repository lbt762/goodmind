"""LangGraph StateGraph — pipeline definition and node wiring.

All node implementations live in src/agents/ and src/nodes/.
This file defines PipelineState, builds the graph, and wires edges.

Provider/logger injection uses LangGraph's RunnableConfig mechanism
instead of functools.partial, keeping node signatures clean.
"""

from __future__ import annotations

from typing import Any, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from src.agents.analyst import deep_analysis_node
from src.agents.finalizer import finalize_node
from src.agents.planner import draft_node
from src.agents.providers import Providers, build_providers
from src.agents.refiner import self_refine_node
from src.agents.researcher import (
    engineering_query_node,
    engineering_report_node,
    product_query_node,
    product_report_node,
    risk_query_node,
    risk_report_node,
    trend_query_node,
    trend_report_node,
)
from src.agents.reviewer import review_product_node, review_technical_node
from src.agents.url_verify import url_verify_node
from src.agents.verifier import verify_node
from src.chain_checker import check_chain
from src.logger import RunLogger
from src.nodes.coverage_audit import coverage_audit_node
from src.nodes.depth_gate import (
    depth_gate_router,
    report_augment_node,
    report_depth_gate_node,
)
from src.nodes.memory import memory_node
from src.nodes.search import search_node
from src.output import markdown_node
from src.reasoning_chain import ReasoningChain


class PipelineState(TypedDict):
    # Input
    topic: str
    constraints: str
    direction_context: str
    # Query phase (4 parallel)
    engineering_query: str
    product_query: str
    trend_query: str
    risk_query: str
    # Search phase
    sources: list[dict[str, str]]
    search_diagnostics: list[dict[str, Any]]
    # Report phase (4 parallel, merged brief+spec)
    engineering_report: str
    product_report: str
    trend_report: str
    risk_report: str
    # Report augmentation tracking
    augmented_reports: list[str]
    # Dynamic routing signals (computed at depth_gate)
    routing_signals: dict[str, Any]
    # Memory
    memory_hits: list[dict[str, Any]]
    # Evidence table (structured references from search)
    evidence_table: list[dict[str, Any]]
    # Deep Analysis
    deep_analysis: str
    # Draft + Review + Verification
    draft: str
    verification_report: str
    critique_technical: str
    critique_product: str
    # Reasoning chain (DAG step tracking)
    reasoning_chain: ReasoningChain
    chain_check_result: dict[str, Any]
    # Output
    final_plan: dict[str, Any] | None
    final_markdown: str


# ---------------------------------------------------------------------------
# Node wrappers — inject providers/logger from closure, keeping node
# signatures compatible with (state) -> dict for LangGraph.
# ---------------------------------------------------------------------------

def _wrap_agent(fn, providers: Providers):
    """Wrap a (state, providers) node into a (state) -> dict node."""
    async def _wrapped(state):
        return await fn(state, providers)
    _wrapped.__name__ = getattr(fn, "__name__", "agent_node")
    _wrapped.__qualname__ = getattr(fn, "__qualname__", "agent_node")
    return _wrapped


def _wrap_agent_logger(fn, providers: Providers, logger: RunLogger):
    """Wrap a (state, providers, logger) node into a (state) -> dict node."""
    async def _wrapped(state):
        return await fn(state, providers, logger)
    _wrapped.__name__ = getattr(fn, "__name__", "agent_node")
    _wrapped.__qualname__ = getattr(fn, "__qualname__", "agent_node")
    return _wrapped


def _wrap_logger(fn, logger: RunLogger):
    """Wrap a (state, logger) node into a (state) -> dict node."""
    async def _wrapped(state):
        return await fn(state, logger)
    _wrapped.__name__ = getattr(fn, "__name__", "logger_node")
    _wrapped.__qualname__ = getattr(fn, "__qualname__", "logger_node")
    return _wrapped


def _chain_check_node(
    state: dict[str, Any], logger: RunLogger,
) -> dict[str, Any]:
    """Verify reasoning chain integrity before finalization."""
    chain = state.get("reasoning_chain")
    if chain is None:
        chain = ReasoningChain()
    result = check_chain(
        chain,
        evidence_table=state.get("evidence_table", []),
        draft=state.get("draft", ""),
    )
    logger.log_event("chain_check", "ok", **result.to_dict())
    logger.save_json("chain_check.json", result.to_dict())
    chain.save(str(logger.run_dir / "reasoning_chain.json"))
    return {"chain_check_result": result.to_dict()}


def build_graph(logger: RunLogger) -> Any:
    """Build the LangGraph StateGraph with InMemorySaver checkpoint."""
    providers = build_providers()
    logger.log_event("providers", "ok", **_provider_summary(providers))

    def agent(fn):
        return _wrap_agent(fn, providers)

    def agent_log(fn):
        return _wrap_agent_logger(fn, providers, logger)

    def logged(fn):
        return _wrap_logger(fn, logger)

    builder = StateGraph(PipelineState)

    # -- Register all nodes --
    _nodes = {
        # Stage 1: Query generation (4 parallel)
        "engineering_query": agent(engineering_query_node),
        "product_query":     agent(product_query_node),
        "trend_query":       agent(trend_query_node),
        "risk_query":        agent(risk_query_node),
        # Stage 2: Search + URL verification
        "search":            logged(search_node),
        "url_verify":        logged(url_verify_node),
        # Stage 3: Report writing (4 parallel)
        "engineering_report": agent(engineering_report_node),
        "product_report":     agent(product_report_node),
        "trend_report":       agent(trend_report_node),
        "risk_report":        agent(risk_report_node),
        # Depth gate + augmentation
        "report_depth_gate": logged(report_depth_gate_node),
        "report_augment":    agent_log(report_augment_node),
        # Stage 4: Memory + Deep Analysis
        "memory":            logged(memory_node),
        "deep_analysis":     agent(deep_analysis_node),
        # Stage 5: Draft + Refinement
        "draft":             agent(draft_node),
        "self_refine":       agent(self_refine_node),
        # Stage 6: Verification + Chain Check
        "verify":            agent(verify_node),
        "chain_check":       logged(_chain_check_node),
        "coverage_audit":    logged(coverage_audit_node),
        # Stage 7: Review (2 parallel)
        "review_technical":  agent(review_technical_node),
        "review_product":    agent(review_product_node),
        # Stage 8: Finalize + Markdown
        "finalize":          agent_log(finalize_node),
        "markdown":          agent(markdown_node),
    }
    for name, fn in _nodes.items():
        builder.add_node(name, fn)

    # -- Edges: declarative fan-out/fan-in pipeline --
    _PARALLEL_STAGES = [
        # (source, parallel_nodes, sink)
        (START, [
            "engineering_query", "product_query", "trend_query", "risk_query",
        ], "search"),
        ("url_verify", [
            "engineering_report", "product_report", "trend_report", "risk_report",
        ], "report_depth_gate"),
    ]
    for source, nodes, sink in _PARALLEL_STAGES:
        for node in nodes:
            builder.add_edge(source, node)
            builder.add_edge(node, sink)

    # search -> url_verify (sequential)
    builder.add_edge("search", "url_verify")

    # Depth gate conditional routing
    builder.add_conditional_edges(
        "report_depth_gate",
        depth_gate_router,
        {"report_augment": "report_augment", "memory": "memory"},
    )
    builder.add_edge("report_augment", "report_depth_gate")

    # Sequential pipeline: memory -> deep_analysis -> draft -> ... -> END
    _SEQUENTIAL = [
        ("memory", "deep_analysis"),
        ("deep_analysis", "draft"),
        ("draft", "self_refine"),
        ("self_refine", "verify"),
        ("verify", "chain_check"),
    ]
    for src, dst in _SEQUENTIAL:
        builder.add_edge(src, dst)

    # Parallel reviews after chain_check
    builder.add_edge("chain_check", "review_technical")
    builder.add_edge("chain_check", "review_product")
    builder.add_edge("review_technical", "finalize")
    builder.add_edge("review_product", "finalize")

    # Final stages
    builder.add_edge("finalize", "coverage_audit")
    builder.add_edge("coverage_audit", "markdown")
    builder.add_edge("markdown", END)

    checkpointer = InMemorySaver()
    return builder.compile(checkpointer=checkpointer)


def _provider_summary(p: Providers) -> dict[str, str]:
    """Build a human-readable summary of configured providers."""
    def _unwrap(llm):
        bound = getattr(llm, "bound", None)
        return bound if bound is not None else llm

    def _desc(llm) -> str:
        inner = _unwrap(llm)
        model = getattr(inner, "model_name", None) or getattr(inner, "model", "?")
        base = (
            getattr(inner, "openai_api_base", None)
            or getattr(inner, "base_url", None)
            or getattr(inner, "anthropic_api_url", None)
            or "?"
        )
        return f"{model}@{base}"

    return {
        "gpt": _desc(p.gpt),
        "gemini": _desc(p.gemini),
        "claude": _desc(p.claude),
        "claude_thinking": _desc(p.claude_thinking) + " [thinking]",
        "claude_websearch": _desc(p.claude_websearch) + " [web_search]",
        "grok": _desc(p.grok),
    }
