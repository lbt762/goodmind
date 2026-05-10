"""Python registry for graph stages.

The registry is the extension point for adding ordinary agent stages without
editing graph assembly code. Complex stages can still be registered as custom
nodes in src.graph.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal

from src.agents.analyst import deep_analysis_node
from src.agents.meta_planner import meta_planner_node
from src.agents.planner import draft_node
from src.agents.url_verify import url_verify_node
from src.nodes.search import search_node

StageKind = Literal["flat"]


@dataclass(frozen=True)
class StageSpec:
    graph_name: str
    runner_name: str
    agent: Callable[..., Any]
    kind: StageKind = "flat"
    complete_as: str | None = None


FLAT_STAGE_SPECS: tuple[StageSpec, ...] = (
    StageSpec("plan_research", "meta_planner", meta_planner_node, complete_as="plan_research"),
    StageSpec("search", "search", search_node),
    StageSpec("verify_sources", "url_verify", url_verify_node, complete_as="verify_sources"),
    StageSpec("analyze", "deep_analysis", deep_analysis_node, complete_as="analyze"),
    StageSpec("draft", "draft", draft_node),
)


def flat_stage_specs() -> tuple[StageSpec, ...]:
    return FLAT_STAGE_SPECS
