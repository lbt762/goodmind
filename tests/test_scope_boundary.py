"""Regression checks for the routeaudit educational-OJ scope boundary."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.meta_planner import _fallback_meta_plan, _resolve_planning_policy
from src.configurator.schema import apply_config_patch
from src.nodes.search import _scope_query
from src.workspace.prompts import build_workspace_prompt
from src.workspace.runtime import node_input_state
from src.workspace.state import create_initial_workspace


SCOPE_POLICY = {
    "primary_domain": "educational_oj",
    "label": "教育 OJ / 在线编程评测",
    "query_context": "educational online judge student programming assessment",
    "required_context_terms": ["education", "student", "assessment", "OJ", "教育"],
    "excluded_query_terms": ["SWE-bench", "HumanEval", "AgentBench"],
    "enforce_query_scope": True,
}


def test_scope_policy_is_carried_into_workspace_and_prompt() -> None:
    state = create_initial_workspace(
        run_id="scope-boundary-test",
        topic="educational OJ assessment",
        constraints="Keep the analysis in educational OJ.",
        project_config={"scope_policy": SCOPE_POLICY},
    )
    assert state["configuration"]["active"]["scope_policy"]["primary_domain"] == (
        "educational_oj"
    )
    assert node_input_state(state)["scope_policy"]["label"] == "教育 OJ / 在线编程评测"
    prompt = build_workspace_prompt(
        state,
        "query",
        {
            "perspective": "OJ validity",
            "topic": "educational OJ assessment",
            "constraints": "Keep the analysis in educational OJ.",
            "direction": "",
            "guidance": "",
        },
    )
    assert "HARD RESEARCH SCOPE" in prompt
    assert "educational_oj" in prompt


def test_scope_query_rejects_unscoped_generic_benchmark() -> None:
    query, reason = _scope_query("SWE-bench agent evaluation", SCOPE_POLICY)
    assert query == ""
    assert reason == "excluded_without_domain_context"


def test_scope_query_augments_generic_method_query() -> None:
    query, reason = _scope_query("finite population exact test", SCOPE_POLICY)
    assert reason == "domain_context_added"
    assert query.startswith(SCOPE_POLICY["query_context"])


def test_scoped_fallback_planner_uses_oj_perspectives() -> None:
    state = {
        "topic": "educational OJ assessment",
        "constraints": "OJ only",
        "scope_policy": SCOPE_POLICY,
    }
    policy = _resolve_planning_policy(state, None, {"planning_policy": {
        "min_perspectives": 3,
        "max_perspectives": 3,
        "min_review_angles": 2,
        "adaptive": False,
    }})
    plan = _fallback_meta_plan(state, policy, "educational OJ")
    assert len(plan["perspectives"]) == 3
    assert all("OJ" in item["name"] or "Student" in item["name"] for item in plan["perspectives"])
    assert all("OJ" in item["name"] or "Educational" in item["name"] for item in plan["review_angles"])


def test_runtime_patch_cannot_disable_or_bypass_scope() -> None:
    state = create_initial_workspace(
        run_id="scope-patch-test",
        topic="educational OJ assessment",
        constraints="OJ only",
        project_config={"scope_policy": SCOPE_POLICY},
    )
    rejected_policy = apply_config_patch(state, {
        "target": "scope_policy",
        "operation": "set",
        "path": "enforce_query_scope",
        "value": False,
        "reason": "disable guard",
    })
    assert rejected_policy["configuration"]["active"]["scope_policy"]["enforce_query_scope"] is True
    assert rejected_policy["messages"][0]["patch"]["status"] == "rejected_scope"

    rejected_query = apply_config_patch(state, {
        "target": "search",
        "operation": "append",
        "path": "enrichment_queries",
        "value": ["SWE-bench benchmark results"],
        "reason": "broaden search",
    })
    assert rejected_query["configuration"]["active"].get("search", {}) == {}
    assert rejected_query["messages"][0]["patch"]["status"] == "rejected_scope"


if __name__ == "__main__":
    test_scope_policy_is_carried_into_workspace_and_prompt()
    test_scope_query_rejects_unscoped_generic_benchmark()
    test_scope_query_augments_generic_method_query()
    test_scoped_fallback_planner_uses_oj_perspectives()
    test_runtime_patch_cannot_disable_or_bypass_scope()
    print("scope boundary tests passed")
