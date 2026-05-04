"""Smoke tests for the workspace/controller graph primitives.

These checks avoid real providers and network calls. They validate that the
new shared workspace shape can be initialized, merged, and routed.
"""

import asyncio
import hashlib
from types import SimpleNamespace

from src.agents.finalizer import _ground_sections_with_evidence
from src.agents.finalizer import _normalize_section_title
from src.agents.meta_planner import _resolve_planning_policy
from src.agents.planner import _final_document_title_policy
from src.agents.verifier import _extract_claims_from_draft
from src.agents.verifier import _merge_batch_verdicts
from src.agents.verifier import _new_progress
from src.agents.controller import controller_node
from src.agents.controller import _allowed_actions
from src.agents.controller import _forced_decision
from src.configurator.schema import apply_config_patch
from src.context import ContextPacketBuilder
from src.logger import RunLogger
from src.model_selection import append_selection_to_config, consume_pending_selections
from src.nodes.coverage_audit import _audit_final_plan_sections
from src.graph import _apply_workspace_patches
from src.graph import _extract_workspace_patches
from src.workspace_patches import build_final_plan_patch
from src.workspace_patches import build_review_patch
from src.workspace_patches import build_verification_batch_patch
from src.workspace_patches import build_verification_manifest_patch
from src.workspace_patches import build_verification_patch
from src.workspace_runtime import merge_legacy_update
from src.workspace_runtime import compute_quality
from src.workspace_state import create_initial_workspace
from src.workspace_reducer import apply_workspace_patch
from src.workspace_prompts import build_workspace_prompt
from src.workspace_runtime import complete_action


class _RewriteLLM:
    async def ainvoke(self, messages):
        return SimpleNamespace(
            content=(
                "Because the candidate source reports concrete support, this "
                "section now argues from the evidence instead of relying on an "
                "appendix [E001]."
            )
        )


class _MemoryLogger:
    def log_event(self, *args, **kwargs):
        return None


def _draft_fingerprint(text: str) -> str:
    normalized = "\n".join(line.rstrip() for line in str(text or "").splitlines()).strip()
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:16]


def test_workspace_merge() -> None:
    state = create_initial_workspace(run_id="run-test", topic="topic", constraints="constraints")
    update = merge_legacy_update(
        state,
        {
            "perspectives": [{"name": "Perspective A"}],
            "queries": [{"perspective": "Perspective A", "text": "query"}],
            "sources": [
                {"title": "Source", "url": "https://example.com", "snippet": "snippet"}
            ],
            "evidence_table": [
                {
                    "eid": "E001",
                    "title": "Source",
                    "url": "https://example.com",
                    "snippet": "snippet",
                    "url_verified": True,
                }
            ],
            "reports": [
                {
                    "perspective": "Perspective A",
                    "text": "Report cites [E001].",
                    "is_thin": False,
                }
            ],
        },
        node="test",
    )
    state.update(update)
    assert state["quality"]["report_count"] == 1
    assert state["quality"]["total_evidence"] == 1
    assert any(a["type"] == "report" for a in state["artifacts"].values())
    assert state["sections"]
    assert state["evidence_links"]


def test_final_plan_projects_to_sections_and_issues() -> None:
    state = create_initial_workspace(run_id="run-section-test", topic="topic", constraints="constraints")
    update = merge_legacy_update(
        state,
        {
            "evidence_table": [{"eid": "E001"}],
            "final_plan": {
                "sections": [
                    {
                        "title": "Decision A",
                        "content": "Supported body cites evidence [E001].",
                        "key_findings": [],
                    },
                    {
                        "title": "Decision B",
                        "content": "Unsupported body with no citation.",
                        "key_findings": [],
                    },
                ]
            },
        },
        node="test",
    )
    state.update(update)
    final_sections = [
        s for s in state["sections"].values()
        if s["artifact_id"].startswith("000-final-plan")
    ]
    assert len(final_sections) == 2
    supported = [s for s in final_sections if s["title"] == "Decision A"][0]
    unsupported = [s for s in final_sections if s["title"] == "Decision B"][0]
    assert supported["evidence_ids"] == ["E001"]
    assert unsupported["status"] == "needs_revision"
    assert any(i["target_id"] == unsupported["id"] for i in state["issues"].values())


def test_workspace_patch_updates_section_and_rejects_stale_revision() -> None:
    state = create_initial_workspace(run_id="run-patch-test", topic="topic", constraints="constraints")
    state.update(merge_legacy_update(
        state,
        {
            "final_plan": {
                "sections": [
                    {
                        "title": "Decision A",
                        "content": "Original content [E001].",
                        "key_findings": [],
                    }
                ]
            }
        },
        node="test",
    ))
    sid = next(iter(state["sections"]))
    patch = {
        "patch_id": "patch-1",
        "author": "unit-test",
        "base_revisions": {sid: state["sections"][sid]["revision"]},
        "ops": [
            {
                "op": "update_section_content",
                "target_type": "section",
                "target_id": sid,
                "value": "Updated content with stronger reasoning [E001].",
            }
        ],
    }
    update = apply_workspace_patch(state, patch)
    state.update(update)
    assert state["sections"][sid]["content"].startswith("Updated content")
    assert state["sections"][sid]["revision"] == 1

    stale = {
        "patch_id": "patch-2",
        "author": "unit-test",
        "base_revisions": {sid: 0},
        "ops": [
            {
                "op": "update_section_content",
                "target_type": "section",
                "target_id": sid,
                "value": "Stale update should not apply.",
            }
        ],
    }
    update = apply_workspace_patch(state, stale)
    state.update(update)
    assert state["sections"][sid]["content"].startswith("Updated content")
    assert any(i["type"] == "merge_conflict" for i in state["issues"].values())


def test_workspace_patch_updates_artifact() -> None:
    state = create_initial_workspace(run_id="run-artifact-patch-test", topic="topic", constraints="constraints")
    patch = {
        "patch_id": "patch-artifact",
        "author": "unit-test",
        "base_revisions": {},
        "ops": [
            {
                "op": "create_artifact",
                "value": {
                    "id": "artifact-1",
                    "type": "draft",
                    "title": "Draft",
                    "content": "Original",
                    "summary": "Original",
                    "status": "active",
                    "created_by": "unit-test",
                    "iteration": 0,
                    "evidence_ids": [],
                    "metadata": {},
                    "section_ids": [],
                    "revision": 0,
                    "provenance": {},
                },
            },
            {
                "op": "update_artifact",
                "target_type": "artifact",
                "target_id": "artifact-1",
                "value": {"summary": "Updated", "section_ids": ["section-1"]},
            },
        ],
    }
    state.update(apply_workspace_patch(state, patch))
    artifact = state["artifacts"]["artifact-1"]
    assert artifact["summary"] == "Updated"
    assert artifact["section_ids"] == ["section-1"]
    assert artifact["revision"] == 1


def test_final_plan_patch_creates_sections_links_and_issues() -> None:
    state = create_initial_workspace(run_id="run-final-patch-test", topic="topic", constraints="constraints")
    plan = {
        "sections": [
            {
                "title": "Decision A",
                "content": "Body-native citation supports this decision [E001].",
                "key_findings": [],
            },
            {
                "title": "Decision B",
                "content": "Section evidence: [E002]\n\nThis body is uncited.",
                "key_findings": [],
            },
        ]
    }
    patch = build_final_plan_patch(state, plan=plan, iteration=0)
    state.update(apply_workspace_patch(state, patch))
    final_artifact = state["artifacts"]["000-final-plan-final-plan"]
    assert len(final_artifact["section_ids"]) == 2
    supported = [
        s for s in state["sections"].values()
        if s["title"] == "Decision A"
    ][0]
    unsupported = [
        s for s in state["sections"].values()
        if s["title"] == "Decision B"
    ][0]
    assert supported["evidence_ids"] == ["E001"]
    assert unsupported["evidence_ids"] == []
    assert any(
        link["target_id"] == supported["id"] and link["cited_in_body"]
        for link in state["evidence_links"].values()
    )
    assert any(
        issue["type"] == "missing_native_citation"
        and issue["target_id"] == unsupported["id"]
        for issue in state["issues"].values()
    )


def test_review_and_verification_patches_create_first_class_artifacts() -> None:
    state = create_initial_workspace(run_id="run-review-verify-patch-test", topic="topic", constraints="constraints")
    state.update(merge_legacy_update(
        state,
        {
            "draft": "Draft body cites [E001].",
            "evidence_table": [{"eid": "E001"}],
        },
        node="test",
    ))
    review_patch = build_review_patch(
        state,
        angle="Evidence Review",
        text="Missing evidence coverage in one claim.",
        iteration=0,
    )
    verify_patch = build_verification_patch(
        state,
        text="One claim is unsupported by the cited evidence.",
        iteration=0,
    )
    state.update(apply_workspace_patch(state, review_patch))
    state.update(apply_workspace_patch(state, verify_patch))
    assert any(a["type"] == "review" for a in state["artifacts"].values())
    assert any(a["type"] == "verification" for a in state["artifacts"].values())
    assert any(
        s["created_by"].startswith("review:")
        and s["metadata"]["legacy_projection"] is False
        for s in state["sections"].values()
    )
    assert any(
        s["created_by"] == "verify"
        and s["metadata"]["legacy_projection"] is False
        for s in state["sections"].values()
    )
    assert any(i["type"] == "review_evidence_concern" for i in state["issues"].values())
    assert any(i["type"] == "verification_unsupported_claim" for i in state["issues"].values())


def test_verifier_extracts_deterministic_claim_manifest() -> None:
    draft = """# Decision A

Because the benchmark reports lower latency, choose option A [E001].

# Decision B

The deployment requires 3 stages and a rollback gate.
"""
    claims = _extract_claims_from_draft(draft)
    assert [claim["claim_id"] for claim in claims] == ["C001", "C002"]
    assert claims[0]["section"] == "Decision A"
    assert claims[0]["evidence_ids"] == ["E001"]
    assert claims[1]["section"] == "Decision B"


def test_partial_verification_state_does_not_count_as_complete() -> None:
    state = create_initial_workspace(run_id="run-verification-progress-test", topic="topic", constraints="constraints")
    draft = "Claim one [E001]. Claim two [E002]."
    claims = [
        {
            "claim_id": "C001",
            "section": "Draft",
            "text": "Claim one [E001].",
            "evidence_ids": ["E001"],
            "status": "pending",
        },
        {
            "claim_id": "C002",
            "section": "Draft",
            "text": "Claim two [E002].",
            "evidence_ids": ["E002"],
            "status": "pending",
        },
    ]
    progress = _new_progress(
        claims=claims,
        draft_fingerprint=_draft_fingerprint(draft),
        batch_size=1,
        complete=False,
    )
    progress = _merge_batch_verdicts(
        progress,
        [
            {
                "claim_id": "C001",
                "section": "Draft",
                "claim": "Claim one [E001].",
                "verdict": "SUPPORTED",
                "evidence_ids": ["E001"],
                "reason": "Supported.",
            }
        ],
        batch_index=0,
    )
    state.update(merge_legacy_update(
        state,
        {
            "perspectives": [{"name": "Perspective A"}],
            "queries": [{"perspective": "Perspective A", "text": "query"}],
            "evidence_table": [
                {"eid": "E001", "source_tier": "web"},
                {"eid": "E002", "source_tier": "web"},
                {"eid": "E003", "source_tier": "web"},
            ],
            "reports": [
                {
                    "perspective": "Perspective A",
                    "text": "Report body " + ("detail " * 90) + "[E001].",
                    "is_thin": False,
                }
            ],
            "deep_analysis": "analysis",
            "draft": draft,
            "verification_state": progress,
            "verification_report": "",
        },
        node="test",
    ))
    assert state["quality"]["has_verification"] is False
    assert state["quality"]["verification_progress"]["verified_count"] == 1
    assert "incomplete_verification" in state["quality"]["blockers"]
    actions = _allowed_actions(state, state["quality"])
    assert "verify_draft" in actions
    assert "review" not in actions


def test_complete_verification_state_counts_as_verified() -> None:
    state = create_initial_workspace(run_id="run-verification-complete-test", topic="topic", constraints="constraints")
    draft = "Claim one [E001]."
    claims = [
        {
            "claim_id": "C001",
            "section": "Draft",
            "text": "Claim one [E001].",
            "evidence_ids": ["E001"],
            "status": "pending",
        }
    ]
    progress = _new_progress(
        claims=claims,
        draft_fingerprint=_draft_fingerprint(draft),
        batch_size=1,
        complete=False,
    )
    progress = _merge_batch_verdicts(
        progress,
        [
            {
                "claim_id": "C001",
                "section": "Draft",
                "claim": "Claim one [E001].",
                "verdict": "SUPPORTED",
                "evidence_ids": ["E001"],
                "reason": "Supported.",
            }
        ],
        batch_index=0,
    )
    state.update(merge_legacy_update(
        state,
        {
            "evidence_table": [{"eid": "E001", "source_tier": "web"}],
            "draft": draft,
            "verification_state": progress,
            "verification_report": progress["summary"],
        },
        node="test",
    ))
    assert state["quality"]["has_verification"] is True
    assert state["quality"]["verification_complete"] is True
    assert "incomplete_verification" not in state["quality"]["blockers"]


def test_partial_verification_batch_does_not_advance_global_iteration() -> None:
    state = create_initial_workspace(run_id="run-verification-budget-test", topic="topic", constraints="constraints")
    update = complete_action(state, "verify_draft", advance_iteration=False)
    assert update["run"]["iteration"] == 0
    assert update["control"]["budget"]["verification_batches"] == 1
    update = complete_action({**state, **update}, "verify_draft", advance_iteration=True)
    assert update["run"]["iteration"] == 1
    assert update["control"]["budget"]["verification_batches"] == 2


def test_verification_manifest_and_batch_patches_create_claim_issues() -> None:
    state = create_initial_workspace(run_id="run-verification-batch-patch-test", topic="topic", constraints="constraints")
    draft = "Draft body cites [E001]."
    state.update(merge_legacy_update(
        state,
        {
            "draft": draft,
            "evidence_table": [{"eid": "E001"}],
        },
        node="test",
    ))
    claims = _extract_claims_from_draft(draft)
    manifest_patch = build_verification_manifest_patch(
        state,
        claims=claims,
        draft_fingerprint=_draft_fingerprint(draft),
        iteration=0,
        batch_size=1,
    )
    batch_patch = build_verification_batch_patch(
        state,
        verdicts=[
            {
                "claim_id": "C001",
                "section": "Draft",
                "claim": "Draft body cites [E001].",
                "verdict": "UNSUPPORTED",
                "evidence_ids": ["E001"],
                "reason": "Evidence does not support the claim.",
            }
        ],
        batch_index=0,
        iteration=0,
        complete=True,
    )
    state.update(apply_workspace_patch(state, manifest_patch))
    state.update(apply_workspace_patch(state, batch_patch))
    assert any(a["type"] == "verification_manifest" for a in state["artifacts"].values())
    assert any(a["type"] == "verification_batch" for a in state["artifacts"].values())
    assert any(i["type"] == "verification_unsupported_claim" for i in state["issues"].values())
    assert any(w["type"] == "rewrite" for w in state["work_items"])


def test_controller_routes_completed_verification_blockers_to_review_before_draft() -> None:
    state = create_initial_workspace(run_id="run-verification-blocker-route-test", topic="topic", constraints="constraints")
    draft = "Draft body cites [E001]."
    state.update(merge_legacy_update(
        state,
        {
            "perspectives": [{"name": "Perspective A"}],
            "queries": [{"perspective": "Perspective A", "text": "query"}],
            "evidence_table": [
                {"eid": "E001", "source_tier": "web"},
                {"eid": "E002", "source_tier": "web"},
                {"eid": "E003", "source_tier": "web"},
            ],
            "reports": [
                {
                    "perspective": "Perspective A",
                    "text": "Report body " + ("detail " * 90) + "[E001].",
                    "is_thin": False,
                }
            ],
            "deep_analysis": "analysis",
            "draft": draft,
        },
        node="test",
    ))
    claims = _extract_claims_from_draft(draft)
    progress = _new_progress(
        claims=claims,
        draft_fingerprint=_draft_fingerprint(draft),
        batch_size=1,
        complete=False,
    )
    progress = _merge_batch_verdicts(
        progress,
        [
            {
                "claim_id": "C001",
                "section": "Draft",
                "claim": "Draft body cites [E001].",
                "verdict": "UNSUPPORTED",
                "evidence_ids": ["E001"],
                "reason": "Evidence does not support the claim.",
            }
        ],
        batch_index=0,
    )
    state.update(merge_legacy_update(
        state,
        {
            "verification_state": progress,
            "verification_report": progress["summary"],
        },
        node="test",
    ))
    state.update(apply_workspace_patch(
        state,
        build_verification_batch_patch(
            state,
            verdicts=list(progress["verdicts"].values()),
            batch_index=0,
            iteration=0,
            complete=True,
        ),
    ))
    state["quality"] = compute_quality(
        state["legacy"],
        state["quality"],
        issues=state["issues"],
        sections=state["sections"],
        evidence_links=state["evidence_links"],
    )
    actions = _allowed_actions(state, state["quality"])
    assert "draft" in actions
    assert actions[0] == "review"
    assert "review" in actions
    assert "finalize" not in actions


def test_reviewed_verification_blockers_can_finalize_with_caveats() -> None:
    state = create_initial_workspace(run_id="run-reviewed-verification-blockers-test", topic="topic", constraints="constraints")
    draft = "Draft body cites [E001]."
    state.update(merge_legacy_update(
        state,
        {
            "perspectives": [{"name": "Perspective A"}],
            "review_angles": [{"name": "Evidence Review"}, {"name": "Decision Review"}],
            "queries": [{"perspective": "Perspective A", "text": "query"}],
            "evidence_table": [
                {"eid": "E001", "url": "https://example.com/1", "source_tier": "web"},
                {"eid": "E002", "url": "https://example.com/2", "source_tier": "web"},
                {"eid": "E003", "url": "https://example.com/3", "source_tier": "web"},
            ],
            "reports": [
                {
                    "perspective": "Perspective A",
                    "text": "Report body " + ("detail " * 90) + "[E001].",
                    "is_thin": False,
                }
            ],
            "deep_analysis": "analysis",
            "draft": draft,
        },
        node="test",
    ))
    claims = _extract_claims_from_draft(draft)
    progress = _new_progress(
        claims=claims,
        draft_fingerprint=_draft_fingerprint(draft),
        batch_size=1,
        complete=False,
    )
    progress = _merge_batch_verdicts(
        progress,
        [
            {
                "claim_id": "C001",
                "section": "Draft",
                "claim": draft,
                "verdict": "UNSUPPORTED",
                "evidence_ids": ["E001"],
                "reason": "Evidence does not support the claim.",
            }
        ],
        batch_index=0,
    )
    state.update(merge_legacy_update(
        state,
        {
            "verification_state": progress,
            "verification_report": progress["summary"],
            "reviews": [{"text": "review one"}, {"text": "review two"}],
        },
        node="test",
    ))
    state.update(apply_workspace_patch(
        state,
        build_verification_batch_patch(
            state,
            verdicts=list(progress["verdicts"].values()),
            batch_index=0,
            iteration=0,
            complete=True,
        ),
    ))
    state["quality"] = compute_quality(
        state["legacy"],
        state["quality"],
        issues=state["issues"],
        sections=state["sections"],
        evidence_links=state["evidence_links"],
    )
    assert state["quality"]["open_blocker_count"] == 0
    actions = _allowed_actions(state, state["quality"])
    assert "finalize" in actions
    assert "draft" not in actions


def test_stale_verification_routes_back_to_verify() -> None:
    state = create_initial_workspace(run_id="run-stale-verification-test", topic="topic", constraints="constraints")
    original = "Original claim [E001]."
    revised = "Revised claim [E001]."
    progress = _new_progress(
        claims=_extract_claims_from_draft(original),
        draft_fingerprint=_draft_fingerprint(original),
        batch_size=1,
        complete=True,
        summary="verified original",
    )
    state.update(merge_legacy_update(
        state,
        {
            "perspectives": [{"name": "Perspective A"}],
            "queries": [{"perspective": "Perspective A", "text": "query"}],
            "evidence_table": [
                {"eid": "E001", "url": "https://example.com/1", "source_tier": "web"},
                {"eid": "E002", "url": "https://example.com/2", "source_tier": "web"},
                {"eid": "E003", "url": "https://example.com/3", "source_tier": "web"},
            ],
            "reports": [
                {
                    "perspective": "Perspective A",
                    "text": "Report body " + ("detail " * 90) + "[E001].",
                    "is_thin": False,
                }
            ],
            "deep_analysis": "analysis",
            "draft": revised,
            "verification_state": progress,
            "verification_report": "verified original",
        },
        node="test",
    ))
    assert state["quality"]["verification_stale"] is True
    assert "stale_verification" in state["quality"]["blockers"]
    actions = _allowed_actions(state, state["quality"])
    assert actions[0] == "verify_draft"


def test_graph_patch_helper_strips_internal_field_and_returns_deltas() -> None:
    state = create_initial_workspace(run_id="run-graph-patch-helper-test", topic="topic", constraints="constraints")
    legacy_update = merge_legacy_update(
        state,
        {"draft": "Draft body cites [E001]."},
        node="test",
    )
    payload = {
        "draft": "Draft body cites [E001].",
        "_workspace_patches": [
            build_review_patch(
                {**state, **legacy_update},
                angle="Evidence Review",
                text="Evidence citation gap.",
                iteration=0,
            )
        ],
    }
    patches = _extract_workspace_patches(payload)
    assert "_workspace_patches" not in payload
    legacy_update = merge_legacy_update({**state, **legacy_update}, payload, node="test")
    assert "_workspace_patches" not in legacy_update["legacy"]
    patch_update = _apply_workspace_patches({**state, **legacy_update}, patches)
    assert len(patch_update["patch_history"]) == 1
    assert len(patch_update["work_items"]) == 1
    assert any(a["type"] == "review" for a in patch_update["artifacts"].values())


def test_context_packet_includes_sections_issues_and_links() -> None:
    state = create_initial_workspace(run_id="run-context-test", topic="topic", constraints="constraints")
    state.update(merge_legacy_update(
        state,
        {
            "evidence_table": [{"eid": "E001"}],
            "final_plan": {
                "sections": [
                    {
                        "title": "Decision A",
                        "content": "Supported content [E001].",
                        "key_findings": [],
                    },
                    {
                        "title": "Decision B",
                        "content": "Needs evidence.",
                        "key_findings": [],
                    },
                ]
            },
        },
        node="test",
    ))
    packet = ContextPacketBuilder(state).build("unit-test")
    assert packet["sections"]
    assert packet["open_issues"]
    assert packet["evidence_links"]


async def _controller_once() -> str:
    state = create_initial_workspace(run_id="run-controller-test", topic="topic", constraints="constraints")
    update = await controller_node(
        state,
        {"configurable": {"logger": RunLogger(run_id="run-controller-test")}},
    )
    return update["control"]["next_action"]


def test_controller_initial_action() -> None:
    action = asyncio.run(_controller_once())
    assert action == "plan_research"


def test_runtime_configuration_patch() -> None:
    state = create_initial_workspace(
        run_id="run-config-test",
        topic="topic",
        constraints="constraints",
        project_config={
            "query_guidance": "initial guidance",
            "success_criteria": {"min_sources": 5, "coverage_threshold": 80},
            "convergence_policy": {"max_iterations": 9, "max_search_rounds": 2},
            "planning_policy": {"min_perspectives": 2, "max_perspectives": 8},
            "prompt_overrides": {"draft": "be specific"},
            "model_policy": {
                "stage_requirements": {"draft": {"reasoning": 0.7, "long_context": 0.3}},
                "score_adjustments": {"gpt": {"draft": -5}},
            },
        },
    )
    assert state["configuration"]["active"]["query_guidance"] == "initial guidance"
    assert state["control"]["max_iterations"] == 9
    assert state["control"]["budget"]["max_search_rounds"] == 2
    assert state["configuration"]["active"]["planning_policy"]["min_perspectives"] == 2
    assert state["configuration"]["active"]["planning_policy"]["max_perspectives"] == 8

    update = apply_config_patch(state, {
        "reason": "Need broader search",
        "target": "search",
        "operation": "append",
        "path": "enrichment_queries",
        "value": ["topic benchmark"],
        "expected_effect": "More evidence",
    })
    state.update({k: v for k, v in update.items() if k != "messages"})
    assert state["configuration"]["active"]["search"]["enrichment_queries"] == ["topic benchmark"]
    assert len(state["configuration"]["patch_history"]) == 1


def test_project_max_iterations_has_minimum_run_budget() -> None:
    state = create_initial_workspace(
        run_id="run-min-budget-test",
        topic="topic",
        constraints="constraints",
        project_config={"convergence_policy": {"max_iterations": 3}},
    )
    assert state["control"]["max_iterations"] == 9


def test_planning_policy_is_runtime_configurable() -> None:
    state = create_initial_workspace(
        run_id="run-planning-policy-test",
        topic="small topic",
        constraints="short constraints",
        project_config={
            "planning_policy": {
                "min_perspectives": 2,
                "max_perspectives": 4,
                "min_review_angles": 1,
                "adaptive": False,
            }
        },
    )
    policy = _resolve_planning_policy(
        state["legacy"],
        state,
        {"planning_policy": {"min_perspectives": 3, "max_perspectives": 6}},
    )
    assert policy["min_perspectives"] == 2
    assert policy["max_perspectives"] == 4
    assert policy["min_review_angles"] == 1
    assert policy["adaptive"] is False


def test_planning_policy_adapts_to_complex_topics() -> None:
    state = {
        "topic": "决策 1 模型。决策 2 图。决策 3 KG。决策 4 运维。",
        "constraints": "- a\n" * 30,
        "direction_context": "",
    }
    policy = _resolve_planning_policy(state, None, {})
    assert policy["min_perspectives"] >= 7
    assert policy["max_perspectives"] >= 7


def test_controller_allows_configuration_revision_for_low_evidence() -> None:
    state = create_initial_workspace(run_id="run-action-test", topic="topic", constraints="constraints")
    state.update(merge_legacy_update(
        state,
        {
            "perspectives": [{"name": "Perspective A"}],
            "queries": [{"perspective": "Perspective A", "text": "query"}],
        },
        node="test",
    ))
    actions = _allowed_actions(state, state["quality"])
    assert actions[0] == "revise_configuration"


def test_final_plan_section_quality_blocks_uncited_sections() -> None:
    plan = {
        "sections": [
            {
                "title": "Decision A",
                "content": "Evidence-backed section " + ("detail " * 90) + "[E001].",
                "key_findings": [],
            },
            {
                "title": "Decision B",
                "content": "Unsupported section " + ("detail " * 90),
                "key_findings": [],
            },
        ]
    }
    section_quality = _audit_final_plan_sections(plan)
    assert section_quality["uncited_section_count"] == 1
    assert section_quality["auto_only_section_count"] == 0

    quality = compute_quality(
        {
            "evidence_table": [{"eid": "E001"}],
            "final_plan": plan,
            "coverage_audit": {
                "utilization_pct": 100.0,
                "final_plan_section_quality": section_quality,
            },
        }
    )
    assert "uncited_final_plan_sections" in quality["blockers"]


def test_final_plan_auto_only_citations_remain_blockers() -> None:
    plan = {
        "sections": [
            {
                "title": "Decision A",
                "content": (
                    "Substantive but uncited body " + ("detail " * 90)
                    + "\n\nSection evidence: [E001] Source title"
                ),
                "key_findings": [],
            },
        ]
    }
    section_quality = _audit_final_plan_sections(plan)
    assert section_quality["uncited_section_count"] == 0
    assert section_quality["auto_only_section_count"] == 1
    assert section_quality["native_cited_section_count"] == 0

    quality = compute_quality(
        {
            "evidence_table": [{"eid": "E001"}],
            "final_plan": plan,
            "coverage_audit": {
                "utilization_pct": 100.0,
                "final_plan_section_quality": section_quality,
            },
        }
    )
    assert "auto_only_final_plan_citations" in quality["blockers"]


def test_key_findings_do_not_count_as_native_content_citations() -> None:
    plan = {
        "sections": [
            {
                "title": "Decision A",
                "content": "Substantive section body " + ("detail " * 90),
                "key_findings": [
                    {
                        "finding": "Finding with citation [E001]",
                        "evidence_ids": "[E001]",
                        "significance": "summary",
                    }
                ],
            },
        ]
    }
    section_quality = _audit_final_plan_sections(plan)
    metric = section_quality["sections"][0]
    assert metric["native_content_citation_count"] == 0
    assert metric["summary_citation_count"] == 1
    assert section_quality["uncited_section_count"] == 0
    assert section_quality["auto_only_section_count"] == 1


def test_native_content_citation_passes_section_audit() -> None:
    plan = {
        "sections": [
            {
                "title": "Decision A",
                "content": (
                    "Because the source reports a concrete result, the section "
                    "can adopt the recommendation [E001]. " + ("detail " * 90)
                ),
                "key_findings": [],
            },
        ]
    }
    section_quality = _audit_final_plan_sections(plan)
    metric = section_quality["sections"][0]
    assert metric["native_content_citation_count"] == 1
    assert section_quality["uncited_section_count"] == 0
    assert section_quality["auto_only_section_count"] == 0


def test_section_evidence_line_is_not_native_content() -> None:
    plan = {
        "sections": [
            {
                "title": "Decision A",
                "content": (
                    "Substantive but uncited body "
                    + ("detail " * 90)
                    + "\n\nSection evidence: [E001] Source title"
                ),
                "key_findings": [],
            },
        ]
    }
    section_quality = _audit_final_plan_sections(plan)
    metric = section_quality["sections"][0]
    assert metric["native_content_citation_count"] == 0
    assert metric["summary_citation_count"] == 1
    assert section_quality["auto_only_section_count"] == 1


def test_finalizer_section_rewrite_does_not_emit_section_evidence() -> None:
    sections = [
        {
            "title": "Decision A",
            "content": "Substantive section without citations. " + ("detail " * 90),
        }
    ]
    state = {
        "evidence_table": [
            {
                "eid": "E001",
                "title": "Decision A source",
                "url": "https://example.com/1",
                "snippet": "Concrete support for Decision A.",
            }
        ],
        "deep_analysis": "Decision A depends on the concrete support [E001].",
        "reports": [],
        "reviews": [],
    }
    grounded = asyncio.run(_ground_sections_with_evidence(
        sections,
        state,
        _RewriteLLM(),
        _MemoryLogger(),
    ))
    assert "[E001]" in grounded[0]["content"]
    assert "Section evidence:" not in grounded[0]["content"]


def test_controller_keeps_final_plan_blockers_in_loop() -> None:
    state = create_initial_workspace(run_id="run-final-plan-test", topic="topic", constraints="constraints")
    state.update(merge_legacy_update(
        state,
        {
            "perspectives": [{"name": "Perspective A"}],
            "review_angles": [{"name": "Review A"}],
            "queries": [{"perspective": "Perspective A", "text": "query"}],
            "evidence_table": [
                {"eid": "E001", "url": "https://example.com/1", "source_tier": "web"},
                {"eid": "E002", "url": "https://example.com/2", "source_tier": "web"},
                {"eid": "E003", "url": "https://example.com/3", "source_tier": "web"},
            ],
            "reports": [
                {
                    "perspective": "Perspective A",
                    "text": "Report body " + ("detail " * 90) + "[E001].",
                    "is_thin": False,
                }
            ],
            "deep_analysis": "analysis",
            "draft": "draft [E001]",
            "verification_report": "verified",
            "reviews": [{"text": "review one"}, {"text": "review two"}],
            "final_plan": {
                "sections": [
                    {
                        "title": "Decision A",
                        "content": "No section citation " + ("detail " * 90),
                        "key_findings": [],
                    }
                ]
            },
            "coverage_audit": {
                "utilization_pct": 100.0,
                "final_plan_section_quality": {
                    "section_count": 1,
                    "uncited_section_count": 1,
                    "short_section_count": 0,
                },
            },
        },
        node="test",
    ))
    actions = _allowed_actions(state, state["quality"])
    assert "stop" not in actions
    assert "draft" in actions
    assert "finalize" in actions


def test_max_iterations_do_not_stop_with_blockers() -> None:
    state = create_initial_workspace(
        run_id="run-max-iteration-test",
        topic="topic",
        constraints="constraints",
        max_iterations=1,
    )
    state["run"]["iteration"] = 1
    quality = {
        "has_final_plan": True,
        "blockers": ["uncited_final_plan_sections"],
    }
    decision = _forced_decision(state, quality)
    assert decision is not None
    assert decision["action"] == "fail"


def test_max_iterations_honor_verification_batch_budget() -> None:
    state = create_initial_workspace(
        run_id="run-max-iteration-verification-budget-test",
        topic="topic",
        constraints="constraints",
        max_iterations=1,
    )
    state["run"]["iteration"] = 1
    state["control"]["budget"]["verification_batches"] = 2
    state["control"]["budget"]["max_verification_batches"] = 2
    quality = {
        "verification_progress": {"complete": False, "claims": [{"claim_id": "C001"}]},
        "verification_complete": False,
        "verification_stale": False,
    }
    decision = _forced_decision(state, quality)
    assert decision is not None
    assert decision["action"] == "fail"
    assert decision["stop_reason"] == "verification_budget_exhausted"


def test_max_iterations_allow_terminal_finalize_after_revision() -> None:
    state = create_initial_workspace(
        run_id="run-terminal-finalize-test",
        topic="topic",
        constraints="constraints",
        max_iterations=1,
    )
    state["run"]["iteration"] = 1
    state["control"]["last_action"] = "draft"
    state.update(merge_legacy_update(
        state,
        {
            "perspectives": [{"name": "Perspective A"}],
            "queries": [{"perspective": "Perspective A", "text": "query"}],
            "evidence_table": [
                {"eid": "E001", "url": "https://example.com/1", "source_tier": "web"},
                {"eid": "E002", "url": "https://example.com/2", "source_tier": "web"},
                {"eid": "E003", "url": "https://example.com/3", "source_tier": "web"},
            ],
            "reports": [
                {
                    "perspective": "Perspective A",
                    "text": "Report body " + ("detail " * 90) + "[E001].",
                    "is_thin": False,
                }
            ],
            "deep_analysis": "analysis",
            "draft": "draft [E001]",
            "verification_report": "verified",
            "reviews": [{"text": "review one"}, {"text": "review two"}],
        },
        node="test",
    ))
    decision = _forced_decision(state, state["quality"])
    assert decision is not None
    assert decision["action"] == "finalize"


def test_workspace_prompt_override() -> None:
    state = create_initial_workspace(
        run_id="run-prompt-test",
        topic="topic",
        constraints="constraints",
        project_config={
            "query_guidance": "find benchmark sources",
            "prompt_overrides": {"draft": "cite every unused source"},
        },
    )
    prompt = build_workspace_prompt(state, "draft", {
        "topic": "topic",
        "constraints": "constraints",
        "direction": "",
        "memory_hits_json": "[]",
        "deep_analysis": "",
        "all_reports": "",
        "evidence_table": "",
        "safety_requirement": "",
        "routing_hints": "",
    })
    assert "cite every unused source" in prompt
    assert "find benchmark sources" in prompt


def test_final_document_title_policy_is_explicit() -> None:
    policy = _final_document_title_policy()
    assert "top-level Markdown headings" in policy
    assert "final_plan.sections[].title" in policy
    assert "Avoid generic titles" in policy


def test_finalizer_cleans_reader_facing_titles() -> None:
    assert _normalize_section_title("Section 4: 最终总表", 3) == "综合决策矩阵"
    assert _normalize_section_title("90 天实施方案", 4) == "90 天实施路线图"
    assert _normalize_section_title("A", 0) == "决策一：模型复杂度升级路径"


def test_pending_model_selection_history() -> None:
    state = create_initial_workspace(run_id="run-selection-test", topic="topic", constraints="constraints")
    config = {"configurable": {}}
    append_selection_to_config(config, {
        "stage": "draft",
        "provider": "gpt",
        "requirements": {"reasoning": 1.0},
        "scores": {},
        "final_score": 90,
        "llm": object(),
    })
    update = consume_pending_selections(state, config)
    state.update(update)
    history = state["configuration"]["active"]["model_policy"]["selection_history"]
    assert history[0]["stage"] == "draft"
    assert history[0]["provider"] == "gpt"


if __name__ == "__main__":
    test_workspace_merge()
    test_final_plan_projects_to_sections_and_issues()
    test_workspace_patch_updates_section_and_rejects_stale_revision()
    test_workspace_patch_updates_artifact()
    test_final_plan_patch_creates_sections_links_and_issues()
    test_review_and_verification_patches_create_first_class_artifacts()
    test_verifier_extracts_deterministic_claim_manifest()
    test_partial_verification_state_does_not_count_as_complete()
    test_complete_verification_state_counts_as_verified()
    test_partial_verification_batch_does_not_advance_global_iteration()
    test_verification_manifest_and_batch_patches_create_claim_issues()
    test_controller_routes_completed_verification_blockers_to_review_before_draft()
    test_reviewed_verification_blockers_can_finalize_with_caveats()
    test_stale_verification_routes_back_to_verify()
    test_graph_patch_helper_strips_internal_field_and_returns_deltas()
    test_context_packet_includes_sections_issues_and_links()
    test_controller_initial_action()
    test_runtime_configuration_patch()
    test_project_max_iterations_has_minimum_run_budget()
    test_planning_policy_is_runtime_configurable()
    test_planning_policy_adapts_to_complex_topics()
    test_controller_allows_configuration_revision_for_low_evidence()
    test_final_plan_section_quality_blocks_uncited_sections()
    test_final_plan_auto_only_citations_remain_blockers()
    test_key_findings_do_not_count_as_native_content_citations()
    test_native_content_citation_passes_section_audit()
    test_section_evidence_line_is_not_native_content()
    test_finalizer_section_rewrite_does_not_emit_section_evidence()
    test_controller_keeps_final_plan_blockers_in_loop()
    test_max_iterations_do_not_stop_with_blockers()
    test_max_iterations_allow_terminal_finalize_after_revision()
    test_workspace_prompt_override()
    test_final_document_title_policy_is_explicit()
    test_finalizer_cleans_reader_facing_titles()
    test_pending_model_selection_history()
    print("workspace graph smoke tests passed")
