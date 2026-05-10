"""Smoke tests for the workspace/controller graph primitives.

These checks avoid real providers and network calls. They validate that the
new shared workspace shape can be initialized, merged, and routed.
"""

import asyncio
import hashlib
import json
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.graph as graph_module
from src.agents.finalizer import _ground_sections_with_evidence
from src.agents.finalizer import _normalize_section_title
from src.agents.finalizer import _post_process
from src.agents.meta_planner import _resolve_planning_policy
from src.agents.planner import _final_document_title_policy
from src.agents.verifier import _extract_claims_from_draft
from src.agents.verifier import _merge_batch_verdicts
from src.agents.verifier import _new_progress
from src.agents.controller import controller_node
from src.agents.controller import _allowed_actions
from src.agents.controller import _forced_decision
from src.agents.controller import _fallback_decision
from src.attribution import build_attribution_audit
from src.configurator.schema import apply_config_patch
from src.context import ContextPacketBuilder
from src.logger import RunLogger
from src.model_selection import append_selection_to_config, consume_pending_selections
from src.nodes.coverage_audit import _audit_final_plan_sections
from src.graph import _apply_workspace_patches
from src.graph import _commit_update
from src.graph import _extract_workspace_patches
from src.graph import _sync_runtime_update
from src.search.rerank import merge_search_results
from src.workspace.patches import build_final_plan_patch
from src.workspace.patches import build_review_patch
from src.workspace.patches import build_verification_batch_patch
from src.workspace.patches import build_verification_manifest_patch
from src.workspace.patches import build_verification_patch
from src.workspace.runtime import project_node_update
from src.workspace.runtime import build_workspace_patches_from_update
from src.workspace.runtime import compute_quality
from src.workspace.runtime import node_input_state
from src.workspace.state import create_initial_workspace
from src.workspace.reducer import apply_workspace_patch
from src.workspace.prompts import build_workspace_prompt
from src.workspace.runtime import complete_action
from src.adapters.file.workspace_store import SQLiteWorkspaceStore
from src.cot import ainvoke_with_private_cot
from src.cot import scrub_private_cot
from src.workspace.blackboard import begin_workspace_session
from src.workspace.blackboard import read_blackboard
from src.workspace.blackboard import session_budget_for_stage
from src.workspace.blackboard import submit_session_patch
from src.adapters.base import normalize_upsert_items
from src.evidence_highlight import build_evidence_highlights
from src.evidence_highlight import contains_highlight_tags
from src.evidence_highlight import scrub_highlight_tags
from src.models import Challenge
from src.models import Recommendation
from src.models import ReportSection
from src.models import ResearchPlan


class _MemoryWorkspaceStore:
    def __init__(self, state):
        self.state = state
        self.patches = []

    async def init_run(self, run_id, user_id, workspace):
        self.state = workspace

    async def update_snapshot(self, run_id, workspace, status=None):
        self.state = workspace

    async def get_snapshot(self, run_id):
        return self.state

    async def apply_patch(self, run_id, patch, expected_version=None):
        self.patches.append(patch)
        update = apply_workspace_patch(self.state, patch)
        previous_history = list(self.state.get("patch_history", []) or [])
        self.state = {**self.state, **update}
        if "patch_history" in update:
            self.state["patch_history"] = [
                *previous_history,
                *(update.get("patch_history", []) or []),
            ]
        return update["patch_history"][0]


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
    def __init__(self) -> None:
        self.evidence_highlights = []

    def log_event(self, *args, **kwargs):
        return None

    def save_evidence_highlights(self, record):
        self.evidence_highlights.append(record)


class _PrivateCotLLM:
    def __init__(self) -> None:
        self.calls = 0

    async def ainvoke(self, messages, **kwargs):
        self.calls += 1
        if self.calls == 1:
            return SimpleNamespace(content=json.dumps({
                "private_cot": "secret private scratchpad",
                "shared_decision_brief": {
                    "goal": "produce safe public output",
                    "intended_blackboard_changes": ["create public artifact"],
                    "evidence_ids": ["E001"],
                    "risks_checked": ["no private CoT in workspace"],
                    "output_constraints": ["public only"],
                },
            }))
        return SimpleNamespace(content="public answer [E001]")


def _draft_fingerprint(text: str) -> str:
    normalized = "\n".join(line.rstrip() for line in str(text or "").splitlines()).strip()
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:16]


def test_memory_upsert_items_deduplicate_batch_ids() -> None:
    items = normalize_upsert_items([
        {"id": "evidence-a", "text": "first", "metadata": {"rank": 1}},
        {"id": "evidence-b", "text": "second", "metadata": {"rank": 2}},
        {"id": "evidence-a", "text": "updated", "metadata": {"rank": 3}},
        {"id": "", "text": "missing id"},
        {"id": "blank-text", "text": "   "},
    ])

    assert [item["id"] for item in items] == ["evidence-a", "evidence-b"]
    assert items[0]["text"] == "updated"
    assert items[0]["metadata"]["rank"] == 3


def test_workspace_merge() -> None:
    state = create_initial_workspace(run_id="run-test", topic="topic", constraints="constraints")
    update = project_node_update(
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


def test_replace_evidence_set_drops_stale_items_and_preserves_diagnostics() -> None:
    state = create_initial_workspace(
        run_id="run-replace-evidence-test",
        topic="topic",
        constraints="constraints",
    )
    seed_patch = {
        "patch_id": "patch-seed-evidence",
        "author": "search",
        "base_revisions": {},
        "ops": [
            {
                "op": "upsert_evidence_source",
                "value": {
                    "title": "Keep",
                    "url": "https://example.com/keep",
                    "snippet": "keep",
                },
            },
            {
                "op": "upsert_evidence_source",
                "value": {
                    "title": "Drop",
                    "url": "https://example.com/drop",
                    "snippet": "drop",
                },
            },
            {
                "op": "upsert_evidence_item",
                "value": {
                    "eid": "E001",
                    "title": "Keep",
                    "url": "https://example.com/keep",
                    "snippet": "keep",
                },
            },
            {
                "op": "upsert_evidence_item",
                "value": {
                    "eid": "E002",
                    "title": "Drop",
                    "url": "https://example.com/drop",
                    "snippet": "drop",
                },
            },
            {
                "op": "append_evidence_diagnostic",
                "value": {"query": "topic", "returned_count": 2},
            },
        ],
    }
    state.update(apply_workspace_patch(state, seed_patch))

    replace_patch = {
        "patch_id": "patch-verified-evidence",
        "author": "url_verify",
        "base_revisions": {},
        "ops": [
            {
                "op": "replace_evidence_set",
                "value": {
                    "sources": [
                        {
                            "title": "Keep verified",
                            "url": "https://example.com/keep",
                            "snippet": "keep verified",
                        }
                    ],
                    "table": [
                        {
                            "eid": "E001",
                            "title": "Keep verified",
                            "url": "https://example.com/keep",
                            "snippet": "keep verified",
                            "url_verified": True,
                        }
                    ],
                },
            }
        ],
    }
    state.update(apply_workspace_patch(state, replace_patch))

    assert [item["eid"] for item in state["evidence"]["table"]] == ["E001"]
    assert [source["url"] for source in state["evidence"]["sources"]] == [
        "https://example.com/keep"
    ]
    assert state["evidence"]["diagnostics"] == [{"query": "topic", "returned_count": 2}]


def test_url_verify_patch_replaces_evidence_pool() -> None:
    state = create_initial_workspace(
        run_id="run-url-verify-replace-test",
        topic="topic",
        constraints="constraints",
    )
    search_patches = build_workspace_patches_from_update(
        state,
        {
            "sources": [
                {"title": "Keep", "url": "https://example.com/keep", "snippet": "keep"},
                {"title": "Drop", "url": "https://example.com/drop", "snippet": "drop"},
            ],
            "evidence_table": [
                {"eid": "E001", "title": "Keep", "url": "https://example.com/keep"},
                {"eid": "E002", "title": "Drop", "url": "https://example.com/drop"},
            ],
        },
        node="search",
    )
    for patch in search_patches:
        state.update(apply_workspace_patch(state, patch))

    verify_patches = build_workspace_patches_from_update(
        state,
        {
            "sources": [
                {
                    "eid": "E001",
                    "title": "Keep verified",
                    "url": "https://example.com/keep",
                    "url_verified": True,
                }
            ],
            "evidence_table": [
                {
                    "eid": "E001",
                    "title": "Keep verified",
                    "url": "https://example.com/keep",
                    "url_verified": True,
                }
            ],
        },
        node="url_verify",
    )
    assert verify_patches[0]["ops"][0]["op"] == "replace_evidence_set"

    for patch in verify_patches:
        state.update(apply_workspace_patch(state, patch))

    flat = node_input_state(state)
    assert [item["eid"] for item in flat["evidence_table"]] == ["E001"]
    assert [source["url"] for source in flat["sources"]] == ["https://example.com/keep"]
    assert compute_quality(state)["total_evidence"] == 1


def test_flat_projection_uses_latest_report_per_perspective() -> None:
    state = create_initial_workspace(run_id="run-latest-report-test", topic="topic", constraints="constraints")
    state.update(project_node_update(
        state,
        {
            "perspectives": [{"name": "Perspective A"}],
            "reports": [{
                "perspective": "Perspective A",
                "text": "Thin report.",
                "is_thin": True,
            }],
        },
        node="test",
    ))
    state["run"]["iteration"] = 1
    state.update(project_node_update(
        state,
        {
            "reports": [{
                "perspective": "Perspective A",
                "text": "Replacement report cites enough evidence [E001] [E002] [E003].",
                "is_thin": False,
            }],
        },
        node="test",
    ))
    flat = node_input_state(state)
    assert len(flat["reports"]) == 1
    assert flat["reports"][0]["is_thin"] is False
    quality = compute_quality(
        state,
        state["quality"],
        issues=state["issues"],
        sections=state["sections"],
        evidence_links=state["evidence_links"],
    )
    assert quality["thin_reports"] == []


def test_context_packet_includes_bounded_insights_and_filters_reports() -> None:
    state = create_initial_workspace(run_id="run-context-insight-test", topic="topic", constraints="constraints")
    state.update(project_node_update(
        state,
        {
            "reports": [{
                "perspective": "Perspective A",
                "text": "Report body with detail [E001].",
                "is_thin": False,
                "perspective_insight": {
                    "perspective": "Perspective A",
                    "focus": "Focus A",
                    "key_findings": ["Finding A creates a dependency with another view."],
                    "questions_for_other_perspectives": [],
                    "evidence_ids": ["E001"],
                    "confidence": "medium",
                },
            }],
            "insight_ledger": [{
                "id": "XI001",
                "type": "cross_perspective",
                "summary": "High-confidence interaction insight.",
                "evidence_ids": ["E001"],
                "confidence": "high",
                "relevant_stages": ["draft", "review", "finalize"],
            }],
            "interaction_brief": [{
                "id": "IB001",
                "type": "dependency",
                "between": ["Perspective A", "Perspective B"],
                "description": "A constrains B.",
                "related_insight_ids": ["XI001"],
                "draft_instruction": "Make this dependency explicit.",
            }],
        },
        node="test",
    ))
    packet = ContextPacketBuilder(state).build("draft")
    assert packet["workspace_version"] == state["version"]
    assert packet["insight_ledger"][0]["id"] == "XI001"
    assert packet["interaction_brief"][0]["id"] == "IB001"
    assert all(item["type"] != "report" for item in packet["artifacts"])


def test_content_index_is_derived_for_sections_and_context_packets() -> None:
    state = create_initial_workspace(
        run_id="run-content-index-test",
        topic="topic",
        constraints="constraints",
    )
    state.update(project_node_update(
        state,
        {
            "draft": (
                "First claim should use the cited source because it reports the key result [E001].\n\n"
                "Second paragraph describes a rollout risk that must be reviewed."
            )
        },
        node="draft",
    ))
    section = next(iter(state["sections"].values()))
    index = section["metadata"]["content_index"]
    assert index["block_count"] == 2
    assert index["claims"]
    assert index["blocks"][0]["evidence_ids"] == ["E001"]
    packet = ContextPacketBuilder(state).build("review")
    indexed_sections = [
        item for item in packet["sections"]
        if item.get("content_index", {}).get("block_count")
    ]
    assert indexed_sections
    assert indexed_sections[0]["content_index"]["claims"]


def test_evidence_highlighter_selects_cited_issue_and_recent_blocks() -> None:
    state = create_initial_workspace(
        run_id="run-highlight-select-test",
        topic="topic",
        constraints="constraints",
    )
    state.update(project_node_update(
        state,
        {
            "evidence_table": [{"eid": "E001", "title": "Source"}],
            "draft": (
                "The cited rollout claim should be retained because source data "
                "reports the concrete result [E001].\n\n"
                "A second uncited paragraph describes a risk that reviewers must check."
            ),
        },
        node="draft",
    ))
    section_id = next(iter(state["sections"]))
    state["issues"]["issue-highlight"] = {
        "id": "issue-highlight",
        "type": "review_evidence_concern",
        "severity": "warning",
        "target_type": "section",
        "target_id": section_id,
        "status": "open",
        "rationale": "Review the cited rollout claim.",
        "created_by": "unit",
    }
    highlights = build_evidence_highlights(state, "review", max_blocks=4)
    assert highlights["selected_blocks"]
    reasons = {
        reason
        for block in highlights["selected_blocks"]
        for reason in block.get("reasons", [])
    }
    assert "cited_evidence" in reasons
    assert "open_issue_target" in reasons
    assert "<start_important" in highlights["text"]
    assert "E001" in highlights["text"]


def test_context_packet_logs_transient_evidence_highlights() -> None:
    from src.context import set_current_run_logger

    logger = _MemoryLogger()
    set_current_run_logger(logger)
    state = create_initial_workspace(
        run_id="run-highlight-log-test",
        topic="topic",
        constraints="constraints",
    )
    state.update(project_node_update(
        state,
        {
            "draft": (
                "This cited claim should guide review because evidence supports it [E001]."
            )
        },
        node="draft",
    ))
    packet = ContextPacketBuilder(state).build("review")
    assert packet["evidence_highlights"]["selected_blocks"]
    assert logger.evidence_highlights
    assert logger.evidence_highlights[-1]["stage"] == "review"
    assert logger.evidence_highlights[-1]["selected_blocks"][0]["block_id"]
    set_current_run_logger(None)


def test_workspace_writes_strip_evidence_highlight_tags() -> None:
    state = create_initial_workspace(
        run_id="run-highlight-strip-test",
        topic="topic",
        constraints="constraints",
    )
    tagged = (
        '<start_important evidence_ids="E001" block_id="b1">'
        "Public highlighted claim [E001]."
        "</end_important>"
    )
    update = project_node_update(state, {"draft": tagged}, node="draft")
    merged = {**state, **update}
    assert not contains_highlight_tags(merged)
    assert "start_important" not in json.dumps(merged, ensure_ascii=False)
    section = next(iter(merged["sections"].values()))
    assert section["content"] == "Public highlighted claim [E001]."

    cleaned, warnings = scrub_highlight_tags({"text": tagged})
    assert cleaned["text"] == "Public highlighted claim [E001]."
    assert warnings


def test_sqlite_workspace_store_strips_highlight_tags_from_patch(tmp_path: Path) -> None:
    async def _run() -> None:
        state = create_initial_workspace(
            run_id="run-store-highlight-strip-test",
            topic="topic",
            constraints="constraints",
        )
        store = SQLiteWorkspaceStore(user_id="unit", base_dir=tmp_path)
        await store.init_run("run-store-highlight-strip-test", "unit", state)
        result = await store.apply_patch("run-store-highlight-strip-test", {
            "patch_id": "patch-highlight",
            "author": "unit",
            "base_revisions": {},
            "ops": [{
                "op": "create_artifact",
                "value": {
                    "id": "artifact-highlight",
                    "type": "draft",
                    "title": "draft",
                    "content": (
                        '<start_important evidence_ids="E001" block_id="b1">'
                        "Visible text [E001]."
                        "</end_important>"
                    ),
                    "summary": "summary",
                    "status": "active",
                    "created_by": "unit",
                    "iteration": 0,
                    "evidence_ids": ["E001"],
                    "metadata": {},
                    "section_ids": [],
                    "revision": 0,
                },
            }],
        })
        assert result["status"] == "applied"
        snapshot = await store.get_snapshot("run-store-highlight-strip-test")
        assert not contains_highlight_tags(snapshot)
        assert snapshot["artifacts"]["artifact-highlight"]["content"] == "Visible text [E001]."

    asyncio.run(_run())


def test_private_cot_is_logged_but_not_returned_to_blackboard(tmp_path: Path) -> None:
    async def _run() -> None:
        logger = RunLogger(run_id="run-private-cot-test", base_dir=tmp_path)
        llm = _PrivateCotLLM()
        response = await ainvoke_with_private_cot(
            llm,
            [SimpleNamespace(content="write a public answer")],
            stage="draft",
            agent="draft",
            config={"configurable": {"logger": logger, "workspace": {"version": 7}}},
            output_contract="public answer only",
        )
        assert response.content == "public answer [E001]"
        assert llm.calls == 2
        manifest = logger.private_cot_manifest_path.read_text(encoding="utf-8")
        assert "run-private-cot-test" in manifest
        cot_files = list(logger.private_cot_dir.glob("draft_draft_*.json"))
        assert len(cot_files) == 1
        cot_record = json.loads(cot_files[0].read_text(encoding="utf-8"))
        assert cot_record["private_cot"] == "secret private scratchpad"
        assert "secret private scratchpad" not in response.content

    asyncio.run(_run())


def test_workspace_projection_and_context_strip_private_cot() -> None:
    state = create_initial_workspace(
        run_id="run-cot-strip-test",
        topic="topic",
        constraints="constraints",
    )
    update = project_node_update(
        state,
        {
            "reasoning_chain": [{"private_cot": "secret"}],
            "draft": "<private_cot>secret</private_cot>Public draft [E001].",
            "insight_ledger": [{
                "id": "XI001",
                "summary": "Public insight",
                "private_cot": "secret",
            }],
        },
        node="draft",
    )
    merged = {**state, **update}
    assert "reasoning_chain" not in merged["plan"]
    assert "secret" not in json.dumps(merged, ensure_ascii=False)
    assert "reasoning_chain" not in node_input_state(merged)
    packet = ContextPacketBuilder(merged).build("draft")
    assert "secret" not in json.dumps(packet, ensure_ascii=False)


def test_sqlite_workspace_store_rejects_private_cot_patch(tmp_path: Path) -> None:
    async def _run() -> None:
        state = create_initial_workspace(
            run_id="run-store-cot-reject-test",
            topic="topic",
            constraints="constraints",
        )
        store = SQLiteWorkspaceStore(user_id="unit", base_dir=tmp_path)
        await store.init_run("run-store-cot-reject-test", "unit", state)
        result = await store.apply_patch("run-store-cot-reject-test", {
            "patch_id": "patch-private-cot",
            "author": "unit",
            "base_revisions": {},
            "ops": [{
                "op": "append_message",
                "value": {"role": "unit", "private_cot": "secret"},
            }],
        })
        snapshot = await store.get_snapshot("run-store-cot-reject-test")
        assert result["status"] == "rejected"
        assert snapshot["version"] == 0
        assert "secret" not in json.dumps(snapshot, ensure_ascii=False)

    asyncio.run(_run())


def test_scrub_private_cot_removes_keys_and_marked_text() -> None:
    cleaned, warnings = scrub_private_cot({
        "public": "<private_cot>secret</private_cot>visible",
        "private_cot": "secret",
        "nested": {"reasoning_chain": ["secret"]},
    })
    assert cleaned == {"public": "visible", "nested": {}}
    assert warnings


def test_scrub_private_cot_removes_dialectical_tags() -> None:
    cleaned, warnings = scrub_private_cot({
        "public": "<thesis>actor blame</thesis>visible<antithesis>observer blame</antithesis>",
        "nested": "<synthesis>private synthesis</synthesis>public",
    })
    assert cleaned == {"public": "visible", "nested": "public"}
    assert warnings


def test_sqlite_workspace_store_applies_patch_transactionally(tmp_path: Path) -> None:
    async def _run() -> None:
        state = create_initial_workspace(
            run_id="run-store-test",
            topic="topic",
            constraints="constraints",
        )
        store = SQLiteWorkspaceStore(user_id="unit", base_dir=tmp_path)
        await store.init_run("run-store-test", "unit", state)
        patch = {
            "patch_id": "patch-query",
            "author": "unit",
            "base_revisions": {},
            "ops": [{
                "op": "create_query",
                "value": {
                    "id": "query-1",
                    "perspective_id": "p1",
                    "text": "topic benchmark",
                    "status": "active",
                    "created_by": "unit",
                    "iteration": 0,
                    "metadata": {},
                },
            }],
        }
        result = await store.apply_patch("run-store-test", patch)
        snapshot = await store.get_snapshot("run-store-test")
        events = await store.list_events("run-store-test")
        assert result["status"] == "applied"
        assert snapshot["version"] == 1
        assert snapshot["queries"]["query-1"]["text"] == "topic benchmark"
        assert len(snapshot["patch_history"]) == 1
        assert len(events) == 1

        patch2 = {
            "patch_id": "patch-message",
            "author": "unit",
            "base_revisions": {},
            "ops": [{
                "op": "append_message",
                "value": {"role": "unit", "content": "second patch"},
            }],
        }
        await store.apply_patch("run-store-test", patch2)
        snapshot2 = await store.get_snapshot("run-store-test")
        assert snapshot2["version"] == 2
        assert len(snapshot2["patch_history"]) == 2
        assert snapshot2["messages"][-1]["content"] == "second patch"

        stale = await store.apply_patch(
            "run-store-test",
            patch,
            expected_version=1,
        )
        assert stale["status"] == "rejected"
        assert (await store.get_snapshot("run-store-test"))["version"] == 2

    asyncio.run(_run())


def test_search_provider_sets_are_json_safe_for_workspace_store(tmp_path: Path) -> None:
    async def _run() -> None:
        state = create_initial_workspace(
            run_id="run-store-json-safe-test",
            topic="topic",
            constraints="constraints",
        )
        store = SQLiteWorkspaceStore(user_id="unit", base_dir=tmp_path)
        await store.init_run("run-store-json-safe-test", "unit", state)

        merged = merge_search_results(
            [
                {
                    "adapter": "alpha",
                    "results": [{
                        "title": "Shared Source",
                        "url": "https://example.com/shared",
                        "snippet": "topic benchmark evidence",
                    }],
                    "error": None,
                },
                {
                    "adapter": "beta",
                    "results": [{
                        "title": "Shared Source",
                        "url": "https://example.com/shared",
                        "snippet": "topic benchmark evidence with more detail",
                    }],
                    "error": None,
                },
            ],
            query_origin="topic benchmark",
        )
        assert merged[0]["providers"] == ["alpha", "beta"]

        patch = {
            "patch_id": "patch-source",
            "author": "search",
            "base_revisions": {},
            "ops": [{"op": "upsert_evidence_source", "value": merged[0]}],
        }
        result = await store.apply_patch("run-store-json-safe-test", patch)
        snapshot = await store.get_snapshot("run-store-json-safe-test")
        events = await store.list_events("run-store-json-safe-test")

        assert result["status"] == "applied"
        assert snapshot["evidence"]["sources"][0]["providers"] == ["alpha", "beta"]
        assert events[0]["patch"]["ops"][0]["value"]["providers"] == ["alpha", "beta"]

    asyncio.run(_run())


def test_workspace_sessions_enforce_sequence_and_lock_scope(tmp_path: Path) -> None:
    async def _run() -> None:
        state = create_initial_workspace(
            run_id="run-session-test",
            topic="topic",
            constraints="constraints",
        )
        store = SQLiteWorkspaceStore(user_id="unit", base_dir=tmp_path)
        await store.init_run("run-session-test", "unit", state)

        session = await store.begin_session(
            "run-session-test",
            agent="verify",
            stage="verify_draft",
            lock_scope="verification:draft",
        )
        patch1 = {
            "patch_id": "patch-session-1",
            "author": "verify",
            "session_id": session["session_id"],
            "sequence": 1,
            "base_version": 0,
            "lock_scope": "verification:draft",
            "base_revisions": {},
            "ops": [{
                "op": "append_message",
                "value": {"role": "verify", "content": "first"},
            }],
        }
        result1 = await store.apply_session_patch(
            "run-session-test",
            session["session_id"],
            patch1,
        )
        assert result1["status"] == "applied"

        duplicate = await store.apply_session_patch(
            "run-session-test",
            session["session_id"],
            patch1,
        )
        assert duplicate["status"] == "rejected"
        assert "sequence conflict" in duplicate["rejected_ops"][0]["reason"]

        skipped = {
            **patch1,
            "patch_id": "patch-session-3",
            "sequence": 3,
            "ops": [{
                "op": "append_message",
                "value": {"role": "verify", "content": "skip"},
            }],
        }
        skipped_result = await store.apply_session_patch(
            "run-session-test",
            session["session_id"],
            skipped,
        )
        assert skipped_result["status"] == "rejected"

        patch2 = {
            **patch1,
            "patch_id": "patch-session-2",
            "sequence": 2,
            "base_version": 1,
            "ops": [{
                "op": "append_message",
                "value": {"role": "verify", "content": "second"},
            }],
        }
        result2 = await store.apply_session_patch(
            "run-session-test",
            session["session_id"],
            patch2,
        )
        assert result2["status"] == "applied"

        try:
            await store.begin_session(
                "run-session-test",
                agent="other",
                stage="verify_draft",
                lock_scope="verification:draft",
            )
        except ValueError as exc:
            assert "already held" in str(exc)
        else:
            raise AssertionError("expected lock conflict")

        report_session = await store.begin_session(
            "run-session-test",
            agent="report",
            stage="write_report",
            lock_scope="report:market",
        )
        report_patch = {
            "patch_id": "patch-report-session",
            "author": "write_reports",
            "session_id": report_session["session_id"],
            "sequence": 1,
            "base_version": 2,
            "lock_scope": "report:market",
            "base_revisions": {},
            "ops": [{
                "op": "append_message",
                "value": {"role": "report", "content": "parallel scope"},
            }],
        }
        assert (
            await store.apply_session_patch(
                "run-session-test",
                report_session["session_id"],
                report_patch,
            )
        )["status"] == "applied"

        snapshot = await store.get_snapshot("run-session-test")
        assert snapshot["version"] == 3
        assert snapshot["messages"][-1]["content"] == "parallel scope"
        events = await store.list_events("run-session-test")
        assert [event["sequence"] for event in events] == [1, 2, 1]
        assert events[0]["session_id"] == session["session_id"]
        assert events[0]["lock_scope"] == "verification:draft"

    asyncio.run(_run())


def test_session_commit_read_sees_previous_write(tmp_path: Path) -> None:
    async def _run() -> None:
        state = create_initial_workspace(
            run_id="run-session-read-test",
            topic="topic",
            constraints="constraints",
        )
        store = SQLiteWorkspaceStore(user_id="unit", base_dir=tmp_path)
        await store.init_run("run-session-read-test", "unit", state)
        session = await store.begin_session(
            "run-session-read-test",
            agent="draft",
            stage="draft",
            lock_scope="draft",
        )
        patch = {
            "patch_id": "patch-draft-read",
            "author": "draft",
            "session_id": session["session_id"],
            "sequence": 1,
            "base_version": 0,
            "lock_scope": "draft",
            "base_revisions": {},
            "ops": [{
                "op": "create_artifact",
                "value": {
                    "id": "artifact-draft",
                    "type": "draft",
                    "title": "draft",
                    "content": "Draft content.",
                    "summary": "Draft content.",
                    "status": "active",
                    "created_by": "draft",
                    "iteration": 0,
                    "evidence_ids": [],
                    "metadata": {},
                    "section_ids": [],
                    "revision": 0,
                    "provenance": {},
                },
            }],
        }
        await store.apply_session_patch("run-session-read-test", session["session_id"], patch)
        snapshot = await store.get_snapshot("run-session-read-test")
        assert snapshot["version"] == 1
        assert snapshot["artifacts"]["artifact-draft"]["content"] == "Draft content."
        assert snapshot["artifacts"]["artifact-draft"]["last_session_id"] == session["session_id"]

    asyncio.run(_run())


def test_workspace_session_budget_defaults_are_stage_specific(tmp_path: Path) -> None:
    async def _run() -> None:
        state = create_initial_workspace(
            run_id="run-session-budget-defaults-test",
            topic="topic",
            constraints="constraints",
        )
        store = SQLiteWorkspaceStore(user_id="unit", base_dir=tmp_path)
        await store.init_run("run-session-budget-defaults-test", "unit", state)
        default_session = await store.begin_session(
            "run-session-budget-defaults-test",
            agent="unit",
            stage="unknown",
            lock_scope="unknown",
        )
        assert default_session["max_reads"] == 6
        assert default_session["max_writes"] == 4
        await store.end_session("run-session-budget-defaults-test", default_session["session_id"])

        draft_session = await begin_workspace_session(
            store,
            "run-session-budget-defaults-test",
            agent="draft",
            stage="draft",
            lock_scope="draft",
        )
        assert draft_session["max_reads"] == 8
        assert draft_session["max_writes"] == 5
        await store.end_session("run-session-budget-defaults-test", draft_session["session_id"])

        controller_budget = session_budget_for_stage("controller")
        assert controller_budget == {"max_reads": 3, "max_writes": 1}

    asyncio.run(_run())


def test_session_working_memory_survives_read_write_read(tmp_path: Path) -> None:
    async def _run() -> None:
        state = create_initial_workspace(
            run_id="run-session-memory-test",
            topic="topic",
            constraints="constraints",
        )
        store = SQLiteWorkspaceStore(user_id="unit", base_dir=tmp_path)
        await store.init_run("run-session-memory-test", "unit", state)
        session = await begin_workspace_session(
            store,
            "run-session-memory-test",
            agent="draft",
            stage="draft",
            lock_scope="draft",
            task_brief="Revise the draft while preserving evidence caveats.",
            working_memory={
                "observations": ["Need to keep unsupported claims caveated."],
                "next_intent": "Read the draft artifact before editing.",
            },
        )

        first = await read_blackboard(
            store,
            "run-session-memory-test",
            purpose="draft",
            filters={
                "session_id": session["session_id"],
                "stage": "draft",
                "memory_update": {
                    "observations": ["No draft artifact exists yet."],
                    "next_intent": "Create the first draft artifact.",
                },
            },
        )
        assert first["session"]["task_brief"].startswith("Revise the draft")
        assert first["session"]["read_count"] == 1
        assert "No draft artifact exists yet." in first["session"]["working_memory"]["observations"]
        assert first["session"]["working_memory"]["next_intent"] == "Create the first draft artifact."

        patch = {
            "patch_id": "patch-session-memory-draft",
            "author": "draft",
            "session_id": session["session_id"],
            "sequence": 1,
            "base_version": first["workspace_version"],
            "lock_scope": "draft",
            "session_update": {
                "changes_made": ["Created initial draft artifact."],
                "next_intent": "Read latest workspace and verify the artifact is visible.",
            },
            "base_revisions": {},
            "ops": [{
                "op": "create_artifact",
                "value": {
                    "id": "artifact-memory-draft",
                    "type": "draft",
                    "title": "draft",
                    "content": "Draft content.",
                    "summary": "Draft content.",
                    "status": "active",
                    "created_by": "draft",
                    "iteration": 0,
                    "evidence_ids": [],
                    "metadata": {},
                    "section_ids": [],
                    "revision": 0,
                    "provenance": {},
                },
            }],
        }
        result = await submit_session_patch(
            store,
            "run-session-memory-test",
            session["session_id"],
            patch,
        )
        assert result["status"] == "applied"

        second = await read_blackboard(
            store,
            "run-session-memory-test",
            purpose="draft",
            filters={"session_id": session["session_id"], "stage": "draft"},
        )
        memory = second["session"]["working_memory"]
        assert second["session"]["read_count"] == 2
        assert second["session"]["write_count"] == 1
        assert memory["current_goal"].startswith("Revise the draft")
        assert "Created initial draft artifact." in memory["changes_made"]
        assert memory["next_intent"] == "Read latest workspace and verify the artifact is visible."
        assert any(item["id"] == "artifact-memory-draft" for item in second["artifacts"])

    asyncio.run(_run())


def test_session_read_budget_prevents_unbounded_observation(tmp_path: Path) -> None:
    async def _run() -> None:
        state = create_initial_workspace(
            run_id="run-session-read-budget-test",
            topic="topic",
            constraints="constraints",
        )
        store = SQLiteWorkspaceStore(user_id="unit", base_dir=tmp_path)
        await store.init_run("run-session-read-budget-test", "unit", state)
        session = await begin_workspace_session(
            store,
            "run-session-read-budget-test",
            agent="review",
            stage="review",
            lock_scope="review:evidence",
            task_brief="Review evidence coverage.",
            max_reads=1,
        )
        await read_blackboard(
            store,
            "run-session-read-budget-test",
            purpose="review",
            filters={"session_id": session["session_id"], "stage": "review"},
        )
        try:
            await read_blackboard(
                store,
                "run-session-read-budget-test",
                purpose="review",
                filters={"session_id": session["session_id"], "stage": "review"},
            )
        except ValueError as exc:
            assert "read budget exceeded" in str(exc)
        else:
            raise AssertionError("expected read budget failure")

    asyncio.run(_run())


def test_sync_runtime_update_preserves_workspace_events(tmp_path: Path) -> None:
    async def _run() -> None:
        state = create_initial_workspace(
            run_id="run-sync-events-test",
            topic="topic",
            constraints="constraints",
        )
        store = SQLiteWorkspaceStore(user_id="unit", base_dir=tmp_path)
        await store.init_run("run-sync-events-test", "unit", state)
        patch = {
            "patch_id": "patch-message",
            "author": "unit",
            "base_revisions": {},
            "ops": [{
                "op": "append_message",
                "value": {"role": "unit", "content": "persisted"},
            }],
        }
        await store.apply_patch("run-sync-events-test", patch)
        snapshot = await store.get_snapshot("run-sync-events-test")
        update = complete_action(snapshot, "search")
        await graph_module._sync_runtime_update(
            snapshot,
            {
                "configurable": {
                    "thread_id": "run-sync-events-test",
                    "user_id": "unit",
                    "workspace_store": store,
                }
            },
            update,
        )
        events = await store.list_events("run-sync-events-test")
        after = await store.get_snapshot("run-sync-events-test")
        assert len(events) == 1
        assert events[0]["patch_id"] == "patch-message"
        assert after["version"] == 1
        assert after["control"]["last_action"] == "search"

    asyncio.run(_run())


def test_sync_runtime_update_recomputes_quality_after_coverage_audit(tmp_path: Path) -> None:
    async def _run() -> None:
        state = create_initial_workspace(
            run_id="run-sync-quality-test",
            topic="topic",
            constraints="constraints",
        )
        state["quality"] = {
            **state["quality"],
            "has_final_plan": True,
            "blockers": ["short_final_plan_sections"],
            "final_plan_section_quality": {"short_section_count": 1},
        }
        store = SQLiteWorkspaceStore(user_id="unit", base_dir=tmp_path)
        await store.init_run("run-sync-quality-test", "unit", state)
        update = {
            "plan": {
                **state["plan"],
                "coverage_audit": {
                    "utilization_pct": 100.0,
                    "final_plan_section_quality": {
                        "section_count": 1,
                        "uncited_section_count": 0,
                        "short_section_count": 0,
                        "auto_only_section_count": 0,
                    },
                },
            }
        }
        synced = await _sync_runtime_update(
            state,
            {
                "configurable": {
                    "thread_id": "run-sync-quality-test",
                    "workspace_store": store,
                }
            },
            update,
        )
        assert synced["quality"]["blockers"] == []
        persisted = await store.get_snapshot("run-sync-quality-test")
        assert persisted["quality"]["blockers"] == []

    asyncio.run(_run())


def test_compute_quality_prefers_workspace_coverage_over_stale_quality() -> None:
    state = create_initial_workspace(
        run_id="run-quality-coverage-precedence-test",
        topic="topic",
        constraints="constraints",
    )
    state["quality"] = {
        **state["quality"],
        "coverage_audit": {
            "utilization_pct": 10.0,
            "final_plan_section_quality": {
                "short_section_count": 1,
            },
        },
        "blockers": ["short_final_plan_sections"],
    }
    state["plan"]["coverage_audit"] = {
        "utilization_pct": 100.0,
        "final_plan_section_quality": {
            "section_count": 1,
            "uncited_section_count": 0,
            "short_section_count": 0,
            "auto_only_section_count": 0,
        },
    }
    quality = compute_quality(state, state["quality"])
    assert quality["coverage_pct"] == 100.0
    assert quality["final_plan_section_quality"]["short_section_count"] == 0
    assert "short_final_plan_sections" not in quality["blockers"]


def test_final_plan_projects_to_sections_and_issues() -> None:
    state = create_initial_workspace(run_id="run-section-test", topic="topic", constraints="constraints")
    update = project_node_update(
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
    state.update(project_node_update(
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


def test_same_session_artifact_update_does_not_false_conflict() -> None:
    state = create_initial_workspace(run_id="run-same-session-conflict-test", topic="topic", constraints="constraints")
    create_patch = {
        "patch_id": "patch-create-draft",
        "author": "draft",
        "session_id": "session-draft",
        "sequence": 1,
        "base_version": 0,
        "lock_scope": "draft",
        "base_revisions": {},
        "ops": [{
            "op": "create_artifact",
            "value": {
                "id": "artifact-draft",
                "type": "draft",
                "title": "draft",
                "content": "Original",
                "summary": "Original",
                "status": "active",
                "created_by": "draft",
                "iteration": 0,
                "evidence_ids": [],
                "metadata": {},
                "section_ids": [],
                "revision": 0,
                "provenance": {},
            },
        }],
    }
    state.update(apply_workspace_patch(state, create_patch))
    update_patch = {
        "patch_id": "patch-update-draft",
        "author": "draft",
        "session_id": "session-draft",
        "sequence": 2,
        "base_version": 1,
        "lock_scope": "draft",
        "base_revisions": {"artifact-draft": 0},
        "ops": [{
            "op": "update_artifact",
            "target_type": "artifact",
            "target_id": "artifact-draft",
            "value": {"summary": "Updated"},
        }],
    }
    state.update(apply_workspace_patch(state, update_patch))
    assert state["artifacts"]["artifact-draft"]["summary"] == "Updated"
    assert not [
        issue for issue in state["issues"].values()
        if issue.get("type") == "merge_conflict"
    ]


def test_other_session_stale_artifact_update_creates_conflict() -> None:
    state = create_initial_workspace(run_id="run-other-session-conflict-test", topic="topic", constraints="constraints")
    create_patch = {
        "patch_id": "patch-create-artifact",
        "author": "draft",
        "session_id": "session-a",
        "sequence": 1,
        "base_version": 0,
        "lock_scope": "draft",
        "base_revisions": {},
        "ops": [{
            "op": "create_artifact",
            "value": {
                "id": "artifact-draft",
                "type": "draft",
                "title": "draft",
                "content": "Original",
                "summary": "Original",
                "status": "active",
                "created_by": "draft",
                "iteration": 0,
                "evidence_ids": [],
                "metadata": {},
                "section_ids": [],
                "revision": 0,
                "provenance": {},
            },
        }],
    }
    state.update(apply_workspace_patch(state, create_patch))
    state.update(apply_workspace_patch(state, {
        "patch_id": "patch-update-artifact",
        "author": "draft",
        "session_id": "session-a",
        "sequence": 2,
        "base_version": 1,
        "lock_scope": "draft",
        "base_revisions": {"artifact-draft": 0},
        "ops": [{
            "op": "update_artifact",
            "target_type": "artifact",
            "target_id": "artifact-draft",
            "value": {"summary": "Updated"},
        }],
    }))
    stale_other = {
        "patch_id": "patch-stale-other",
        "author": "review",
        "session_id": "session-b",
        "sequence": 1,
        "base_version": 1,
        "lock_scope": "review:evidence",
        "base_revisions": {"artifact-draft": 0},
        "ops": [{
            "op": "update_artifact",
            "target_type": "artifact",
            "target_id": "artifact-draft",
            "value": {"summary": "Other"},
        }],
    }
    state.update(apply_workspace_patch(state, stale_other))
    assert state["artifacts"]["artifact-draft"]["summary"] == "Updated"
    assert any(issue["type"] == "merge_conflict" for issue in state["issues"].values())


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
    state.update(project_node_update(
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
        and s["metadata"]["native_projection"] is True
        for s in state["sections"].values()
    )
    assert any(
        s["created_by"] == "verify"
        and s["metadata"]["native_projection"] is True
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
    state.update(project_node_update(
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
    state.update(project_node_update(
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
    state.update(project_node_update(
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


def test_attribution_audit_classifies_unverified_claim_as_evidence_gap() -> None:
    state = create_initial_workspace(run_id="run-attribution-evidence-gap-test", topic="topic", constraints="constraints")
    state.update(project_node_update(
        state,
        {
            "perspectives": [{"name": "Perspective A"}],
            "queries": [{"perspective": "Perspective A", "text": "query"}],
            "evidence_table": [
                {"eid": "E001", "source_tier": "web"},
                {"eid": "E002", "source_tier": "web"},
                {"eid": "E003", "source_tier": "web"},
            ],
            "reports": [{"perspective": "Perspective A", "text": "Report body " + ("detail " * 90) + "[E001]."}],
            "deep_analysis": "analysis",
            "draft": "Claim without enough public evidence.",
            "verification_state": _new_progress(
                claims=[],
                draft_fingerprint=_draft_fingerprint("Claim without enough public evidence."),
                batch_size=1,
                complete=True,
                summary="complete",
            ),
            "verification_report": "complete",
            "reviews": [{"text": "review one"}, {"text": "review two"}],
        },
        node="test",
    ))
    state["issues"]["issue-unverified"] = {
        "id": "issue-unverified",
        "type": "verification_unverified_claim",
        "severity": "blocker",
        "target_type": "claim",
        "target_id": "C001",
        "status": "open",
        "rationale": "No relevant evidence is available.",
        "created_by": "verify",
        "metadata": {"claim_id": "C001", "evidence_ids": []},
    }
    quality = compute_quality(
        state,
        state["quality"],
        issues=state["issues"],
        sections=state["sections"],
        evidence_links=state["evidence_links"],
    )
    audit = build_attribution_audit(state, quality)
    assert audit["items"][0]["synthesis"]["attribution"] == "evidence_gap"
    assert audit["recommended_actions"][0] == "search"
    actions = _allowed_actions(state, quality)
    assert "search" in actions
    decision = _fallback_decision(state, quality, audit)
    assert decision["action"] == "search"


def test_attribution_audit_classifies_unsupported_claim_as_draft_error() -> None:
    state = create_initial_workspace(run_id="run-attribution-draft-error-test", topic="topic", constraints="constraints")
    state.update(project_node_update(
        state,
        {
            "evidence_table": [{"eid": "E001"}],
            "draft": "Unsupported claim [E001].",
        },
        node="test",
    ))
    state["issues"]["issue-unsupported"] = {
        "id": "issue-unsupported",
        "type": "verification_unsupported_claim",
        "severity": "blocker",
        "target_type": "claim",
        "target_id": "C001",
        "status": "open",
        "rationale": "Evidence does not support the claim.",
        "created_by": "verify",
        "metadata": {"claim_id": "C001", "evidence_ids": ["E001"]},
    }
    audit = build_attribution_audit(state, state["quality"])
    item = audit["items"][0]
    assert item["actor_view"] == "evidence_mismatch"
    assert item["observer_view"] == "draft_overclaim"
    assert item["bias_warning"] == "actor_observer_disagreement"
    assert item["synthesis"]["attribution"] == "draft_reasoning_error"
    assert item["synthesis"]["recommended_action"] == "draft"


def test_controller_routes_completed_verification_blockers_to_review_before_draft() -> None:
    state = create_initial_workspace(run_id="run-verification-blocker-route-test", topic="topic", constraints="constraints")
    draft = "Draft body cites [E001]."
    state.update(project_node_update(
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
    state.update(project_node_update(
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
        state,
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
    state.update(project_node_update(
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
    state.update(project_node_update(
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
        state,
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
    state.update(project_node_update(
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


def test_verify_draft_persists_progress_with_explicit_patches() -> None:
    state = create_initial_workspace(run_id="run-verify-progress-test", topic="topic", constraints="constraints")
    draft = "Draft claim cites evidence [E001]. Another claim cites evidence [E002]."
    state.update(project_node_update(
        state,
        {
            "draft": draft,
            "evidence_table": [
                {"eid": "E001", "url": "https://example.com/1", "source_tier": "web"},
                {"eid": "E002", "url": "https://example.com/2", "source_tier": "web"},
            ],
        },
        node="test",
    ))
    claims = [
        {
            "claim_id": "C001",
            "section": "Draft",
            "text": "Draft claim cites evidence [E001].",
            "evidence_ids": ["E001"],
            "status": "pending",
        },
        {
            "claim_id": "C002",
            "section": "Draft",
            "text": "Another claim cites evidence [E002].",
            "evidence_ids": ["E002"],
            "status": "pending",
        },
    ]
    progress = _new_progress(
        claims=claims,
        draft_fingerprint=_draft_fingerprint(draft),
        batch_size=1,
        complete=False,
        summary="Partial verification: 1 claim checked, 1 claim still pending.",
    )
    progress["verdicts"] = {
        "C001": {
            "claim_id": "C001",
            "verdict": "SUPPORTED",
            "evidence_ids": ["E001"],
            "reason": "Supported by E001.",
        }
    }
    progress["verified_count"] = 1
    progress["next_batch_index"] = 1

    async def _fake_verify_node(flat, config):
        return {
            "verification_state": progress,
            "verification_report": "",
            "_workspace_patches": [{
                "patch_id": "patch-verify-extra",
                "author": "verify",
                "base_revisions": {},
                "ops": [{
                    "op": "append_message",
                    "value": {"role": "verify", "content": "extra verification patch"},
                }],
            }],
        }

    original = graph_module.verify_node
    graph_module.verify_node = _fake_verify_node
    try:
        store = _MemoryWorkspaceStore(state)
        config = {
            "configurable": {
                "thread_id": "run-verify-progress-test",
                "workspace_store": store,
            }
        }
        result = asyncio.run(graph_module._verify_draft_node(state, config))
    finally:
        graph_module.verify_node = original

    assert result["plan"]["verification_state"]["verified_count"] == 1
    assert result["control"]["budget"]["verification_batches"] == 1
    assert any(
        message.get("content") == "extra verification patch"
        for message in store.state.get("messages", [])
    )


def test_graph_patch_helper_strips_internal_field_and_returns_deltas() -> None:
    state = create_initial_workspace(run_id="run-graph-patch-helper-test", topic="topic", constraints="constraints")
    native_update = project_node_update(
        state,
        {"draft": "Draft body cites [E001]."},
        node="test",
    )
    payload = {
        "draft": "Draft body cites [E001].",
        "_workspace_patches": [
            build_review_patch(
                {**state, **native_update},
                angle="Evidence Review",
                text="Evidence citation gap.",
                iteration=0,
            )
        ],
    }
    patches = _extract_workspace_patches(payload)
    assert "_workspace_patches" not in payload
    native_update = project_node_update({**state, **native_update}, payload, node="test")
    assert "_workspace_patches" not in native_update
    patch_update = _apply_workspace_patches({**state, **native_update}, patches)
    assert len(patch_update["patch_history"]) == 1
    assert len(patch_update["work_items"]) == 1
    assert any(a["type"] == "review" for a in patch_update["artifacts"].values())


def test_commit_update_does_not_duplicate_explicit_workspace_patches() -> None:
    state = create_initial_workspace(run_id="run-explicit-patch-test", topic="topic", constraints="constraints")
    explicit = build_review_patch(
        state,
        angle="Evidence Review",
        text="Evidence citation gap.",
        iteration=0,
    )
    store = _MemoryWorkspaceStore(state)
    config = {
        "configurable": {
            "thread_id": "run-explicit-patch-test",
            "workspace_store": store,
        }
    }

    async def _run() -> None:
        await _commit_update(
            state,
            config,
            {
                "reviews": [{"angle": "Evidence Review", "text": "Evidence citation gap."}],
                "_workspace_patches": [explicit],
            },
            node="review",
        )

    asyncio.run(_run())
    explicit_ids = [
        patch["patch_id"]
        for patch in store.patches
        if patch["patch_id"] == explicit["patch_id"]
    ]
    assert len(explicit_ids) == 1
    assert [
        patch for patch in store.patches
        if patch["patch_id"].startswith("patch-review-")
    ] == [explicit]


def test_commit_update_logs_model_write_trace(tmp_path: Path) -> None:
    state = create_initial_workspace(run_id="run-model-write-trace-test", topic="topic", constraints="constraints")
    store = _MemoryWorkspaceStore(state)
    logger = RunLogger(run_id="run-model-write-trace-test", base_dir=tmp_path)
    config = {
        "configurable": {
            "thread_id": "run-model-write-trace-test",
            "workspace_store": store,
            "logger": logger,
            "_workspace_model_selections": [{
                "stage": "draft",
                "provider": "gpt",
                "requirements": {"reasoning": 0.7},
                "final_score": 90,
            }],
        }
    }

    async def _run() -> None:
        await _commit_update(
            state,
            config,
            {"draft": "Draft body [E001]."},
            node="draft",
        )

    asyncio.run(_run())
    lines = logger.model_writes_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["stage"] == "draft"
    assert record["provider"] == "gpt"
    assert record["patch_id"].startswith("patch-draft-")
    assert record["write_summary"]["artifact_ids"]
    assert record["write_summary"]["content_indexes"]
    assert record["write_summary"]["content_indexes"][0]["blocks"]
    assert record["write_summary"]["op_count"] >= 1


def test_draft_rewrite_supersedes_downstream_artifacts() -> None:
    state = create_initial_workspace(
        run_id="run-draft-downstream-invalidated-test",
        topic="topic",
        constraints="constraints",
    )
    state.update(project_node_update(
        state,
        {
            "draft": "Original draft [E001].",
            "verification_report": "Verified original draft [E001].",
            "reviews": [{"angle": "Evidence Review", "text": "Original review [E001]."}],
            "final_plan": {
                "sections": [{
                    "title": "Original",
                    "content": "Original final plan [E001].",
                    "key_findings": [],
                }],
            },
            "final_markdown": "# Original\n\nOriginal final markdown [E001].",
        },
        node="test",
    ))
    old_downstream = {
        aid
        for aid, artifact in state["artifacts"].items()
        if artifact.get("type") in {"verification", "review", "final_plan", "markdown"}
    }
    patches = build_workspace_patches_from_update(
        state,
        {"draft": "Revised draft [E002]."},
        node="draft",
    )
    assert any(
        op.get("op") == "supersede_artifact"
        for patch in patches
        for op in patch.get("ops", [])
    )
    for patch in patches:
        state.update(apply_workspace_patch(state, patch))
    for aid in old_downstream:
        assert state["artifacts"][aid]["status"] == "superseded"
    flat = node_input_state(state)
    assert flat["draft"] == "Revised draft [E002]."
    assert flat["verification_report"] == ""
    assert flat["reviews"] == []
    assert flat["final_plan"] is None
    assert flat["final_markdown"] == ""


def test_context_packet_includes_sections_issues_and_links() -> None:
    state = create_initial_workspace(run_id="run-context-test", topic="topic", constraints="constraints")
    state.update(project_node_update(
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
        node_input_state(state),
        state,
        {"planning_policy": {"min_perspectives": 3, "max_perspectives": 6}},
    )
    assert policy["min_perspectives"] == 2
    assert policy["max_perspectives"] == 4
    assert policy["min_review_angles"] == 1
    assert policy["adaptive"] is False


def test_planning_policy_adapts_to_complex_topics() -> None:
    state = {
        "topic": "decision 1 model. decision 2 graph. decision 3 KG. decision 4 operations.",
        "constraints": "- a\n" * 30,
        "direction_context": "",
    }
    policy = _resolve_planning_policy(state, None, {})
    assert policy["min_perspectives"] >= 7
    assert policy["max_perspectives"] >= 7


def test_controller_allows_configuration_revision_for_low_evidence() -> None:
    state = create_initial_workspace(run_id="run-action-test", topic="topic", constraints="constraints")
    state.update(project_node_update(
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
    state.update(project_node_update(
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
    state.update(project_node_update(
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


def test_max_iterations_allow_terminal_finalize_after_source_verification() -> None:
    state = create_initial_workspace(
        run_id="run-terminal-finalize-after-source-verify-test",
        topic="topic",
        constraints="constraints",
        max_iterations=1,
    )
    state["run"]["iteration"] = 1
    state["control"]["last_action"] = "verify_sources"
    state.update(project_node_update(
        state,
        {
            "perspectives": [{"name": "Perspective A"}],
            "queries": [{"perspective": "Perspective A", "text": "query"}],
            "evidence_table": [
                {
                    "eid": "E001",
                    "url": "https://example.com/1",
                    "source_tier": "academic",
                    "url_verified": True,
                    "citable": True,
                },
                {
                    "eid": "E002",
                    "url": "https://example.com/2",
                    "source_tier": "academic",
                    "url_verified": True,
                    "citable": True,
                },
                {
                    "eid": "E003",
                    "url": "https://example.com/3",
                    "source_tier": "academic",
                    "url_verified": True,
                    "citable": True,
                },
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


def test_max_iterations_run_source_verification_before_terminal_failure() -> None:
    state = create_initial_workspace(
        run_id="run-terminal-source-verify-test",
        topic="topic",
        constraints="constraints",
        max_iterations=1,
    )
    state["run"]["iteration"] = 1
    state["control"]["last_action"] = "review"
    state.update(project_node_update(
        state,
        {
            "perspectives": [{"name": "Perspective A"}],
            "queries": [{"perspective": "Perspective A", "text": "query"}],
            "evidence_table": [
                {"eid": "E001", "url": "https://example.com/1"},
                {"eid": "E002", "url": "https://example.com/2"},
                {"eid": "E003", "url": "https://example.com/3"},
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
    assert decision["action"] == "verify_sources"


def test_max_iterations_repair_short_final_plan_sections_once() -> None:
    state = create_initial_workspace(
        run_id="run-short-final-plan-repair-test",
        topic="topic",
        constraints="constraints",
        max_iterations=1,
    )
    state["run"]["iteration"] = 1
    state["control"]["last_action"] = "finalize"
    state.update(project_node_update(
        state,
        {
            "perspectives": [{"name": "Perspective A"}],
            "queries": [{"perspective": "Perspective A", "text": "query"}],
            "evidence_table": [
                {
                    "eid": "E001",
                    "url": "https://example.com/1",
                    "source_tier": "academic",
                    "url_verified": True,
                    "citable": True,
                },
                {
                    "eid": "E002",
                    "url": "https://example.com/2",
                    "source_tier": "academic",
                    "url_verified": True,
                    "citable": True,
                },
                {
                    "eid": "E003",
                    "url": "https://example.com/3",
                    "source_tier": "academic",
                    "url_verified": True,
                    "citable": True,
                },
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
                        "title": "Short Section",
                        "content": "Short but cited [E001]. " * 15,
                        "key_findings": [],
                    }
                ],
                "sources": [],
            },
            "coverage_audit": {
                "utilization_pct": 100.0,
                "final_plan_section_quality": {
                    "section_count": 1,
                    "uncited_section_count": 0,
                    "short_section_count": 1,
                    "auto_only_section_count": 0,
                },
            },
        },
        node="test",
    ))
    decision = _forced_decision(state, state["quality"])
    assert decision is not None
    assert decision["action"] == "finalize"


def test_max_iterations_allow_terminal_finalize_after_reports() -> None:
    state = create_initial_workspace(
        run_id="run-terminal-finalize-after-reports-test",
        topic="topic",
        constraints="constraints",
        max_iterations=1,
    )
    state["run"]["iteration"] = 1
    state["control"]["last_action"] = "write_reports"
    state.update(project_node_update(
        state,
        {
            "perspectives": [{"name": "Perspective A"}],
            "queries": [{"perspective": "Perspective A", "text": "query"}],
            "evidence_table": [
                {
                    "eid": "E001",
                    "url": "https://example.com/1",
                    "source_tier": "academic",
                    "url_verified": True,
                    "citable": True,
                },
                {
                    "eid": "E002",
                    "url": "https://example.com/2",
                    "source_tier": "academic",
                    "url_verified": True,
                    "citable": True,
                },
                {
                    "eid": "E003",
                    "url": "https://example.com/3",
                    "source_tier": "academic",
                    "url_verified": True,
                    "citable": True,
                },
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
    assert "Section 4" not in _normalize_section_title("Section 4: Final table", 3)
    assert _normalize_section_title("90-Day implementation plan", 4) == "90-Day implementation plan"
    assert len(_normalize_section_title("A", 0)) > 1


def test_finalizer_source_building_handles_short_titles() -> None:
    logger = RunLogger(run_id="run-source-title-test")
    plan = ResearchPlan(
        topic="topic",
        generated_at="2026-05-08T00:00:00Z",
        research_question="What evidence supports this topic?",
        executive_summary="This is a sufficiently long executive summary for the schema.",
        sections=[
            ReportSection(
                title="Evidence Section",
                content=("Body cites a short-title source [E001]. " * 12),
                key_findings=[],
            )
        ],
        challenges=[
            Challenge(
                problem="Citation metadata can be incomplete",
                impact="Invalid source metadata can otherwise abort finalization.",
                status="open",
            )
        ],
        recommendations=[
            Recommendation(
                title="Normalize source metadata",
                rationale=(
                    "Finalization should sanitize source fields so weak search "
                    "metadata does not prevent a valid final plan."
                ),
                priority="P0",
            )
        ],
        sources=[],
    )
    processed = _post_process(
        plan,
        {
            "evidence_table": [
                {
                    "eid": "E001",
                    "title": "标题",
                    "url": "https://example.com/source",
                    "snippet": "短",
                }
            ],
            "sources": [],
            "draft": "draft [E001]",
        },
        logger,
        ["E001"],
    )
    assert processed.sources
    assert processed.sources[0].title == "Source example.com"
    assert len(processed.sources[0].snippet) >= 10


def test_finalizer_repairs_audit_short_sections() -> None:
    logger = RunLogger(run_id="run-short-section-test")
    short_content = "Short but cited conclusion [E001]. " * 10
    plan = ResearchPlan(
        topic="topic",
        generated_at="2026-05-08T00:00:00Z",
        research_question="What evidence supports this topic?",
        executive_summary="This is a sufficiently long executive summary for the schema.",
        sections=[
            ReportSection(
                title="Evidence Section",
                content=short_content,
                key_findings=[],
            )
        ],
        challenges=[
            Challenge(
                problem="Sections can be below audit threshold",
                impact="A valid schema section can still fail final quality audit.",
                status="open",
            )
        ],
        recommendations=[
            Recommendation(
                title="Repair short sections",
                rationale=(
                    "Post-processing should satisfy the downstream section audit "
                    "before the controller makes terminal routing decisions."
                ),
                priority="P0",
            )
        ],
        sources=[],
    )
    processed = _post_process(
        plan,
        {
            "evidence_table": [
                {
                    "eid": "E001",
                    "title": "Evidence Source",
                    "url": "https://example.com/source",
                    "snippet": "Evidence snippet with enough length.",
                }
            ],
            "sources": [],
            "draft": "draft [E001]",
        },
        logger,
        ["E001"],
    )
    section_quality = _audit_final_plan_sections(processed.model_dump())
    assert section_quality["short_section_count"] == 0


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
    test_memory_upsert_items_deduplicate_batch_ids()
    test_workspace_merge()
    test_replace_evidence_set_drops_stale_items_and_preserves_diagnostics()
    test_url_verify_patch_replaces_evidence_pool()
    test_flat_projection_uses_latest_report_per_perspective()
    test_context_packet_includes_bounded_insights_and_filters_reports()
    test_content_index_is_derived_for_sections_and_context_packets()
    test_evidence_highlighter_selects_cited_issue_and_recent_blocks()
    test_context_packet_logs_transient_evidence_highlights()
    test_workspace_writes_strip_evidence_highlight_tags()
    test_sqlite_workspace_store_strips_highlight_tags_from_patch(Path(".tmp-test-store-highlight-strip"))
    test_private_cot_is_logged_but_not_returned_to_blackboard(Path(".tmp-test-private-cot"))
    test_workspace_projection_and_context_strip_private_cot()
    test_sqlite_workspace_store_rejects_private_cot_patch(Path(".tmp-test-store-cot-reject"))
    test_scrub_private_cot_removes_keys_and_marked_text()
    test_scrub_private_cot_removes_dialectical_tags()
    test_sqlite_workspace_store_applies_patch_transactionally(Path(".tmp-test-store"))
    test_search_provider_sets_are_json_safe_for_workspace_store(Path(".tmp-test-store-json-safe"))
    test_workspace_sessions_enforce_sequence_and_lock_scope(Path(".tmp-test-store-session"))
    test_session_commit_read_sees_previous_write(Path(".tmp-test-store-session-read"))
    test_workspace_session_budget_defaults_are_stage_specific(Path(".tmp-test-store-session-budget"))
    test_session_working_memory_survives_read_write_read(Path(".tmp-test-store-session-memory"))
    test_session_read_budget_prevents_unbounded_observation(Path(".tmp-test-store-session-read-budget"))
    test_sync_runtime_update_preserves_workspace_events(Path(".tmp-test-store-sync-events"))
    test_sync_runtime_update_recomputes_quality_after_coverage_audit(Path(".tmp-test-store-sync-quality"))
    test_compute_quality_prefers_workspace_coverage_over_stale_quality()
    test_final_plan_projects_to_sections_and_issues()
    test_workspace_patch_updates_section_and_rejects_stale_revision()
    test_workspace_patch_updates_artifact()
    test_same_session_artifact_update_does_not_false_conflict()
    test_other_session_stale_artifact_update_creates_conflict()
    test_final_plan_patch_creates_sections_links_and_issues()
    test_review_and_verification_patches_create_first_class_artifacts()
    test_verifier_extracts_deterministic_claim_manifest()
    test_partial_verification_state_does_not_count_as_complete()
    test_complete_verification_state_counts_as_verified()
    test_partial_verification_batch_does_not_advance_global_iteration()
    test_verification_manifest_and_batch_patches_create_claim_issues()
    test_attribution_audit_classifies_unverified_claim_as_evidence_gap()
    test_attribution_audit_classifies_unsupported_claim_as_draft_error()
    test_controller_routes_completed_verification_blockers_to_review_before_draft()
    test_reviewed_verification_blockers_can_finalize_with_caveats()
    test_stale_verification_routes_back_to_verify()
    test_verify_draft_persists_progress_with_explicit_patches()
    test_graph_patch_helper_strips_internal_field_and_returns_deltas()
    test_commit_update_does_not_duplicate_explicit_workspace_patches()
    test_commit_update_logs_model_write_trace(Path(f".tmp-test-model-write-trace-{uuid.uuid4().hex[:8]}"))
    test_draft_rewrite_supersedes_downstream_artifacts()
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
    test_max_iterations_honor_verification_batch_budget()
    test_max_iterations_allow_terminal_finalize_after_revision()
    test_max_iterations_allow_terminal_finalize_after_source_verification()
    test_max_iterations_run_source_verification_before_terminal_failure()
    test_max_iterations_repair_short_final_plan_sections_once()
    test_max_iterations_allow_terminal_finalize_after_reports()
    test_workspace_prompt_override()
    test_final_document_title_policy_is_explicit()
    test_finalizer_cleans_reader_facing_titles()
    test_finalizer_source_building_handles_short_titles()
    test_finalizer_repairs_audit_short_sections()
    test_pending_model_selection_history()
    print("workspace graph smoke tests passed")


