"""Smoke tests for the workspace/controller graph primitives.

These checks avoid real providers and network calls. They validate that the
new shared workspace shape can be initialized, merged, and routed.
"""

import asyncio
import hashlib
import httpx
import json
import os
import sys
import types
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.graph as graph_module
import src.agents.planner as planner_module
import src.agents.researcher as researcher_module
import src.nodes.depth_gate as depth_gate_module
from src.agents.providers import GeminiSearchLLM
from src.agents.finalizer import _ground_sections_with_evidence
from src.agents.finalizer import _normalize_section_title
from src.agents.finalizer import _parse_draft_sections
from src.agents.finalizer import _post_process
from src.agents.meta_planner import _fallback_meta_plan
from src.agents.meta_planner import _resolve_planning_policy
from src.agents.meta_planner import _validate_perspectives
from src.agents.meta_planner import _validate_review_angles
from src.agents.planner import _final_document_title_policy
from src.agents.verifier import _build_batch_prompt
from src.agents.verifier import _extract_claims_from_draft
from src.agents.verifier import _merge_batch_verdicts
from src.agents.verifier import _new_progress
from src.agents.verifier import _shared_batch_evidence
from src.agents.controller import controller_node
from src.agents.controller import _allowed_actions
from src.agents.controller import _forced_decision
from src.agents.controller import _fallback_decision
from src.attribution import build_attribution_audit
from src.configurator.schema import apply_config_patch
from src.context import ContextPacketBuilder
from src.logger import RunLogger
from src.llm_rate_limit import GatewayRateLimitError
from src.model_selection import append_selection_to_config, consume_pending_selections
from src.nodes.coverage_audit import _audit_final_plan_sections
from src.nodes.depth_gate import depth_gate_router
from src.nodes.depth_gate import report_depth_gate_node
from src.graph import _apply_workspace_patches
from src.graph import _commit_update
from src.graph import _degraded_custom_stage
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
from src.cot import astream_to_ai_message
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


class _ShortRewriteLLM:
    async def ainvoke(self, messages):
        return SimpleNamespace(content="Short supported rewrite [E001].")


class _MemoryLogger:
    def __init__(self) -> None:
        self.events = []
        self.evidence_highlights = []

    def log_event(self, *args, **kwargs):
        self.events.append((args, kwargs))
        return None

    def save_evidence_highlights(self, record):
        self.evidence_highlights.append(record)

    def save_json(self, name, data):
        return None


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


class _StreamingPrivateCotLLM:
    def __init__(self) -> None:
        self.calls = 0

    async def astream(self, messages, **kwargs):
        from langchain_core.messages import AIMessageChunk

        self.calls += 1
        if self.calls == 1:
            payload = json.dumps({
                "private_cot": "secret streaming scratchpad",
                "shared_decision_brief": {
                    "goal": "produce safe public output",
                    "intended_blackboard_changes": ["create public artifact"],
                    "evidence_ids": ["E001"],
                    "risks_checked": ["no private CoT in workspace"],
                    "output_constraints": ["public only"],
                },
            })
            midpoint = len(payload) // 2
            yield AIMessageChunk(content=payload[:midpoint])
            yield AIMessageChunk(content=payload[midpoint:])
            return
        yield AIMessageChunk(content="public ")
        yield AIMessageChunk(content="streamed answer [E001]")


class _EmptyStreamingLLM:
    async def astream(self, messages, **kwargs):
        if False:
            yield None


class _HeartbeatStreamingLLM:
    async def astream(self, messages, **kwargs):
        from langchain_core.messages import AIMessageChunk

        while True:
            await asyncio.sleep(0.005)
            yield AIMessageChunk(content="")


class _PrivateTimeoutThenFinalLLM:
    def __init__(self) -> None:
        self.calls = 0

    async def astream(self, messages, **kwargs):
        from langchain_core.messages import AIMessageChunk

        self.calls += 1
        if self.calls == 1:
            while True:
                await asyncio.sleep(0.005)
                yield AIMessageChunk(content="")
        yield AIMessageChunk(content="public answer after private timeout [E001]")


class _FakeGeminiStreamResponse:
    def __init__(self, lines):
        self._lines = lines

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    def raise_for_status(self):
        return None

    async def aiter_lines(self):
        for line in self._lines:
            yield line


class _FakeGeminiStreamClient:
    is_closed = False

    def __init__(self, lines):
        self.lines = lines
        self.requests = []

    def stream(self, method, url, json=None, headers=None):
        self.requests.append({
            "method": method,
            "url": url,
            "json": json,
            "headers": headers,
        })
        return _FakeGeminiStreamResponse(self.lines)


class _FlakyGeminiStreamClient(_FakeGeminiStreamClient):
    def __init__(self, lines):
        super().__init__(lines)
        self.calls = 0

    def stream(self, method, url, json=None, headers=None):
        self.calls += 1
        if self.calls == 1:
            raise httpx.ConnectError("proxy connect failed")
        return super().stream(method, url, json=json, headers=headers)


class _GoodQueryLLM:
    def __init__(self) -> None:
        self.calls = 0

    async def ainvoke(self, messages, **kwargs):
        self.calls += 1
        return SimpleNamespace(
            content=(
                "resilient search adapter comparison\n"
                "provider fallback query generation\n"
                "network outage deterministic queries"
            )
        )


class _FailingQueryLLM:
    def __init__(self) -> None:
        self.calls = 0

    async def ainvoke(self, messages, **kwargs):
        self.calls += 1
        raise httpx.ConnectError("proxy connect failed")


class _EmptyQueryLLM:
    def __init__(self) -> None:
        self.calls = 0

    async def ainvoke(self, messages, **kwargs):
        self.calls += 1
        return SimpleNamespace(content="")


class _EmptyReportLLM:
    def __init__(self) -> None:
        self.calls = 0

    async def ainvoke(self, messages, **kwargs):
        self.calls += 1
        return SimpleNamespace(content="")


class _GoodReportLLM:
    def __init__(self) -> None:
        self.calls = 0

    async def ainvoke(self, messages, **kwargs):
        self.calls += 1
        return SimpleNamespace(
            content=(
                ("Detailed evidence-grounded sentence " * 140)
                + "[E001] [E002] [E003] [E004] [E005] [E006]"
            )
        )


class _SlowReportLLM:
    active = 0
    max_active = 0

    def __init__(self) -> None:
        self.calls = 0

    async def ainvoke(self, messages, **kwargs):
        self.calls += 1
        type(self).active += 1
        type(self).max_active = max(type(self).max_active, type(self).active)
        try:
            await asyncio.sleep(0.01)
            return SimpleNamespace(
                content=(
                    "## Part 1\n"
                    "EVIDENCE_ITEM: E001 supports the first finding.\n"
                    "EVIDENCE_ITEM: E002 supports the second finding.\n"
                    "EVIDENCE_ITEM: E003 supports the third finding.\n"
                    "## Part 2\n"
                    "EVIDENCE_ITEM: E004 supports the fourth finding.\n"
                    "EVIDENCE_ITEM: E005 supports the fifth finding.\n"
                    + ("Concurrent report sentence " * 760)
                    + "[E001] [E002] [E003] [E004] [E005] [E006]"
                )
            )
        finally:
            type(self).active -= 1


class _GoodAugmentLLM:
    def __init__(self) -> None:
        self.calls = 0

    async def ainvoke(self, messages, **kwargs):
        self.calls += 1
        return SimpleNamespace(
            content=(
                "## Part 1\n"
                "EVIDENCE_ITEM: E001 supports the main revision priority.\n"
                "EVIDENCE_ITEM: E002 adds methodological constraints.\n"
                "EVIDENCE_ITEM: E003 clarifies implementation risk.\n"
                "## Part 2\n"
                "EVIDENCE_ITEM: E004 anchors the evaluation criteria.\n"
                "EVIDENCE_ITEM: E005 shows the reporting implications.\n"
                + ("Expanded evidence-grounded augmentation sentence " * 520)
                + "[E001] [E002] [E003] [E004] [E005] [E006]"
            )
        )


class _FailingReportLLM:
    def __init__(self) -> None:
        self.calls = 0

    async def ainvoke(self, messages, **kwargs):
        self.calls += 1
        raise RuntimeError("Upstream request failed")


class _HangingAugmentLLM:
    """Provider that never completes, used to exercise augmentation bounds."""

    def __init__(self) -> None:
        self.calls = 0

    async def ainvoke(self, messages, **kwargs):
        self.calls += 1
        await asyncio.sleep(60)
        return SimpleNamespace(content="unreachable")


class _GoodDraftLLM:
    def __init__(self) -> None:
        self.calls = 0

    async def ainvoke(self, messages, **kwargs):
        self.calls += 1
        return SimpleNamespace(
            content=(
                "# Evidence-Grounded Findings\n"
                "This draft contains a substantial evidence-grounded synthesis "
                "that can be parsed by downstream verifier and finalizer stages "
                "without repeating the empty primary provider response [E001]."
            )
        )


class _ReportFallbackRegistry:
    def __init__(self, primary, fallback) -> None:
        self.primary = primary
        self.fallback = fallback
        self.available_names = ["fallback", "primary"]
        self.stage_requirements = {
            "write_report": {
                "reasoning": 0.35,
                "long_context": 0.3,
                "structured_output": 0.25,
                "speed": 0.1,
            }
        }
        self._capability_scores = {
            "reasoning": {"primary": 100, "fallback": 80},
            "long_context": {"primary": 100, "fallback": 80},
            "structured_output": {"primary": 100, "fallback": 80},
            "speed": {"primary": 100, "fallback": 80},
        }

    def get(self, name):
        return self.fallback if name == "fallback" else self.primary

    def get_for_stage(self, stage):
        return self.primary

    def get_stage_provider_name(self, stage):
        return "primary"

    def get_fallback_chain(self, stage, *, exclude=None, custom_requirements=None):
        return [("fallback", self.fallback)]

    def match(self, requirements):
        return "primary"

    def match_instance(self, requirements):
        return self.primary


class _QueryFallbackRegistry:
    def __init__(self, primary, fallback) -> None:
        self.primary = primary
        self.fallback = fallback
        self.available_names = ["fallback", "primary"]
        self.stage_requirements = {
            "generate_query": {
                "grounding": 0.35,
                "reasoning": 0.35,
                "structured_output": 0.2,
                "speed": 0.1,
            }
        }
        self._capability_scores = {
            "grounding": {"primary": 100, "fallback": 80},
            "reasoning": {"primary": 100, "fallback": 80},
            "structured_output": {"primary": 100, "fallback": 80},
            "speed": {"primary": 100, "fallback": 80},
        }

    def get(self, name):
        return self.fallback if name == "fallback" else self.primary

    def get_for_stage(self, stage):
        return self.primary

    def get_stage_provider_name(self, stage):
        return "primary"

    def get_fallback_chain(self, stage, *, exclude=None, custom_requirements=None):
        return [("fallback", self.fallback)]

    def match(self, requirements, context=""):
        return "primary"

    def match_instance(self, requirements):
        return self.primary


class _ScoredReportRegistry:
    stage_requirements = {
        "write_report": {
            "reasoning": 0.35,
            "long_context": 0.3,
            "structured_output": 0.25,
            "speed": 0.1,
        }
    }

    def __init__(self) -> None:
        self.primary = _GoodReportLLM()
        self.available_names = ["stable", "reasoning_only"]
        self._capability_scores = {
            "reasoning": {"stable": 60, "reasoning_only": 100},
            "long_context": {"stable": 100, "reasoning_only": 0},
            "structured_output": {"stable": 100, "reasoning_only": 0},
            "speed": {"stable": 100, "reasoning_only": 0},
        }

    def get(self, name):
        return self.primary

    def get_fallback_chain(self, stage, *, exclude=None, custom_requirements=None):
        return []


class _MemoryExperience:
    def __init__(self) -> None:
        self.provider_failures = []

    def record_provider_failure(self, provider, node, error_type):
        self.provider_failures.append((provider, node, error_type))

    def get_provider_reliability(self, provider):
        return 1.0


class _ReportMemory:
    def __init__(self, hits=None) -> None:
        self.hits = list(hits or [])
        self.calls: list[tuple[str, int]] = []
        self.enhanced_calls = 0

    async def query(self, query: str, top_k: int):
        self.calls.append((query, top_k))
        return list(self.hits)

    async def query_enhanced(self, query: str, top_k: int):
        self.enhanced_calls += 1
        raise AssertionError("report workers must not issue enhanced RAG LLM calls")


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


def test_augmented_report_names_survive_workspace_projection() -> None:
    state = create_initial_workspace(
        run_id="run-augmented-report-projection-test",
        topic="topic",
        constraints="constraints",
    )
    state.update(project_node_update(
        state,
        {"augmented_reports": ["Perspective A", {"bad": True}, "Perspective B"]},
        node="report_augment",
    ))
    assert node_input_state(state)["augmented_reports"] == [
        "Perspective A",
        "Perspective B",
    ]
    patches = build_workspace_patches_from_update(
        state,
        {"augmented_reports": ["Perspective C"]},
        node="report_augment",
    )
    assert patches
    next_state = state
    for patch in patches:
        next_state.update(apply_workspace_patch(next_state, patch))
    assert node_input_state(next_state)["augmented_reports"] == ["Perspective C"]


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


def test_empty_report_projection_creates_issue_without_insight() -> None:
    state = create_initial_workspace(
        run_id="run-empty-report-issue-test",
        topic="topic",
        constraints="constraints",
    )
    state.update(project_node_update(
        state,
        {
            "perspectives": [{"name": "Evidence baseline"}],
            "reports": [{
                "perspective": "Evidence baseline",
                "text": "",
                "provider": "gemini",
                "failure": {
                    "type": "empty_response",
                    "provider": "gemini",
                    "message": "empty body",
                },
                "perspective_insight": {
                    "perspective": "Evidence baseline",
                    "key_findings": [],
                },
            }],
        },
        node="write_reports",
    ))
    assert not state["artifacts"]
    assert state["plan"]["perspective_insights"] == []
    assert any(
        issue["type"] == "report_generation_failed"
        and issue["metadata"]["provider"] == "gemini"
        for issue in state["issues"].values()
    )
    quality = compute_quality(
        state,
        state["quality"],
        issues=state["issues"],
        sections=state["sections"],
        evidence_links=state["evidence_links"],
    )
    assert "open_workspace_issues" in quality["blockers"]
    audit = build_attribution_audit(state, quality)
    assert audit["recommended_actions"][0] == "write_reports"


def test_empty_report_commit_creates_issue_patch(tmp_path: Path) -> None:
    state = create_initial_workspace(
        run_id="run-empty-report-commit-test",
        topic="topic",
        constraints="constraints",
    )
    store = _MemoryWorkspaceStore(state)
    logger = RunLogger(run_id="run-empty-report-commit-test", base_dir=tmp_path)
    config = {
        "configurable": {
            "thread_id": "run-empty-report-commit-test",
            "workspace_store": store,
            "logger": logger,
            "_workspace_model_selections": [{
                "stage": "write_report",
                "provider": "gemini",
                "requirements": {"reasoning": 0.7},
                "final_score": 90,
            }],
        }
    }

    async def _run() -> None:
        await _commit_update(
            state,
            config,
            {"reports": [{
                "perspective": "Evidence baseline",
                "text": "",
                "provider": "gemini",
                "failure": {
                    "type": "empty_response",
                    "provider": "gemini",
                    "message": "empty body",
                },
            }]},
            node="write_reports",
        )

    asyncio.run(_run())
    assert any(issue["type"] == "report_generation_failed" for issue in store.state["issues"].values())
    issue = next(issue for issue in store.state["issues"].values() if issue["type"] == "report_generation_failed")
    assert issue["metadata"]["provider"] == "gemini"
    lines = logger.model_writes_path.read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[0])
    assert record["stage"] == "write_reports"
    assert record["write_summary"]["op_types"] == ["create_issue"]


def test_successful_report_resolves_prior_generation_failure() -> None:
    state = create_initial_workspace(
        run_id="run-report-failure-resolve-test",
        topic="topic",
        constraints="constraints",
    )
    state.update(project_node_update(
        state,
        {
            "reports": [{
                "perspective": "Evidence baseline",
                "text": "",
                "provider": "gemini",
                "failure": {
                    "type": "empty_response",
                    "provider": "gemini",
                    "message": "empty body",
                },
            }]
        },
        node="write_reports",
    ))
    issue_id = next(
        iid for iid, issue in state["issues"].items()
        if issue["type"] == "report_generation_failed"
    )
    state["run"]["iteration"] = 1
    state.update(project_node_update(
        state,
        {
            "reports": [{
                "perspective": "Evidence baseline",
                "text": "Recovered report body with enough citations [E001] [E002] [E003].",
                "is_thin": False,
            }]
        },
        node="write_reports",
    ))
    assert state["issues"][issue_id]["status"] == "resolved"
    assert state["issues"][issue_id]["resolved_by"] == "write_reports"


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


def test_private_cot_streaming_llm_is_merged(tmp_path: Path) -> None:
    async def _run() -> None:
        logger = RunLogger(run_id="run-private-cot-stream-test", base_dir=tmp_path)
        llm = _StreamingPrivateCotLLM()
        response = await ainvoke_with_private_cot(
            llm,
            [SimpleNamespace(content="write a public answer")],
            stage="draft",
            agent="draft",
            config={"configurable": {"logger": logger, "workspace": {"version": 7}}},
            output_contract="public answer only",
        )
        assert response.content == "public streamed answer [E001]"
        assert llm.calls == 2
        cot_files = list(logger.private_cot_dir.glob("draft_draft_*.json"))
        assert len(cot_files) == 1
        cot_record = json.loads(cot_files[0].read_text(encoding="utf-8"))
        assert cot_record["private_cot"] == "secret streaming scratchpad"
        assert "secret streaming scratchpad" not in response.content

    asyncio.run(_run())


def test_astream_to_ai_message_handles_empty_stream() -> None:
    async def _run() -> None:
        response = await astream_to_ai_message(
            _EmptyStreamingLLM(),
            [SimpleNamespace(content="empty response")],
        )
        assert response.content == ""

    asyncio.run(_run())


def test_astream_to_ai_message_has_wall_clock_timeout() -> None:
    async def _run() -> None:
        loop = asyncio.get_running_loop()
        started = loop.time()
        try:
            await astream_to_ai_message(
                _HeartbeatStreamingLLM(),
                [SimpleNamespace(content="never-ending heartbeat stream")],
                hard_timeout_seconds=0.04,
                operation="heartbeat test",
            )
        except TimeoutError as exc:
            assert "heartbeat test exceeded" in str(exc)
        else:
            raise AssertionError("Expected wall-clock timeout")
        assert loop.time() - started < 0.5

    asyncio.run(_run())


def test_private_cot_timeout_does_not_block_final_call(tmp_path: Path) -> None:
    async def _run() -> None:
        logger = RunLogger(run_id="run-private-cot-timeout", base_dir=tmp_path)
        llm = _PrivateTimeoutThenFinalLLM()
        response = await ainvoke_with_private_cot(
            llm,
            [SimpleNamespace(content="write a public answer")],
            stage="draft",
            agent="draft",
            config={"configurable": {"logger": logger}},
            private_timeout_seconds=0.04,
            final_timeout_seconds=1,
        )

        assert response.content == "public answer after private timeout [E001]"
        assert llm.calls == 2
        cot_files = list(logger.private_cot_dir.glob("draft_draft_*.json"))
        assert len(cot_files) == 1
        record = json.loads(cot_files[0].read_text(encoding="utf-8"))
        assert any("hard timeout" in warning for warning in record["warnings"])

    asyncio.run(_run())


def test_gemini_search_llm_streams_sse_and_grounding_sources() -> None:
    async def _run() -> None:
        lines = [
            'data: {"candidates":[{"content":{"parts":[{"text":"Hello "}]}}]}',
            (
                'data: {"candidates":[{"content":{"parts":[{"text":"world"}]},'
                '"groundingMetadata":{"groundingChunks":[{"web":'
                '{"uri":"https://example.test/source","title":"Example"}}]}}]}'
            ),
        ]
        llm = GeminiSearchLLM("test-key", "https://generativelanguage.googleapis.com/v1", "gemini-test")
        client = _FakeGeminiStreamClient(lines)
        llm._client = client

        response = await llm.ainvoke([SimpleNamespace(type="human", content="hi")])

        assert response.content == "Hello world"
        assert response.additional_kwargs["grounding_sources"] == [{
            "url": "https://example.test/source",
            "title": "Example",
        }]
        assert client.requests[0]["url"].endswith(
            "/v1beta/models/gemini-test:streamGenerateContent?alt=sse"
        )

    asyncio.run(_run())


def test_gemini_native_stream_retries_connect_error() -> None:
    async def _run() -> None:
        async def _no_sleep(seconds):
            return None

        lines = [
            'data: {"candidates":[{"content":{"parts":[{"text":"Recovered"}]}}]}',
        ]
        llm = GeminiSearchLLM("test-key", "https://generativelanguage.googleapis.com/v1", "gemini-test")
        client = _FlakyGeminiStreamClient(lines)
        llm._client = client

        original_sleep = asyncio.sleep
        asyncio.sleep = _no_sleep
        try:
            response = await llm.ainvoke([SimpleNamespace(type="human", content="hi")])
        finally:
            asyncio.sleep = original_sleep

        assert response.content == "Recovered"
        assert client.calls == 2
        assert len(client.requests) == 1

    asyncio.run(_run())


def test_generate_query_primary_connect_error_falls_back() -> None:
    async def _run() -> None:
        async def _no_sleep(seconds):
            return None

        primary = _FailingQueryLLM()
        fallback = _GoodQueryLLM()
        registry = _QueryFallbackRegistry(primary, fallback)
        original_get_registry = researcher_module.get_registry
        original_model_get_registry = sys.modules["src.model_selection"].get_registry
        original_sleep = researcher_module.asyncio.sleep
        researcher_module.get_registry = lambda: registry
        sys.modules["src.model_selection"].get_registry = lambda: registry
        researcher_module.asyncio.sleep = _no_sleep
        experience = _MemoryExperience()
        logger = _MemoryLogger()
        try:
            result = await researcher_module.generate_query_node(
                {
                    "topic": "resilient multi agent research",
                    "constraints": "avoid live network",
                    "direction_context": "",
                    "perspective": {"name": "Search reliability", "provider": "primary"},
                },
                {
                    "configurable": {
                        "experience": experience,
                        "logger": logger,
                        "disable_private_cot": True,
                    }
                },
            )
        finally:
            researcher_module.get_registry = original_get_registry
            sys.modules["src.model_selection"].get_registry = original_model_get_registry
            researcher_module.asyncio.sleep = original_sleep

        query = result["queries"][0]
        assert query["provider"] == "fallback"
        assert query["selected_provider"] == "primary"
        assert "provider fallback query generation" in query["text"]
        assert len(query["text"].splitlines()) == 3
        assert query["provider_diagnostics"]["fallback_used"] is True
        assert primary.calls == 2
        assert fallback.calls == 1
        assert any(
            item == ("primary", "generate_query", "ConnectError")
            for item in experience.provider_failures
        )

    asyncio.run(_run())


def test_generate_query_all_providers_fail_uses_deterministic_fallback() -> None:
    async def _run() -> None:
        async def _no_sleep(seconds):
            return None

        primary = _FailingQueryLLM()
        fallback = _FailingQueryLLM()
        registry = _QueryFallbackRegistry(primary, fallback)
        original_get_registry = researcher_module.get_registry
        original_model_get_registry = sys.modules["src.model_selection"].get_registry
        original_sleep = researcher_module.asyncio.sleep
        researcher_module.get_registry = lambda: registry
        sys.modules["src.model_selection"].get_registry = lambda: registry
        researcher_module.asyncio.sleep = _no_sleep
        try:
            result = await researcher_module.generate_query_node(
                {
                    "topic": "provider outage fallback planning",
                    "constraints": "continue without live network",
                    "direction_context": "",
                    "perspective": {
                        "name": "Search reliability",
                        "provider": "primary",
                        "query_guidance": "adapter coverage",
                    },
                },
                {"configurable": {"disable_private_cot": True}},
            )
        finally:
            researcher_module.get_registry = original_get_registry
            sys.modules["src.model_selection"].get_registry = original_model_get_registry
            researcher_module.asyncio.sleep = original_sleep

        query = result["queries"][0]
        lines = query["text"].splitlines()
        assert query["provider"] == "deterministic_fallback"
        assert query["failure"]["type"] == "ConnectError"
        assert len(lines) == 3
        assert all(len(line) >= 10 for line in lines)
        assert primary.calls == 2
        assert fallback.calls == 1

    asyncio.run(_run())


def test_generate_queries_worker_provider_failure_commits_fallback_query() -> None:
    async def _run() -> None:
        async def _fake_generate_query_node(worker_state, config):
            perspective = worker_state["perspective"]
            if perspective["name"] == "Broken":
                raise httpx.ConnectError("proxy connect failed")
            return {
                "queries": [{
                    "perspective": perspective["name"],
                    "text": "stable worker generated query",
                    "provider": "primary",
                }]
            }

        original_generate_query_node = graph_module.generate_query_node
        graph_module.generate_query_node = _fake_generate_query_node
        state = create_initial_workspace(
            run_id="run-generate-query-worker-fallback",
            topic="provider outage fallback planning",
            constraints="continue without live network",
        )
        state["plan"]["perspectives"] = [
            {"name": "Stable", "provider": "primary"},
            {"name": "Broken", "provider": "primary"},
        ]
        logger = _MemoryLogger()
        try:
            result_state = await graph_module._generate_queries_node(
                state,
                {
                    "configurable": {
                        "logger": logger,
                        "disable_private_cot": True,
                    }
                },
            )
        finally:
            graph_module.generate_query_node = original_generate_query_node

        queries = node_input_state(result_state)["queries"]
        assert len(queries) == 2
        broken = next(query for query in queries if query["perspective_id"] == "Broken")
        assert broken["metadata"]["provider"] == "deterministic_fallback"
        assert broken["metadata"]["failure"]["type"] == "ConnectError"
        assert len(broken["text"].splitlines()) == 3
        assert any(
            args[:2] == ("generate_queries", "warning")
            and kwargs.get("perspective") == "Broken"
            for args, kwargs in logger.events
        )

    asyncio.run(_run())


def test_write_report_empty_primary_falls_back() -> None:
    async def _run() -> None:
        primary = _EmptyReportLLM()
        fallback = _GoodReportLLM()
        registry = _ReportFallbackRegistry(primary, fallback)
        original_get_registry = researcher_module.get_registry
        original_model_get_registry = sys.modules["src.model_selection"].get_registry
        researcher_module.get_registry = lambda: registry
        sys.modules["src.model_selection"].get_registry = lambda: registry
        experience = _MemoryExperience()
        memory = _ReportMemory([{
            "id": "injected-memory",
            "text": "Injected workspace knowledge",
            "metadata": {"source": "test"},
            "score": 0.9,
        }])
        logger = _MemoryLogger()
        try:
            result = await researcher_module.write_report_node(
                {
                    "topic": "topic",
                    "constraints": "constraints",
                    "direction_context": "",
                    "sources": [],
                    "evidence_table": [{"eid": "E001"}, {"eid": "E002"}, {"eid": "E003"}],
                    "perspective": {"name": "Evidence baseline", "provider": "primary"},
                },
                {
                    "configurable": {
                        "experience": experience,
                        "memory": memory,
                        "logger": logger,
                        "disable_private_cot": True,
                    }
                },
            )
        finally:
            researcher_module.get_registry = original_get_registry
            sys.modules["src.model_selection"].get_registry = original_model_get_registry
        report = result["reports"][0]
        assert report["text"]
        assert report["provider"] == "fallback"
        assert report["selected_provider"] == "primary"
        assert report["perspective_insight"]["perspective"] == "Evidence baseline"
        assert report["provider_diagnostics"]["fallback_used"] is True
        assert primary.calls == 2
        assert fallback.calls == 1
        assert len(memory.calls) == 1
        assert memory.calls[0][1] == 3
        assert memory.enhanced_calls == 0
        assert not hasattr(researcher_module, "memory_query_enhanced")
        assert ("primary", "write_report", "empty_response") in experience.provider_failures
        assert any(
            args[:2] == ("llm_call", "empty_response")
            for args, _kwargs in logger.events
        )

    asyncio.run(_run())


def test_write_report_blends_stage_and_perspective_requirements() -> None:
    async def _run() -> None:
        registry = _ScoredReportRegistry()
        original_get_registry = researcher_module.get_registry
        original_model_get_registry = sys.modules["src.model_selection"].get_registry
        researcher_module.get_registry = lambda: registry
        sys.modules["src.model_selection"].get_registry = lambda: registry
        memory = _ReportMemory()
        workspace = create_initial_workspace(
            run_id="run-write-report-requirements",
            topic="topic",
            constraints="constraints",
            project_config={
                "model_policy": {
                    "stage_requirements": {
                        "write_report": {
                            "reasoning": 0.35,
                            "long_context": 0.3,
                            "structured_output": 0.25,
                            "speed": 0.1,
                        }
                    }
                }
            },
        )
        logger = _MemoryLogger()
        try:
            result = await researcher_module.write_report_node(
                {
                    "topic": "topic",
                    "constraints": "constraints",
                    "direction_context": "",
                    "sources": [],
                    "evidence_table": [{"eid": "E001"}, {"eid": "E002"}, {"eid": "E003"}],
                    "perspective": {
                        "name": "Evidence baseline",
                        "provider": "reasoning_only",
                        "requirements": {"reasoning": 1.0},
                    },
                },
                {
                    "configurable": {
                        "workspace": workspace,
                        "memory": memory,
                        "logger": logger,
                        "disable_private_cot": True,
                    }
                },
            )
        finally:
            researcher_module.get_registry = original_get_registry
            sys.modules["src.model_selection"].get_registry = original_model_get_registry

        report = result["reports"][0]
        assert report["provider"] == "stable"
        assert report["selection_requirements"]["reasoning"] < 1.0
        assert report["selection_requirements"]["long_context"] > 0

    asyncio.run(_run())


def test_write_reports_limits_concurrency_and_summarizes_provider_diagnostics() -> None:
    async def _run() -> None:
        primary = _SlowReportLLM()
        fallback = _GoodReportLLM()
        _SlowReportLLM.active = 0
        _SlowReportLLM.max_active = 0
        registry = _ReportFallbackRegistry(primary, fallback)
        original_get_registry = researcher_module.get_registry
        original_model_get_registry = sys.modules["src.model_selection"].get_registry
        researcher_module.get_registry = lambda: registry
        sys.modules["src.model_selection"].get_registry = lambda: registry
        memory = _ReportMemory()
        state = create_initial_workspace(
            run_id="run-write-report-concurrency",
            topic="topic",
            constraints="constraints",
            project_config={"model_policy": {"write_report_max_concurrency": 2}},
        )
        state["plan"]["perspectives"] = [
            {"name": f"Perspective {idx}", "provider": "primary"}
            for idx in range(4)
        ]
        state["evidence"]["table"] = [
            {"eid": "E001"},
            {"eid": "E002"},
            {"eid": "E003"},
            {"eid": "E004"},
            {"eid": "E005"},
            {"eid": "E006"},
        ]
        logger = _MemoryLogger()
        try:
            await graph_module._write_reports_node(
                state,
                {
                    "configurable": {
                        "memory": memory,
                        "logger": logger,
                        "disable_private_cot": True,
                    }
                },
            )
        finally:
            researcher_module.get_registry = original_get_registry
            sys.modules["src.model_selection"].get_registry = original_model_get_registry

        assert _SlowReportLLM.max_active <= 2
        assert any(
            args[:2] == ("write_reports", "ok")
            and kwargs.get("max_concurrency") == 2
            and kwargs.get("total_reports") == 4
            for args, kwargs in logger.events
        )

    asyncio.run(_run())


def test_write_reports_worker_timeout_does_not_block_batch() -> None:
    async def _run() -> None:
        original_write_report = graph_module.write_report_node

        async def fake_write_report(state, config):
            perspective = state["perspective"]["name"]
            if perspective == "Hung report":
                await asyncio.sleep(60)
            text = (
                "## Part 1\n"
                + "EVIDENCE_ITEM: grounded finding.\n" * 6
                + "Detailed report evidence analysis " * 800
                + "[E001] [E002] [E003] [E004] [E005] [E006]\n"
                + "## Part 2\n"
            )
            return {"reports": [{
                "perspective": perspective,
                "text": text,
                "word_count": 3200,
                "eid_count": 6,
                "is_thin": False,
                "provider": "test",
            }]}

        state = create_initial_workspace(
            run_id="run-write-report-worker-timeout",
            topic="topic",
            constraints="constraints",
            project_config={
                "model_policy": {
                    "write_report_max_concurrency": 2,
                    "write_report_timeout_seconds": 0.04,
                }
            },
        )
        state["plan"]["perspectives"] = [
            {"name": "Hung report", "provider": "test"},
            {"name": "Good report", "provider": "test"},
        ]
        logger = _MemoryLogger()
        started = asyncio.get_running_loop().time()
        graph_module.write_report_node = fake_write_report
        try:
            result = await graph_module._write_reports_node(
                state,
                {"configurable": {"logger": logger}},
            )
        finally:
            graph_module.write_report_node = original_write_report

        assert asyncio.get_running_loop().time() - started < 0.8
        assert any(
            args[:2] == ("write_report_worker", "error")
            and kwargs.get("perspective") == "Hung report"
            for args, kwargs in logger.events
        )
        assert any(
            args[:2] == ("write_reports", "warning")
            and kwargs.get("failed_reports") == ["Hung report"]
            and kwargs.get("total_reports") == 2
            for args, kwargs in logger.events
        )

    asyncio.run(_run())


def test_write_reports_augmentation_budget_does_not_consume_graph_turn() -> None:
    """A slow depth-repair pass must leave the committed reports resumable."""
    async def _run() -> None:
        original_write_report = graph_module.write_report_node
        original_augment = graph_module.report_augment_node

        async def fake_write_report(state, config):
            perspective = state["perspective"]["name"]
            # Long enough to trigger the depth gate, but intentionally missing
            # EVIDENCE_ITEM markers so augmentation is scheduled.
            text = (
                "## Part 1\n"
                + "Detailed report evidence analysis " * 720
                + "[E001] [E002] [E003] [E004] [E005] [E006]\n"
                + "## Part 2\n"
            )
            return {"reports": [{
                "perspective": perspective,
                "text": text,
                "word_count": 3200,
                "eid_count": 6,
                "is_thin": False,
                "provider": "test",
            }]}

        async def fake_augment(state, config):
            # This simulates an adapter that ignores cancellation.  The outer
            # write_reports budget must convert it into a marker update.
            await asyncio.sleep(60)
            return {"augmented_reports": ["never"]}

        state = create_initial_workspace(
            run_id="run-write-report-augment-budget",
            topic="topic",
            constraints="constraints",
            project_config={
                "model_policy": {
                    "write_report_max_concurrency": 1,
                    "write_report_timeout_seconds": 0.01,
                }
            },
        )
        state["plan"]["perspectives"] = [
            {"name": "Thin report", "provider": "test"},
        ]
        logger = _MemoryLogger()
        graph_module.write_report_node = fake_write_report
        graph_module.report_augment_node = fake_augment
        started = asyncio.get_running_loop().time()
        try:
            result = await graph_module._write_reports_node(
                state,
                {
                    "configurable": {
                        "logger": logger,
                        "stage_timeout_seconds": {"write_reports": 0.2},
                    }
                },
            )
        finally:
            graph_module.write_report_node = original_write_report
            graph_module.report_augment_node = original_augment

        assert asyncio.get_running_loop().time() - started < 0.8
        flat = node_input_state(result)
        assert flat["reports"][0]["perspective"] == "Thin report"
        assert "Thin report" in flat.get("augmented_reports", [])
        assert any(
            args[:2] == ("report_augment", "error")
            for args, _kwargs in logger.events
        ) or any(
            args[:2] == ("report_augment", "warning")
            for args, _kwargs in logger.events
        )

    asyncio.run(_run())


def test_review_worker_timeout_commits_degraded_reviews() -> None:
    """A stalled review fan-out must return artifacts before the parent deadline."""
    async def _run() -> None:
        original_review = graph_module.run_review_node

        async def fake_review(state, config):
            await asyncio.sleep(60)
            return {"reviews": [{
                "angle": state["review_angle"]["name"],
                "text": "unreachable review",
            }]}

        state = create_initial_workspace(
            run_id="run-review-worker-timeout",
            topic="topic",
            constraints="constraints",
            project_config={
                "model_policy": {"review_worker_timeout_seconds": 0.04},
            },
        )
        state["plan"]["review_angles"] = [
            {"name": "Evidence Review", "focus": "citations"},
            {"name": "Completeness Review", "focus": "coverage"},
        ]
        logger = _MemoryLogger()
        started = asyncio.get_running_loop().time()
        graph_module.run_review_node = fake_review
        try:
            result = await graph_module._review_node(
                state,
                {
                    "configurable": {
                        "logger": logger,
                        "stage_timeout_seconds": {"review": 0.1},
                    },
                },
            )
        finally:
            graph_module.run_review_node = original_review

        assert asyncio.get_running_loop().time() - started < 0.8
        flat = node_input_state(result)
        assert len(flat["reviews"]) == 2
        assert result["control"]["last_action"] == "review"
        assert result["run"]["iteration"] == 1
        assert any(
            isinstance(issue, dict)
            and issue.get("type") == "review_generation_failed"
            for issue in result.get("issues", {}).values()
        )
        assert any(
            args[:2] == ("review", "warning")
            and kwargs.get("failed_workers") == 2
            for args, kwargs in logger.events
        )

    asyncio.run(_run())


def _thin_report_state() -> dict[str, Any]:
    return {
        "reports": [{
            "perspective": "Evidence baseline",
            "text": "Thin report [E001].",
            "word_count": 3,
            "eid_count": 1,
            "is_thin": True,
            "provider": "primary",
        }],
        "augmented_reports": [],
        "evidence_table": [
            {"eid": "E001", "title": "Evidence 1", "snippet": "First evidence."},
            {"eid": "E002", "title": "Evidence 2", "snippet": "Second evidence."},
            {"eid": "E003", "title": "Evidence 3", "snippet": "Third evidence."},
            {"eid": "E004", "title": "Evidence 4", "snippet": "Fourth evidence."},
            {"eid": "E005", "title": "Evidence 5", "snippet": "Fifth evidence."},
            {"eid": "E006", "title": "Evidence 6", "snippet": "Sixth evidence."},
        ],
    }


def test_report_augment_primary_failure_falls_back() -> None:
    async def _run() -> None:
        primary = _FailingReportLLM()
        fallback = _GoodAugmentLLM()
        registry = _ReportFallbackRegistry(primary, fallback)
        original_get_registry = depth_gate_module.get_registry
        depth_gate_module.get_registry = lambda: registry
        experience = _MemoryExperience()
        logger = _MemoryLogger()
        try:
            result = await depth_gate_module.report_augment_node(
                _thin_report_state(),
                {
                    "configurable": {
                        "experience": experience,
                        "logger": logger,
                        "disable_private_cot": True,
                    }
                },
            )
        finally:
            depth_gate_module.get_registry = original_get_registry

        assert result["augmented_reports"] == ["Evidence baseline"]
        report = result["reports"][0]
        assert report["provider"] == "fallback"
        assert report["selected_provider"] == "primary"
        assert report["is_thin"] is False
        assert primary.calls == 2
        assert fallback.calls == 1
        assert any(
            args[:2] == ("llm_call", "ok")
            and kwargs.get("stage_name") == "report_augment"
            and kwargs.get("provider") == "fallback"
            for args, kwargs in logger.events
        )

    asyncio.run(_run())


def test_report_augment_all_providers_fail_keeps_original_report() -> None:
    async def _run() -> None:
        primary = _FailingReportLLM()
        fallback = _FailingReportLLM()
        registry = _ReportFallbackRegistry(primary, fallback)
        original_get_registry = depth_gate_module.get_registry
        depth_gate_module.get_registry = lambda: registry
        experience = _MemoryExperience()
        logger = _MemoryLogger()
        state = _thin_report_state()
        try:
            result = await depth_gate_module.report_augment_node(
                state,
                {
                    "configurable": {
                        "experience": experience,
                        "logger": logger,
                        "disable_private_cot": True,
                    }
                },
            )
        finally:
            depth_gate_module.get_registry = original_get_registry

        assert result == {"augmented_reports": ["Evidence baseline"]}
        assert state["reports"][0]["text"] == "Thin report [E001]."
        assert primary.calls == 2
        assert fallback.calls == 1
        assert ("fallback", "report_augment", "RuntimeError") in experience.provider_failures
        assert any(
            args[:2] == ("report_augment", "warning")
            and kwargs.get("report") == "Evidence baseline"
            for args, kwargs in logger.events
        )

    asyncio.run(_run())


def test_report_augment_timeout_keeps_original_and_returns_promptly() -> None:
    async def _run() -> None:
        primary = _HangingAugmentLLM()
        fallback = _HangingAugmentLLM()
        registry = _ReportFallbackRegistry(primary, fallback)
        original_get_registry = depth_gate_module.get_registry
        depth_gate_module.get_registry = lambda: registry
        logger = _MemoryLogger()
        started = asyncio.get_running_loop().time()
        try:
            result = await depth_gate_module.report_augment_node(
                _thin_report_state(),
                {
                    "configurable": {
                        "logger": logger,
                        "disable_private_cot": True,
                        "report_augment_timeout_seconds": 0.05,
                        "report_augment_stage_timeout_seconds": 0.1,
                    }
                },
            )
        finally:
            depth_gate_module.get_registry = original_get_registry

        assert asyncio.get_running_loop().time() - started < 0.8
        assert result["augmented_reports"] == ["Evidence baseline"]
        assert "reports" not in result
        assert primary.calls >= 1
        assert any(
            args[:2] == ("report_augment", "warning")
            and kwargs.get("report") == "Evidence baseline"
            for args, kwargs in logger.events
        )

    asyncio.run(_run())


def test_report_augment_empty_primary_falls_back() -> None:
    async def _run() -> None:
        primary = _EmptyReportLLM()
        fallback = _GoodAugmentLLM()
        registry = _ReportFallbackRegistry(primary, fallback)
        original_get_registry = depth_gate_module.get_registry
        depth_gate_module.get_registry = lambda: registry
        experience = _MemoryExperience()
        logger = _MemoryLogger()
        try:
            result = await depth_gate_module.report_augment_node(
                _thin_report_state(),
                {
                    "configurable": {
                        "experience": experience,
                        "logger": logger,
                        "disable_private_cot": True,
                    }
                },
            )
        finally:
            depth_gate_module.get_registry = original_get_registry

        assert result["reports"][0]["provider"] == "fallback"
        assert primary.calls == 2
        assert fallback.calls == 1
        assert ("primary", "report_augment", "empty_response") in experience.provider_failures
        assert any(
            args[:2] == ("llm_call", "empty_response")
            and kwargs.get("stage_name") == "report_augment"
            for args, kwargs in logger.events
        )

    asyncio.run(_run())


def _draft_test_state() -> dict[str, Any]:
    report_text = (
        "The manuscript has a theory-contribution risk because the distinction "
        "between supportive and dependent AI use needs stronger conceptual "
        "grounding and clearer operationalization [E001]. The method section "
        "also needs manipulation checks, measurement validity evidence, and "
        "a transparent explanation of mixed-methods integration [E002]. "
        "Revision should separate must-fix design problems from expression-level "
        "polishing so the final checklist is actionable for journal submission [E003]."
    )
    return {
        "topic": "Generative AI programming education SSCI review",
        "constraints": "Produce a submission-readiness revision checklist.",
        "direction_context": "",
        "memory_hits": [],
        "deep_analysis": (
            "Cross-perspective analysis identifies theory, method, citation, "
            "and academic-writing risks that must be reconciled before finalization [E001] [E002]."
        ),
        "reports": [{
            "perspective": "Theory and method review",
            "text": report_text,
        }],
        "evidence_table": [
            {"eid": "E001", "title": "Theory source", "snippet": "AI learning theory."},
            {"eid": "E002", "title": "Method source", "snippet": "Quasi-experimental validity."},
            {"eid": "E003", "title": "Writing source", "snippet": "Revision checklist."},
        ],
        "routing_signals": {},
        "interaction_brief": [],
        "insight_ledger": [],
    }


def test_draft_empty_primary_falls_back() -> None:
    async def _run() -> None:
        primary = _EmptyReportLLM()
        fallback = _GoodDraftLLM()
        registry = _ReportFallbackRegistry(primary, fallback)
        original_get_registry = planner_module.get_registry
        original_get_prompt = planner_module.get_prompt
        planner_module.get_registry = lambda: registry
        planner_module.get_prompt = lambda _name: (
            "{topic}\n{constraints}\n{deep_analysis}\n{all_reports}\n{evidence_table}"
        )
        experience = _MemoryExperience()
        logger = _MemoryLogger()
        try:
            result = await planner_module.draft_node(
                _draft_test_state(),
                {
                    "configurable": {
                        "experience": experience,
                        "logger": logger,
                        "disable_private_cot": True,
                    }
                },
            )
        finally:
            planner_module.get_registry = original_get_registry
            planner_module.get_prompt = original_get_prompt
        assert result["draft"].startswith("# Evidence-Grounded Findings")
        assert fallback.calls == 1
        assert primary.calls == 3
        assert ("primary", "draft", "empty_response") in experience.provider_failures

    asyncio.run(_run())


def test_draft_all_empty_providers_uses_deterministic_fallback() -> None:
    async def _run() -> None:
        primary = _EmptyReportLLM()
        fallback = _EmptyReportLLM()
        registry = _ReportFallbackRegistry(primary, fallback)
        original_get_registry = planner_module.get_registry
        original_get_prompt = planner_module.get_prompt
        planner_module.get_registry = lambda: registry
        planner_module.get_prompt = lambda _name: (
            "{topic}\n{constraints}\n{deep_analysis}\n{all_reports}\n{evidence_table}"
        )
        logger = _MemoryLogger()
        try:
            result = await planner_module.draft_node(
                _draft_test_state(),
                {
                    "configurable": {
                        "logger": logger,
                        "disable_private_cot": True,
                    }
                },
            )
        finally:
            planner_module.get_registry = original_get_registry
            planner_module.get_prompt = original_get_prompt
        draft = result["draft"]
        assert "# Evidence-Grounded Findings" in draft
        assert "# Revision Priorities" in draft
        assert "[E001]" in draft
        assert "returned no usable content" in draft
        assert primary.calls == 3
        assert fallback.calls == 1
        assert any(
            args[:2] == ("draft_fallback", "warning")
            for args, _kwargs in logger.events
        )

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
        # On Windows sqlite3's transaction context alone can leave the DB locked.
        moved = store.db_path.with_suffix(".moved")
        store.db_path.rename(moved)
        moved.rename(store.db_path)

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


def test_report_depth_gate_warning_routes_to_augment() -> None:
    async def _run() -> None:
        logger = _MemoryLogger()
        report = (
            "This report is long enough for legacy policy thresholds but lacks "
            "the explicit EVIDENCE_ITEM accountability lines required by the "
            "depth gate. "
            + ("analysis detail " * 110)
            + "[E001] [E002] [E003] [E004] [E005] [E006]"
        )
        state = {
            "reports": [{"perspective": "Depth mismatch", "text": report}],
            "evidence_table": [{"eid": "E001", "source_tier": "academic"}],
            "augmented_reports": [],
        }
        update = await report_depth_gate_node(
            state,
            {"configurable": {"logger": logger}},
        )
        routed_state = {**state, **update}
        assert update["routing_signals"]["has_thin_reports"] is True
        assert depth_gate_router(routed_state) == "report_augment"
        assert any(
            args[:2] == ("report_depth_gate", "warning")
            for args, _kwargs in logger.events
        )

    asyncio.run(_run())


def test_degraded_report_does_not_reenter_augmentation_loop() -> None:
    async def _run() -> None:
        logger = _MemoryLogger()
        state = {
            "reports": [{
                "perspective": "Provider outage",
                "text": "short fallback [E001]",
                "degraded": True,
            }],
            "evidence_table": [{"eid": "E001", "source_tier": "web"}],
            "augmented_reports": [],
        }
        update = await report_depth_gate_node(
            state,
            {"configurable": {"logger": logger}},
        )
        routed_state = {**state, **update}
        assert update["routing_signals"]["has_thin_reports"] is False
        assert depth_gate_router(routed_state) == "memory"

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

    long_claim = "The documented queue delay was 27.5 milliseconds " + (
        "under the signed procedure with the recorded operating conditions " * 8
    ) + "and applies only to the validation drill [E003]."
    follow_up = "A possible next step is to sample production traffic before drawing conclusions."
    entries = _extract_claims_from_draft(f"# Timing\n\n{long_claim} {follow_up}")
    assert entries[0]["text"] == long_claim
    assert entries[0]["evidence_ids"] == ["E003"]
    assert all(not entry["evidence_ids"] for entry in entries[1:])
    many = "\n".join(f"- Volume of sample {i} was recorded as {i} items [E001]." for i in range(45))
    assert len(_extract_claims_from_draft(many)) == 45


def test_verifier_places_stable_evidence_before_batch_claims() -> None:
    claims = _extract_claims_from_draft("The drill measured 46 days [E002]. The delay was 27 ms [E001].")
    evidence = [
        {"eid": "E001", "title": "Queue audit", "extracted_text": "The delay was 27 ms."},
        {"eid": "E002", "title": "Retention record", "extracted_text": "The drill measured 46 days."},
    ]
    first = _build_batch_prompt("Synthetic drill", claims, evidence)
    second = _build_batch_prompt("Synthetic drill", list(reversed(claims)), evidence)
    assert first != second
    prefix = first.split("Claims JSON:\n", 1)[0]
    assert second.startswith(prefix)
    assert "Queue audit" in prefix and "Retention record" in prefix

    batches = _extract_claims_from_draft(
        "The audit found a 27 ms delay [E001] [E002]. The audit reported a retention period [E001] [E003]."
    )
    evidence.append({"eid": "E003", "title": "Retention policy", "extracted_text": "The records are retained for 46 days."})
    shared = _shared_batch_evidence(batches, evidence, batch_size=1)
    assert [item["eid"] for item in shared] == ["E001"]
    first = _build_batch_prompt("Synthetic drill", batches[:1], evidence, shared_evidence=shared)
    second = _build_batch_prompt("Synthetic drill", batches[1:], evidence, shared_evidence=shared)
    prefix = first.split("Claims JSON:\n", 1)[0]
    assert second.startswith(prefix)
    assert "Queue audit" in prefix and "Retention record" not in prefix
    assert first.count("Queue audit") == second.count("Queue audit") == 1
    assert "Retention record" in first and "Retention policy" in second


def test_cooldown_does_not_commit_verification_or_review_failures() -> None:
    async def run() -> None:
        draft = "Queue delay was 27 milliseconds during the drill [E001]. Retention was 46 days [E002]."
        state = create_initial_workspace(run_id="run-cooldown-checkpoint", topic="drill", constraints="local evidence")
        state.update(project_node_update(state, {"draft": draft}, node="draft"))
        progress = _new_progress(
            claims=_extract_claims_from_draft(draft),
            draft_fingerprint=_draft_fingerprint(draft), batch_size=1, complete=False,
        )
        progress = _merge_batch_verdicts(progress, [{"claim_id": "C001", "verdict": "SUPPORTED"}], batch_index=0)
        state.update(project_node_update(state, {"verification_state": progress}, node="verify"))
        config = {"configurable": {}}
        blocked = AsyncMock(side_effect=GatewayRateLimitError(60))
        with (
            patch("src.agents.providers.get_registry", return_value=object()),
            patch("src.model_selection.select_llm_for_stage", return_value={"llm": object(), "provider": "offline"}),
            patch("src.agents.verifier._invoke_batch_with_retry", blocked),
        ):
            try:
                await graph_module._safe_custom_stage(state, config, "verify_draft", graph_module._verify_draft_node)
            except GatewayRateLimitError:
                pass
            else:
                raise AssertionError("Cooling down must preserve the pending batch")
        assert state["plan"]["verification_state"]["next_batch_index"] == 1
        assert [claim["claim_id"] for claim in blocked.await_args.args[1]] == ["C002"]
        assert not state["issues"]

        with patch("src.graph.run_review_node", AsyncMock(side_effect=GatewayRateLimitError(60))):
            try:
                await graph_module._safe_custom_stage(state, config, "review", graph_module._review_node)
            except GatewayRateLimitError:
                pass
            else:
                raise AssertionError("Cooling down must preserve the pending review")
        assert not state["issues"]

        merged = _merge_batch_verdicts(progress, [{"claim_id": "C002", "verdict": "UNVERIFIED"}], batch_index=1)
        assert merged["processed_count"] == 2
        assert merged["verified_count"] == 1
        assert merged["unverified_count"] == 1

    asyncio.run(run())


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
                {"eid": "E001", "source_tier": "web", "url_verified": True},
                {"eid": "E002", "source_tier": "web", "url_verified": True},
                {"eid": "E003", "source_tier": "web", "url_verified": True},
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
        },
        node="draft",
    ))
    state = asyncio.run(_commit_update(
        state,
        {},
        {
            "verification_state": progress,
            "verification_report": progress["summary"],
        },
        node="verify",
    ))
    assert state["quality"]["has_verification"] is True
    assert state["quality"]["verification_complete"] is True
    assert "incomplete_verification" not in state["quality"]["blockers"]
    assert "open_workspace_issues" not in state["quality"]["blockers"]
    assert node_input_state(state)["verification_report"] == progress["summary"]


def test_partial_verification_batch_does_not_advance_global_iteration() -> None:
    state = create_initial_workspace(run_id="run-verification-budget-test", topic="topic", constraints="constraints")
    update = complete_action(state, "verify_draft", advance_iteration=False)
    assert update["run"]["iteration"] == 0
    assert update["control"]["budget"]["verification_batches"] == 1
    update = complete_action({**state, **update}, "verify_draft", advance_iteration=True)
    assert update["run"]["iteration"] == 1
    assert update["control"]["budget"]["verification_batches"] == 2


def test_verification_batch_budget_resets_for_new_draft_fingerprint() -> None:
    state = create_initial_workspace(run_id="run-verification-fingerprint-budget-test", topic="topic", constraints="constraints")
    old_fingerprint = _draft_fingerprint("Original claim [E001].")
    new_fingerprint = _draft_fingerprint("Revised claim [E001].")
    state["control"]["budget"]["verification_batches"] = 12
    state["control"]["budget"]["verification_fingerprint"] = old_fingerprint
    state["plan"]["verification_state"] = {
        "mode": "claim_batch",
        "complete": False,
        "claim_count": 2,
        "verified_count": 1,
        "draft_fingerprint": new_fingerprint,
    }
    update = complete_action(state, "verify_draft", advance_iteration=False)
    assert update["control"]["budget"]["verification_fingerprint"] == new_fingerprint
    assert update["control"]["budget"]["verification_batches"] == 1

    next_state = {**state, **update}
    update = complete_action(next_state, "verify_draft", advance_iteration=False)
    assert update["control"]["budget"]["verification_fingerprint"] == new_fingerprint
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
                {"eid": "E001", "source_tier": "web", "url_verified": True},
                {"eid": "E002", "source_tier": "web", "url_verified": True},
                {"eid": "E003", "source_tier": "web", "url_verified": True},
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
                {"eid": "E001", "source_tier": "web", "url_verified": True},
                {"eid": "E002", "source_tier": "web", "url_verified": True},
                {"eid": "E003", "source_tier": "web", "url_verified": True},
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


def test_reviewed_verification_blockers_require_draft_revision() -> None:
    state = create_initial_workspace(run_id="run-reviewed-verification-blockers-test", topic="topic", constraints="constraints")
    draft = "Draft body cites [E001]."
    state.update(project_node_update(
        state,
        {
            "perspectives": [{"name": "Perspective A"}],
            "review_angles": [{"name": "Evidence Review"}, {"name": "Decision Review"}],
            "queries": [{"perspective": "Perspective A", "text": "query"}],
            "evidence_table": [
                {"eid": "E001", "url": "https://example.com/1", "source_tier": "web", "url_verified": True},
                {"eid": "E002", "url": "https://example.com/2", "source_tier": "web", "url_verified": True},
                {"eid": "E003", "url": "https://example.com/3", "source_tier": "web", "url_verified": True},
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
    assert state["quality"]["open_blocker_count"] == 1
    assert "open_workspace_issues" in state["quality"]["blockers"]
    actions = _allowed_actions(state, state["quality"])
    assert "draft" in actions
    assert "finalize" not in actions


def test_max_iterations_revise_reviewed_verification_blockers() -> None:
    state = create_initial_workspace(
        run_id="run-max-iteration-reviewed-verification-blockers-test",
        topic="topic",
        constraints="constraints",
        max_iterations=1,
    )
    state["run"]["iteration"] = 1
    state["control"]["last_action"] = "review"
    draft = "Draft body cites [E001]."
    state.update(project_node_update(
        state,
        {
            "perspectives": [{"name": "Perspective A"}],
            "review_angles": [{"name": "Evidence Review"}, {"name": "Decision Review"}],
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
            "draft": draft,
            "reviews": [
                {"angle": "Evidence Review", "text": "review one"},
                {"angle": "Decision Review", "text": "review two"},
            ],
        },
        node="test",
    ))
    progress = _new_progress(
        claims=_extract_claims_from_draft(draft),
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
                "verdict": "UNVERIFIED",
                "evidence_ids": ["E001"],
                "reason": "Evidence is insufficient to fully verify the claim.",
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
    assert state["quality"]["open_blocker_count"] == 1
    assert "open_workspace_issues" in state["quality"]["blockers"]

    decision = _forced_decision(state, state["quality"])
    assert decision is not None
    assert decision["action"] == "draft"
    assert decision["stop_reason"] == ""

    state["control"]["budget"]["draft_rounds"] = state["control"]["budget"][
        "max_draft_rounds"
    ]
    exhausted = _forced_decision(state, state["quality"])
    assert exhausted is not None
    assert exhausted["action"] == "fail"
    assert exhausted["stop_reason"] == "draft_revision_budget_exhausted"


def test_max_iterations_do_not_repeat_terminal_finalize() -> None:
    state = create_initial_workspace(
        run_id="run-terminal-finalize-repeat-test",
        topic="topic",
        constraints="constraints",
        max_iterations=1,
    )
    state["run"]["iteration"] = 1
    state["control"]["last_action"] = "review"
    state["control"]["decision_history"] = [
        {
            "iteration": 1,
            "action": "finalize",
            "rationale": (
                "Maximum iterations reached after the workspace completed the "
                "required draft, verification, review, and source checks. "
                "Running one terminal finalize pass before deciding whether "
                "the workspace converged."
            ),
        }
    ]
    state.update(project_node_update(
        state,
        {
            "perspectives": [{"name": "Perspective A"}],
            "queries": [{"perspective": "Perspective A", "text": "query"}],
            "evidence_table": [
                {"eid": "E001", "url": "https://example.com/1", "source_tier": "web", "url_verified": True},
                {"eid": "E002", "url": "https://example.com/2", "source_tier": "web", "url_verified": True},
                {"eid": "E003", "url": "https://example.com/3", "source_tier": "web", "url_verified": True},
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
    assert decision["action"] == "fail"
    assert decision["stop_reason"] == "max_iterations"


def test_max_iterations_do_not_repeat_failed_terminal_review() -> None:
    """A timed-out terminal review must not consume the graph recursion cap."""
    state = create_initial_workspace(
        run_id="run-terminal-review-repeat-test",
        topic="topic",
        constraints="constraints",
        max_iterations=1,
    )
    state["run"]["iteration"] = 2
    state["control"]["last_action"] = "review"
    state.update(project_node_update(
        state,
        {
            "perspectives": [{"name": "Perspective A"}],
            "queries": [{"perspective": "Perspective A", "text": "query"}],
            "evidence_table": [
                {
                    "eid": "E001",
                    "url": "https://example.com/1",
                    "source_tier": "web",
                    "url_verified": True,
                },
                {
                    "eid": "E002",
                    "url": "https://example.com/2",
                    "source_tier": "web",
                    "url_verified": True,
                },
                {
                    "eid": "E003",
                    "url": "https://example.com/3",
                    "source_tier": "web",
                    "url_verified": True,
                },
            ],
            "reports": [{
                "perspective": "Perspective A",
                "text": "Report body " + ("detail " * 90) + "[E001].",
                "is_thin": False,
            }],
            "deep_analysis": "analysis",
            "draft": "draft [E001]",
            "verification_report": "verified",
            "verification_state": {
                "complete": True,
                "draft_fingerprint": "draft-fingerprint",
            },
            "reviews": [],
        },
        node="test",
    ))
    state["quality"] = {
        **state["quality"],
        "has_deep_analysis": True,
        "has_draft": True,
        "has_verification": True,
        "verification_complete": True,
        "verification_stale": False,
        "review_count": 0,
        "blockers": [],
    }
    decision = _forced_decision(state, state["quality"])
    assert decision is not None
    assert decision["action"] == "fail"
    assert decision["stop_reason"] == "review_budget_exhausted"


def test_controller_terminal_failure_replaces_stale_run_error() -> None:
    state = create_initial_workspace(
        run_id="run-terminal-diagnostic-test",
        topic="topic",
        constraints="constraints",
        max_iterations=1,
    )
    state["run"]["iteration"] = 2
    state["run"]["error"] = (
        "GraphRecursionError: Recursion limit reached in an earlier attempt"
    )
    update = asyncio.run(controller_node(state, {"configurable": {}}))
    assert update["run"]["status"] == "failed"
    assert "GraphRecursionError" not in update["run"]["error"]
    assert update["run"]["previous_error"].startswith("GraphRecursionError")
    assert "max_iterations" in update["run"]["error"]


def test_degraded_controller_uses_terminal_budget_guard() -> None:
    """A broken controller must not loop through its own fallback route."""
    state = create_initial_workspace(
        run_id="run-degraded-controller-guard-test",
        topic="topic",
        constraints="constraints",
        max_iterations=1,
    )
    state["run"]["iteration"] = 1
    update = asyncio.run(_degraded_custom_stage(
        state,
        {"configurable": {}},
        "controller",
        "TimeoutError: controller composite stage exceeded deadline",
    ))
    assert update["control"]["next_action"] == "fail"
    assert update["control"]["stop_reason"] == "max_iterations"
    assert update["run"]["status"] == "failed"


def test_degraded_write_reports_keeps_a_resumable_report_set() -> None:
    state = create_initial_workspace(
        run_id="run-degraded-write-reports-test",
        topic="topic",
        constraints="constraints",
    )
    state["plan"]["perspectives"] = [
        {"name": "Perspective A", "provider": "primary"},
        {"name": "Perspective B", "provider": "primary"},
    ]
    update = asyncio.run(_degraded_custom_stage(
        state,
        {"configurable": {}},
        "write_reports",
        "TimeoutError: write_reports composite stage exceeded deadline",
    ))
    assert len(update["reports"]) == 2
    assert all(report["degraded"] for report in update["reports"])
    assert all(report["text"] for report in update["reports"])


def test_max_iterations_attempts_missing_reports_before_review() -> None:
    state = create_initial_workspace(
        run_id="run-terminal-report-recovery-test",
        topic="topic",
        constraints="constraints",
        max_iterations=1,
    )
    state["run"]["iteration"] = 1
    state["plan"]["perspectives"] = [{"name": "Perspective A"}]
    quality = {
        "missing_perspectives": ["Perspective A"],
        "has_draft": False,
        "has_deep_analysis": False,
        "verification_complete": False,
    }
    decision = _forced_decision(state, quality)
    assert decision is not None
    assert decision["action"] == "write_reports"

    state["control"]["last_action"] = "write_reports"
    state["run"]["iteration"] = 2
    exhausted = _forced_decision(state, quality)
    assert exhausted is not None
    assert exhausted["action"] == "fail"
    assert exhausted["stop_reason"] == "report_generation_budget_exhausted"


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
                {"eid": "E001", "url": "https://example.com/1", "source_tier": "web", "url_verified": True},
                {"eid": "E002", "url": "https://example.com/2", "source_tier": "web", "url_verified": True},
                {"eid": "E003", "url": "https://example.com/3", "source_tier": "web", "url_verified": True},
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


def test_max_iterations_verify_sources_before_stale_draft() -> None:
    state = create_initial_workspace(
        run_id="run-source-before-stale-draft-test",
        topic="topic",
        constraints="constraints",
        max_iterations=1,
    )
    state["run"]["iteration"] = 1
    state.update(project_node_update(
        state,
        {
            "evidence_table": [
                {"eid": "E001", "url": "https://example.com/1"},
                {"eid": "E002", "url": "https://example.com/2"},
                {"eid": "E003", "url": "https://example.com/3"},
            ],
            "draft": "Revised draft [E001].",
        },
        node="test",
    ))
    quality = {
        **state["quality"],
        "verification_progress": {
            "complete": False,
            "draft_fingerprint": _draft_fingerprint("Original draft [E001]."),
        },
        "verification_complete": False,
        "verification_stale": True,
    }

    decision = _forced_decision(state, quality)

    assert decision is not None
    assert decision["action"] == "verify_sources"


def test_required_local_primary_source_fails_before_synthesis() -> None:
    state = create_initial_workspace(
        run_id="run-required-primary-source-test",
        topic="Review a private protocol",
        constraints="Use the supplied protocol as the primary source.",
        project_config={
            "source_policy": {"require_local_primary": True},
        },
    )
    state["control"]["last_action"] = "search"
    state.update(project_node_update(
        state,
        {
            "evidence_table": [
                {"eid": "E001", "url": "https://example.com/1"},
                {"eid": "E002", "url": "https://example.com/2"},
                {"eid": "E003", "url": "https://example.com/3"},
            ],
        },
        node="test",
    ))

    refresh = _forced_decision(state, state["quality"])
    assert refresh is not None
    assert refresh["action"] == "verify_sources"

    state["control"]["last_action"] = "verify_sources"
    state.update(project_node_update(
        state,
        {
            "evidence_table": [
                {
                    "eid": "E001",
                    "url": "https://example.com/1",
                    "source_tier": "academic",
                    "url_verified": True,
                    "title_match": True,
                    "citable": True,
                }
            ],
        },
        node="test",
    ))
    missing = _forced_decision(state, state["quality"])
    assert missing is not None
    assert missing["action"] == "fail"
    assert missing["stop_reason"] == "missing_primary_source"

    state.update(project_node_update(
        state,
        {
            "evidence_table": [
                {
                    "eid": "E010",
                    "url": "urn:goodmind:local:protocol",
                    "source_tier": "primary_local",
                    "url_verified": True,
                    "title_match": True,
                    "citable": True,
                    "local_source": True,
                    "memory_kind": "user_import",
                    "memory_id": "user-protocol-chunk-0",
                    "extracted_text": "Canonical protocol text.",
                }
            ],
        },
        node="test",
    ))
    assert _forced_decision(state, state["quality"]) is None


def test_stale_verification_ignores_exhausted_previous_budget() -> None:
    state = create_initial_workspace(
        run_id="run-stale-verification-budget-test",
        topic="topic",
        constraints="constraints",
        max_iterations=1,
    )
    state["run"]["iteration"] = 1
    state["control"]["budget"]["verification_batches"] = 12
    state["control"]["budget"]["max_verification_batches"] = 12
    state["control"]["budget"]["verification_fingerprint"] = _draft_fingerprint("Original claim [E001].")
    quality = {
        "verification_progress": {
            "complete": False,
            "draft_fingerprint": _draft_fingerprint("Original claim [E001]."),
        },
        "verification_complete": False,
        "verification_stale": True,
    }
    decision = _forced_decision(state, quality)
    assert decision is not None
    assert decision["action"] == "verify_draft"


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


def test_commit_update_accepts_patch_only_agent_result() -> None:
    state = create_initial_workspace(run_id="run-patch-only-test", topic="topic", constraints="constraints")
    explicit = build_review_patch(
        state,
        angle="Evidence Review",
        text="Evidence citation gap.",
        iteration=0,
    )
    store = _MemoryWorkspaceStore(state)
    config = {
        "configurable": {
            "thread_id": "run-patch-only-test",
            "workspace_store": store,
        }
    }

    async def _run() -> None:
        await _commit_update(
            state,
            config,
            {
                "reviews": [{"angle": "Evidence Review", "text": "Evidence citation gap."}],
                "patches": [explicit],
            },
            node="review",
        )

    asyncio.run(_run())
    assert [patch["patch_id"] for patch in store.patches] == [explicit["patch_id"]]
    assert any(a["type"] == "review" for a in store.state["artifacts"].values())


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


def test_build_async_pg_backend_awaits_pool() -> None:
    import src.container as container_module

    previous_backend = os.environ.get("STORAGE_BACKEND")
    previous_modules = {
        name: sys.modules.get(name)
        for name in (
            "src.adapters.pg.db",
            "src.adapters.pg.experience",
            "src.adapters.pg.memory",
            "src.adapters.pg.run_store",
            "src.adapters.pg.workspace_store",
        )
    }

    class _PgExperience:
        def __init__(self, *, pool, user_id):
            self.pool = pool
            self.user_id = user_id

    class _DualPgMemory:
        def __init__(self, *, pool, user_id):
            self.pool = pool
            self.user_id = user_id

    class _PgRunStore:
        def __init__(self, *, pool, user_id):
            self.pool = pool
            self.user_id = user_id

    class _PgWorkspaceStore:
        def __init__(self, *, pool, user_id):
            self.pool = pool
            self.user_id = user_id

    async def _get_pool():
        return {"pool": "ok"}

    def _module(name: str, **attrs):
        module = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        return module

    try:
        os.environ["STORAGE_BACKEND"] = "pg"
        sys.modules["src.adapters.pg.db"] = _module("src.adapters.pg.db", get_pool=_get_pool)
        sys.modules["src.adapters.pg.experience"] = _module("src.adapters.pg.experience", PgExperience=_PgExperience)
        sys.modules["src.adapters.pg.memory"] = _module("src.adapters.pg.memory", DualPgMemory=_DualPgMemory)
        sys.modules["src.adapters.pg.run_store"] = _module("src.adapters.pg.run_store", PgRunStore=_PgRunStore)
        sys.modules["src.adapters.pg.workspace_store"] = _module(
            "src.adapters.pg.workspace_store",
            PgWorkspaceStore=_PgWorkspaceStore,
        )

        app = asyncio.run(container_module.build_async("unit"))
        assert app.user_id == "unit"
        assert app.workspace_store.pool == {"pool": "ok"}
    finally:
        if previous_backend is None:
            os.environ.pop("STORAGE_BACKEND", None)
        else:
            os.environ["STORAGE_BACKEND"] = previous_backend
        for name, module in previous_modules.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def test_sync_pg_build_requires_async_constructor() -> None:
    import src.container as container_module

    previous_backend = os.environ.get("STORAGE_BACKEND")
    try:
        os.environ["STORAGE_BACKEND"] = "pg"
        try:
            container_module.build("unit")
        except RuntimeError as exc:
            assert "build_async" in str(exc)
        else:
            raise AssertionError("expected sync pg build to require build_async")
    finally:
        if previous_backend is None:
            os.environ.pop("STORAGE_BACKEND", None)
        else:
            os.environ["STORAGE_BACKEND"] = previous_backend


def test_pg_experience_uses_cache_inside_running_event_loop() -> None:
    from src.adapters.pg.experience import PgExperience

    class _Pool:
        def __init__(self):
            self.inserts: list[tuple[str, str, str, str]] = []

        def acquire(self):
            pool = self

            class _Acquire:
                async def __aenter__(self):
                    return _Conn(pool)

                async def __aexit__(self, exc_type, exc, tb):
                    return False

            return _Acquire()

    class _Conn:
        def __init__(self, pool):
            self.pool = pool

        async def fetch(self, sql, user_id, kind, limit):
            return [
                {
                    "data": {
                        "provider": "weak",
                        "timestamp": 4102444800,
                    }
                }
            ] if kind == "provider_failure" else []

        async def execute(self, sql, user_id, run_id, kind, payload):
            self.pool.inserts.append((user_id, run_id, kind, payload))

    async def _run() -> None:
        pool = _Pool()
        exp = PgExperience(pool=pool, user_id="unit")
        await exp.load_cache()
        assert exp.get_provider_reliability("weak") < 1.0
        await exp.arecord_run(
            run_id="run-pg-experience",
            perspectives=[],
            reports=[],
            evidence_count=0,
            success=False,
            error="no final_plan",
        )
        assert pool.inserts
        assert exp.analyze_run("run-pg-experience") == []

    asyncio.run(_run())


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


def test_draft_rewrite_resolves_superseded_downstream_issues() -> None:
    state = create_initial_workspace(
        run_id="run-draft-downstream-issue-resolution-test",
        topic="topic",
        constraints="constraints",
    )
    state.update(project_node_update(
        state,
        {
            "draft": "Original draft claim [E001]. Another weak claim [E002].",
            "evidence_table": [{"eid": "E001"}, {"eid": "E002"}],
        },
        node="test",
    ))
    downstream_patches = [
        build_verification_batch_patch(
            state,
            verdicts=[
                {
                    "claim_id": "C001",
                    "section": "Draft",
                    "claim": "Original draft claim [E001].",
                    "verdict": "UNSUPPORTED",
                    "evidence_ids": ["E001"],
                    "reason": "Evidence does not support the claim.",
                },
                {
                    "claim_id": "C002",
                    "section": "Draft",
                    "claim": "Another weak claim [E002].",
                    "verdict": "PARTIAL",
                    "evidence_ids": ["E002"],
                    "reason": "Evidence only partially supports the claim.",
                },
            ],
            batch_index=0,
            iteration=0,
            complete=True,
        ),
        build_review_patch(
            state,
            angle="Evidence Review",
            text="Evidence citation gap.",
            iteration=0,
        ),
        build_final_plan_patch(
            state,
            plan={
                "sections": [{
                    "title": "Uncited Section",
                    "content": "This final section has no body citation.",
                    "key_findings": [],
                }],
            },
            iteration=0,
        ),
    ]
    for patch in downstream_patches:
        state.update(apply_workspace_patch(state, patch))

    issue_ids = {
        iid
        for iid, issue in state["issues"].items()
        if issue.get("type") in {
            "verification_unsupported_claim",
            "verification_partial_support",
            "review_evidence_concern",
            "missing_native_citation",
        }
    }
    assert issue_ids
    quality = compute_quality(
        state,
        state["quality"],
        issues=state["issues"],
        sections=state["sections"],
        evidence_links=state["evidence_links"],
    )
    assert quality["open_blocker_count"] >= 1

    patches = build_workspace_patches_from_update(
        state,
        {"draft": "Revised draft claim [E001]."},
        node="draft",
    )
    resolve_ops = {
        op.get("target_id")
        for patch in patches
        for op in patch.get("ops", [])
        if op.get("op") == "resolve_issue"
    }
    assert issue_ids <= resolve_ops

    for patch in patches:
        state.update(apply_workspace_patch(state, patch))
    for iid in issue_ids:
        assert state["issues"][iid]["status"] == "resolved"
        assert (
            state["issues"][iid]["resolution_rationale"]
            == "Draft changed; issue belongs to superseded downstream artifact."
        )
    quality = compute_quality(
        state,
        state["quality"],
        issues=state["issues"],
        sections=state["sections"],
        evidence_links=state["evidence_links"],
    )
    assert quality["open_blocker_count"] == 0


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

    state = create_initial_workspace(
        run_id="run-controller-without-draft",
        topic="topic",
        constraints="constraints",
        project_config={"research_react": {"enabled": True}},
    )
    state.update(project_node_update(
        state,
        {"perspectives": [{"name": "Perspective A"}], "deep_analysis": "analysis"},
        node="analyze",
    ))
    actions = _allowed_actions(state, {**state["quality"], "verification_complete": True})
    assert "draft" in actions
    assert "verify_draft" not in actions
    assert "review" not in actions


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


def test_meta_planner_fallback_satisfies_policy_minimums() -> None:
    state = {
        "topic": "Build an edit-aware blackboard pipeline for incremental research verification",
        "constraints": "Avoid full reruns after small document edits.",
        "direction_context": "Prioritize claim-level invalidation and cache scheduling.",
    }
    policy = {
        "min_perspectives": 5,
        "max_perspectives": 8,
        "min_review_angles": 3,
        "adaptive": False,
    }
    result = _fallback_meta_plan(
        state,
        policy,
        "incremental computation, semantic cache, dirty region recomputation",
        reason="invalid JSON",
    )
    perspectives = _validate_perspectives(result["perspectives"])
    review_angles = _validate_review_angles(result["review_angles"])
    assert len(perspectives) == 5
    assert len(review_angles) == 3
    assert result["_fallback_reason"] == "invalid JSON"
    assert all(p["query_guidance"] for p in perspectives)


def test_meta_planner_invalid_json_uses_fallback_plan() -> None:
    import src.agents.meta_planner as meta_planner_module
    import src.project as project_module

    class _BadJsonLLM:
        async def ainvoke(self, messages, **kwargs):
            return SimpleNamespace(
                content=(
                    '{"perspectives":[{"name":"Bad","description":"contains '
                    '"unescaped quotes"}],"review_angles":[]}'
                )
            )

    class _Registry:
        capability_rankings = {}

        def get_stage_provider_name(self, stage):
            return "primary"

        def get(self, name):
            return _BadJsonLLM()

        def get_for_stage(self, stage):
            return _BadJsonLLM()

        def match(self, requirements, context=""):
            return "fake"

    previous_registry = meta_planner_module.get_registry
    previous_get_prompt = meta_planner_module.get_prompt
    previous_project_config = project_module.load_project_config
    try:
        meta_planner_module.get_registry = lambda: _Registry()
        meta_planner_module.get_prompt = lambda name: "{topic}"
        project_module.load_project_config = lambda: {
            "query_guidance": "incremental verification cache",
            "planning_policy": {
                "min_perspectives": 4,
                "max_perspectives": 6,
                "min_review_angles": 2,
                "adaptive": False,
            },
        }
        result = asyncio.run(meta_planner_module.meta_planner_node(
            {
                "topic": "Edit-aware blackboard verification",
                "constraints": "Avoid full reruns.",
                "direction_context": "",
            },
            {"configurable": {}},
        ))
    finally:
        meta_planner_module.get_registry = previous_registry
        meta_planner_module.get_prompt = previous_get_prompt
        project_module.load_project_config = previous_project_config

    assert len(result["perspectives"]) == 4
    assert len(result["review_angles"]) == 2
    assert all(p["provider"] == "fake" for p in result["perspectives"])


def test_meta_planner_connection_error_uses_fallback_plan() -> None:
    import src.agents.meta_planner as meta_planner_module
    import src.project as project_module
    import src.utils as utils_module

    class _ConnectionFailLLM:
        async def ainvoke(self, messages, **kwargs):
            raise RuntimeError("APIConnectionError: Connection error.")

    class _Registry:
        capability_rankings = {}

        def get_stage_provider_name(self, stage):
            return "primary"

        def get(self, name):
            return _ConnectionFailLLM()

        def get_fallback_chain(self, stage, *, exclude=None, custom_requirements=None):
            return []

        def match(self, requirements, context=""):
            return "fake"

    async def _no_sleep(seconds):
        return None

    previous_registry = meta_planner_module.get_registry
    previous_get_prompt = meta_planner_module.get_prompt
    previous_project_config = project_module.load_project_config
    previous_sleep = utils_module.asyncio.sleep
    try:
        meta_planner_module.get_registry = lambda: _Registry()
        meta_planner_module.get_prompt = lambda name: "{topic}"
        project_module.load_project_config = lambda: {
            "query_guidance": "connection resilient planning",
            "planning_policy": {
                "min_perspectives": 3,
                "max_perspectives": 5,
                "min_review_angles": 2,
                "adaptive": False,
            },
        }
        utils_module.asyncio.sleep = _no_sleep
        result = asyncio.run(meta_planner_module.meta_planner_node(
            {
                "topic": "Provider outage fallback planning",
                "constraints": "Continue without network LLM access.",
                "direction_context": "",
            },
            {"configurable": {}},
        ))
    finally:
        meta_planner_module.get_registry = previous_registry
        meta_planner_module.get_prompt = previous_get_prompt
        project_module.load_project_config = previous_project_config
        utils_module.asyncio.sleep = previous_sleep

    assert len(result["perspectives"]) == 3
    assert len(result["review_angles"]) == 2
    assert all(p["provider"] == "fake" for p in result["perspectives"])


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


def test_finalizer_preserves_long_section_when_rewrite_is_short() -> None:
    original = "Long uncited analysis. " + ("important detail " * 140)
    sections = [{"title": "Long Decision", "content": original}]
    state = {
        "evidence_table": [
            {
                "eid": "E001",
                "title": "Long Decision source",
                "url": "https://example.com/1",
                "snippet": "Concrete support for the long decision.",
            }
        ],
        "deep_analysis": "The long decision depends on concrete support [E001].",
        "reports": [],
        "reviews": [],
    }
    grounded = asyncio.run(_ground_sections_with_evidence(
        sections,
        state,
        _ShortRewriteLLM(),
        _MemoryLogger(),
    ))
    assert len(grounded[0]["content"]) >= len(original)
    assert original.strip() in grounded[0]["content"]
    assert "[E001]" in grounded[0]["content"]


def test_finalizer_parses_one_or_two_long_draft_sections() -> None:
    draft = (
        "# First Long Section\n\n"
        + "First section detail [E001]. "
        + ("analysis " * 90)
        + "\n\n# Second Long Section\n\n"
        + "Second section detail [E002]. "
        + ("tradeoff " * 90)
    )
    sections = _parse_draft_sections(draft)
    assert [section["title"] for section in sections] == [
        "First Long Section",
        "Second Long Section",
    ]
    assert all(len(section["content"]) >= 300 for section in sections)


def test_finalizer_minimal_fallback_preserves_all_parsed_sections() -> None:
    import src.agents.finalizer as finalizer_module

    draft = "\n\n".join(
        f"# Section {idx}\n\n"
        f"Section {idx} evidence-backed body [E001]. "
        + ("detail " * 80)
        for idx in range(1, 8)
    )
    result = finalizer_module._finalize_minimal_fallback({
        "topic": "Long report",
        "draft": draft,
    })
    assert len(result["final_plan"]["sections"]) == 7


def test_controller_keeps_final_plan_blockers_in_loop() -> None:
    state = create_initial_workspace(run_id="run-final-plan-test", topic="topic", constraints="constraints")
    state.update(project_node_update(
        state,
        {
            "perspectives": [{"name": "Perspective A"}],
            "review_angles": [{"name": "Review A"}],
            "queries": [{"perspective": "Perspective A", "text": "query"}],
            "evidence_table": [
                {"eid": "E001", "url": "https://example.com/1", "source_tier": "web", "url_verified": True},
                {"eid": "E002", "url": "https://example.com/2", "source_tier": "web", "url_verified": True},
                {"eid": "E003", "url": "https://example.com/3", "source_tier": "web", "url_verified": True},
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
    assert "finalize" not in actions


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
    state["control"]["budget"]["verification_fingerprint"] = "current-draft"
    quality = {
        "verification_progress": {
            "complete": False,
            "claims": [{"claim_id": "C001"}],
            "draft_fingerprint": "current-draft",
        },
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
                {"eid": "E001", "url": "https://example.com/1", "source_tier": "web", "url_verified": True},
                {"eid": "E002", "url": "https://example.com/2", "source_tier": "web", "url_verified": True},
                {"eid": "E003", "url": "https://example.com/3", "source_tier": "web", "url_verified": True},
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


def test_degraded_finalize_after_missing_reviews_stops_after_one_pass() -> None:
    """A degraded candidate must not route finalize forever at the budget edge."""
    state = create_initial_workspace(
        run_id="run-degraded-finalize-loop-test",
        topic="topic",
        constraints="constraints",
        max_iterations=1,
    )
    state["run"]["iteration"] = 2
    state["control"].update({
        "allow_degraded_final_plan": True,
        "last_action": "finalize",
        "terminal_recovery_attempts": {"finalize": 1},
    })
    state.update(project_node_update(
        state,
        {
            "perspectives": [{"name": "Perspective A"}],
            "evidence_table": [
                {
                    "eid": "E001",
                    "url": "https://example.com/1",
                    "source_tier": "academic",
                    "url_verified": True,
                },
                {
                    "eid": "E002",
                    "url": "https://example.com/2",
                    "source_tier": "academic",
                    "url_verified": True,
                },
                {
                    "eid": "E003",
                    "url": "https://example.com/3",
                    "source_tier": "academic",
                    "url_verified": True,
                },
            ],
            "reports": [{
                "perspective": "Perspective A",
                "text": "Report body " + ("detail " * 90) + "[E001].",
                "is_thin": False,
            }],
            "deep_analysis": "analysis",
            "draft": "draft [E001]",
            "verification_report": "verified",
            "final_plan": {
                "sections": [{
                    "title": "Candidate",
                    "content": "Candidate body [E001]. " + ("detail " * 30),
                    "key_findings": [],
                }],
                "sources": [],
            },
        },
        node="test",
    ))
    quality = {
        **state["quality"],
        "has_deep_analysis": True,
        "has_draft": True,
        "has_final_plan": True,
        "has_verification": True,
        "verification_complete": True,
        "verification_stale": False,
        "review_count": 0,
        "blockers": ["open_workspace_issues"],
        "open_blocker_count": 1,
    }
    decision = _forced_decision(state, quality)
    assert decision is not None
    assert decision["action"] == "stop"
    assert decision["stop_reason"] == "degraded_final_plan_candidate"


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
    test_augmented_report_names_survive_workspace_projection()
    test_context_packet_includes_bounded_insights_and_filters_reports()
    test_empty_report_projection_creates_issue_without_insight()
    test_empty_report_commit_creates_issue_patch(Path(f".tmp-test-model-write-trace-{uuid.uuid4().hex[:8]}"))
    test_successful_report_resolves_prior_generation_failure()
    test_content_index_is_derived_for_sections_and_context_packets()
    test_evidence_highlighter_selects_cited_issue_and_recent_blocks()
    test_context_packet_logs_transient_evidence_highlights()
    test_workspace_writes_strip_evidence_highlight_tags()
    test_sqlite_workspace_store_strips_highlight_tags_from_patch(Path(".tmp-test-store-highlight-strip"))
    test_private_cot_is_logged_but_not_returned_to_blackboard(Path(".tmp-test-private-cot"))
    test_private_cot_streaming_llm_is_merged(Path(".tmp-test-private-cot-stream"))
    test_astream_to_ai_message_handles_empty_stream()
    test_astream_to_ai_message_has_wall_clock_timeout()
    test_private_cot_timeout_does_not_block_final_call(Path(".tmp-test-private-cot-timeout"))
    test_gemini_search_llm_streams_sse_and_grounding_sources()
    test_gemini_native_stream_retries_connect_error()
    test_generate_query_primary_connect_error_falls_back()
    test_generate_query_all_providers_fail_uses_deterministic_fallback()
    test_generate_queries_worker_provider_failure_commits_fallback_query()
    test_write_report_empty_primary_falls_back()
    test_write_report_blends_stage_and_perspective_requirements()
    test_write_reports_limits_concurrency_and_summarizes_provider_diagnostics()
    test_write_reports_worker_timeout_does_not_block_batch()
    test_write_reports_augmentation_budget_does_not_consume_graph_turn()
    test_review_worker_timeout_commits_degraded_reviews()
    test_report_augment_primary_failure_falls_back()
    test_report_augment_all_providers_fail_keeps_original_report()
    test_report_augment_timeout_keeps_original_and_returns_promptly()
    test_report_augment_empty_primary_falls_back()
    test_draft_empty_primary_falls_back()
    test_draft_all_empty_providers_uses_deterministic_fallback()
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
    test_report_depth_gate_warning_routes_to_augment()
    test_degraded_report_does_not_reenter_augmentation_loop()
    test_compute_quality_prefers_workspace_coverage_over_stale_quality()
    test_final_plan_projects_to_sections_and_issues()
    test_workspace_patch_updates_section_and_rejects_stale_revision()
    test_workspace_patch_updates_artifact()
    test_same_session_artifact_update_does_not_false_conflict()
    test_other_session_stale_artifact_update_creates_conflict()
    test_final_plan_patch_creates_sections_links_and_issues()
    test_review_and_verification_patches_create_first_class_artifacts()
    test_verifier_extracts_deterministic_claim_manifest()
    test_verifier_places_stable_evidence_before_batch_claims()
    test_cooldown_does_not_commit_verification_or_review_failures()
    test_partial_verification_state_does_not_count_as_complete()
    test_complete_verification_state_counts_as_verified()
    test_partial_verification_batch_does_not_advance_global_iteration()
    test_verification_batch_budget_resets_for_new_draft_fingerprint()
    test_verification_manifest_and_batch_patches_create_claim_issues()
    test_attribution_audit_classifies_unverified_claim_as_evidence_gap()
    test_attribution_audit_classifies_unsupported_claim_as_draft_error()
    test_controller_routes_completed_verification_blockers_to_review_before_draft()
    test_reviewed_verification_blockers_require_draft_revision()
    test_max_iterations_revise_reviewed_verification_blockers()
    test_max_iterations_do_not_repeat_terminal_finalize()
    test_max_iterations_do_not_repeat_failed_terminal_review()
    test_controller_terminal_failure_replaces_stale_run_error()
    test_max_iterations_attempts_missing_reports_before_review()
    test_stale_verification_routes_back_to_verify()
    test_max_iterations_verify_sources_before_stale_draft()
    test_required_local_primary_source_fails_before_synthesis()
    test_stale_verification_ignores_exhausted_previous_budget()
    test_verify_draft_persists_progress_with_explicit_patches()
    test_graph_patch_helper_strips_internal_field_and_returns_deltas()
    test_commit_update_does_not_duplicate_explicit_workspace_patches()
    test_commit_update_accepts_patch_only_agent_result()
    test_commit_update_logs_model_write_trace(Path(f".tmp-test-model-write-trace-{uuid.uuid4().hex[:8]}"))
    test_build_async_pg_backend_awaits_pool()
    test_sync_pg_build_requires_async_constructor()
    test_pg_experience_uses_cache_inside_running_event_loop()
    test_draft_rewrite_supersedes_downstream_artifacts()
    test_draft_rewrite_resolves_superseded_downstream_issues()
    test_context_packet_includes_sections_issues_and_links()
    test_controller_initial_action()
    test_runtime_configuration_patch()
    test_project_max_iterations_has_minimum_run_budget()
    test_planning_policy_is_runtime_configurable()
    test_planning_policy_adapts_to_complex_topics()
    test_meta_planner_fallback_satisfies_policy_minimums()
    test_meta_planner_invalid_json_uses_fallback_plan()
    test_meta_planner_connection_error_uses_fallback_plan()
    test_degraded_write_reports_keeps_a_resumable_report_set()
    test_controller_allows_configuration_revision_for_low_evidence()
    test_final_plan_section_quality_blocks_uncited_sections()
    test_final_plan_auto_only_citations_remain_blockers()
    test_key_findings_do_not_count_as_native_content_citations()
    test_native_content_citation_passes_section_audit()
    test_section_evidence_line_is_not_native_content()
    test_finalizer_section_rewrite_does_not_emit_section_evidence()
    test_finalizer_preserves_long_section_when_rewrite_is_short()
    test_finalizer_parses_one_or_two_long_draft_sections()
    test_finalizer_minimal_fallback_preserves_all_parsed_sections()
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


