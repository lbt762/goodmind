"""Offline regression checks for citation and publication quality gates."""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from main import _is_publishable_result, _save_outputs  # noqa: E402
from configure import _run_is_completed  # noqa: E402
import src.agents.url_verify as url_verify_module  # noqa: E402
from src.agents.finalizer import _ground_sections_with_evidence  # noqa: E402
from src.agents.researcher import (  # noqa: E402
    _query_lines_from_response,
    deterministic_query_text,
)
from src.agents.url_verify import _extract_pdf_text, _is_search_redirect_url  # noqa: E402
from src.nodes.search import (  # noqa: E402
    _merge_evidence_table,
    _query_local_primary_evidence,
)
from src.nodes.coverage_audit import _audit_final_plan_sections  # noqa: E402
from src.output import (  # noqa: E402
    _postprocess_markdown,
    _replace_sources_section,
    markdown_node,
)
from src.utils import (  # noqa: E402
    evidence_is_admissible,
    sanitize_reader_facing_text,
    sanitize_search_query,
    strip_internal_evidence_audit_sections,
)
from src.workspace.runtime import compute_quality  # noqa: E402
from src.workspace.state import create_initial_workspace  # noqa: E402
from src.workspace.patches import _structured_verification_issue  # noqa: E402


class _NoCallLLM:
    async def ainvoke(self, messages):
        raise AssertionError("unrelated evidence must not trigger a rewrite")


class _MemoryLogger:
    def log_event(self, *args, **kwargs) -> None:
        return None

    def save_json(self, *args, **kwargs) -> None:
        return None


class _MemoryStore:
    def __init__(self) -> None:
        self.items = []

    async def upsert(self, items) -> None:
        self.items.extend(items)


class _LocalImportMemory:
    async def query_user_imports(self, query, top_k):
        return [
            {
                "id": "user-routeaudit-chunk-0",
                "text": "RouteAudit canonical protocol clause A-21 and its exact test.",
                "metadata": {
                    "kind": "user_import",
                    "source": "routeaudit.md",
                    "chunk_index": 0,
                },
                "score": 0.99,
            },
            {
                "id": "cached-search-result",
                "text": "Background web result.",
                "metadata": {"kind": "search_import"},
                "score": 0.98,
            },
        ]


class _OutputLogger:
    run_id = "run-publication-gate-test"

    def save_json(self, *args, **kwargs) -> None:
        return None

    def save_text(self, *args, **kwargs) -> None:
        return None

    def log_event(self, *args, **kwargs) -> None:
        return None


def test_query_generation_drops_model_self_narration() -> None:
    response = "\n".join([
        (
            "I'm currently working through the initial request, carefully "
            "analyzing the defined role as a search query specialist."
        ),
        "LLM agent evaluation benchmark contamination 2025",
        "finite population randomization inference language models",
    ])

    assert _query_lines_from_response(response) == [
        "LLM agent evaluation benchmark contamination 2025",
        "finite population randomization inference language models",
    ]


def test_query_generation_drops_thinking_progress_headings() -> None:
    response = "\n".join([
        "**Defining the Parameters**",
        "**Analyzing the Protocol**",
        "**Refining the Statistical Angle**",
        "SWE-bench Verified agent evaluation 2024 site:arxiv.org",
    ])

    assert _query_lines_from_response(response) == [
        "SWE-bench Verified agent evaluation 2024 site:arxiv.org",
    ]
    assert not sanitize_search_query("**Defining the Scope**")
    assert sanitize_search_query("**SWE-bench Verified agent evaluation**") == (
        "SWE-bench Verified agent evaluation"
    )


def test_query_filter_rejects_observed_plain_progress_lines() -> None:
    progress_lines = [
        "Refining Query Parameters",
        "Here's the planned approach for the queries:",
        "Analyzing Evaluation Landscape",
        "Refining Specific Benchmarks",
        "Developing Comparative Queries",
        "Reviewing Boundaries",
        "Generating Search Queries",
        "Refining Search Terms",
        "Refining the Queries",
        "Finalizing the Queries",
        "Confirming the Final Lines",
        "Constructing Queries Now",
        "Developing Search Iterations",
        "Finalizing Query Formulations",
    ]

    assert all(not sanitize_search_query(line) for line in progress_lines)
    assert sanitize_search_query(
        "Evaluating Large Language Models Trained on Code HumanEval benchmark"
    )


def test_reader_facing_filter_keeps_last_completed_document() -> None:
    raw = "\n\n".join([
        "# Partial draft",
        "This is an abandoned candidate.",
        "**Analyzing the Protocol**",
        "I'm now revising the structure before writing the final answer.",
        "# Final document",
        "This is the reader-facing result [E001].",
    ])

    cleaned, diagnostics = sanitize_reader_facing_text(raw)

    assert cleaned == "# Final document\n\nThis is the reader-facing result [E001]."
    assert diagnostics["removed_blocks"] >= 1


def test_internal_evidence_audit_is_removed_from_public_draft() -> None:
    raw = "\n\n".join([
        "# Peer review",
        "Reader-facing findings [E001].",
        "### Evidence Accountability (证据责任清单)",
        "**CITED:** [E001] internal allocation notes.",
        "**EXCLUDED:** none.",
    ])

    cleaned, diagnostics = strip_internal_evidence_audit_sections(raw)

    assert cleaned == "# Peer review\n\nReader-facing findings [E001]."
    assert diagnostics["removed_sections"] == 1


def test_backtrack_search_preserves_existing_evidence_ids() -> None:
    existing = [
        {
            "eid": "E005",
            "title": "Existing source",
            "url": "https://example.com/existing",
            "url_verified": True,
        },
        {
            "eid": "E010",
            "title": "Second source",
            "url": "https://example.com/second",
        },
    ]
    discovered = [
        {
            "title": "Duplicate result",
            "url": "https://example.com/existing/",
            "query_origin": "valid duplicate evidence query",
        },
        {
            "title": "New source",
            "url": "https://example.com/new",
            "query_origin": "valid new evidence query",
        },
    ]

    merged = _merge_evidence_table(existing, discovered)

    assert [item["eid"] for item in merged] == ["E005", "E010", "E011"]
    assert merged[0]["url_verified"] is True
    assert merged[2]["url"] == "https://example.com/new"


def test_user_import_is_promoted_to_numbered_local_evidence() -> None:
    evidence = asyncio.run(_query_local_primary_evidence(
        {
            "configurable": {
                "memory": _LocalImportMemory(),
                "logger": _MemoryLogger(),
            }
        },
        "RouteAudit canonical protocol review",
    ))

    assert len(evidence) == 1
    assert evidence[0]["title"] == "routeaudit.md (chunk 1)"
    assert evidence[0]["url"].startswith("urn:goodmind:local:")
    assert evidence[0]["source_tier"] == "primary_local"
    assert evidence[0]["citable"] is True


def test_non_pdf_payload_is_not_sent_to_pdf_parser() -> None:
    assert _extract_pdf_text(b"<html><body>not a PDF</body></html>") is None


def test_deterministic_queries_are_search_engine_sized() -> None:
    text = deterministic_query_text(
        {"topic": "RouteAudit " + ("long topic " * 80)},
        {
            "name": "Statistical audit " + ("perspective " * 40),
            "focus": "finite population inference " * 30,
            "query_guidance": "academic benchmark " * 30,
        },
    )
    lines = text.splitlines()
    assert len(lines) == 3
    assert all(10 <= len(line) <= 320 for line in lines)


def test_dataify_search_redirect_is_not_a_source() -> None:
    assert _is_search_redirect_url("https://www.google.com/url?url=opaque-token")
    assert not _is_search_redirect_url("https://arxiv.org/abs/2501.00001")


def test_url_verify_only_returns_and_caches_citable_sources() -> None:
    async def _fake_check(item, client):
        accepted = item["eid"] == "E001"
        return {
            **item,
            "url_verified": True,
            "title_match": accepted,
            "citable": accepted,
            "source_tier": "other" if accepted else "blog",
            "extracted_text": "Alpha verified technical evidence." if accepted else "",
        }

    async def _identity_summaries(items):
        return items

    memory = _MemoryStore()
    previous_check = url_verify_module._check_url
    import src.rag_enhance as rag_enhance_module
    previous_summarize = rag_enhance_module.summarize_rag_items
    try:
        url_verify_module._check_url = _fake_check
        rag_enhance_module.summarize_rag_items = _identity_summaries
        result = asyncio.run(url_verify_module.url_verify_node(
            {
                "topic": "Alpha research",
                "evidence_table": [
                    {
                        "eid": "E000",
                        "title": "RouteAudit canonical protocol",
                        "url": "urn:goodmind:local:routeaudit",
                        "snippet": "Canonical protocol text.",
                        "extracted_text": "Canonical RouteAudit protocol clause A-21.",
                        "query_origin": "Alpha research canonical protocol",
                        "source_tier": "primary_local",
                        "url_verified": True,
                        "title_match": True,
                        "citable": True,
                        "local_source": True,
                        "memory_kind": "user_import",
                        "memory_id": "user-routeaudit-chunk-0",
                    },
                    {
                        "eid": "E001",
                        "title": "Alpha verified evidence source",
                        "url": "https://example.com/accepted",
                        "snippet": "Technical support for Alpha.",
                    },
                    {
                        "eid": "E002",
                        "title": "Alpha rejected blog source",
                        "url": "https://example.com/rejected",
                        "snippet": "Unreliable background.",
                    },
                ],
            },
            {"configurable": {"logger": _MemoryLogger(), "memory": memory}},
        ))
    finally:
        url_verify_module._check_url = previous_check
        rag_enhance_module.summarize_rag_items = previous_summarize

    assert [item["eid"] for item in result["evidence_table"]] == ["E000", "E001"]
    assert [item["eid"] for item in result["sources"]] == ["E000", "E001"]
    assert len(memory.items) == 1
    assert memory.items[0]["metadata"]["url"] == "https://example.com/accepted"


def test_explicitly_rejected_evidence_is_not_admissible() -> None:
    assert evidence_is_admissible({
        "eid": "E001",
        "url_verified": True,
        "title_match": True,
        "citable": True,
        "source_tier": "academic",
    })
    assert not evidence_is_admissible({
        "eid": "E002",
        "url_verified": True,
        "title_match": False,
        "citable": True,
        "source_tier": "other",
    })
    assert not evidence_is_admissible({
        "eid": "E003",
        "url_verified": True,
        "title_match": True,
        "citable": False,
        "source_tier": "blog",
    })
    assert not evidence_is_admissible({
        "eid": "E004",
        "query_origin": "**Analyzing the Protocol**",
        "url_verified": True,
        "title_match": True,
        "citable": True,
        "source_tier": "academic",
    })


def test_finalizer_does_not_force_unrelated_evidence() -> None:
    original = "Alphaquux decision. " + ("alphaquux constraint " * 40)
    grounded = asyncio.run(_ground_sections_with_evidence(
        [{"title": "Alphaquux", "content": original}],
        {
            "evidence_table": [{
                "eid": "E001",
                "title": "Zetawombat marine biology",
                "url": "https://example.com/zetawombat",
                "snippet": "A study of coral spawning and ocean salinity.",
            }],
            "reports": [],
            "reviews": [],
        },
        _NoCallLLM(),
        _MemoryLogger(),
    ))

    assert grounded == [{"title": "Alphaquux", "content": original.strip()}]
    assert "[E001]" not in grounded[0]["content"]


def test_invalid_final_citation_blocks_publication_quality() -> None:
    plan = {
        "sections": [{
            "title": "Decision",
            "content": "Claim backed by a rejected page [E001]. " + ("detail " * 90),
            "key_findings": [],
        }],
    }
    evidence = [{
        "eid": "E001",
        "url": "https://example.com/rejected",
        "url_verified": True,
        "title_match": False,
        "citable": False,
        "source_tier": "other",
    }]
    section_quality = _audit_final_plan_sections(plan, evidence)
    quality = compute_quality({
        "evidence_table": evidence,
        "final_plan": plan,
        "coverage_audit": {
            "utilization_pct": 100.0,
            "final_plan_section_quality": section_quality,
        },
    })

    assert section_quality["invalid_citation_ids"] == ["E001"]
    assert "invalid_final_plan_citations" in quality["blockers"]


def test_partial_claim_support_requires_revision() -> None:
    assert _structured_verification_issue({"verdict": "PARTIAL"}) == (
        "verification_partial_support",
        "blocker",
    )


def test_markdown_sources_are_replaced_from_plan() -> None:
    model_markdown = (
        "# Report\n\nSupported statement [E001].\n\n"
        "## References\n\n- [Invented](https://bad.example/source)\n"
    )
    sources = [{
        "title": "Verified Source",
        "url": "https://arxiv.org/abs/2501.00001",
        "snippet": "Direct support for the statement. [E001]",
    }]

    markdown = _postprocess_markdown(
        _replace_sources_section(model_markdown, sources)
    )

    assert "https://arxiv.org/abs/2501.00001" in markdown
    assert "https://bad.example/source" not in markdown
    assert '<a href="#ref-e001">[E001]</a>' in markdown
    assert '<a id="ref-e001"></a>[E001]' in markdown


def test_project_can_preserve_strict_draft_markdown() -> None:
    draft = (
        "第一部分：贡献与缺陷 [E001]\n\n"
        "第二部分：Weak Reject；清晰性、可靠性、创新性、相关性。\n\n"
        "第三部分：优点、批评和 Rebuttal 问题。\n"
    )
    result = asyncio.run(markdown_node(
        {
            "draft": draft,
            "output_policy": {"preserve_draft_markdown": True},
            "final_plan": {
                "sources": [{
                    "title": "Verified Source",
                    "url": "https://arxiv.org/abs/2501.00001",
                    "snippet": "Direct support. [E001]",
                }],
            },
        },
        {"configurable": {}},
    ))

    assert "第一部分：贡献与缺陷" in result["final_markdown"]
    assert "第二部分：Weak Reject" in result["final_markdown"]
    assert "第三部分：优点、批评和 Rebuttal 问题" in result["final_markdown"]
    assert "https://arxiv.org/abs/2501.00001" in result["final_markdown"]


def test_failed_candidate_is_not_publishable() -> None:
    state = create_initial_workspace(
        run_id="run-publication-gate-test",
        topic="publication gate",
        constraints="only publish successful runs",
    )
    state["artifacts"]["artifact-final"] = {
        "id": "artifact-final",
        "type": "final_plan",
        "title": "final_plan",
        "content": "candidate",
        "status": "active",
        "iteration": 1,
        "metadata": {"plan": {"topic": "publication gate", "sources": []}},
    }
    state["quality"]["blockers"] = []
    state["run"]["status"] = "completed"
    assert _is_publishable_result(state)

    state["run"]["status"] = "failed"
    assert not _is_publishable_result(state)

    state["run"]["status"] = "completed"
    state["quality"]["blockers"] = ["invalid_final_plan_citations"]
    assert not _is_publishable_result(state)


def test_failed_candidate_does_not_overwrite_root_output() -> None:
    state = create_initial_workspace(
        run_id="run-publication-write-test",
        topic="publication write gate",
        constraints="only publish successful runs",
    )
    state["artifacts"]["artifact-final"] = {
        "id": "artifact-final",
        "type": "final_plan",
        "title": "final_plan",
        "content": "candidate",
        "status": "active",
        "iteration": 1,
        "metadata": {
            "plan": {
                "topic": "publication write gate",
                "sources": [],
                "sections": [],
                "challenges": [],
                "recommendations": [],
            },
        },
    }
    state["run"]["status"] = "failed"
    state["quality"]["blockers"] = ["invalid_final_plan_citations"]

    previous = Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            _save_outputs(_OutputLogger(), state)
            assert not Path("final_plan.md").exists()

            state["run"]["status"] = "completed"
            state["quality"]["blockers"] = []
            _save_outputs(_OutputLogger(), state)
            assert Path("final_plan.md").exists()
        finally:
            os.chdir(previous)


def test_failed_run_is_not_reused_as_successful_history() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp) / "run-failed"
        snapshots = run_dir / "snapshots"
        snapshots.mkdir(parents=True)
        (snapshots / "001_fail.json").write_text(
            '{"run": {"status": "failed"}}',
            encoding="utf-8",
        )
        assert not _run_is_completed(run_dir)

        (snapshots / "002_stop.json").write_text(
            '{"run": {"status": "completed"}}',
            encoding="utf-8",
        )
        assert _run_is_completed(run_dir)


if __name__ == "__main__":
    test_query_generation_drops_model_self_narration()
    test_query_generation_drops_thinking_progress_headings()
    test_query_filter_rejects_observed_plain_progress_lines()
    test_reader_facing_filter_keeps_last_completed_document()
    test_internal_evidence_audit_is_removed_from_public_draft()
    test_backtrack_search_preserves_existing_evidence_ids()
    test_user_import_is_promoted_to_numbered_local_evidence()
    test_non_pdf_payload_is_not_sent_to_pdf_parser()
    test_deterministic_queries_are_search_engine_sized()
    test_dataify_search_redirect_is_not_a_source()
    test_url_verify_only_returns_and_caches_citable_sources()
    test_explicitly_rejected_evidence_is_not_admissible()
    test_finalizer_does_not_force_unrelated_evidence()
    test_invalid_final_citation_blocks_publication_quality()
    test_partial_claim_support_requires_revision()
    test_markdown_sources_are_replaced_from_plan()
    test_project_can_preserve_strict_draft_markdown()
    test_failed_candidate_is_not_publishable()
    test_failed_candidate_does_not_overwrite_root_output()
    test_failed_run_is_not_reused_as_successful_history()
    print("Quality guard tests passed")
