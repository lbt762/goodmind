"""Planner node — synthesizes all reports into a draft plan."""

from __future__ import annotations

import json
import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.graph import PipelineState

from langchain_core.runnables import RunnableConfig

from src.agents.providers import get_registry
from src.context import fit_reports_and_evidence
from src.cot import ainvoke_with_private_cot
from src.project import get_prompt, get_role_config
from src.utils import (
    EmptyLLMResponseError,
    ainvoke_with_stage_fallbacks,
    build_all_reports_text,
    build_messages,
    extract_evidence_ids,
    extract_text_from_response,
    fallback_stderr_enabled,
    format_evidence_table,
    sanitize_reader_facing_text,
    strip_internal_evidence_audit_sections,
)

_PLAN = get_role_config("planner")


def _build_routing_hints(signals: dict[str, Any]) -> str:
    if not signals:
        return ""
    hints: list[str] = []
    if signals.get("require_benchmarks"):
        hints.append(
            "Evidence is predominantly academic. For each claim, include "
            "specific benchmark names, datasets, metrics, and exact numbers."
        )
    if signals.get("evidence_scarce"):
        hints.append(
            "Evidence is limited. Maximize use of every available source. "
            "Do not leave any evidence item uncited."
        )
    if signals.get("academic_ratio", 0) < 0.2:
        hints.append(
            "Evidence is mostly non-academic (industry reports, documentation, news). "
            "Focus on practical insights and real-world case studies."
        )
    if signals.get("depth_ratio", 1) < 0.3:
        hints.append(
            "Report depth is uneven across perspectives. Pay extra attention "
            "to perspectives with thinner coverage."
        )
    return "\n".join(f"- {h}" for h in hints) if hints else ""


async def draft_node(state: "PipelineState", config: RunnableConfig) -> dict[str, Any]:
    registry = get_registry()
    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    configurable = configurable if isinstance(configurable, dict) else {}
    workspace = configurable.get("workspace")
    if workspace:
        from src.model_selection import append_selection_to_config, select_llm_for_stage
        selection = select_llm_for_stage(workspace, "draft", config)
        llm = selection["llm"]
        append_selection_to_config(config, selection)
    else:
        llm = registry.get_for_stage("draft")

    # Log model selection
    from src.node_logger import log_stage_model
    provider = selection["provider"] if workspace else registry.get_stage_provider_name("draft")
    log_stage_model("draft", provider)

    evidence_text = format_evidence_table(state.get("evidence_table", []))
    signals = state.get("routing_signals") or {}
    # Research needs full reports for comprehensive synthesis — no compaction.
    all_reports = build_all_reports_text(state)

    draft_provider = provider
    all_reports, evidence_text = fit_reports_and_evidence(state.get("reports", []), all_reports, evidence_text, draft_provider)

    variables = {
        "topic": str(state.get("topic") or "Research topic"),
        "constraints": str(state.get("constraints") or "No additional constraints."),
        "direction": state.get("direction_context", ""),
        "memory_hits_json": json.dumps(state.get("memory_hits", []), ensure_ascii=False),
        "deep_analysis": state.get("deep_analysis", ""),
        "all_reports": all_reports,
        "evidence_table": evidence_text,
        "safety_requirement": _PLAN.get("safety_requirement", ""),
        "routing_hints": _build_routing_hints(signals),
        "revision_context": _build_revision_context(state),
        "interaction_brief": _format_interaction_brief(state.get("interaction_brief", [])),
        "insight_ledger": _format_insight_ledger(state.get("insight_ledger", [])),
    }
    if workspace:
        from src.workspace.prompts import build_workspace_prompt
        prompt = build_workspace_prompt(workspace, "draft", variables)
    else:
        prompt = get_prompt("draft").format_map(variables)
    prompt += _final_document_title_policy()
    prompt += (
        "\n\n--- PUBLIC OUTPUT ONLY ---\n"
        "Return only the completed reader-facing draft. Do not include planning "
        "notes, progress updates, scratchpad headings, self-talk, or statements "
        "about what you are about to write. Begin directly with the document. "
        "Internal evidence-allocation aids such as Evidence Accountability, "
        "SECTION_ALLOCATION, CITED/EXCLUDED inventories, and IB identifiers must "
        "not appear unless the user's output constraints explicitly request them.\n"
        "Treat the evidence table as the source of factual claims. Write one claim per sentence "
        "with its directly supporting citation and scope. Label a possible explanation as a hypothesis "
        "or omit it. Length and report depth follow the evidence and the user's requirements. "
        "If the sources establish only a few findings, keep the report concise.\n"
    )
    revision_context = variables["revision_context"]
    if revision_context:
        prompt += (
            "\n\n--- VERIFICATION AND REVIEW REVISION CONTEXT ---\n"
            f"{revision_context}\n"
            "Resolve every listed blocker. Remove an unsupported claim or replace it with the "
            "specific evidence-supported portion and its scope. Record any missing fact as an open "
            "question. Keep supported findings and avoid introducing new factual assertions in the revision.\n"
        )
    brief = variables["interaction_brief"]
    ledger = variables["insight_ledger"]
    if brief or ledger:
        prompt += (
            "\n\n--- STRUCTURED CROSS-PERSPECTIVE BRIEF ---\n"
            f"{brief or '(no interaction brief)'}\n\n"
            "--- INSIGHT LEDGER ---\n"
            f"{ledger or '(no insight ledger)'}\n\n"
            "You must consume these ledger and brief entries by turning them "
            "into explicit trade-offs, dependencies, conflicts, caveats, or "
            "recommendations. Do not merely mention that perspectives exist.\n"
        )
    # Draft gate retry: append the failed draft + specific feedback so the LLM
    # revises incrementally. Without this, it would regenerate from scratch and
    # likely produce the same structural issues.
    feedback = state.get("_draft_feedback", "")
    prev_draft = state.get("draft", "")
    if feedback and prev_draft:
        prompt += (
            f"\n\n--- REVISION REQUEST ---\n"
            f"{feedback}\n\n"
            f"YOUR PREVIOUS DRAFT (revise and expand, do NOT start over):\n"
            f"{prev_draft}\n"
            f"--- END PREVIOUS DRAFT ---\n"
        )

    messages = build_messages(_PLAN["system"], prompt)

    active_provider = provider

    async def _invoke_draft(candidate_llm: Any, candidate_provider: str) -> str:
        resp = await ainvoke_with_private_cot(
            candidate_llm,
            messages,
            stage="draft",
            agent="draft",
            config=config,
            output_contract="reader-facing draft plan with inline [E###] citations",
        )
        raw_text = extract_text_from_response(getattr(resp, "content", ""))
        text, filter_info = sanitize_reader_facing_text(raw_text)
        audit_filter_info = {"removed_sections": 0, "removed_chars": 0}
        if bool((state.get("output_policy") or {}).get("hide_internal_evidence_audit")):
            text, audit_filter_info = strip_internal_evidence_audit_sections(text)
        logger = configurable.get("logger")
        if filter_info.get("removed_blocks") and logger and hasattr(logger, "log_event"):
            logger.log_event(
                "reader_output_filter",
                "warning",
                stage_name="draft",
                provider=candidate_provider,
                removed_blocks=filter_info["removed_blocks"],
                removed_chars=filter_info["removed_chars"],
            )
        if audit_filter_info.get("removed_sections") and logger and hasattr(logger, "log_event"):
            logger.log_event(
                "reader_output_filter",
                "warning",
                stage_name="draft",
                provider=candidate_provider,
                removed_internal_audit_sections=audit_filter_info["removed_sections"],
                removed_chars=audit_filter_info["removed_chars"],
            )
        if not text.strip():
            _record_provider_failure(config, candidate_provider, "draft", "empty_response")
            raise EmptyLLMResponseError(
                "draft",
                candidate_provider,
                "no reader-facing draft remained after filtering process narration",
            )
        _provider_stderr(f"[INFO] draft: received response from {candidate_provider}")
        return text

    async def _primary() -> str:
        nonlocal active_provider
        active_provider = provider
        _provider_stderr(f"[INFO] draft: invoking {provider}...")
        return await _invoke_draft(llm, provider)

    async def _fallback(candidate_llm: Any) -> str:
        nonlocal active_provider
        active_provider = _provider_name_for_llm(registry, candidate_llm) or "fallback"
        _provider_stderr(f"[INFO] draft: trying {active_provider}")
        return await _invoke_draft(candidate_llm, active_provider)

    try:
        text = await ainvoke_with_stage_fallbacks(
            primary=_primary,
            fallback_factory=_fallback,
            registry=registry,
            stage="draft",
            provider=provider,
            attempts=3,
            retry_base_seconds=4,
            log_prefix="draft",
            config=config,
        )
    except Exception as exc:
        _record_provider_failure(config, active_provider, "draft", type(exc).__name__)
        text = _build_deterministic_draft(
            state,
            failure_reason=f"{type(exc).__name__}: {exc}",
        )
        logger = configurable.get("logger")
        if logger and hasattr(logger, "log_event"):
            logger.log_event(
                "draft_fallback",
                "warning",
                provider=active_provider,
                error=f"{type(exc).__name__}: {exc}",
                content_length=len(text),
            )
    return {"draft": text}


def _build_revision_context(state: "PipelineState") -> str:
    parts: list[str] = []
    progress = state.get("verification_state")
    verdicts = progress.get("verdicts") if isinstance(progress, dict) else {}
    blocked = [
        verdict for verdict in verdicts.values() if isinstance(verdict, dict) and verdict.get("verdict") in {
            "PARTIAL", "UNSUPPORTED", "FABRICATED", "UNVERIFIED", "NEEDS_EXTERNAL_CHECK",
        }
    ] if isinstance(verdicts, dict) else []
    verification = str(state.get("verification_report") or "").strip()
    if blocked:
        parts.append("Claims to correct before publication\n" + "\n".join(
            f"- {row.get('claim_id', '')} {row.get('verdict', '')}\n"
            f"  {row.get('claim', '')}\n"
            f"  {row.get('reason', '')}"
            for row in blocked[:24]
        ))
    elif verification:
        parts.append("Verification report:\n" + verification[:6000])

    for label, value in (
        ("Technical critique", state.get("critique_technical", "")),
        ("Product critique", state.get("critique_product", "")),
    ):
        text = str(value or "").strip()
        if text:
            parts.append(f"{label}:\n{text[:3000]}")

    reviews = state.get("reviews", []) or []
    for review in reviews[:4]:
        if not isinstance(review, dict):
            continue
        angle = str(review.get("angle") or "Review")
        text = str(review.get("text") or "").strip()
        if text:
            parts.append(f"{angle}:\n{text[:3000]}")

    return "\n\n".join(parts)


def _final_document_title_policy() -> str:
    return (
        "\n\n--- FINAL DOCUMENT TITLE POLICY ---\n"
        "You are responsible for the final reader-facing section titles in the draft.\n"
        "Use top-level Markdown headings (#) only for final document sections, not "
        "for code comments, numbered implementation steps, or internal notes.\n"
        "Use concise, polished titles that describe the decision or deliverable.\n"
        "Avoid generic titles such as \"Final table\", \"Summary\", \"Section 4\", "
        "\"Option B\", or one-word headings.\n"
        "Each top-level section title should be stable enough for final_plan.sections[].title.\n"
        "Good examples:\n"
        "# Decision 1: Model Complexity Upgrade Path\n"
        "# Decision 2: Prerequisite Graph Granularity\n"
        "# Decision 3: Knowledge Graph Adoption Boundary\n"
        "# Integrated Decision Matrix\n"
        "# 90-Day Implementation Roadmap\n"
        "Keep all evidence citations [E###] in the body of the relevant section."
    )


def _format_interaction_brief(items: Any) -> str:
    lines: list[str] = []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        related = ", ".join(
            str(v) for v in item.get("related_insight_ids", []) or [] if str(v)
        )
        between = ", ".join(str(v) for v in item.get("between", []) or [] if str(v))
        line = (
            f"- {item.get('id', '')} [{item.get('type', '')}] "
            f"{between}: {item.get('description', '')}"
        ).strip()
        if related:
            line += f" Related insights: {related}."
        instruction = str(item.get("draft_instruction") or "")
        if instruction:
            line += f" Instruction: {instruction}"
        lines.append(line)
    return "\n".join(lines[:30])


def _format_insight_ledger(items: Any) -> str:
    lines: list[str] = []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        if "draft" not in set(item.get("relevant_stages", []) or []):
            continue
        eids = " ".join(f"[{eid}]" for eid in item.get("evidence_ids", []) or [] if str(eid))
        confidence = item.get("confidence", "")
        line = f"- {item.get('id', '')} ({confidence}): {item.get('summary', '')} {eids}".strip()
        lines.append(line)
    return "\n".join(lines[:40])


def _record_provider_failure(
    config: RunnableConfig,
    provider: str,
    node: str,
    error_type: str,
) -> None:
    experience = config.get("configurable", {}).get("experience")
    if not experience or not hasattr(experience, "record_provider_failure"):
        return
    try:
        experience.record_provider_failure(provider, node, error_type)
    except Exception:
        return


def _provider_stderr(message: str) -> None:
    if fallback_stderr_enabled():
        print(message, file=sys.stderr, flush=True)


def _provider_name_for_llm(registry: Any, llm: Any) -> str:
    for name in getattr(registry, "available_names", []) or []:
        try:
            if registry.get(name) is llm:
                return str(name)
        except Exception:
            continue
    return ""


def _build_deterministic_draft(
    state: dict[str, Any],
    *,
    failure_reason: str,
) -> str:
    """Build a parseable evidence-cited draft when every draft LLM fails.

    This fallback is intentionally conservative: it does not invent new
    findings, and it keeps source IDs visible so verifier/finalizer stages can
    continue with the material already in the workspace.
    """
    topic = str(state.get("topic") or "Research topic").strip() or "Research topic"
    constraints = _compact_text(state.get("constraints", ""), 900)
    evidence_ids = _state_evidence_ids(state)
    citation = _citation_suffix(evidence_ids)
    reports = [
        report for report in state.get("reports", []) or []
        if isinstance(report, dict) and str(report.get("text") or "").strip()
    ]
    if not reports and state.get("deep_analysis"):
        reports = [{
            "perspective": "Deep analysis",
            "text": str(state.get("deep_analysis") or ""),
        }]

    lines: list[str] = [
        "# Executive Synthesis",
        (
            f"This draft was assembled deterministically because the configured "
            f"draft model returned no usable content after retries. The research "
            f"question remains: {topic}. The synthesis below is limited to "
            f"workspace reports, deep analysis, and cited evidence already "
            f"collected in this run {citation}."
        ),
    ]
    if constraints:
        lines.append(f"Operational constraints: {constraints} {citation}")
    lines.extend([
        "",
        "# Evidence-Grounded Findings",
        _findings_section(reports, state, evidence_ids),
        "",
        "# Revision Priorities",
        _revision_priorities_section(reports, state, evidence_ids),
        "",
        "# Verification And Citation Caveats",
        _caveats_section(state, evidence_ids, failure_reason),
        "",
        "# Actionable Revision Checklist",
        _checklist_section(reports, evidence_ids),
    ])
    return "\n\n".join(part.strip() for part in lines if str(part).strip())


def _findings_section(
    reports: list[dict[str, Any]],
    state: dict[str, Any],
    evidence_ids: list[str],
) -> str:
    bullets: list[str] = []
    for report in reports[:8]:
        perspective = str(report.get("perspective") or "Report")
        text = str(report.get("text") or "")
        sentence = _first_substantial_sentence(text) or _compact_text(text, 360)
        eids = extract_evidence_ids(text) or evidence_ids[:3]
        if sentence:
            bullets.append(f"- {perspective}: {sentence} {_citation_suffix(eids)}")

    deep = str(state.get("deep_analysis") or "").strip()
    if deep:
        bullets.append(
            f"- Cross-perspective synthesis: {_first_substantial_sentence(deep) or _compact_text(deep, 360)} "
            f"{_citation_suffix(extract_evidence_ids(deep) or evidence_ids[:3])}"
        )

    if bullets:
        return "\n".join(bullets)
    return (
        "The workspace has enough evidence to continue, but no report text was "
        f"available for detailed synthesis. Treat this section as a placeholder "
        f"for verifier review {_citation_suffix(evidence_ids)}."
    )


def _revision_priorities_section(
    reports: list[dict[str, Any]],
    state: dict[str, Any],
    evidence_ids: list[str],
) -> str:
    priorities = [
        "Separate must-fix flaws from optional improvements and expression-level edits.",
        "Tie each recommendation to a concrete section, risk type, and evidence basis.",
        "Mark any reference or numeric claim that still needs external verification.",
    ]
    insights = state.get("insight_ledger", []) or []
    for item in insights[:5]:
        if not isinstance(item, dict):
            continue
        summary = _compact_text(item.get("summary", ""), 260)
        if summary:
            priorities.append(summary)
    for report in reports[:4]:
        text = str(report.get("text") or "")
        sentence = _sentence_with_keyword(
            text,
            (
                "risk",
                "\u98ce\u9669",
                "revise",
                "\u4fee\u6539",
                "reject",
                "\u62d2\u7a3f",
                "must",
                "\u5fc5\u987b",
            ),
        )
        if sentence:
            priorities.append(sentence)
    lines = []
    for idx, priority in enumerate(priorities[:10], start=1):
        lines.append(f"{idx}. {priority} {_citation_suffix(evidence_ids, offset=idx - 1)}")
    return "\n".join(lines)


def _caveats_section(
    state: dict[str, Any],
    evidence_ids: list[str],
    failure_reason: str,
) -> str:
    verification = _compact_text(state.get("verification_report", ""), 700)
    caveats = [
        (
            "This draft was generated from committed workspace material after "
            f"draft model failure: {failure_reason[:240]}."
        ),
        "Do not treat uncited assertions as verified; verifier should check each factual claim before finalization.",
    ]
    if verification:
        caveats.append(f"Existing verification context: {verification}")
    if evidence_ids:
        caveats.append(
            "Available evidence IDs should be reused directly and not replaced "
            "with uncited paraphrases."
        )
    return "\n".join(
        f"- {item} {_citation_suffix(evidence_ids, offset=idx)}"
        for idx, item in enumerate(caveats)
    )


def _checklist_section(
    reports: list[dict[str, Any]],
    evidence_ids: list[str],
) -> str:
    report_names = [
        str(report.get("perspective") or "report")
        for report in reports[:6]
    ]
    if not report_names:
        report_names = ["evidence review", "method review", "final synthesis"]
    items = [
        f"For {name}, convert report findings into section-specific revision tasks."
        for name in report_names
    ]
    items.extend([
        "For references, keep only sources whose title, venue, date, and relevance were verified.",
        "For final writing, preserve citations beside the claims they support.",
    ])
    return "\n".join(
        f"- [ ] {item} {_citation_suffix(evidence_ids, offset=idx)}"
        for idx, item in enumerate(items[:10])
    )


def _state_evidence_ids(state: dict[str, Any]) -> list[str]:
    ids: list[str] = []
    for item in state.get("evidence_table", []) or []:
        if isinstance(item, dict) and item.get("eid"):
            ids.append(str(item["eid"]))
    for key in ("deep_analysis", "verification_report", "draft"):
        ids.extend(extract_evidence_ids(str(state.get(key) or "")))
    for report in state.get("reports", []) or []:
        if isinstance(report, dict):
            ids.extend(extract_evidence_ids(str(report.get("text") or "")))
    return list(dict.fromkeys(ids))


def _citation_suffix(
    evidence_ids: list[str],
    *,
    offset: int = 0,
    count: int = 3,
) -> str:
    if not evidence_ids:
        return ""
    rotated = evidence_ids[offset:] + evidence_ids[:offset]
    return " ".join(f"[{eid.strip('[]')}]" for eid in rotated[:count])


def _compact_text(value: Any, limit: int) -> str:
    return " ".join(str(value or "").split())[:limit].strip()


def _first_substantial_sentence(text: str) -> str:
    for sentence in _split_sentences(text):
        cleaned = sentence.strip(" -*\t")
        if len(cleaned) >= 80 and not cleaned.startswith("#"):
            return _compact_text(cleaned, 420)
    return ""


def _sentence_with_keyword(text: str, keywords: tuple[str, ...]) -> str:
    lowered_keywords = tuple(keyword.lower() for keyword in keywords)
    for sentence in _split_sentences(text):
        cleaned = sentence.strip(" -*\t")
        lowered = cleaned.lower()
        if len(cleaned) >= 60 and any(keyword in lowered for keyword in lowered_keywords):
            return _compact_text(cleaned, 360)
    return ""


def _split_sentences(text: str) -> list[str]:
    import re

    parts = re.split(r"(?<=[.!?\u3002\uff01\uff1f])\s+|[\r\n]+", str(text or ""))
    return [part.strip() for part in parts if part.strip()]
