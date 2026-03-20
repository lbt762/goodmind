"""Finalizer node — programmatic draft→JSON with LLM only for short metadata."""

from __future__ import annotations

import json
import re
import traceback
from typing import TYPE_CHECKING, Any

from langchain_core.messages import HumanMessage, SystemMessage

if TYPE_CHECKING:
    from src.graph import PipelineState

from src.agents.providers import Providers
from src.logger import RunLogger
from src.models import (
    Challenge,
    KeyFinding,
    Recommendation,
    ReportSection,
    ResearchPlan,
    Source,
)
from src.project import get_prompt, get_role_config
from src.roles import get_llm
from src.utils import build_messages, extract_evidence_ids, format_evidence_table, utc_now

_FIN = get_role_config("finalizer")
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?\s*```", re.DOTALL)
_THINK_RE = re.compile(r"<think(?:ing)?>\s*.*?\s*</think(?:ing)?>", re.DOTALL)
_EID_RE = re.compile(r"\[E(\d{3})\]")

# Minimum content length to consider a section as "real" (not critique/divider)
_MIN_SECTION_CHARS = 500


# ---------------------------------------------------------------------------
# Text extraction helpers
# ---------------------------------------------------------------------------

def _extract_text(resp: Any) -> str:
    content = resp.content if hasattr(resp, "content") else str(resp)
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "\n".join(parts)
    return content


def _extract_json(text: str) -> str:
    m = _JSON_FENCE_RE.search(text)
    if m:
        return m.group(1).strip()
    open_fence = re.search(r"```(?:json)?\s*\n?", text)
    if open_fence:
        text = text[open_fence.end():]
    text = _THINK_RE.sub("", text).strip()
    return text


# ---------------------------------------------------------------------------
# Draft parsing — extract sections programmatically
# ---------------------------------------------------------------------------

_SKIP_TITLES = {"CITED", "EXCLUDED", "Evidence Accountability"}


def _parse_draft_sections(draft: str) -> list[dict[str, str]]:
    """Split draft into sections by ## headings.

    Returns [{title, content}, ...] for substantial content sections.
    Skips self-critique items, appendices, and short dividers.
    """
    lines = draft.split("\n")
    sections: list[dict[str, str]] = []
    current_title: str | None = None
    current_lines: list[str] = []

    for line in lines:
        if line.startswith("## "):
            if current_title is not None:
                sections.append({
                    "title": current_title,
                    "content": "\n".join(current_lines).strip(),
                })
            current_title = line[3:].strip()
            current_lines = []
        else:
            current_lines.append(line)

    if current_title is not None:
        sections.append({
            "title": current_title,
            "content": "\n".join(current_lines).strip(),
        })

    # Filter: keep only substantial content sections
    filtered: list[dict[str, str]] = []
    for s in sections:
        title = s["title"].strip()
        # Skip known appendix sections
        if any(title.startswith(skip) for skip in _SKIP_TITLES):
            continue
        # Skip short sections (critique items, dividers, titles)
        if len(s["content"]) < _MIN_SECTION_CHARS:
            continue
        filtered.append(s)

    return filtered


def _extract_key_findings(
    content: str, max_findings: int = 3,
) -> list[dict[str, str]]:
    """Extract key findings from section content by locating evidence-cited sentences."""
    # Split on Chinese/English sentence boundaries
    sentences = re.split(r"(?<=[。.!?！？\n])", content)

    findings: list[dict[str, str]] = []
    seen_eids: set[str] = set()

    for sent in sentences:
        sent = sent.strip()
        if len(sent) < 15:
            continue
        eids = _EID_RE.findall(sent)
        if not eids:
            continue
        # Only include new EIDs
        new_eids = [e for e in eids if e not in seen_eids]
        if not new_eids:
            continue
        for e in new_eids:
            seen_eids.add(e)
        findings.append({
            "finding": sent[:300],
            "evidence_ids": " ".join(f"[E{e}]" for e in new_eids),
            "significance": "基于证据的核心研究发现",
        })
        if len(findings) >= max_findings:
            break

    # Fallback: if no sentence-level findings, use first EIDs in content
    if not findings:
        all_eids = _EID_RE.findall(content)
        if all_eids:
            findings.append({
                "finding": content[:100].strip(),
                "evidence_ids": " ".join(f"[E{e}]" for e in all_eids[:3]),
                "significance": "章节主要研究发现",
            })

    return findings


# ---------------------------------------------------------------------------
# LLM metadata generation — only short fields
# ---------------------------------------------------------------------------

async def _generate_metadata(
    llm: Any,
    state: dict[str, Any],
    section_titles: list[str],
    logger: RunLogger,
) -> dict[str, Any]:
    """Ask LLM to generate only short metadata fields (no section content)."""
    evidence_text = format_evidence_table(state.get("evidence_table", []))
    titles_text = "\n".join(f"  {i+1}. {t}" for i, t in enumerate(section_titles))

    prompt = get_prompt("finalize_meta").format_map({
        "topic": state["topic"],
        "constraints": state["constraints"],
        "section_titles": titles_text,
        "draft": state["draft"],
        "verification_report": state.get("verification_report", ""),
        "evidence_table": evidence_text,
    })
    messages = build_messages(_FIN["system"], prompt)

    resp = await llm.ainvoke(messages)
    raw = _extract_text(resp)
    cleaned = _extract_json(raw)
    meta = json.loads(cleaned)

    # Validate minimum lengths
    if len(meta.get("research_question", "")) < 20:
        meta["research_question"] = f"关于{state['topic']}的核心研究问题与技术挑战分析"
    if len(meta.get("executive_summary", "")) < 200:
        logger.log_event("finalize_meta", "warning",
                         msg="executive_summary too short, will pad from draft")
        # Pad from draft intro
        draft_intro = state["draft"][:500].replace("\n", " ").strip()
        meta["executive_summary"] = (
            meta.get("executive_summary", "") + " " + draft_intro
        )

    return meta


# ---------------------------------------------------------------------------
# Main finalize node
# ---------------------------------------------------------------------------

async def finalize_node(
    state: PipelineState,
    providers: Providers,
    logger: RunLogger,
) -> dict[str, Any]:
    draft = state.get("draft", "")
    llm = get_llm(providers, "finalizer")

    # --- Try programmatic approach first ---
    sections = _parse_draft_sections(draft)
    if len(sections) >= 4:
        try:
            plan = await _finalize_programmatic(
                llm, state, sections, logger,
            )
            logger.log_event("finalizer", "ok", method="programmatic",
                             section_count=len(sections))
            return {"final_plan": plan.model_dump()}
        except Exception as exc:
            logger.log_event("finalizer", "programmatic_failed",
                             error=f"{type(exc).__name__}: {exc}")
            logger.save_failure_sample("finalizer_programmatic", {
                "error": str(exc),
                "traceback": traceback.format_exc(),
            })
    else:
        logger.log_event("finalizer", "skip_programmatic",
                         reason=f"only {len(sections)} sections parsed (need >= 4)")

    # --- Fallback: full LLM approach ---
    return await _finalize_llm_full(state, llm, logger)


async def _finalize_programmatic(
    llm: Any,
    state: dict[str, Any],
    sections: list[dict[str, str]],
    logger: RunLogger,
) -> ResearchPlan:
    """Build ResearchPlan with programmatic content + LLM metadata."""
    section_titles = [s["title"] for s in sections]

    # Step 1: Extract key_findings per section (pure code, no LLM)
    for sec in sections:
        sec["key_findings"] = _extract_key_findings(sec["content"])

    # Step 2: LLM generates only short metadata
    meta = await _generate_metadata(llm, state, section_titles, logger)

    # Step 3: Assemble ResearchPlan
    report_sections = [
        ReportSection(
            title=sec["title"],
            content=sec["content"],
            key_findings=[KeyFinding(**kf) for kf in sec["key_findings"]],
        )
        for sec in sections
    ]

    challenges = [Challenge(**c) for c in meta.get("challenges", [])]
    recommendations = [Recommendation(**r) for r in meta.get("recommendations", [])]

    plan = ResearchPlan(
        topic=state["topic"],
        generated_at=utc_now(),
        research_question=meta["research_question"],
        executive_summary=meta["executive_summary"],
        sections=report_sections,
        challenges=challenges,
        recommendations=recommendations,
        sources=[],  # filled by _post_process
    )

    draft_manifest = extract_evidence_ids(state.get("draft", ""))
    plan = _post_process(plan, state, logger, draft_manifest)

    logger.log_event("finalize_programmatic", "ok",
                     sections=len(report_sections),
                     challenges=len(challenges),
                     recommendations=len(recommendations),
                     content_chars=[len(s["content"]) for s in sections])
    return plan


# ---------------------------------------------------------------------------
# Fallback: full LLM approach (original logic)
# ---------------------------------------------------------------------------

async def _invoke_and_parse(
    llm: Any, messages: list, logger: RunLogger, attempt: int,
) -> ResearchPlan:
    resp = await llm.ainvoke(messages)
    raw = _extract_text(resp)
    stop = (
        getattr(resp, "response_metadata", {}).get("stop_reason")
        or getattr(resp, "response_metadata", {}).get("finish_reason")
    )
    if stop == "max_tokens":
        logger.log_event("finalizer", "truncated", attempt=attempt)
    cleaned = _extract_json(raw)
    return ResearchPlan.model_validate_json(cleaned)


async def _finalize_llm_full(
    state: dict[str, Any],
    llm: Any,
    logger: RunLogger,
) -> dict[str, Any]:
    """Original full-LLM finalize: ask model to produce entire JSON."""
    schema = ResearchPlan.model_json_schema()
    evidence_text = format_evidence_table(state.get("evidence_table", []))

    prompt = get_prompt("finalize").format_map({
        "schema_json": json.dumps(schema, ensure_ascii=False),
        "topic": state["topic"],
        "constraints": state["constraints"],
        "direction": state.get("direction_context", ""),
        "draft": state["draft"],
        "critique_technical": state.get("critique_technical", ""),
        "critique_product": state.get("critique_product", ""),
        "verification_report": state.get("verification_report", ""),
        "evidence_table": evidence_text,
        "sources_json": evidence_text,
        "content_scope": _FIN.get("content_scope", ""),
    })
    messages = build_messages(_FIN["system"], prompt)
    draft_manifest = extract_evidence_ids(state.get("draft", ""))

    # Attempt 1
    first_err_str = ""
    try:
        plan = await _invoke_and_parse(llm, messages, logger, 1)
        plan = _post_process(plan, state, logger, draft_manifest)
        logger.log_event("finalizer", "ok", method="llm_full", attempt=1)
        return {"final_plan": plan.model_dump()}
    except Exception as exc:
        first_err_str = str(exc)
        logger.log_event("finalizer", "retry", attempt=1, error=first_err_str)
        logger.save_failure_sample("finalizer_attempt1", {
            "error": first_err_str,
            "traceback": traceback.format_exc(),
        })

    # Attempt 2: repair
    repair_prompt = get_prompt("finalize_repair").format_map({
        "schema_json": json.dumps(schema, ensure_ascii=False),
        "error": first_err_str,
        "sources_json": evidence_text,
        "draft": state["draft"],
    })
    repair_messages = build_messages(_FIN["system"], repair_prompt)
    plan = await _invoke_and_parse(llm, repair_messages, logger, 2)
    plan = _post_process(plan, state, logger, draft_manifest)
    logger.log_event("finalizer", "ok", method="llm_full", attempt=2)
    return {"final_plan": plan.model_dump()}


# ---------------------------------------------------------------------------
# Post-processing: citation gate + source building
# ---------------------------------------------------------------------------

def _post_process(
    plan: ResearchPlan,
    state: dict[str, Any],
    logger: RunLogger,
    draft_manifest: list[str] | None = None,
) -> ResearchPlan:
    plan.generated_at = utc_now()

    # 1. Collect all [E###] IDs referenced in the plan
    plan_text = plan.model_dump_json()
    cited_ids = extract_evidence_ids(plan_text)

    # 1b. Restore draft citations lost during conversion
    if draft_manifest:
        lost = [eid for eid in draft_manifest if eid not in cited_ids]
        if lost and plan.executive_summary:
            plan.executive_summary += " " + " ".join(f"[{eid}]" for eid in lost)
            plan_text = plan.model_dump_json()
            cited_ids = extract_evidence_ids(plan_text)
            logger.log_event(
                "citation_manifest_repair", "repaired",
                draft_count=len(draft_manifest),
                plan_count=len(cited_ids),
                restored=lost,
            )

    # 2. Build evidence lookup
    evidence_by_id: dict[str, dict] = {}
    for item in state.get("evidence_table", []):
        evidence_by_id[item["eid"]] = item

    # 3. Split into mapped (has URL) vs unmapped
    mapped_ids = [
        eid for eid in cited_ids
        if eid in evidence_by_id and evidence_by_id[eid].get("url")
    ]
    unmapped_ids = [
        eid for eid in cited_ids
        if eid not in evidence_by_id or not evidence_by_id[eid].get("url")
    ]

    logger.log_event(
        "citation_gate", "ok",
        cited=len(cited_ids),
        mapped=len(mapped_ids),
        unmapped=len(unmapped_ids),
        unmapped_ids=unmapped_ids[:20],
    )

    # 4. Build sources from cited evidence with URLs
    seen_urls: set[str] = set()
    built_sources: list[Source] = []
    for eid in mapped_ids:
        item = evidence_by_id[eid]
        url = item["url"]
        if url in seen_urls:
            continue
        seen_urls.add(url)
        built_sources.append(Source(
            title=item.get("title") or item.get("claim", "Untitled"),
            url=url,
            snippet=_build_snippet(item, eid),
        ))

    # 5. Backfill to minimum 3 sources
    if len(built_sources) < 3:
        for s in state.get("sources", [])[:12]:
            if s["url"] not in seen_urls:
                built_sources.append(Source(**s))
                seen_urls.add(s["url"])
            if len(built_sources) >= 3:
                break

    plan.sources = built_sources
    return plan


def _build_snippet(item: dict, eid: str) -> str:
    parts = []
    if item.get("snippet"):
        parts.append(item["snippet"][:200])
    elif item.get("claim"):
        parts.append(item["claim"][:200])
    parts.append(f"[{eid}]")
    return " ".join(parts)
