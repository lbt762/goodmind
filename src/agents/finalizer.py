"""Finalizer node — programmatic draft→JSON with LLM only for short metadata."""

from __future__ import annotations

import json
import re
import traceback
from typing import TYPE_CHECKING, Any

from langchain_core.messages import HumanMessage

if TYPE_CHECKING:
    from src.graph import PipelineState

from src.agents.providers import get_registry
from src.constants import (
    DRAFT_INTRO_MAX_CHARS,
    DRAFT_SUMMARY_MAX_CHARS,
    ERROR_CONTEXT_MAX_CHARS,
    FINDING_MAX_CHARS,
    FINDING_SHORT_MAX_CHARS,
    MIN_EXECUTIVE_SUMMARY_CHARS,
    MIN_RESEARCH_QUESTION_CHARS,
    MIN_SECTION_CONTENT_CHARS,
    SNIPPET_MAX_CHARS,
)
from src.error_handling import safe_json_loads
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
from langchain_core.runnables import RunnableConfig
from src.utils import (
    build_messages,
    extract_evidence_ids,
    extract_json_from_response,
    format_evidence_compact,
    format_evidence_table,
    utc_now,
)

_FIN = get_role_config("finalizer")
_EID_RE = re.compile(r"\[E(\d{3})\]")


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
    """Alias for backward compat; delegates to shared util."""
    return extract_json_from_response(text)


# ---------------------------------------------------------------------------
# Draft parsing — extract sections programmatically
# ---------------------------------------------------------------------------

_SKIP_TITLES = {"CITED", "EXCLUDED", "Evidence Accountability"}
_CRITIQUE_PATTERNS = re.compile(
    r"(自我批判|self.critique|self.review|对原.?draft|修订说明|changes?\s*made|revision\s*notes)",
    re.IGNORECASE,
)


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
        # Skip self-critique / revision meta-commentary sections
        if _CRITIQUE_PATTERNS.search(title):
            continue
        # Skip short sections (critique items, dividers, titles)
        if len(s["content"]) < MIN_SECTION_CONTENT_CHARS:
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
            "finding": sent[:FINDING_MAX_CHARS],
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
                "finding": content[:FINDING_SHORT_MAX_CHARS].strip(),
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
    evidence_compact = format_evidence_compact(state.get("evidence_table", []))
    titles_text = "\n".join(f"  {i+1}. {t}" for i, t in enumerate(section_titles))
    draft_summary = state["draft"][:DRAFT_SUMMARY_MAX_CHARS].replace("\n", " ").strip()

    prompt = get_prompt("finalize_meta").format_map({
        "topic": state["topic"],
        "constraints": state["constraints"],
        "section_titles": titles_text,
        "draft_summary": draft_summary,
        "evidence_compact": evidence_compact,
    })
    messages = build_messages(_FIN["system"], prompt)

    resp = await llm.ainvoke(messages)
    raw = _extract_text(resp)
    cleaned = _extract_json(raw)
    try:
        meta = safe_json_loads(cleaned, "finalize_meta")
    except ValueError as e:
        logger.log_event("finalize_meta", "error", error=str(e))
        raise

    # Validate minimum lengths
    if len(meta.get("research_question", "")) < MIN_RESEARCH_QUESTION_CHARS:
        meta["research_question"] = f"关于{state.get('topic', '未知主题')}的核心研究问题与技术挑战分析"
    if len(meta.get("executive_summary", "")) < MIN_EXECUTIVE_SUMMARY_CHARS:
        logger.log_event("finalize_meta", "warning",
                         msg="executive_summary too short, will pad from draft")
        # Pad from draft intro
        draft_intro = state.get("draft", "")[:DRAFT_INTRO_MAX_CHARS].replace("\n", " ").strip()
        meta["executive_summary"] = (
            meta.get("executive_summary", "") + " " + draft_intro
        )

    return meta


# ---------------------------------------------------------------------------
# Main finalize node
# ---------------------------------------------------------------------------

async def finalize_node(
    state: PipelineState,
    config: RunnableConfig,
) -> dict[str, Any]:
    logger: RunLogger = config["configurable"]["logger"]
    draft = state.get("draft", "")

    try:
        llm = get_registry().get_for_stage("finalize")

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
    except Exception:
        logger.log_event("finalizer", "all_methods_failed", msg="using minimal fallback")
        return _finalize_minimal_fallback(state)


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
        "evidence_table": evidence_text,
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

    # 1b. Restore draft citations lost during programmatic conversion.
    # When _parse_draft_sections filters short sections, their [E###] refs
    # get dropped. Track them for source building but don't pollute visible text.
    if draft_manifest:
        lost = [eid for eid in draft_manifest if eid not in cited_ids]
        if lost:
            cited_ids = list(cited_ids) + lost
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
        evidence_table_size=len(state.get("evidence_table", [])),
        raw_sources_size=len(state.get("sources", [])),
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

    # 5. Backfill from raw search results if cited evidence yielded < 3 sources.
    # This ensures the report always has a minimum references section.
    if len(built_sources) < 3:
        for s in state.get("sources", []):
            if len(built_sources) >= 3:
                break
            if s["url"] not in seen_urls:
                built_sources.append(Source(**s))
                seen_urls.add(s["url"])

    # 6. Warn if insufficient sources (don't fabricate fake data)
    if len(built_sources) < 3:
        logger.log_event(
            "finalize_sources", "warning",
            message=f"Only {len(built_sources)} valid sources found (minimum: 3). "
                    "Report may lack sufficient references.",
            built_count=len(built_sources),
        )

    plan.sources = built_sources
    return plan


def _build_snippet(item: dict, eid: str) -> str:
    parts = []
    if item.get("snippet"):
        parts.append(item["snippet"][:SNIPPET_MAX_CHARS])
    elif item.get("claim"):
        parts.append(item["claim"][:SNIPPET_MAX_CHARS])
    parts.append(f"[{eid}]")
    return " ".join(parts)


def _finalize_minimal_fallback(state: dict[str, Any]) -> dict[str, Any]:
    """Minimal fallback when all LLM methods fail."""
    sections = _parse_draft_sections(state.get("draft", ""))

    # Ensure at least 4 sections with 300+ chars each
    while len(sections) < 4:
        sections.append({
            "title": f"研究内容 {len(sections) + 1}",
            "content": "由于模型调用失败，此部分内容未能生成。建议检查 API 配置、网络连接和模型可用性，然后重新运行 finalize 阶段以生成完整的研究报告内容。" * 3
        })

    # Ensure each section has 300+ chars
    for s in sections:
        if len(s["content"]) < 300:
            s["content"] = s["content"] + "。" + "此部分内容因模型调用失败而不完整，建议重新运行以获取完整分析。" * 5

    # Ensure executive_summary has 200+ chars
    draft_text = state.get("draft", "")
    summary = draft_text[:500] if draft_text else ""
    if len(summary) < 200:
        summary = f"关于{state.get('topic', '未知主题')}的研究报告生成过程中遇到模型调用失败。" + "建议检查 API 配置和网络连接，确保所有必需的环境变量已正确设置，然后重新运行 finalize 阶段以生成完整的研究摘要和分析内容。" * 2

    # Ensure topic has 5+ chars
    topic = state.get("topic", "研究报告主题")
    if len(topic) < 5:
        topic = "研究报告主题"

    plan = ResearchPlan(
        topic=topic,
        generated_at=utc_now(),
        research_question=f"关于{state.get('topic', '未知主题')}的核心研究问题与技术挑战分析",
        executive_summary=summary,
        sections=[
            ReportSection(
                title=s["title"],
                content=s["content"],
                key_findings=[],
            )
            for s in sections[:6]
        ],
        challenges=[
            Challenge(
                problem="研究数据来源不足或模型调用失败",
                impact="影响研究分析的深度和准确性，建议检查配置",
                status="待解决"
            ),
            Challenge(
                problem="API 连接不稳定或响应格式异常",
                impact="导致数据获取失败，需要验证网络和代理配置",
                status="待解决"
            )
        ],
        recommendations=[
            Recommendation(
                title="补充数据源",
                rationale="建议增加更多搜索适配器或检查当前 API 配置和网络连接状态，以提高研究数据的质量、覆盖范围和分析深度，确保研究结果的准确性和完整性",
                priority="高优先级"
            ),
            Recommendation(
                title="验证模型配置",
                rationale="检查 providers.json 中的模型配置和 API 密钥是否正确，确保所有必需的环境变量已设置",
                priority="中优先级"
            ),
            Recommendation(
                title="测试备用端点",
                rationale="如果主 API 端点不稳定，尝试切换到备用 URL（如 hk.linkapi.ai 或 linkapi.cc）",
                priority="中优先级"
            )
        ],
        sources=[
            Source(title="配置文档", url="file://providers.json", snippet="模型配置参考文件，包含所有 provider 定义"),
            Source(title="环境变量", url="file://.env", snippet="API 密钥和端点配置文件"),
            Source(title="项目文档", url="file://README.md", snippet="项目使用说明和配置指南")
        ],
    )
    return {"final_plan": plan.model_dump()}
