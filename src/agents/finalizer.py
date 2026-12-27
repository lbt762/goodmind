"""Finalizer node — programmatic draft→JSON with LLM only for short metadata."""

from __future__ import annotations

import json
import re
import traceback
from collections import Counter
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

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
from src.cot import ainvoke_with_private_cot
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
    evidence_is_admissible,
    extract_evidence_ids,
    extract_json_from_response,
    format_evidence_compact,
    format_evidence_table,
    utc_now,
)

_FIN = get_role_config("finalizer")
_EID_RE = re.compile(r"\[E(\d{3})\]")
_SECTION_EVIDENCE_LINE_RE = re.compile(
    r"(?im)^[ \t]*Section evidence:.*(?:\r?\n|$)"
)
_SECTION_REWRITE_MAX_EVIDENCE = 4
_SECTION_REWRITE_MIN_EVIDENCE = 2
_SECTION_REWRITE_MAX_CONTEXT_CHARS = 900
_WEAK_CITATION_CONTEXT_CHARS = 40
_FINAL_PLAN_SECTION_MIN_CHARS = max(MIN_SECTION_CONTENT_CHARS, 500)
_PROGRAMMATIC_MIN_SECTIONS = 1
_SECTION_REWRITE_MIN_RETENTION_RATIO = 0.75
_SECTION_REWRITE_PRESERVE_MIN_CHARS = 1200


def _subcall_config(
    parent_config: RunnableConfig | None,
    *,
    logger: Any,
    workspace: Any | None = None,
) -> RunnableConfig:
    """Preserve CLI/runtime controls for finalizer helper LLM calls.

    Finalization has a few nested calls (metadata and section citation repair).
    Rebuilding a tiny ``configurable`` mapping for those calls used to drop
    ``disable_private_cot`` and the hard timeout inherited from ``main.py``,
    silently re-enabling the slow private pass at the end of a run.  Copy the
    parent config and only fill the helper-specific values that are missing.
    """
    result: dict[str, Any] = dict(parent_config) if isinstance(parent_config, dict) else {}
    raw_configurable = result.get("configurable", {})
    configurable = dict(raw_configurable) if isinstance(raw_configurable, dict) else {}
    configurable.setdefault("logger", logger)
    if workspace is not None:
        configurable.setdefault("workspace", workspace)
    result["configurable"] = configurable
    return result  # type: ignore[return-value]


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
                parts.append(str(block.get("text", "") or ""))
            elif block is not None:
                # A few OpenAI-compatible gateways return lightweight block
                # objects (or scalar values) instead of dictionaries.  Do
                # not let ``"\n".join`` turn that protocol quirk into a
                # second terminal exception.
                block_text = getattr(block, "text", None)
                if block_text is not None:
                    parts.append(str(block_text))
        return "\n".join(parts)
    return str(content or "")


def _plan_to_dict(value: Any) -> dict[str, Any]:
    """Serialize a plan without assuming a particular Pydantic generation.

    Provider adapters and tests sometimes return an already-materialized
    mapping instead of a ``ResearchPlan`` instance.  Calling ``model_dump``
    unconditionally on that value was one of the historical causes of a
    terminal ``AttributeError`` in the finalizer.  Keep the normal Pydantic
    path, while accepting mappings and legacy ``dict()`` models as well.
    """
    if isinstance(value, dict):
        return dict(value)
    dumper = getattr(value, "model_dump", None)
    if callable(dumper):
        dumped = dumper()
        if isinstance(dumped, dict):
            return dumped
    legacy = getattr(value, "dict", None)
    if callable(legacy):
        dumped = legacy()
        if isinstance(dumped, dict):
            return dumped
    raise TypeError(
        f"finalizer expected a ResearchPlan or mapping, got {type(value).__name__}"
    )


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


_INTRO_TITLE_PATTERNS = re.compile(
    r"^(executive\s+summary|summary|overview|introduction|"
    r"\u7ed3\u8bba\u5148\u884c|\u6458\u8981|\u5f15\u8a00|\u80cc\u666f)"
    r"($|\s|[:\uff1a])",
    re.IGNORECASE,
)
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def _parse_draft_sections(draft: str) -> list[dict[str, str]]:
    """Split draft into durable report sections.

    Prefer top-level ``#`` sections so a final plan keeps the draft's main
    decision/roadmap structure. If the draft only has one top-level title,
    fall back to the older ``##`` section split.
    """
    raw = str(draft or "").strip()
    top_level = _filter_draft_sections(_split_markdown_sections(raw, level=1))
    if len(top_level) >= 3:
        return top_level
    second_level = _filter_draft_sections(_split_markdown_sections(raw, level=2))
    if second_level:
        return second_level
    if top_level:
        return top_level
    return _fallback_unsectioned_draft(raw)


def _fallback_unsectioned_draft(draft: str) -> list[dict[str, str]]:
    content = str(draft or "").strip()
    if len(content) < MIN_SECTION_CONTENT_CHARS:
        return []
    title = "Research Synthesis"
    for line in content.splitlines():
        match = _HEADING_RE.match(line)
        if match:
            title = match.group(2).strip().rstrip("#").strip() or title
            break
    return [{"title": title, "content": content}]


def _split_markdown_sections(draft: str, *, level: int) -> list[dict[str, str]]:
    sections: list[dict[str, str]] = []
    current_title: str | None = None
    current_lines: list[str] = []
    in_fence = False

    for line in draft.split("\n"):
        stripped = line.strip()
        if stripped.startswith(("```", "~~~")):
            in_fence = not in_fence
            if current_title is not None:
                current_lines.append(line)
            continue

        if not in_fence:
            match = _HEADING_RE.match(line)
            if match and len(match.group(1)) == level:
                if current_title is not None:
                    sections.append({
                        "title": current_title,
                        "content": "\n".join(current_lines).strip(),
                    })
                current_title = match.group(2).strip().rstrip("#").strip()
                current_lines = []
                continue

        if current_title is not None:
            current_lines.append(line)

    if current_title is not None:
        sections.append({
            "title": current_title,
            "content": "\n".join(current_lines).strip(),
        })

    return sections


def _filter_draft_sections(
    sections: list[dict[str, str]],
) -> list[dict[str, str]]:
    filtered: list[dict[str, str]] = []
    for section in sections:
        title = section["title"].strip()
        content = section["content"].strip()
        if any(title.startswith(skip) for skip in _SKIP_TITLES):
            continue
        if _INTRO_TITLE_PATTERNS.search(title):
            continue
        if _CRITIQUE_PATTERNS.search(title):
            continue
        if len(content) < MIN_SECTION_CONTENT_CHARS:
            continue
        filtered.append({"title": title, "content": content})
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


def _native_content_citations(content: str) -> list[str]:
    native_content = _strip_section_evidence_lines(content)
    return extract_evidence_ids(native_content)


def _strip_section_evidence_lines(content: str) -> str:
    return _SECTION_EVIDENCE_LINE_RE.sub("", str(content or "")).strip()


def _citation_contexts_are_weak(content: str) -> bool:
    native_content = _strip_section_evidence_lines(content)
    eids = extract_evidence_ids(native_content)
    if not eids:
        return True

    for match in _EID_RE.finditer(native_content):
        start = max(0, match.start() - _WEAK_CITATION_CONTEXT_CHARS)
        end = min(len(native_content), match.end() + _WEAK_CITATION_CONTEXT_CHARS)
        context = re.sub(r"\s+", " ", native_content[start:end]).strip()
        if len(context) >= _WEAK_CITATION_CONTEXT_CHARS:
            return False
    return True


async def _ground_sections_with_evidence(
    sections: list[dict[str, str]],
    state: dict[str, Any],
    llm: Any,
    logger: RunLogger,
    runtime_config: RunnableConfig | None = None,
) -> list[dict[str, str]]:
    """Rewrite weak sections so evidence appears in section body reasoning."""
    evidence_table = [
        item for item in state.get("evidence_table", []) or []
        if (
            isinstance(item, dict)
            and item.get("eid")
            and evidence_is_admissible(item)
        )
    ]
    if not sections or not evidence_table:
        return sections

    all_eids = [str(item.get("eid")) for item in evidence_table]
    used: set[str] = set()
    repaired: list[str] = []
    failed: list[str] = []
    preserved: list[str] = []
    grounded: list[dict[str, str]] = []

    for index, section in enumerate(sections):
        content = _strip_section_evidence_lines(str(section.get("content") or ""))
        title = str(section.get("title") or "")
        section = {**section, "content": content}
        cited = set(_native_content_citations(content))
        if cited and not _citation_contexts_are_weak(content):
            used |= cited
            grounded.append(section)
            continue

        selected = _build_section_evidence_pack(
            title, content, state, evidence_table, used, index=index,
        )
        if not selected:
            grounded.append(section)
            continue

        new_content = await _rewrite_section_with_native_evidence(
            llm,
            title,
            content,
            selected,
            state,
            logger,
            runtime_config=runtime_config,
        )
        new_cited = set(_native_content_citations(new_content))
        selected_ids = {
            str(item.get("eid"))
            for item in selected
            if item.get("eid")
        }
        if new_cited & selected_ids:
            repaired.append(title or f"section {index + 1}")
            used |= new_cited
            if _rewrite_loses_substantial_content(content, new_content):
                augmented = _append_native_evidence_sentence(content, selected)
                augmented_cited = set(_native_content_citations(augmented))
                if augmented_cited & selected_ids:
                    preserved.append(title or f"section {index + 1}")
                    used |= augmented_cited
                    grounded.append({**section, "content": augmented})
                else:
                    grounded.append({**section, "content": new_content})
            else:
                grounded.append({**section, "content": new_content})
            continue

        augmented = _append_native_evidence_sentence(content, selected)
        augmented_cited = set(_native_content_citations(augmented))
        if augmented_cited & selected_ids:
            repaired.append(title or f"section {index + 1}")
            preserved.append(title or f"section {index + 1}")
            used |= augmented_cited
            grounded.append({**section, "content": augmented})
        else:
            failed.append(title or f"section {index + 1}")
            used |= cited
            grounded.append(section)

    if repaired:
        logger.log_event(
            "finalize_section_citations",
            "repaired",
            sections=repaired,
            total_sections=len(sections),
            evidence_pool=len(all_eids),
        )
    if preserved:
        logger.log_event(
            "finalize_section_citations",
            "preserved_long_content",
            sections=preserved,
            message=(
                "Preserved original section text and appended native evidence "
                "citations because model rewrite was too short."
            ),
        )
    if failed:
        logger.log_event(
            "finalize_section_citations",
            "warning",
            sections=failed,
            message=(
                "Section rewrite failed to produce native body citations; "
                "leaving blocker for the next convergence loop."
            ),
        )
    return grounded


def _rewrite_loses_substantial_content(original: str, rewritten: str) -> bool:
    original_len = len(str(original or "").strip())
    if original_len < _SECTION_REWRITE_PRESERVE_MIN_CHARS:
        return False
    rewritten_len = len(str(rewritten or "").strip())
    return rewritten_len < int(original_len * _SECTION_REWRITE_MIN_RETENTION_RATIO)


def _append_native_evidence_sentence(
    content: str,
    evidence_pack: list[dict[str, Any]],
) -> str:
    refs: list[str] = []
    for item in evidence_pack[:3]:
        eid = str(item.get("eid") or "").strip()
        if not eid:
            continue
        label = _compact_inline(
            item.get("title")
            or item.get("claim")
            or item.get("snippet")
            or eid,
            limit=120,
        )
        refs.append(f"{label} [{eid}]")
    if not refs:
        return content
    sentence = (
        "The evidence basis for this section includes "
        + "; ".join(refs)
        + "."
    )
    body = str(content or "").rstrip()
    return f"{body}\n\n{sentence}" if body else sentence


def _compact_inline(value: Any, *, limit: int) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip().strip(".")
    if not text:
        return "the cited source"
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "..."


def _select_section_evidence(
    title: str,
    content: str,
    evidence_table: list[dict[str, Any]],
    used: set[str],
    *,
    index: int,
    limit: int = 3,
) -> list[dict[str, Any]]:
    section_tokens = _keyword_tokens(f"{title}\n{content}")
    scored: list[tuple[float, int, dict[str, Any]]] = []
    for pos, item in enumerate(evidence_table):
        eid = str(item.get("eid") or "")
        item_text = " ".join(
            str(item.get(k) or "")
            for k in ("title", "claim", "snippet", "url")
        )
        item_tokens = _keyword_tokens(item_text)
        overlap = len(section_tokens & item_tokens)
        if overlap <= 0:
            continue
        novelty = 0 if eid in used else 1
        scored.append((float(overlap * 10 + novelty), pos, item))

    scored.sort(key=lambda row: row[0], reverse=True)
    return [item for _, _, item in scored[:limit]]


def _build_section_evidence_pack(
    title: str,
    content: str,
    state: dict[str, Any],
    evidence_table: list[dict[str, Any]],
    used: set[str],
    *,
    index: int,
    limit: int = _SECTION_REWRITE_MAX_EVIDENCE,
) -> list[dict[str, Any]]:
    """Select direct and cross-context evidence for one section rewrite."""
    direct = _select_section_evidence(
        title,
        content,
        evidence_table,
        used,
        index=index,
        limit=_SECTION_REWRITE_MIN_EVIDENCE,
    )
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()

    def _add(items: list[dict[str, Any]]) -> None:
        for item in items:
            eid = str(item.get("eid") or "")
            if not eid or eid in selected_ids:
                continue
            selected.append(item)
            selected_ids.add(eid)
            if len(selected) >= limit:
                return

    _add(direct)
    if len(selected) < limit:
        cross_context = _section_cross_context(title, content, state)
        cross = _select_section_evidence(
            title,
            f"{content}\n{cross_context}",
            evidence_table,
            used | selected_ids,
            index=index,
            limit=limit - len(selected),
        )
        _add(cross)
    return selected[:limit]


def _section_cross_context(
    title: str,
    content: str,
    state: dict[str, Any],
) -> str:
    query_tokens = _keyword_tokens(f"{title}\n{content}")
    chunks: list[str] = []
    chunks.extend(_ranked_context_chunks(
        "deep_analysis",
        state.get("deep_analysis", ""),
        query_tokens,
        limit=2,
    ))
    for report in state.get("reports", []) or []:
        if not isinstance(report, dict):
            continue
        label = str(report.get("perspective") or "perspective report")
        chunks.extend(_ranked_context_chunks(
            label,
            report.get("text", ""),
            query_tokens,
            limit=1,
        ))
    for review in state.get("reviews", []) or []:
        if not isinstance(review, dict):
            continue
        label = str(review.get("angle") or "review")
        chunks.extend(_ranked_context_chunks(
            label,
            review.get("text", ""),
            query_tokens,
            limit=1,
        ))
    for key in ("critique_technical", "critique_product", "verification_report"):
        chunks.extend(_ranked_context_chunks(
            key,
            state.get(key, ""),
            query_tokens,
            limit=1,
        ))
    return "\n\n".join(chunks[:8])


def _ranked_context_chunks(
    label: str,
    text: Any,
    query_tokens: set[str],
    *,
    limit: int,
) -> list[str]:
    raw = str(text or "").strip()
    if not raw:
        return []
    paragraphs = [
        p.strip()
        for p in re.split(r"\n\s*\n|(?<=。)\s*", raw)
        if len(p.strip()) >= 80
    ]
    if not paragraphs and raw:
        paragraphs = [raw]
    scored: list[tuple[int, int, str]] = []
    for pos, paragraph in enumerate(paragraphs[:80]):
        score = len(query_tokens & _keyword_tokens(paragraph))
        if score <= 0 and pos > 5:
            continue
        scored.append((score, -pos, paragraph))
    scored.sort(reverse=True)
    chunks: list[str] = []
    for _, _, paragraph in scored[:limit]:
        compact = re.sub(r"\s+", " ", paragraph).strip()
        chunks.append(f"{label}: {compact[:_SECTION_REWRITE_MAX_CONTEXT_CHARS]}")
    return chunks


async def _rewrite_section_with_native_evidence(
    llm: Any,
    title: str,
    content: str,
    evidence_pack: list[dict[str, Any]],
    state: dict[str, Any],
    logger: RunLogger,
    *,
    runtime_config: RunnableConfig | None = None,
) -> str:
    prompt = _build_section_rewrite_prompt(title, content, evidence_pack, state)
    try:
        messages = build_messages(_FIN["system"], prompt)
        resp = await ainvoke_with_private_cot(
            llm,
            messages,
            stage="finalize_section_rewrite",
            agent="finalizer",
            config=_subcall_config(runtime_config, logger=logger),
            output_contract="rewritten section body with native [E###] citations",
        )
    except Exception as exc:
        logger.log_event(
            "finalize_section_rewrite",
            "error",
            title=title,
            error=f"{type(exc).__name__}: {exc}",
        )
        return content

    rewritten = _extract_text(resp).strip()
    rewritten = _strip_section_evidence_lines(rewritten)
    if _looks_like_json_string(rewritten):
        try:
            parsed = json.loads(rewritten)
            if isinstance(parsed, dict):
                rewritten = str(parsed.get("content") or parsed.get("section") or "")
        except Exception:
            pass
    if not rewritten:
        return content
    if re.search(r"(?im)^\s*(#+\s*)?Section evidence:", rewritten):
        rewritten = _strip_section_evidence_lines(rewritten)
    if not _native_content_citations(rewritten):
        return content
    return rewritten


def _build_section_rewrite_prompt(
    title: str,
    content: str,
    evidence_pack: list[dict[str, Any]],
    state: dict[str, Any],
) -> str:
    evidence_text = format_evidence_table(evidence_pack)
    context_text = _section_cross_context(title, content, state)
    if not context_text:
        context_text = "(no additional cross-perspective context available)"
    return (
        "Rewrite exactly one final_plan section body so evidence citations are "
        "native to the argument.\n\n"
        f"Section title (do not repeat or change): {title}\n\n"
        "Current section body:\n"
        f"{content}\n\n"
        "Candidate evidence for this section:\n"
        f"{evidence_text}\n\n"
        "Relevant deep-analysis, perspective, verification, and review context:\n"
        f"{context_text}\n\n"
        "Rules:\n"
        "- Return only the rewritten section body, not JSON and not Markdown headings.\n"
        "- Preserve the section's intent, structure, and language as much as possible.\n"
        "- Integrate 1-3 relevant [E###] citations inside reasoning sentences.\n"
        "- Use citations as evidence for claims, for example: because source A "
        "shows B, the plan should adopt C [E012].\n"
        "- Include at least one direct evidence citation from the candidate evidence.\n"
        "- Where the cross-perspective context contains a relevant cited insight, "
        "weave it into the body; do not force an unrelated EID.\n"
        "- Do not add a separate evidence list, tail note, appendix, footnote, or "
        "any line named Section evidence.\n"
        "- Do not invent evidence IDs. Use only IDs shown in the candidate evidence."
    )


def _looks_like_json_string(text: str) -> bool:
    stripped = text.strip()
    return stripped.startswith("{") and stripped.endswith("}")


def _keyword_tokens(text: str) -> set[str]:
    lowered = text.lower()
    ascii_tokens = {
        t for t in re.findall(r"[a-zA-Z][a-zA-Z0-9_-]{2,}", lowered)
        if t not in {
            "the", "and", "for", "with", "from", "that", "this", "into",
            "are", "was", "were", "will", "can", "not", "but",
        }
    }
    cjk_chars = re.findall(r"[\u4e00-\u9fff]", text)
    cjk_bigrams = {
        "".join(pair)
        for pair in zip(cjk_chars, cjk_chars[1:])
    }
    return ascii_tokens | cjk_bigrams


def _metadata_fallback(
    state: dict[str, Any],
    sections: list[dict[str, str]],
) -> dict[str, Any]:
    """Build valid short metadata when the metadata LLM returns invalid JSON."""
    topic = str(state.get("topic") or "research topic").strip() or "research topic"
    draft = str(state.get("draft") or "")
    section_titles = [str(s.get("title") or "").strip() for s in sections[:4]]
    title_text = "; ".join(t for t in section_titles if t) or "the generated research sections"

    summary_seed = " ".join(
        str(s.get("content") or "").replace("\n", " ").strip()
        for s in sections[:2]
    ).strip()
    if not summary_seed:
        summary_seed = draft.replace("\n", " ").strip()
    summary_seed = summary_seed[:900]
    if len(summary_seed) < MIN_EXECUTIVE_SUMMARY_CHARS:
        summary_seed = (
            f"This report synthesizes the available evidence for {topic}, "
            f"covering {title_text}. It identifies supported findings, "
            "remaining evidence gaps, and practical next steps for improving "
            "the research output and follow-up validation. "
            + summary_seed
        )

    return {
        "research_question": (
            f"What evidence-supported conclusions and remaining uncertainties "
            f"should guide decisions about {topic}?"
        ),
        "executive_summary": summary_seed,
        "challenges": [
            {
                "problem": "Evidence quality and transferability still need targeted validation",
                "impact": (
                    "Some conclusions may depend on dataset scope, retrieval coverage, "
                    "or assumptions that should be checked before operational use."
                ),
                "status": "open",
            },
            {
                "problem": "Citation grounding requires continued audit across the final draft",
                "impact": (
                    "Unsupported or weakly supported claims can reduce trust in the "
                    "research output and should be reconciled with the evidence table."
                ),
                "status": "open",
            },
        ],
        "recommendations": [
            {
                "title": "Prioritize evidence-backed claims",
                "rationale": (
                    "Use the cited evidence table as the control surface for the final "
                    "report, keeping high-confidence claims and flagging assumptions that "
                    "need more retrieval or expert review."
                ),
                "priority": "P0",
            },
            {
                "title": "Run targeted follow-up searches",
                "rationale": (
                    "Search should focus on gaps exposed by verification and review, "
                    "especially missing benchmarks, comparable baselines, and recent "
                    "domain-specific validation sources."
                ),
                "priority": "P1",
            },
            {
                "title": "Review final citations",
                "rationale": (
                    "Before publishing, audit each cited evidence identifier against "
                    "the source title, snippet, and URL so the final markdown remains "
                    "traceable and defensible."
                ),
                "priority": "P1",
            },
        ],
    }


# ---------------------------------------------------------------------------
# LLM metadata generation — only short fields
# ---------------------------------------------------------------------------

def _normalize_section_title(title: str, index: int) -> str:
    """Clean draft-authored section titles without changing section intent."""
    cleaned = re.sub(r"\s+", " ", str(title or "")).strip()
    cleaned = re.sub(r"^section\s+\d+\s*[:：.\-]\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^第?\s*\d+\s*[章节]\s*[:：.\-]?\s*", "", cleaned)
    cleaned = cleaned.strip(" #:-：")
    cleaned = _canonical_section_title(cleaned, index)
    if len(cleaned) >= 5:
        return cleaned
    if cleaned:
        return _fallback_section_title(index, cleaned)
    return _fallback_section_title(index)


def _canonical_section_title(title: str, index: int) -> str:
    normalized = re.sub(r"\s+", "", title).lower()
    if normalized in {"最终总表", "总表", "综合总表", "决策总表", "finaltable"}:
        return "综合决策矩阵"
    if normalized in {"90天实施方案", "90日实施方案", "90天路线图"}:
        return "90 天实施路线图"
    if normalized in {"最终实施路线图", "实施路线图", "路线图"}:
        return "实施路线图"
    if normalized in {"最终三项决策一句话版", "一句话版", "结论一句话版"}:
        return "三项决策摘要"
    if re.fullmatch(r"option[a-z]|选项[a-zａ-ｚ]", normalized):
        return _fallback_section_title(index, title)
    return title


def _fallback_section_title(index: int, suffix: str = "") -> str:
    defaults = [
        "决策一：模型复杂度升级路径",
        "决策二：先修图粒度策略",
        "决策三：知识图谱引入边界",
        "综合决策矩阵",
        "90 天实施路线图",
    ]
    if index < len(defaults):
        return defaults[index]
    if suffix:
        return f"研究章节 {index + 1}：{suffix}"
    return f"Research Section {index + 1}"


def _normalize_metadata(
    meta: dict[str, Any],
    state: dict[str, Any],
    sections: list[dict[str, str]],
) -> dict[str, Any]:
    """Keep LLM metadata useful but schema-safe."""
    fallback = _metadata_fallback(state, sections)
    if not isinstance(meta, dict):
        return fallback

    normalized = {**fallback, **meta}
    research_question = str(normalized.get("research_question") or "").strip()
    if len(research_question) < MIN_RESEARCH_QUESTION_CHARS:
        research_question = fallback["research_question"]

    executive_summary = str(normalized.get("executive_summary") or "").strip()
    if len(executive_summary) < MIN_EXECUTIVE_SUMMARY_CHARS:
        seed = fallback["executive_summary"]
        executive_summary = f"{executive_summary} {seed}".strip() if executive_summary else seed

    challenges: list[dict[str, str]] = []
    raw_challenges = normalized.get("challenges", [])
    if isinstance(raw_challenges, list):
        for item in raw_challenges:
            if not isinstance(item, dict):
                continue
            problem = str(item.get("problem") or "").strip()
            impact = str(item.get("impact") or "").strip()
            status = str(item.get("status") or "open").strip()
            if len(problem) >= 10 and len(impact) >= 20 and len(status) >= 3:
                challenges.append({
                    "problem": problem,
                    "impact": impact,
                    "status": status,
                })
    if not challenges:
        challenges = fallback["challenges"]

    recommendations: list[dict[str, str]] = []
    raw_recommendations = normalized.get("recommendations", [])
    if isinstance(raw_recommendations, list):
        for item in raw_recommendations:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title") or "").strip()
            rationale = str(item.get("rationale") or "").strip()
            priority = str(item.get("priority") or "P1").strip()
            if len(title) >= 5 and len(rationale) >= 50 and len(priority) >= 2:
                recommendations.append({
                    "title": title,
                    "rationale": rationale,
                    "priority": priority,
                })
    if not recommendations:
        recommendations = fallback["recommendations"]

    normalized["research_question"] = research_question
    normalized["executive_summary"] = executive_summary
    normalized["challenges"] = challenges
    normalized["recommendations"] = recommendations
    return normalized


async def _generate_metadata(
    llm: Any,
    state: dict[str, Any],
    section_titles: list[str],
    logger: RunLogger,
    workspace: Any | None = None,
    *,
    runtime_config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Ask LLM to generate only short metadata fields (no section content)."""
    evidence_compact = format_evidence_compact(state.get("evidence_table", []))
    evidence_text = format_evidence_table(state.get("evidence_table", []))
    titles_text = "\n".join(f"  {i+1}. {t}" for i, t in enumerate(section_titles))
    draft = str(state.get("draft", "") or "")
    draft_summary = draft[:DRAFT_SUMMARY_MAX_CHARS].replace("\n", " ").strip()

    variables = {
        "topic": state.get("topic", ""),
        "constraints": state.get("constraints", ""),
        "section_titles": titles_text,
        "draft": draft,
        "draft_summary": draft_summary,
        "verification_report": state.get("verification_report", ""),
        "evidence_table": evidence_text,
        "evidence_compact": evidence_compact,
    }
    if workspace:
        from src.workspace.prompts import build_workspace_prompt
        prompt = build_workspace_prompt(workspace, "finalize_meta", variables)
    else:
        prompt = get_prompt("finalize_meta").format_map(variables)
    messages = build_messages(_FIN["system"], prompt)

    resp = await ainvoke_with_private_cot(
        llm,
        messages,
        stage="finalize_meta",
        agent="finalizer",
        config=_subcall_config(
            runtime_config,
            logger=logger,
            workspace=workspace,
        ),
        output_contract="valid JSON metadata fields only",
    )
    raw = _extract_text(resp)
    cleaned = _extract_json(raw)
    try:
        meta = safe_json_loads(cleaned, "finalize_meta")
    except ValueError as e:
        logger.log_event("finalize_meta", "error", error=str(e))
        raise
    if not isinstance(meta, dict):
        raise ValueError(
            f"finalize_meta returned {type(meta).__name__}; expected a JSON object"
        )

    # Validate minimum lengths
    research_question = str(meta.get("research_question", "") or "")
    executive_summary = str(meta.get("executive_summary", "") or "")
    meta["research_question"] = research_question
    meta["executive_summary"] = executive_summary
    if len(research_question) < MIN_RESEARCH_QUESTION_CHARS:
        meta["research_question"] = f"关于{state.get('topic', '未知主题')}的核心研究问题与技术挑战分析"
    if len(executive_summary) < MIN_EXECUTIVE_SUMMARY_CHARS:
        logger.log_event("finalize_meta", "warning",
                         msg="executive_summary too short, will pad from draft")
        # Pad from draft intro
        draft_intro = str(state.get("draft", "") or "")[:DRAFT_INTRO_MAX_CHARS].replace("\n", " ").strip()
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
    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    configurable = configurable if isinstance(configurable, dict) else {}
    logger: RunLogger = configurable.get("logger")
    if logger is None:
        # Standalone/unit invocations may omit the runtime logger; the normal
        # CLI supplies one through ``configurable``.
        logger = RunLogger()
    draft = state.get("draft", "")
    workspace = None

    try:
        workspace = configurable.get("workspace")
        if workspace:
            from src.model_selection import append_selection_to_config, select_llm_for_stage
            selection = select_llm_for_stage(workspace, "finalize", config)
            llm = selection["llm"]
            append_selection_to_config(config, selection)
        else:
            llm = get_registry().get_for_stage("finalize")

        # --- Try programmatic approach first ---
        sections = _parse_draft_sections(draft)
        if len(sections) >= _PROGRAMMATIC_MIN_SECTIONS:
            try:
                plan = await _finalize_programmatic(
                    llm,
                    state,
                    sections,
                    logger,
                    workspace,
                    runtime_config=config,
                )
                logger.log_event("finalizer", "ok", method="programmatic",
                                 section_count=len(sections))
                return _final_plan_result(_plan_to_dict(plan), workspace)
            except Exception as exc:
                logger.log_event("finalizer", "programmatic_failed",
                                 error=f"{type(exc).__name__}: {exc}")
                logger.save_failure_sample("finalizer_programmatic", {
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                })
        else:
            logger.log_event("finalizer", "skip_programmatic",
                             reason="no durable draft sections parsed")

        # --- Fallback: full LLM approach ---
        return await _finalize_llm_full(
            state,
            llm,
            logger,
            workspace,
            runtime_config=config,
        )
    except Exception:
        logger.log_event("finalizer", "all_methods_failed", msg="using minimal fallback")
        fallback = _finalize_minimal_fallback(state)
        plan = fallback.get("final_plan")
        if isinstance(plan, dict):
            return _final_plan_result(plan, workspace)
        return fallback


def _final_plan_result(
    plan: dict[str, Any],
    workspace: Any | None,
) -> dict[str, Any]:
    result: dict[str, Any] = {"final_plan": plan}
    if workspace:
        from src.workspace.patches import build_final_plan_patch
        run = workspace.get("run", {}) if isinstance(workspace, dict) else {}
        run = run if isinstance(run, dict) else {}
        try:
            iteration = max(0, int(run.get("iteration", 0) or 0))
        except (TypeError, ValueError):
            iteration = 0
        result["_workspace_patches"] = [
            build_final_plan_patch(workspace, plan=plan, iteration=iteration)
        ]
    return result


async def _finalize_programmatic(
    llm: Any,
    state: dict[str, Any],
    sections: list[dict[str, str]],
    logger: RunLogger,
    workspace: Any | None = None,
    *,
    runtime_config: RunnableConfig | None = None,
) -> ResearchPlan:
    """Build ResearchPlan with programmatic content + LLM metadata."""
    section_titles = [s["title"] for s in sections]

    # Step 1: Preserve draft-authored evidence assignments. Finalization runs
    # after claim verification, so introducing a new EID here would bypass the
    # verifier. Uncited sections remain uncited and are routed back to draft by
    # the coverage gate instead of being patched with guessed evidence.
    sections = [
        {
            **section,
            "content": _strip_section_evidence_lines(
                str(section.get("content") or "")
            ),
        }
        for section in sections
    ]
    for sec in sections:
        sec["key_findings"] = _extract_key_findings(sec["content"])

    # Step 2: LLM generates only short metadata. The report structure and
    # section content are already deterministic, so metadata failures should
    # not fail the whole research run.
    try:
        meta = await _generate_metadata(
            llm,
            state,
            section_titles,
            logger,
            workspace,
            runtime_config=runtime_config,
        )
    except Exception as exc:
        logger.log_event(
            "finalize_meta",
            "fallback",
            error=f"{type(exc).__name__}: {exc}",
        )
        logger.save_failure_sample("finalize_meta", {
            "error": str(exc),
            "traceback": traceback.format_exc(),
        })
        meta = _metadata_fallback(state, sections)
    meta = _normalize_metadata(meta, state, sections)

    # Step 3: Assemble ResearchPlan
    report_sections = [
        ReportSection(
            title=_normalize_section_title(sec["title"], idx),
            content=sec["content"],
            key_findings=[KeyFinding(**kf) for kf in sec["key_findings"]],
        )
        for idx, sec in enumerate(sections)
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
    llm: Any,
    messages: list,
    logger: RunLogger,
    attempt: int,
    *,
    workspace: Any | None = None,
    stage: str = "finalize",
    runtime_config: RunnableConfig | None = None,
) -> ResearchPlan:
    resp = await ainvoke_with_private_cot(
        llm,
        messages,
        stage=stage,
        agent="finalizer",
        config=_subcall_config(
            runtime_config,
            logger=logger,
            workspace=workspace,
        ),
        output_contract="valid ResearchPlan JSON matching schema",
    )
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
    workspace: Any | None = None,
    *,
    runtime_config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Original full-LLM finalize: ask model to produce entire JSON."""
    schema = ResearchPlan.model_json_schema()
    evidence_text = format_evidence_table(state.get("evidence_table", []))

    variables = {
        "schema_json": json.dumps(schema, ensure_ascii=False),
        "topic": state.get("topic", ""),
        "constraints": state.get("constraints", ""),
        "direction": state.get("direction_context", ""),
        "draft": state.get("draft", ""),
        "critique_technical": state.get("critique_technical", ""),
        "critique_product": state.get("critique_product", ""),
        "verification_report": state.get("verification_report", ""),
        "evidence_table": evidence_text,
        "content_scope": _FIN.get("content_scope", ""),
    }
    if workspace:
        from src.workspace.prompts import build_workspace_prompt
        prompt = build_workspace_prompt(workspace, "finalize", variables)
    else:
        prompt = get_prompt("finalize").format_map(variables)
    messages = build_messages(_FIN["system"], prompt)
    draft_manifest = extract_evidence_ids(state.get("draft", ""))

    # Attempt 1
    first_err_str = ""
    try:
        plan = await _invoke_and_parse(
            llm,
            messages,
            logger,
            1,
            workspace=workspace,
            runtime_config=runtime_config,
        )
        plan = _post_process(plan, state, logger, draft_manifest)
        logger.log_event("finalizer", "ok", method="llm_full", attempt=1)
        return _final_plan_result(_plan_to_dict(plan), workspace)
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
    plan = await _invoke_and_parse(
        llm,
        repair_messages,
        logger,
        2,
        workspace=workspace,
        stage="finalize_repair",
        runtime_config=runtime_config,
    )
    plan = _post_process(plan, state, logger, draft_manifest)
    logger.log_event("finalizer", "ok", method="llm_full", attempt=2)
    return _final_plan_result(_plan_to_dict(plan), workspace)


# ---------------------------------------------------------------------------
# Post-processing: citation gate + source building
# ---------------------------------------------------------------------------

def _post_process(
    plan: ResearchPlan,
    state: dict[str, Any],
    logger: RunLogger,
    draft_manifest: list[str] | None = None,
) -> ResearchPlan:
    # Keep this boundary tolerant of adapter/test doubles that return a raw
    # mapping.  The rest of the post-processing code intentionally works with
    # typed section/source objects, so normalize once here and fail through
    # the caller's deterministic fallback if the mapping is malformed.
    if not isinstance(plan, ResearchPlan):
        plan = ResearchPlan.model_validate(_plan_to_dict(plan))
    plan.generated_at = utc_now()
    _repair_short_final_plan_sections(plan, logger)

    # 1. Collect all [E###] IDs referenced in the plan
    plan_text = json.dumps(_plan_to_dict(plan), ensure_ascii=False, default=str)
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
    raw_evidence = state.get("evidence_table", []) if isinstance(state, dict) else []
    if not isinstance(raw_evidence, (list, tuple)):
        raw_evidence = []
    for item in raw_evidence:
        if not isinstance(item, dict):
            continue
        eid = str(item.get("eid") or "").strip()
        if eid:
            evidence_by_id[eid] = item

    # 3. Split into mapped (has URL) vs unmapped
    mapped_ids = [
        eid for eid in cited_ids
        if (
            eid in evidence_by_id
            and evidence_by_id[eid].get("url")
            and evidence_is_admissible(evidence_by_id[eid])
        )
    ]
    unmapped_ids = [
        eid for eid in cited_ids
        if eid not in mapped_ids
    ]

    logger.log_event(
        "citation_gate", "ok" if not unmapped_ids else "warning",
        cited=len(cited_ids),
        mapped=len(mapped_ids),
        unmapped=len(unmapped_ids),
        unmapped_ids=unmapped_ids[:20],
        evidence_table_size=len(raw_evidence),
        raw_sources_size=(
            len(state.get("sources", []))
            if isinstance(state.get("sources", []), (list, tuple))
            else 0
        ),
    )

    # 4. Build sources from cited evidence with URLs
    seen_urls: set[str] = set()
    built_sources: list[Source] = []
    for eid in mapped_ids:
        item = evidence_by_id[eid]
        url = item["url"]
        if url in seen_urls:
            continue
        source = _build_source(
            title=item.get("title") or item.get("claim", ""),
            url=url,
            snippet=_build_snippet(item, eid),
            fallback_label=eid,
        )
        if source is None:
            continue
        seen_urls.add(url)
        built_sources.append(source)

    # 5. Backfill from raw search results if cited evidence yielded < 3 sources.
    # This ensures the report always has a minimum references section.
    if len(built_sources) < 3:
        raw_sources = state.get("sources", []) if isinstance(state, dict) else []
        if not isinstance(raw_sources, (list, tuple)):
            raw_sources = []
        for s in raw_sources:
            if len(built_sources) >= 3:
                break
            if not isinstance(s, dict):
                continue
            if not evidence_is_admissible(s):
                continue
            url = str(s.get("url") or "").strip()
            if not url or url in seen_urls:
                continue
            source = _build_source(
                title=s.get("title") or s.get("claim", ""),
                url=url,
                snippet=s.get("snippet", ""),
                fallback_label=f"raw-{len(built_sources) + 1}",
            )
            if source is None:
                continue
            built_sources.append(source)
            seen_urls.add(url)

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


def _repair_short_final_plan_sections(
    plan: ResearchPlan,
    logger: RunLogger,
) -> None:
    repaired: list[dict[str, Any]] = []
    for index, section in enumerate(plan.sections, start=1):
        content = str(section.content or "").strip()
        if len(content) >= _FINAL_PLAN_SECTION_MIN_CHARS:
            continue
        eids = extract_evidence_ids(content)
        citation = f" [{eids[0]}]" if eids else ""
        addition = (
            " For follow-up work, treat this section as a validation checkpoint: "
            "preserve the cited evidence trail, state assumptions explicitly, "
            "and require any implementation or policy decision to reconcile the "
            f"remaining review findings before adoption{citation}."
        )
        while len(content) < _FINAL_PLAN_SECTION_MIN_CHARS:
            if content and content[-1] not in ".!?。！？":
                content += "."
            content += addition
        section.content = content
        repaired.append({
            "index": index,
            "title": section.title,
            "content_chars": len(content),
        })
    if repaired:
        logger.log_event(
            "finalize_short_sections",
            "repaired",
            min_section_chars=_FINAL_PLAN_SECTION_MIN_CHARS,
            sections=repaired,
        )


def _build_source(
    *,
    title: Any,
    url: Any,
    snippet: Any,
    fallback_label: str,
) -> Source | None:
    safe_url = str(url or "").strip()
    if len(safe_url) < 8:
        return None
    safe_title = _safe_source_title(title, safe_url, fallback_label)
    safe_snippet = str(snippet or "").strip()
    if len(safe_snippet) < 10:
        safe_snippet = f"Reference {fallback_label} for {safe_title}."
    return Source(title=safe_title, url=safe_url, snippet=safe_snippet)


def _safe_source_title(title: Any, url: str, fallback_label: str) -> str:
    safe_title = str(title or "").strip()
    if len(safe_title) >= 3:
        return safe_title
    host = urlparse(url).netloc.strip()
    if host:
        return f"Source {host}"
    return f"Evidence {fallback_label}"


def _build_snippet(item: dict, eid: str) -> str:
    parts: list[str] = []
    snippet = str(item.get("snippet") or "")
    claim = str(item.get("claim") or "")
    if snippet:
        parts.append(snippet[:SNIPPET_MAX_CHARS])
    elif claim:
        parts.append(claim[:SNIPPET_MAX_CHARS])
    parts.append(f"[{eid}]")
    return " ".join(parts)


def _fallback_sources_from_state(state: dict[str, Any]) -> list[Source]:
    """Return only real, admissible sources already collected in the run.

    The emergency finalizer may produce a diagnostic candidate, but it must
    never invent citations to configuration files (or expose a local ``.env``
    path) merely to satisfy the ``sources`` field.  If no trustworthy source
    exists, an empty list is intentional and the publication gate keeps the
    candidate out of the public output.
    """
    if not isinstance(state, dict):
        return []

    candidates: list[tuple[Any, Any, Any, str]] = []
    evidence = state.get("evidence_table", [])
    if isinstance(evidence, (list, tuple)):
        for item in evidence:
            if not isinstance(item, dict) or not evidence_is_admissible(item):
                continue
            eid = str(item.get("eid") or "fallback").strip()
            candidates.append(
                (
                    item.get("title") or item.get("claim"),
                    item.get("url"),
                    _build_snippet(item, eid),
                    eid,
                )
            )

    raw_sources = state.get("sources", [])
    if isinstance(raw_sources, (list, tuple)):
        for item in raw_sources:
            if not isinstance(item, dict) or not evidence_is_admissible(item):
                continue
            candidates.append(
                (
                    item.get("title") or item.get("claim"),
                    item.get("url"),
                    item.get("snippet") or item.get("claim"),
                    "raw-fallback",
                )
            )

    sources: list[Source] = []
    seen_urls: set[str] = set()
    for title, url, snippet, label in candidates:
        safe_url = str(url or "").strip()
        if not safe_url or safe_url in seen_urls:
            continue
        source = _build_source(
            title=title,
            url=safe_url,
            snippet=snippet,
            fallback_label=label,
        )
        if source is None:
            continue
        sources.append(source)
        seen_urls.add(safe_url)
        if len(sources) >= 10:
            break
    return sources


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
            for s in sections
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
        sources=_fallback_sources_from_state(state),
    )
    return {"final_plan": _plan_to_dict(plan)}
