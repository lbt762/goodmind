"""Coverage audit node — evidence utilization stats + NLI citation relevance."""

from __future__ import annotations

import json
import os
import random
import re
from typing import Any

from langchain_core.runnables import RunnableConfig

from src.constants import (
    CITATION_RELEVANCE_SAMPLE_SIZE,
    MIN_CITING_SENTENCE_LENGTH,
    MIN_SECTION_CONTENT_CHARS,
    KEYWORD_RELEVANCE_HIGH_THRESHOLD,
    KEYWORD_RELEVANCE_MEDIUM_THRESHOLD,
)
from src.logger import RunLogger
from src.utils import evidence_is_admissible

_CITE_CONTEXT_PATTERN = re.compile(
    r"([^\n.]*?\[E(\d{3})\][^\n.]*\.?)",
)
_SECTION_EVIDENCE_LINE_RE = re.compile(
    r"(?im)^[ \t]*Section evidence:.*(?:\r?\n|$)"
)
_FINAL_PLAN_SECTION_MIN_CHARS = max(MIN_SECTION_CONTENT_CHARS, 500)


class _NullLogger:
    """No-op logger used when the audit node is called outside the CLI graph."""

    def log_event(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    def save_json(self, *_args: Any, **_kwargs: Any) -> None:
        return None


def _extract_cited_eids(text: str) -> set[str]:
    """Extract all cited EIDs from text. Returns a set for O(1) membership checks."""
    return {f"E{m}" for m in re.findall(r"\[E(\d{3})\]", text)}


def _audit_final_plan_sections(
    final_plan: Any,
    evidence_table: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Measure whether final-plan sections are individually evidence-grounded."""
    if not isinstance(final_plan, dict):
        return {}

    raw_sections = final_plan.get("sections", [])
    if not isinstance(raw_sections, list):
        raw_sections = []

    section_metrics: list[dict[str, Any]] = []
    uncited_sections: list[str] = []
    short_sections: list[dict[str, Any]] = []
    warning_sections: list[dict[str, Any]] = []

    for index, section in enumerate(raw_sections, start=1):
        if not isinstance(section, dict):
            continue
        title = str(section.get("title") or f"Section {index}").strip()
        content = str(section.get("content") or "").strip()
        findings_text = _stringify_key_findings(section.get("key_findings"))
        auto_evidence_text = "\n".join(
            _SECTION_EVIDENCE_LINE_RE.findall(content)
        )
        summary_cited = _extract_cited_eids(f"{findings_text}\n{auto_evidence_text}")
        native_content = re.sub(
            _SECTION_EVIDENCE_LINE_RE,
            "",
            content,
        )
        auto_cited = _extract_cited_eids(auto_evidence_text)
        native_cited = _extract_cited_eids(native_content) - auto_cited
        content_cited = native_cited | auto_cited
        cited = content_cited | summary_cited
        content_chars = len(content)
        native_target = 2 if content_chars >= 800 else 1
        native_warning = 0 < len(native_cited) < native_target

        section_metrics.append({
            "index": index,
            "title": title,
            "content_chars": content_chars,
            "citation_count": len(cited),
            "content_citation_count": len(content_cited),
            "native_citation_count": len(native_cited),
            "native_content_citation_count": len(native_cited),
            "summary_citation_count": len(summary_cited),
            "auto_citation_count": len(auto_cited),
            "evidence_ids": sorted(cited),
            "content_evidence_ids": sorted(content_cited),
            "native_evidence_ids": sorted(native_cited),
            "native_content_evidence_ids": sorted(native_cited),
            "summary_evidence_ids": sorted(summary_cited),
            "auto_evidence_ids": sorted(auto_cited),
            "native_citation_target": native_target,
            "native_citation_warning": native_warning,
        })
        if not cited:
            uncited_sections.append(title)
        elif native_warning:
            warning_sections.append({
                "title": title,
                "native_content_citation_count": len(native_cited),
                "target": native_target,
            })
        if content_chars < _FINAL_PLAN_SECTION_MIN_CHARS:
            short_sections.append({
                "title": title,
                "content_chars": content_chars,
            })

    section_count = len(section_metrics)
    cited_count = section_count - len(uncited_sections)
    native_cited_count = sum(
        1 for metric in section_metrics
        if metric.get("native_citation_count", 0) > 0
    )
    auto_only_count = sum(
        1 for metric in section_metrics
        if (
            metric.get("citation_count", 0) > 0
            and metric.get("native_content_citation_count", 0) == 0
        )
    )
    citation_coverage = cited_count / section_count if section_count else 0.0
    native_citation_coverage = (
        native_cited_count / section_count if section_count else 0.0
    )
    invalid_citation_ids: list[str] = []
    if evidence_table is not None:
        evidence_by_id = {
            str(item.get("eid")): item
            for item in evidence_table
            if isinstance(item, dict) and item.get("eid")
        }
        all_plan_citations = _extract_cited_eids(
            json.dumps(final_plan, ensure_ascii=False)
        )
        invalid_citation_ids = sorted(
            eid for eid in all_plan_citations
            if (
                eid not in evidence_by_id
                or not evidence_is_admissible(evidence_by_id[eid])
            )
        )

    return {
        "section_count": section_count,
        "cited_section_count": cited_count,
        "native_cited_section_count": native_cited_count,
        "auto_only_section_count": auto_only_count,
        "uncited_section_count": len(uncited_sections),
        "citation_coverage_pct": round(citation_coverage * 100, 1),
        "native_citation_coverage_pct": round(native_citation_coverage * 100, 1),
        "uncited_sections": uncited_sections,
        "short_section_count": len(short_sections),
        "short_sections": short_sections,
        "native_citation_warning_count": len(warning_sections),
        "native_citation_warnings": warning_sections,
        "invalid_citation_count": len(invalid_citation_ids),
        "invalid_citation_ids": invalid_citation_ids,
        "min_section_chars": _FINAL_PLAN_SECTION_MIN_CHARS,
        "sections": section_metrics,
    }


def _final_plan_citation_text(final_plan: Any) -> str:
    if not isinstance(final_plan, dict):
        return ""
    parts = [
        str(final_plan.get("executive_summary") or ""),
        str(final_plan.get("research_question") or ""),
    ]
    for key in ("sections", "challenges", "recommendations"):
        values = final_plan.get(key, [])
        if not isinstance(values, list):
            continue
        for value in values:
            if isinstance(value, dict):
                parts.extend(str(item or "") for item in value.values())
            else:
                parts.append(str(value or ""))
    return "\n".join(parts)


def _stringify_key_findings(raw_findings: Any) -> str:
    if not isinstance(raw_findings, list):
        return str(raw_findings or "")

    parts: list[str] = []
    for finding in raw_findings:
        if isinstance(finding, dict):
            parts.extend([
                str(finding.get("finding") or ""),
                str(finding.get("evidence_ids") or ""),
                str(finding.get("significance") or ""),
            ])
        else:
            parts.append(str(finding))
    return "\n".join(parts)


def _sample_citation_contexts(
    text: str, evidence_table: list[dict[str, Any]], sample_size: int,
) -> list[dict[str, str]]:
    """Extract up to sample_size (sentence, eid, snippet) tuples."""
    eid_lookup = {item["eid"]: item for item in evidence_table if item.get("eid")}
    matches = _CITE_CONTEXT_PATTERN.findall(text)
    rng = random.Random(42)
    rng.shuffle(matches)

    samples: list[dict[str, str]] = []
    seen_eids: set[str] = set()
    for sentence, eid_num in matches:
        eid = f"E{eid_num}"
        stripped = sentence.strip()
        if eid in seen_eids or eid not in eid_lookup:
            continue
        if len(stripped) < MIN_CITING_SENTENCE_LENGTH:
            continue
        seen_eids.add(eid)
        item = eid_lookup[eid]
        samples.append({
            "eid": eid,
            "citing_sentence": stripped,
            "evidence_snippet": item.get("snippet", ""),
            "evidence_title": item.get("title", ""),
        })
        if len(samples) >= sample_size:
            break
    return samples


# ---------------------------------------------------------------------------
# NLI semantic relevance scoring (with keyword fallback)
# ---------------------------------------------------------------------------
_NLI_PIPELINE = None
_NLI_LOADED = False


def _get_nli_pipeline():
    """Lazy-load multilingual NLI model (supports Chinese + English, ~1.1GB, CPU)."""
    global _NLI_PIPELINE, _NLI_LOADED
    if _NLI_LOADED:
        return _NLI_PIPELINE
    _NLI_LOADED = True
    enabled = os.getenv("CITATION_NLI_ENABLED", "").strip().lower()
    if enabled not in {"1", "true", "yes", "on"}:
        _NLI_PIPELINE = None
        return None
    try:
        from transformers import pipeline as tf_pipeline
        _NLI_PIPELINE = tf_pipeline(
            "zero-shot-classification",
            model="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
        )
    except Exception:
        _NLI_PIPELINE = None
    return _NLI_PIPELINE


def _is_cjk_dominant(text: str) -> bool:
    """Check if text is predominantly CJK (Chinese/Japanese/Korean)."""
    if not text:
        return False
    cjk_count = sum(1 for c in text if '\u4e00' <= c <= '\u9fff'
                    or '\u3040' <= c <= '\u30ff' or '\uac00' <= c <= '\ud7af')
    return cjk_count / max(1, len(text.replace(" ", ""))) > 0.3


def _keyword_overlap(claim: str, evidence: str) -> dict[str, Any]:
    """Compute keyword overlap relevance (works for any language).

    CJK text has no word boundaries, so we use character bigrams instead
    of word tokenization. Overlap ratio is claim-side: |claim ∩ evidence| / |claim|.
    """
    if _is_cjk_dominant(claim):
        # Character bigrams for Chinese text
        def _bigrams(t: str) -> set[str]:
            t = re.sub(r"[\s\[\]E\d{3}]", "", t)  # strip whitespace + [E###] tags
            return {t[i:i+2] for i in range(len(t) - 1)} if len(t) >= 2 else {t}
        claim_tokens = _bigrams(claim)
        evidence_tokens = _bigrams(evidence)
    else:
        stop = {
            "the", "a", "an", "is", "are", "was", "were", "of", "in", "to",
            "and", "or", "for", "on", "with", "that", "this", "by", "from", "as",
        }
        claim_tokens = set(claim.lower().split()) - stop
        evidence_tokens = set(evidence.lower().split()) - stop

    if not claim_tokens or not evidence_tokens:
        return {"word_overlap": 0.0, "relevance": "LOW"}

    overlap = len(claim_tokens & evidence_tokens) / len(claim_tokens)
    if overlap >= KEYWORD_RELEVANCE_HIGH_THRESHOLD:
        relevance = "HIGH"
    elif overlap >= KEYWORD_RELEVANCE_MEDIUM_THRESHOLD:
        relevance = "MEDIUM"
    else:
        relevance = "LOW"
    return {"word_overlap": round(overlap, 3), "relevance": relevance}


def _judge_relevance(sample: dict[str, str]) -> dict[str, Any]:
    """Score citation relevance: does the cited evidence actually support the claim?

    Primary: multilingual NLI (mDeBERTa, supports zh/en). Classifies the
    claim-evidence pair as supported/contradicted/unrelated.
    Fallback: keyword overlap when NLI model is unavailable.
    """
    claim = sample["citing_sentence"]
    evidence = f"{sample['evidence_title']}. {sample['evidence_snippet']}"

    # Try multilingual NLI (works for both Chinese and English)
    nli = _get_nli_pipeline()
    if nli is not None:
        try:
            # zero-shot-classification: does the evidence support the claim?
            result = nli(
                claim[:512],
                candidate_labels=["supported", "contradicted", "unrelated"],
                hypothesis_template="This text is {} by the evidence.",
            )
            label_scores = dict(zip(result["labels"], result["scores"]))
            supported = label_scores.get("supported", 0.0)
            contradicted = label_scores.get("contradicted", 0.0)

            if supported >= 0.5:
                relevance = "HIGH"
            elif supported >= 0.25 and contradicted < 0.3:
                relevance = "MEDIUM"
            else:
                relevance = "LOW"
            return {
                **sample,
                "nli_supported": round(supported, 3),
                "nli_contradicted": round(contradicted, 3),
                "relevance": relevance,
                "method": "nli",
            }
        except Exception:
            pass

    # Fallback: keyword overlap (language-aware)
    result = _keyword_overlap(claim, evidence)
    return {**sample, **result, "method": "keyword"}


# ---------------------------------------------------------------------------
# Coverage audit node
# ---------------------------------------------------------------------------
async def coverage_audit_node(
    state: dict[str, Any], config: RunnableConfig,
) -> dict[str, Any]:
    """Compute evidence utilization and sample citation relevance."""
    state = state if isinstance(state, dict) else {}
    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    logger: RunLogger | Any = (
        configurable.get("logger") if isinstance(configurable, dict) else None
    ) or _NullLogger()
    evidence_table = state.get("evidence_table", [])
    all_eids = {item["eid"] for item in evidence_table if item.get("eid")}

    text_fields = [
        "final_markdown", "draft", "deep_analysis",
        "verification_report", "critique_technical", "critique_product",
    ]

    final_plan = state.get("final_plan")
    final_plan_section_quality = _audit_final_plan_sections(
        final_plan,
        evidence_table,
    )
    if final_plan:
        plan_text = json.dumps(final_plan, ensure_ascii=False)
        text_fields_extra = {"final_plan_json": plan_text}
    else:
        text_fields_extra = {}

    all_cited: set[str] = set()
    per_stage: dict[str, int] = {}
    for field in text_fields:
        text = state.get(field, "") or ""
        stage_cited = _extract_cited_eids(text)
        all_cited |= stage_cited
        if stage_cited:
            per_stage[field] = len(stage_cited)
    for field, text in text_fields_extra.items():
        stage_cited = _extract_cited_eids(text)
        all_cited |= stage_cited
        if stage_cited:
            per_stage[field] = len(stage_cited)

    uncited = all_eids - all_cited
    utilization = len(all_cited) / len(all_eids) if all_eids else 0.0

    # Backfill source_tier for items missing it
    from src.agents.url_verify import _classify_source
    for item in evidence_table:
        if not item.get("source_tier"):
            item["source_tier"] = _classify_source(item.get("url", ""))

    # Source tier breakdown (cache tier_counts dict to avoid repeated .get())
    tier_counts: dict[str, int] = {}
    for item in evidence_table:
        tier = item.get("source_tier", "unknown")
        tier_counts[tier] = tier_counts.get(tier, 0) + 1

    # Citation relevance sampling on natural-language text (draft)
    relevance_samples: list[dict[str, Any]] = []
    sample_text = _final_plan_citation_text(final_plan) or state.get("draft", "") or ""
    if sample_text:
        samples = _sample_citation_contexts(
            sample_text, evidence_table, CITATION_RELEVANCE_SAMPLE_SIZE,
        )
        relevance_samples = [_judge_relevance(s) for s in samples]

    relevance_summary: dict[str, Any] = {}
    if relevance_samples:
        # Cache counts to avoid repeated sum() calls
        high_count = sum(1 for s in relevance_samples if s["relevance"] == "HIGH")
        medium_count = sum(1 for s in relevance_samples if s["relevance"] == "MEDIUM")
        low_count = sum(1 for s in relevance_samples if s["relevance"] == "LOW")
        method = relevance_samples[0].get("method", "keyword")
        if method == "nli":
            avg_score = sum(
                s.get("nli_supported", 0) for s in relevance_samples
            ) / len(relevance_samples)
            score_key = "avg_supported"
        else:
            avg_score = sum(
                s.get("word_overlap", 0) for s in relevance_samples
            ) / len(relevance_samples)
            score_key = "avg_overlap"
        relevance_summary = {
            "sampled": len(relevance_samples),
            "high": high_count,
            "medium": medium_count,
            "low": low_count,
            "method": method,
            score_key: round(avg_score, 3),
        }

    metrics = {
        "total_evidence": len(all_eids),
        "cited_evidence": len(all_cited),
        "uncited_evidence": len(uncited),
        "utilization_pct": round(utilization * 100, 1),
        "uncited_eids": sorted(uncited),
        "per_stage_cited": per_stage,
        "source_tiers": tier_counts,
        "citation_relevance": relevance_summary,
        "final_plan_section_quality": final_plan_section_quality,
    }
    logger.log_event("coverage_audit", "ok", **metrics)
    logger.save_json("coverage_audit.json", metrics)
    if relevance_samples:
        logger.save_json("citation_relevance_samples.json", relevance_samples)
    return {"coverage_audit": metrics}
