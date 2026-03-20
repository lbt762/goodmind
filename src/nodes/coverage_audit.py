"""Coverage audit node — evidence utilization stats + NLI citation relevance."""

from __future__ import annotations

import json
import random
import re
from typing import Any

from src.logger import RunLogger

RELEVANCE_SAMPLE_SIZE = 5

_CITE_CONTEXT_PATTERN = re.compile(
    r"([^\n.]*?\[E(\d{3})\][^\n.]*\.?)",
)


def _extract_cited_eids(text: str) -> set[str]:
    return {f"E{m}" for m in re.findall(r"\[E(\d{3})\]", text)}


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
        if eid in seen_eids or eid not in eid_lookup:
            continue
        seen_eids.add(eid)
        item = eid_lookup[eid]
        samples.append({
            "eid": eid,
            "citing_sentence": sentence.strip(),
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
    """Lazy-load NLI model (cross-encoder/nli-deberta-v3-base, ~350MB, CPU)."""
    global _NLI_PIPELINE, _NLI_LOADED
    if _NLI_LOADED:
        return _NLI_PIPELINE
    _NLI_LOADED = True
    try:
        from transformers import pipeline as tf_pipeline
        _NLI_PIPELINE = tf_pipeline(
            "text-classification",
            model="cross-encoder/nli-deberta-v3-base",
            top_k=None,
        )
    except Exception:
        _NLI_PIPELINE = None
    return _NLI_PIPELINE


def _judge_relevance(sample: dict[str, str]) -> dict[str, Any]:
    """Score citation relevance using NLI entailment, with keyword fallback."""
    claim = sample["citing_sentence"]
    evidence = f"{sample['evidence_title']}. {sample['evidence_snippet']}"

    nli = _get_nli_pipeline()
    if nli is not None:
        try:
            scores = nli({"text": evidence, "text_pair": claim})
            score_map = {r["label"].lower(): r["score"] for r in scores}
            entail = score_map.get("entailment", 0.0)
            contradict = score_map.get("contradiction", 0.0)
            if entail >= 0.5:
                relevance = "HIGH"
            elif entail >= 0.25 and contradict < 0.3:
                relevance = "MEDIUM"
            else:
                relevance = "LOW"
            return {
                **sample,
                "nli_entailment": round(entail, 3),
                "nli_contradiction": round(contradict, 3),
                "relevance": relevance,
                "method": "nli",
            }
        except Exception:
            pass

    # Keyword overlap fallback
    sentence_words = set(claim.lower().split())
    evidence_words = set(evidence.lower().split())
    stop = {
        "the", "a", "an", "is", "are", "was", "were", "of", "in", "to",
        "and", "or", "for", "on", "with", "that", "this", "by", "from", "as",
    }
    sentence_words -= stop
    evidence_words -= stop
    if not sentence_words or not evidence_words:
        overlap = 0.0
    else:
        overlap = len(sentence_words & evidence_words) / len(sentence_words)
    return {
        **sample,
        "word_overlap": round(overlap, 3),
        "relevance": "HIGH" if overlap >= 0.3 else "MEDIUM" if overlap >= 0.15 else "LOW",
        "method": "keyword",
    }


# ---------------------------------------------------------------------------
# Coverage audit node
# ---------------------------------------------------------------------------
async def coverage_audit_node(
    state: dict[str, Any], logger: RunLogger,
) -> dict[str, Any]:
    """Compute evidence utilization and sample citation relevance."""
    evidence_table = state.get("evidence_table", [])
    all_eids = {item["eid"] for item in evidence_table if item.get("eid")}

    text_fields = [
        "final_markdown", "draft", "deep_analysis",
        "verification_report", "critique_technical", "critique_product",
    ]

    final_plan = state.get("final_plan")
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

    # Source tier breakdown
    tier_counts: dict[str, int] = {}
    for item in evidence_table:
        tier = item.get("source_tier", "unknown")
        tier_counts[tier] = tier_counts.get(tier, 0) + 1

    # Citation relevance sampling on natural-language text (draft)
    relevance_samples: list[dict[str, Any]] = []
    sample_text = state.get("draft", "") or ""
    if sample_text:
        samples = _sample_citation_contexts(
            sample_text, evidence_table, RELEVANCE_SAMPLE_SIZE,
        )
        relevance_samples = [_judge_relevance(s) for s in samples]

    relevance_summary: dict[str, Any] = {}
    if relevance_samples:
        low_count = sum(1 for s in relevance_samples if s["relevance"] == "LOW")
        method = relevance_samples[0].get("method", "keyword")
        if method == "nli":
            avg_score = sum(
                s.get("nli_entailment", 0) for s in relevance_samples
            ) / len(relevance_samples)
            score_key = "avg_entailment"
        else:
            avg_score = sum(
                s.get("word_overlap", 0) for s in relevance_samples
            ) / len(relevance_samples)
            score_key = "avg_overlap"
        relevance_summary = {
            "sampled": len(relevance_samples),
            "high": sum(1 for s in relevance_samples if s["relevance"] == "HIGH"),
            "medium": sum(1 for s in relevance_samples if s["relevance"] == "MEDIUM"),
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
    }
    logger.log_event("coverage_audit", "ok", **metrics)
    logger.save_json("coverage_audit.json", metrics)
    if relevance_samples:
        logger.save_json("citation_relevance_samples.json", relevance_samples)
    return {}
