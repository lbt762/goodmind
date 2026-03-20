"""Report depth gate — structure + evidence density checks with augmentation."""

from __future__ import annotations

import re
from typing import Any

from src.agents.providers import Providers
from src.logger import RunLogger

MIN_REPORT_WORDS = 1500
MIN_EVIDENCE_ITEMS = 5
MIN_DISTINCT_EIDS = 4
REQUIRED_HEADINGS = ("## Part 1", "## Part 2")

_EVIDENCE_ITEM_PATTERN = re.compile(r"EVIDENCE_ITEM:", re.IGNORECASE)
_EID_PATTERN = re.compile(r"\[E\d{3}\]")


def _score_report(text: str) -> dict[str, Any]:
    """Score a report on word count, evidence items, distinct EIDs, headings."""
    if not text:
        return {
            "words": 0, "evidence_items": 0, "distinct_eids": 0,
            "heading_hits": 0, "heading_total": len(REQUIRED_HEADINGS),
            "is_thin": True,
        }
    words = len(text.split())
    ev_count = len(_EVIDENCE_ITEM_PATTERN.findall(text))
    distinct_eids = len(set(_EID_PATTERN.findall(text)))
    heading_hits = sum(1 for h in REQUIRED_HEADINGS if h in text)
    is_thin = (
        words < MIN_REPORT_WORDS
        or ev_count < MIN_EVIDENCE_ITEMS
        or distinct_eids < MIN_DISTINCT_EIDS
    )
    return {
        "words": words, "evidence_items": ev_count,
        "distinct_eids": distinct_eids,
        "heading_hits": heading_hits,
        "heading_total": len(REQUIRED_HEADINGS),
        "is_thin": is_thin,
    }


_REPORT_KEYS = (
    "engineering_report", "product_report",
    "trend_report", "risk_report",
)


async def report_depth_gate_node(
    state: dict[str, Any], logger: RunLogger,
) -> dict[str, Any]:
    """Check report quality and log thin reports."""
    already_augmented = set(state.get("augmented_reports") or [])

    scores: dict[str, dict[str, Any]] = {}
    thin_reports: list[str] = []
    for key in _REPORT_KEYS:
        text = state.get(key, "")
        sc = _score_report(text)
        scores[key] = sc
        if sc["is_thin"] and key not in already_augmented:
            thin_reports.append(key)

    word_counts = {k: v["words"] for k, v in scores.items()}
    max_words = max(word_counts.values()) if word_counts else 1
    min_words = min(word_counts.values()) if word_counts else 0
    depth_ratio = round(min_words / max_words, 3) if max_words else 0.0

    metrics = {
        "scores": scores,
        "depth_ratio": depth_ratio,
        "thin_reports": thin_reports,
    }
    logger.log_event("report_depth_gate", "ok",
                     depths={k: v["words"] for k, v in scores.items()},
                     evidence_item_counts={k: v["evidence_items"] for k, v in scores.items()},
                     depth_ratio=depth_ratio, thin_reports=thin_reports)
    logger.save_json("report_depth_gate.json", metrics)

    if thin_reports:
        logger.log_event(
            "report_depth_gate", "warning",
            message=f"Thin reports detected, routing to augment: {thin_reports}",
            depths={k: v["words"] for k, v in scores.items()},
            evidence_item_counts={k: v["evidence_items"] for k, v in scores.items()},
        )

    # Compute routing signals for downstream nodes
    evidence_table = state.get("evidence_table", [])
    total_evidence = len(evidence_table)
    academic_count = sum(
        1 for e in evidence_table if e.get("source_tier") == "academic"
    )
    academic_ratio = round(academic_count / total_evidence, 2) if total_evidence else 0.0

    signals = {
        "academic_ratio": academic_ratio,
        "total_evidence": total_evidence,
        "depth_ratio": depth_ratio,
        "has_thin_reports": len(thin_reports) > 0,
        # Downstream hints
        "rag_top_k": 5 if academic_ratio < 0.3 else 3,
        "require_benchmarks": academic_ratio > 0.5,
        "evidence_scarce": total_evidence < 10,
    }
    logger.log_event("routing_signals", "ok", **signals)

    return {"routing_signals": signals}


def depth_gate_router(state: dict[str, Any]) -> str:
    """Conditional edge: route to augment if thin reports exist, else memory."""
    already_augmented = set(state.get("augmented_reports") or [])
    for key in _REPORT_KEYS:
        text = state.get(key, "")
        sc = _score_report(text)
        if sc["is_thin"] and key not in already_augmented:
            return "report_augment"
    return "memory"


async def report_augment_node(
    state: dict[str, Any], providers: Providers, logger: RunLogger,
) -> dict[str, Any]:
    """Re-invoke the LLM for each thin report with augmentation instructions."""
    from src.project import get_role_config
    from src.roles import get_llm
    from src.utils import build_messages, extract_text_from_response, format_evidence_table

    already_augmented = set(state.get("augmented_reports") or [])
    report_role_map = {
        "engineering_report": ("engineering_report", "engineering_researcher", "engineering"),
        "product_report": ("product_report", "product_researcher", "product"),
        "trend_report": ("trend_report", "trend_researcher", "trend"),
        "risk_report": ("risk_report", "risk_researcher", "risk"),
    }

    updates: dict[str, Any] = {}
    newly_augmented: list[str] = list(already_augmented)

    for key in _REPORT_KEYS:
        text = state.get(key, "")
        sc = _score_report(text)
        if not sc["is_thin"] or key in already_augmented:
            continue

        role_key, role_cfg_key, _spec_key = report_role_map[key]
        role_cfg = get_role_config(role_cfg_key)
        llm = get_llm(providers, role_key)
        evidence = state.get("evidence_table", [])
        evidence_text = format_evidence_table(evidence) if evidence else "[]"

        augment_prompt = (
            f"Your previous report on this topic was insufficient.\n"
            f"Current scores: {sc['words']} words (min {MIN_REPORT_WORDS}), "
            f"{sc['evidence_items']} EVIDENCE_ITEMs (min {MIN_EVIDENCE_ITEMS}), "
            f"{sc['distinct_eids']} distinct [E###] citations (min {MIN_DISTINCT_EIDS}), "
            f"{sc['heading_hits']}/{sc['heading_total']} required headings.\n\n"
            f"PREVIOUS REPORT:\n{text}\n\n"
            f"EVIDENCE TABLE:\n{evidence_text}\n\n"
            f"TASK: Expand and deepen the report. You MUST:\n"
            f"1. Add deeper analysis with more inline [E###] citations from "
            f"the evidence table above (at least {MIN_DISTINCT_EIDS} distinct EIDs).\n"
            f"2. Include at least {MIN_EVIDENCE_ITEMS} EVIDENCE_ITEM lines "
            f"at the end of the report for newly discovered findings. "
            f"Each EVIDENCE_ITEM MUST follow this exact format:\n\n"
            f'EVIDENCE_ITEM: claim="<specific finding with numbers>" '
            f'| source="<paper/system name>" | url="<real URL>" '
            f'| metric="<benchmark: metric = value>" '
            f"| confidence=<HIGH|MEDIUM|LOW>\n\n"
            f"3. Reach at least {MIN_REPORT_WORDS} words total.\n"
            f"4. Include required section headings: {', '.join(REQUIRED_HEADINGS)}.\n"
            f"5. Output the COMPLETE expanded report (not just additions)."
        )

        logger.log_event("report_augment", "start", report=key,
                         original_words=sc["words"], original_evidence=sc["evidence_items"],
                         original_eids=sc["distinct_eids"])
        resp = await llm.ainvoke(build_messages(role_cfg["system"], augment_prompt))
        augmented = extract_text_from_response(resp.content)
        new_sc = _score_report(augmented)
        logger.log_event("report_augment", "done", report=key,
                         new_words=new_sc["words"], new_evidence=new_sc["evidence_items"],
                         new_eids=new_sc["distinct_eids"])
        updates[key] = augmented
        newly_augmented.append(key)

    updates["augmented_reports"] = newly_augmented
    return updates
