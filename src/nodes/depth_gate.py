"""Report depth gate, augmentation, and chain check nodes."""

from __future__ import annotations

import re
import sys
from typing import Any

from langchain_core.runnables import RunnableConfig

from src.cot import ainvoke_with_private_cot
from src.logger import RunLogger
from src.ports.experience import ExperiencePort
from src.utils import count_words, extract_evidence_ids

MIN_REPORT_WORDS = 2000
MIN_EVIDENCE_ITEMS = 5
MIN_DISTINCT_EIDS = 6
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
    words = count_words(text)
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


def _get_report_texts(state: dict[str, Any]) -> dict[str, str]:
    """Extract report texts from the reports list."""
    reports = state.get("reports", [])
    if not isinstance(reports, list):
        # Log the actual type for debugging
        import sys
        print(f"[ERROR] reports is {type(reports).__name__}, expected list", file=sys.stderr)
        return {}
    texts: dict[str, str] = {}
    for i, r in enumerate(reports):
        if not isinstance(r, dict):
            print(f"[WARN] reports[{i}] is {type(r).__name__}, expected dict", file=sys.stderr)
            continue
        persp = r.get("perspective")
        if not persp:
            print(f"[WARN] reports[{i}] missing 'perspective' key", file=sys.stderr)
            continue
        if not isinstance(persp, str):
            print(f"[WARN] reports[{i}]['perspective'] is {type(persp).__name__}, expected str", file=sys.stderr)
            continue
        texts[persp] = r.get("text", "")
    return texts


async def report_depth_gate_node(
    state: dict[str, Any], config: RunnableConfig,
) -> dict[str, Any]:
    """Check report quality and log thin reports."""
    logger: RunLogger = config["configurable"]["logger"]
    already_augmented = set(state.get("augmented_reports") or [])
    report_texts = _get_report_texts(state)

    # Defensive check
    if not isinstance(report_texts, dict):
        logger.log_event("report_depth_gate", "error",
                        message=f"_get_report_texts returned {type(report_texts).__name__}, expected dict")
        return {"routing_signals": {"has_thin_reports": False, "depth_ratio": 0.0}}

    scores: dict[str, dict[str, Any]] = {}
    thin_reports: list[str] = []
    for key, text in report_texts.items():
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

    # Routing signals influence downstream behavior:
    # - rag_top_k: more RAG hits when non-academic evidence dominates
    # - require_benchmarks: hint for draft to include specific numbers
    # - evidence_scarce: hint for draft to cite everything available
    evidence_table = state.get("evidence_table", [])
    total_evidence = len(evidence_table)
    academic_count = sum(
        1 for e in evidence_table if e.get("source_tier") == "academic"
    )
    academic_ratio = round(academic_count / total_evidence, 2) if total_evidence else 0.0

    # Pre-compute experience-derived threshold here (node has config access).
    # The router only receives state, so we store it in routing_signals to
    # avoid the router needing a direct ExperiencePort reference.
    experience: ExperiencePort | None = config["configurable"].get("experience")
    min_evidence_threshold = 0
    if experience is not None:
        min_evidence_threshold = experience.get_min_evidence_for_quality()

    signals = {
        "academic_ratio": academic_ratio,
        "total_evidence": total_evidence,
        "depth_ratio": depth_ratio,
        "has_thin_reports": len(thin_reports) > 0,
        # Downstream hints
        "rag_top_k": 5 if academic_ratio < 0.3 else 3,
        "require_benchmarks": academic_ratio > 0.5,
        "evidence_scarce": total_evidence < 10,
        # Dynamic rule threshold for router (derived from experience)
        "min_evidence_threshold": min_evidence_threshold,
    }
    logger.log_event("routing_signals", "ok", **signals)

    return {"routing_signals": signals}


def depth_gate_router(state: dict[str, Any]) -> str:
    """Conditional edge: route to augment if thin reports exist, else memory.

    Static quality thresholds come from PolicyRuntime (no experience needed).
    The dynamic evidence threshold is pre-computed by report_depth_gate_node
    and stored in routing_signals, so this router requires no config access.
    """
    from src.policy import PolicyRuntime
    policy = PolicyRuntime()  # no experience; only static rules used in router

    already_augmented = set(state.get("augmented_reports") or [])
    report_texts = _get_report_texts(state)

    # Defensive check
    if not isinstance(report_texts, dict):
        return "memory"

    for key, text in report_texts.items():
        if key in already_augmented:
            continue
        sc = _score_report(text)
        if policy.is_report_thin(sc["words"], sc["distinct_eids"]):
            return "report_augment"

    # Dynamic rule: compare against experience-derived threshold stored in signals
    signals = state.get("routing_signals") or {}
    total_evidence = len(state.get("evidence_table", []))
    min_threshold = signals.get("min_evidence_threshold", 0)
    if min_threshold > 0 and total_evidence < min_threshold:
        return "report_augment"

    return "memory"


async def report_augment_node(
    state: dict[str, Any], config: RunnableConfig,
) -> dict[str, Any]:
    """Re-invoke the LLM for each thin report with augmentation instructions."""
    logger: RunLogger = config["configurable"]["logger"]
    from src.agents.providers import get_registry
    from src.utils import build_messages, extract_text_from_response, format_evidence_table

    already_augmented = set(state.get("augmented_reports") or [])
    report_texts = _get_report_texts(state)

    # Defensive check: ensure report_texts is a dict
    if not isinstance(report_texts, dict):
        logger.log_event("report_augment", "error",
                        message=f"_get_report_texts returned {type(report_texts).__name__}, expected dict")
        return {"augmented_reports": list(already_augmented)}

    registry = get_registry()
    evidence = state.get("evidence_table", [])
    evidence_text = format_evidence_table(evidence) if evidence else "[]"

    newly_augmented: list[str] = list(already_augmented)
    updated_reports: list[dict[str, Any]] = []

    for key, text in report_texts.items():
        sc = _score_report(text)
        if not sc["is_thin"] or key in already_augmented:
            continue

        # Pick an LLM for augmentation via tag matching
        llm = registry.match_instance({"reasoning": 1.0})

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
            f"2. Include at least {MIN_EVIDENCE_ITEMS} EVIDENCE_ITEM lines.\n"
            f"3. Reach at least {MIN_REPORT_WORDS} words total.\n"
            f"4. Include required section headings: {', '.join(REQUIRED_HEADINGS)}.\n"
            f"5. Output the COMPLETE expanded report (not just additions)."
        )

        system = f"You are a research specialist expanding a report on: {key}."
        logger.log_event("report_augment", "start", report=key,
                         original_words=sc["words"], original_evidence=sc["evidence_items"],
                         original_eids=sc["distinct_eids"])
        messages = build_messages(system, augment_prompt)
        resp = await ainvoke_with_private_cot(
            llm,
            messages,
            stage="report_augment",
            agent=str(key),
            config=config,
            output_contract="complete expanded report with required headings and citations",
        )
        augmented = extract_text_from_response(resp.content)
        new_sc = _score_report(augmented)
        logger.log_event("report_augment", "done", report=key,
                         new_words=new_sc["words"], new_evidence=new_sc["evidence_items"],
                         new_eids=new_sc["distinct_eids"])

        updated_reports.append({"perspective": key, "text": augmented,
                                "word_count": new_sc["words"]})
        newly_augmented.append(key)

    # Merge augmented reports back into the reports list
    result: dict[str, Any] = {"augmented_reports": newly_augmented}
    if updated_reports:
        existing = list(state.get("reports", []))
        augmented_keys = {r["perspective"] for r in updated_reports}
        kept = [r for r in existing if r.get("perspective") not in augmented_keys]
        result["reports"] = kept + updated_reports

    return result


def chain_check_node(
    state: dict[str, Any], config: RunnableConfig,
) -> dict[str, Any]:
    """Summarize private CoT logging and draft evidence use before finalization."""
    logger: RunLogger = config["configurable"]["logger"]
    evidence_ids = {
        str(item.get("eid") or "")
        for item in state.get("evidence_table", []) or []
        if isinstance(item, dict) and item.get("eid")
    }
    draft_eids = set(extract_evidence_ids(str(state.get("draft") or "")))
    manifest_path = getattr(logger, "private_cot_manifest_path", None)
    private_cot_records = 0
    if manifest_path and manifest_path.exists():
        try:
            private_cot_records = sum(1 for _ in manifest_path.open("r", encoding="utf-8"))
        except OSError:
            private_cot_records = 0
    result = {
        "mode": "private_cot_summary",
        "passed": True,
        "private_cot_records": private_cot_records,
        "evidence_coverage": (
            round(len(draft_eids & evidence_ids) / len(evidence_ids), 3)
            if evidence_ids else 1.0
        ),
        "draft_citation_count": len(draft_eids),
        "shared_reasoning_chain_present": bool(state.get("reasoning_chain")),
    }
    logger.log_event("chain_check", "ok", **result)
    logger.save_json("chain_check.json", result)
    return {"chain_check_result": result}
