"""Report depth gate, augmentation, and chain check nodes."""

from __future__ import annotations

import asyncio
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig

from src.agents.providers import get_registry
from src.cot import ainvoke_with_private_cot
from src.constants import (
    REPORT_AUGMENT_HARD_TIMEOUT_SECONDS,
    REPORT_AUGMENT_STAGE_HARD_TIMEOUT_SECONDS,
)
from src.logger import RunLogger
from src.ports.experience import ExperiencePort
from src.utils import (
    EmptyLLMResponseError,
    ainvoke_with_stage_fallbacks,
    await_with_hard_timeout,
    count_words,
    extract_evidence_ids,
)

MIN_REPORT_WORDS = 2000
MIN_EVIDENCE_ITEMS = 5
MIN_DISTINCT_EIDS = 6
REQUIRED_HEADINGS = ("## Part 1", "## Part 2")

_EVIDENCE_ITEM_PATTERN = re.compile(r"EVIDENCE_ITEM:", re.IGNORECASE)
_EID_PATTERN = re.compile(r"\[E\d{3}\]")


class _NullLogger:
    """No-op logger for direct/custom node calls without observability wiring."""

    private_cot_manifest_path = None

    def log_event(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    def save_json(self, *_args: Any, **_kwargs: Any) -> None:
        return None


def _score_report(text: str) -> dict[str, Any]:
    """Score a report on word count, evidence items, distinct EIDs, headings."""
    # Older snapshots and custom workers occasionally persist a non-string
    # payload.  Scoring is diagnostic; coerce it here rather than allowing a
    # malformed report to abort the whole graph before timeout handling runs.
    text = str(text or "")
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
        if r.get("failure"):
            continue
        raw_text = r.get("text", "")
        texts[persp] = raw_text if isinstance(raw_text, str) else str(raw_text or "")
    return texts


def _degraded_report_names(state: dict[str, Any]) -> set[str]:
    """Return reports that already used the provider-outage fallback.

    A degraded report is deliberately conservative and is marked in its
    metadata by ``write_report_node``.  Sending it straight back through the
    augmentation LLM after every provider has failed only repeats the same
    outage (and can consume the parent ``write_reports`` deadline).  The
    report remains visible to quality/diagnostic code; this helper merely
    treats it as already attempted for depth-routing purposes.
    """
    raw_reports = state.get("reports", []) if isinstance(state, dict) else []
    if not isinstance(raw_reports, (list, tuple)):
        return set()
    names: set[str] = set()
    for report in raw_reports:
        if not isinstance(report, dict):
            continue
        # ``fallback_used`` alone is not enough: a healthy secondary provider
        # may have served the report successfully and should still be eligible
        # for a normal depth pass.  Only explicit degraded artifacts (the
        # deterministic outage/worker-timeout path) bypass augmentation.
        if not report.get("degraded"):
            continue
        name = str(report.get("perspective") or "").strip()
        if name:
            names.add(name)
    return names


def _augmented_report_names(state: dict[str, Any]) -> set[str]:
    """Read persisted augmentation markers without trusting their shape."""
    raw = state.get("augmented_reports", []) if isinstance(state, dict) else []
    if not isinstance(raw, (list, tuple, set)):
        return set()
    return {
        str(item).strip()
        for item in raw
        if isinstance(item, str) and str(item).strip()
    }


def _already_augmented_report_names(state: dict[str, Any]) -> set[str]:
    return _augmented_report_names(state) | _degraded_report_names(state)


def _configurable(config: RunnableConfig | None) -> dict[str, Any]:
    """Return a shape-safe configurable mapping for timeout resolution."""
    if not isinstance(config, dict):
        return {}
    raw = config.get("configurable", {})
    return raw if isinstance(raw, dict) else {}


def _finite_timeout(raw: Any, default: float) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        value = default
    if not math.isfinite(value):
        value = default
    return max(0.01, value)


def _report_augment_stage_budget(
    state: dict[str, Any],
    config: RunnableConfig,
) -> float:
    """Resolve the aggregate budget for one augmentation pass.

    ``_write_reports_node`` supplies a smaller remaining budget when report
    workers have already consumed most of the parent turn.  Direct callers
    (including tests and custom graph users) still get a bounded default.
    """
    cfg = _configurable(config)
    policy = state.get("model_policy", {}) if isinstance(state, dict) else {}
    policy = policy if isinstance(policy, dict) else {}
    raw = policy.get("report_augment_stage_timeout_seconds")
    if raw is None:
        raw = cfg.get("report_augment_stage_timeout_seconds")
    if raw is None:
        stage_overrides = cfg.get("stage_timeout_seconds")
        if isinstance(stage_overrides, dict):
            raw = stage_overrides.get("report_augment")
    if raw is None:
        raw = os.getenv(
            "REPORT_AUGMENT_STAGE_TIMEOUT_SECONDS",
            str(REPORT_AUGMENT_STAGE_HARD_TIMEOUT_SECONDS),
        )
    value = _finite_timeout(raw, REPORT_AUGMENT_STAGE_HARD_TIMEOUT_SECONDS)

    if os.getenv("MULTAGENT_ALLOW_LONG_TIMEOUTS", "0").strip().lower() not in {
        "1", "true", "yes", "on",
    }:
        cap = _finite_timeout(
            os.getenv(
                "MULTAGENT_MAX_REPORT_AUGMENT_STAGE_TIMEOUT_SECONDS",
                str(REPORT_AUGMENT_STAGE_HARD_TIMEOUT_SECONDS),
            ),
            REPORT_AUGMENT_STAGE_HARD_TIMEOUT_SECONDS,
        )
        value = min(value, cap)

    # A parent composite stage can pass the amount of time it has left.  Do
    # not let a stale environment value override that deadline.
    parent_budget = cfg.get("report_augment_budget_seconds")
    if parent_budget is not None:
        value = min(value, _finite_timeout(parent_budget, value))
    return max(0.01, value)


def _report_augment_worker_cap(
    state: dict[str, Any],
    config: RunnableConfig,
) -> float:
    """Resolve the maximum time spent on one provider/fallback chain."""
    cfg = _configurable(config)
    policy = state.get("model_policy", {}) if isinstance(state, dict) else {}
    policy = policy if isinstance(policy, dict) else {}
    raw = policy.get("report_augment_timeout_seconds")
    if raw is None:
        raw = cfg.get("report_augment_timeout_seconds")
    if raw is None:
        raw = os.getenv(
            "REPORT_AUGMENT_TIMEOUT_SECONDS",
            str(REPORT_AUGMENT_HARD_TIMEOUT_SECONDS),
        )
    value = _finite_timeout(raw, REPORT_AUGMENT_HARD_TIMEOUT_SECONDS)
    if os.getenv("MULTAGENT_ALLOW_LONG_TIMEOUTS", "0").strip().lower() not in {
        "1", "true", "yes", "on",
    }:
        cap = _finite_timeout(
            os.getenv(
                "MULTAGENT_MAX_REPORT_AUGMENT_TIMEOUT_SECONDS",
                str(REPORT_AUGMENT_HARD_TIMEOUT_SECONDS),
            ),
            REPORT_AUGMENT_HARD_TIMEOUT_SECONDS,
        )
        value = min(value, cap)
    return max(0.01, value)


async def report_depth_gate_node(
    state: dict[str, Any], config: RunnableConfig,
) -> dict[str, Any]:
    """Check report quality and log thin reports."""
    state = state if isinstance(state, dict) else {}
    configurable = _configurable(config)
    logger: RunLogger | Any = configurable.get("logger") or _NullLogger()
    already_augmented = _already_augmented_report_names(state)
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
    experience: ExperiencePort | None = configurable.get("experience")
    min_evidence_threshold = 0
    if experience is not None:
        min_evidence_threshold = experience.get_min_evidence_for_quality()

    signals = {
        "academic_ratio": academic_ratio,
        "total_evidence": total_evidence,
        "depth_ratio": depth_ratio,
        "has_thin_reports": len(thin_reports) > 0,
        # Persist the exact candidate names so an outer timeout can mark only
        # the reports that were routed to augmentation.
        "thin_reports": list(thin_reports),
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

    The router intentionally uses the same _score_report().is_thin result as
    report_depth_gate_node. Otherwise the logs can say "routing to augment"
    while the actual route skips augmentation.
    """
    already_augmented = _already_augmented_report_names(state)
    report_texts = _get_report_texts(state)

    # Defensive check
    if not isinstance(report_texts, dict):
        return "memory"

    for key, text in report_texts.items():
        if key in already_augmented:
            continue
        sc = _score_report(text)
        if sc["is_thin"]:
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
    state = state if isinstance(state, dict) else {}
    logger: RunLogger | Any = _configurable(config).get("logger") or _NullLogger()
    from src.utils import build_messages, extract_text_from_response, format_evidence_table

    already_augmented = _already_augmented_report_names(state)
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

    # Work out the candidate set before making any provider call.  The
    # augmentation node is invoked from inside ``write_reports`` and therefore
    # shares that composite node's deadline.  A per-report timeout alone is
    # insufficient when several thin reports are processed sequentially: the
    # sum of their fallback chains could still exhaust the parent graph turn.
    candidates: list[tuple[str, str, dict[str, Any]]] = []
    for key, text in report_texts.items():
        sc = _score_report(text)
        if sc["is_thin"] and key not in already_augmented:
            candidates.append((key, text, sc))

    stage_budget = _report_augment_stage_budget(state, config)
    worker_cap = _report_augment_worker_cap(state, config)
    started_at = asyncio.get_running_loop().time()
    deadline = started_at + stage_budget
    failed_count = 0
    budget_skipped_count = 0

    def _mark_attempted(name: str) -> None:
        if name and name not in newly_augmented:
            newly_augmented.append(name)

    def _mark_remaining(
        pending: list[tuple[str, str, dict[str, Any]]],
        *,
        reason: str,
    ) -> None:
        nonlocal budget_skipped_count
        budget_skipped_count += len(pending)
        for pending_key, _pending_text, _pending_score in pending:
            _mark_attempted(pending_key)
        if pending:
            logger.log_event(
                "report_augment",
                "warning",
                message=(
                    "Augmentation budget exhausted; keeping remaining original reports."
                ),
                reports=[item[0] for item in pending],
                error=str(reason)[:500],
                stage_budget_seconds=stage_budget,
            )

    for index, (key, text, sc) in enumerate(candidates):
        remaining = deadline - asyncio.get_running_loop().time()
        pending_count = len(candidates) - index
        if remaining <= 0.02:
            _mark_remaining(
                candidates[index:],
                reason="report_augment stage deadline reached before provider call",
            )
            break

        # Keep a small reserve for cancellation cleanup, logging, and the
        # subsequent depth-gate/commit pass.  Divide the remainder among the
        # reports still pending so an unlucky first provider cannot starve the
        # later perspectives.
        reserve = min(2.0, max(0.01, remaining * 0.10))
        per_report_budget = min(
            worker_cap,
            max(0.01, (remaining - reserve) / max(1, pending_count)),
        )

        # Pick an LLM for augmentation via tag matching
        provider = _match_provider_name(
            registry,
            {"reasoning": 1.0},
            config=config,
        )
        llm = registry.get(provider)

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
                         original_eids=sc["distinct_eids"],
                         timeout_seconds=per_report_budget,
                         stage_budget_seconds=stage_budget)
        messages = build_messages(system, augment_prompt)
        active_provider = provider

        async def _invoke_augment(candidate_llm: Any, candidate_provider: str) -> str:
            resp = await ainvoke_with_private_cot(
                candidate_llm,
                messages,
                stage="report_augment",
                agent=str(key),
                config=config,
                output_contract="complete expanded report with required headings and citations",
            )
            augmented_text = extract_text_from_response(getattr(resp, "content", ""))
            _trace_report_augment_call(
                config,
                report=key,
                provider=candidate_provider,
                response=resp,
                text=augmented_text,
            )
            if not augmented_text.strip():
                _record_provider_failure(
                    config,
                    candidate_provider,
                    "report_augment",
                    "empty_response",
                )
                raise EmptyLLMResponseError("report_augment", candidate_provider)
            return augmented_text

        async def _primary() -> str:
            nonlocal active_provider
            active_provider = provider
            return await _invoke_augment(llm, provider)

        async def _fallback(candidate_llm: Any) -> str:
            nonlocal active_provider
            active_provider = _provider_name_for_llm(registry, candidate_llm) or "fallback"
            return await _invoke_augment(candidate_llm, active_provider)

        try:
            chain = ainvoke_with_stage_fallbacks(
                primary=_primary,
                fallback_factory=_fallback,
                registry=registry,
                stage="report_augment",
                provider=provider,
                attempts=2,
                retry_base_seconds=2,
                log_prefix=f"report_augment:{key}",
                # The fallback helper has its own hard timeout.  Passing the
                # dynamically allocated slice prevents a provider's retries
                # from overrunning this augmentation round.
                total_timeout_seconds=per_report_budget,
                config=config,
            )
            # Keep an explicit outer boundary as well.  This protects custom
            # adapters/tests that replace the fallback helper and accidentally
            # omit its internal timeout contract.
            augmented = await await_with_hard_timeout(
                chain,
                per_report_budget,
                operation=f"report_augment/{key} bounded provider chain",
            )
        except Exception as exc:
            failed_count += 1
            error = f"{type(exc).__name__}: {exc}"
            _record_provider_failure(config, active_provider, "report_augment", type(exc).__name__)
            _trace_report_augment_failure(
                config,
                report=key,
                provider=active_provider,
                error=error,
            )
            logger.log_event(
                "report_augment",
                "warning",
                report=key,
                provider=active_provider,
                message="Augmentation failed after provider retries/fallbacks; keeping original report.",
                error=error[:500],
            )
            newly_augmented.append(key)
            continue

        new_sc = _score_report(augmented)
        logger.log_event("report_augment", "done", report=key,
                         provider=active_provider,
                         new_words=new_sc["words"], new_evidence=new_sc["evidence_items"],
                         new_eids=new_sc["distinct_eids"])

        updated_reports.append({
            "perspective": key,
            "text": augmented,
            "word_count": new_sc["words"],
            "eid_count": new_sc["distinct_eids"],
            "evidence_item_count": new_sc["evidence_items"],
            "is_thin": new_sc["is_thin"],
            "provider": active_provider,
            "selected_provider": provider,
        })
        newly_augmented.append(key)

    elapsed = asyncio.get_running_loop().time() - started_at
    logger.log_event(
        "report_augment",
        "warning" if failed_count or budget_skipped_count else "ok",
        message=(
            "Augmentation pass completed within its bounded budget."
            if not (failed_count or budget_skipped_count)
            else "Augmentation pass completed with bounded failures; originals were kept."
        ),
        candidate_count=len(candidates),
        attempted_count=len(set(newly_augmented) - already_augmented),
        updated_count=len(updated_reports),
        failed_count=failed_count,
        budget_skipped_count=budget_skipped_count,
        elapsed_seconds=round(elapsed, 3),
        stage_budget_seconds=stage_budget,
        worker_timeout_seconds=worker_cap,
    )

    # Merge augmented reports back into the reports list
    result: dict[str, Any] = {"augmented_reports": newly_augmented}
    if updated_reports:
        existing = list(state.get("reports", []))
        augmented_keys = {r["perspective"] for r in updated_reports}
        kept = [r for r in existing if r.get("perspective") not in augmented_keys]
        result["reports"] = kept + updated_reports

    return result


def _match_provider_name(
    registry: Any,
    requirements: dict[str, float],
    *,
    config: RunnableConfig | None = None,
) -> str:
    disable_thinking = bool(_configurable(config).get("disable_thinking"))
    if hasattr(registry, "match"):
        try:
            return str(
                registry.match(
                    requirements,
                    exclude_thinking=disable_thinking,
                )
            )
        except TypeError:
            # Preserve compatibility with lightweight test registries that
            # implement the pre-policy ``match(requirements)`` signature.
            return str(registry.match(requirements))
    llm = registry.match_instance(requirements)
    return _provider_name_for_llm(registry, llm) or "gpt"


def _provider_name_for_llm(registry: Any, llm: Any) -> str:
    for name in getattr(registry, "available_names", []) or []:
        try:
            if registry.get(name) is llm:
                return str(name)
        except Exception:
            continue
    return ""


def _record_provider_failure(
    config: RunnableConfig,
    provider: str,
    node: str,
    error_type: str,
) -> None:
    experience = _configurable(config).get("experience")
    if not experience or not hasattr(experience, "record_provider_failure"):
        return
    try:
        experience.record_provider_failure(provider, node, error_type)
    except Exception:
        return


def _trace_report_augment_call(
    config: RunnableConfig,
    *,
    report: str,
    provider: str,
    response: Any,
    text: str,
) -> None:
    logger = _configurable(config).get("logger")
    if not logger or not hasattr(logger, "log_event"):
        return
    metadata = getattr(response, "response_metadata", {}) or {}
    usage = getattr(response, "usage_metadata", {}) or {}
    try:
        logger.log_event(
            "llm_call",
            "empty_response" if not text.strip() else "ok",
            stage_name="report_augment",
            agent=report,
            provider=provider,
            content_length=len(text),
            finish_reason=(
                metadata.get("finish_reason") or metadata.get("stop_reason", "")
                if isinstance(metadata, dict) else ""
            ),
            response_metadata=_compact_metadata(metadata),
            usage_metadata=usage,
        )
    except Exception:
        return


def _trace_report_augment_failure(
    config: RunnableConfig,
    *,
    report: str,
    provider: str,
    error: str,
) -> None:
    logger = _configurable(config).get("logger")
    if not logger or not hasattr(logger, "log_event"):
        return
    try:
        logger.log_event(
            "llm_call",
            "error",
            stage_name="report_augment",
            agent=report,
            provider=provider,
            error=error[:500],
        )
    except Exception:
        return


def _compact_metadata(metadata: Any) -> dict[str, Any]:
    if not isinstance(metadata, dict):
        return {}
    keep = {
        "finish_reason",
        "stop_reason",
        "model_name",
        "model",
        "id",
        "system_fingerprint",
    }
    return {str(k): v for k, v in metadata.items() if k in keep}


def chain_check_node(
    state: dict[str, Any], config: RunnableConfig,
) -> dict[str, Any]:
    """Summarize private CoT logging and draft evidence use before finalization."""
    state = state if isinstance(state, dict) else {}
    # ``chain_check`` is also useful as a standalone quality probe.  LangGraph
    # normally supplies a RunLogger, but custom callers (and recovery paths)
    # may intentionally omit it.  The check itself is deterministic and must
    # not fail merely because optional observability was not configured.
    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    logger: RunLogger | Any = (
        configurable.get("logger") if isinstance(configurable, dict) else None
    )
    evidence_ids = {
        str(item.get("eid") or "")
        for item in state.get("evidence_table", []) or []
        if isinstance(item, dict) and item.get("eid")
    }
    draft_eids = set(extract_evidence_ids(str(state.get("draft") or "")))
    manifest_path = getattr(logger, "private_cot_manifest_path", None)
    private_cot_records = 0
    if isinstance(manifest_path, (str, Path)):
        manifest_path = Path(manifest_path)
    if (
        manifest_path
        and callable(getattr(manifest_path, "exists", None))
        and manifest_path.exists()
    ):
        try:
            private_cot_records = sum(1 for _ in manifest_path.open("r", encoding="utf-8"))
        except (OSError, TypeError, ValueError):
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
    if logger is not None:
        log_event = getattr(logger, "log_event", None)
        if callable(log_event):
            log_event("chain_check", "ok", **result)
        save_json = getattr(logger, "save_json", None)
        if callable(save_json):
            save_json("chain_check.json", result)
    return {"chain_check_result": result}
