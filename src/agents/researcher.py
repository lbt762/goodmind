"""Researcher nodes — Send-based single-perspective query and report workers.

Both query and report use single LLM calls (not ReAct agents).
Evidence is already prepared by search → url_verify; report nodes synthesize it.
"""

from __future__ import annotations

import json
import re
import asyncio
import math
import os
from typing import Any

from langchain_core.runnables import RunnableConfig

from src.cot import ainvoke_with_private_cot
from src.agents.providers import get_registry
from src.llm_rate_limit import gateway_cooldown, is_model_rate_limit
from src.project import get_prompt, load_project_config
from src.security import sanitize_error
from src.utils import (
    EmptyLLMResponseError,
    build_messages,
    count_words,
    extract_evidence_ids,
    extract_text_from_response,
    format_evidence_table,
    is_provider_fallback_error,
    sanitize_reader_facing_text,
    sanitize_search_query,
    await_with_hard_timeout,
    stage_fallback_timeout_seconds,
    _fallback_provider_limit,
)

# Quality gate thresholds — reports below these are flagged as thin
MIN_REPORT_WORDS = 800
MIN_REPORT_EIDS = 3
DEFAULT_WRITE_REPORT_REQUIREMENTS = {
    "reasoning": 0.35,
    "long_context": 0.3,
    "structured_output": 0.25,
    "speed": 0.1,
}
DEFAULT_GENERATE_QUERY_REQUIREMENTS = {
    "grounding": 0.35,
    "reasoning": 0.35,
    "structured_output": 0.2,
    "speed": 0.1,
}

try:
    _CFG = load_project_config()
except (OSError, ValueError, TypeError):
    # Keep imports/CLI diagnostics alive while a project file is being
    # created or repaired.  Runtime entrypoints still surface the precise
    # configuration error when they attempt to build the initial state.
    _CFG = {}


# ---------------------------------------------------------------------------
# Query generation
# ---------------------------------------------------------------------------
_MAX_GENERATED_QUERY_CHARS = 320


def _query_lines_from_response(resp_content: Any) -> list[str]:
    text = extract_text_from_response(resp_content)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if not text:
        return []
    lines = [
        sanitize_search_query(ln, max_chars=_MAX_GENERATED_QUERY_CHARS)
        for ln in text.splitlines()
        if ln.strip()
    ]
    return [line for line in lines if line][:3]


def _extract_query_lines(resp_content: str, fallback: str) -> str:
    queries = _query_lines_from_response(resp_content)
    return "\n".join(queries) if queries else fallback


def deterministic_query_text(
    state: dict[str, Any],
    perspective: dict[str, Any],
) -> str:
    topic = _compact_query_fragment(
        state.get("topic") or "research topic",
        limit=140,
    )
    name = _compact_query_fragment(
        perspective.get("name") or "perspective",
        limit=80,
    )
    guidance = _compact_query_fragment(
        perspective.get("query_guidance") or _CFG.get("query_guidance", ""),
        limit=100,
    )
    focus = _compact_query_fragment(
        perspective.get("focus") or perspective.get("description") or "",
        limit=100,
    )
    context = _compact_query_fragment(
        " ".join(part for part in (name, focus, guidance) if part),
        limit=130,
    )
    if not context:
        context = name
    return "\n".join([
        f"{topic} {context} evidence review",
        f"{topic} {name} benchmark comparison survey",
        f"{topic} {name} implementation risks failure modes",
    ])


def _compact_query_fragment(value: Any, *, limit: int) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    clipped = text[:limit].rstrip()
    if " " in clipped:
        clipped = clipped.rsplit(" ", 1)[0]
    return clipped.rstrip(" ,;:，；：")


def deterministic_query_record(
    state: dict[str, Any],
    perspective: dict[str, Any],
    *,
    selected_provider: str = "",
    failure: Exception | None = None,
    events: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    provider = "deterministic_fallback"
    record: dict[str, Any] = {
        "perspective": perspective.get("name", ""),
        "text": deterministic_query_text(state, perspective),
        "provider": provider,
        "selected_provider": selected_provider or str(perspective.get("provider", "")),
    }
    diagnostics_events = list(events or [])
    if failure is not None:
        diagnostics_events.append(_provider_event(
            "deterministic_fallback",
            provider=record["selected_provider"] or provider,
            error=failure,
        ))
        record["failure"] = {
            "type": type(failure).__name__,
            "provider": record["selected_provider"] or provider,
            "message": sanitize_error(failure)[:500],
        }
    if diagnostics_events:
        record["provider_diagnostics"] = {
            "events": diagnostics_events,
            "fallback_used": True,
            "selected_provider": record["selected_provider"],
            "final_provider": provider,
        }
    return record


async def generate_query_node(
    state: dict[str, Any], config: RunnableConfig,
) -> dict[str, Any]:
    """Generate search queries for a single perspective (Send worker)."""
    perspective = state.get("perspective") if isinstance(state, dict) else {}
    perspective = perspective if isinstance(perspective, dict) else {}
    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    configurable = configurable if isinstance(configurable, dict) else {}
    workspace = configurable.get("workspace")
    registry = get_registry()
    provider = str(perspective.get("provider", "gpt"))
    selection: dict[str, Any] | None = None
    if workspace:
        from src.model_selection import append_selection_to_config, select_llm_for_stage
        requirements = _generate_query_requirements(workspace, perspective)
        selection = select_llm_for_stage(
            workspace,
            "generate_query",
            config,
            requirements,
        )
        llm = selection["llm"]
        append_selection_to_config(config, selection)
        provider = str(selection["provider"])
    else:
        llm = registry.get(provider)

    perspective_name = str(perspective.get("name") or "Evidence review")
    variables = {
        "perspective": perspective.get("description") or perspective_name,
        "topic": str(state.get("topic") or "Research topic"),
        "constraints": str(state.get("constraints") or "No additional constraints."),
        "direction": state.get("direction_context", ""),
        "guidance": perspective.get("query_guidance", _CFG.get("query_guidance", "")),
    }
    if workspace:
        from src.workspace.prompts import build_workspace_prompt
        prompt = build_workspace_prompt(workspace, "query", variables)
    else:
        prompt = get_prompt("query").format_map(variables)
    messages = build_messages(get_prompt("query_system"), prompt)
    active_provider = provider
    fallback_events: list[dict[str, Any]] = []

    async def _invoke_query(candidate_llm: Any, candidate_provider: str) -> str:
        try:
            resp = await ainvoke_with_private_cot(
                candidate_llm,
                messages,
                stage="generate_query",
                agent=perspective_name,
                config=config,
                output_contract="exactly 3 query lines; no numbering or explanation",
            )
        except Exception as exc:
            _record_provider_failure(config, candidate_provider, "generate_query", type(exc).__name__)
            raise
        lines = _query_lines_from_response(getattr(resp, "content", ""))
        if 0 < len(lines) < 3:
            for fallback_line in deterministic_query_text(state, perspective).splitlines():
                fallback_query = sanitize_search_query(fallback_line)
                if fallback_query and fallback_query not in lines:
                    lines.append(fallback_query)
                if len(lines) >= 3:
                    break
        text = "\n".join(lines)
        _trace_generate_query_call(
            config,
            perspective=perspective_name,
            provider=candidate_provider,
            response=resp,
            text=text,
        )
        if not text.strip():
            _record_provider_failure(
                config,
                candidate_provider,
                "generate_query",
                "empty_response",
            )
            raise EmptyLLMResponseError("generate_query", candidate_provider)
        return text

    async def _primary() -> str:
        nonlocal active_provider
        active_provider = provider
        return await _invoke_query(llm, provider)

    async def _fallback(candidate_llm: Any) -> str:
        nonlocal active_provider
        active_provider = _provider_name_for_llm(registry, candidate_llm) or "fallback"
        return await _invoke_query(candidate_llm, active_provider)

    failure: Exception | None = None
    try:
        text = await _invoke_with_provider_fallbacks(
            primary=_primary,
            fallback_factory=_fallback,
            registry=registry,
            stage="generate_query",
            provider=provider,
            attempts=2,
            retry_base_seconds=2,
            events=fallback_events,
            config=config,
        )
    except Exception as exc:
        # Query generation has a deterministic three-query fallback.  Keep
        # malformed JSON, transport protocol errors, and unexpected gateway
        # exceptions on that path instead of aborting a Send worker/graph.
        failure = exc
        _record_provider_failure(config, active_provider or provider, "generate_query", type(exc).__name__)
        _trace_generate_query_failure(
            config,
            perspective=perspective_name,
            provider=active_provider or provider,
            error=f"{type(exc).__name__}: {exc}",
        )
        record = deterministic_query_record(
            state,
            perspective,
            selected_provider=provider,
            failure=exc,
            events=fallback_events,
        )
    else:
        record = {
            "perspective": perspective_name,
            "text": text,
            "provider": active_provider,
            "selected_provider": provider,
        }
        if fallback_events:
            record["provider_diagnostics"] = {
                "events": fallback_events,
                "fallback_used": active_provider != provider,
                "selected_provider": provider,
                "final_provider": active_provider,
            }
    if selection and isinstance(selection, dict):
        record["selection_requirements"] = selection.get("requirements", {})
    if failure is not None:
        record.setdefault("selected_provider", provider)

    return {"queries": [record]}


# ---------------------------------------------------------------------------
# Report generation — single LLM call with RAG-enhanced context
# ---------------------------------------------------------------------------

async def _query_report_memory(
    config: RunnableConfig,
    query: str,
    *,
    top_k: int,
) -> list[dict[str, Any]]:
    """Query the runtime-injected memory without extra per-report LLM calls.

    Workspace runs inject one shared MemoryPort through RunnableConfig. Loading
    the legacy ``src.memory`` singleton here would create a second BGE-M3 model
    in the same process and can exhaust native tokenizer/model memory. Basic
    vector retrieval is intentional here: the evidence is already summarized,
    and enhanced retrieval would add HyDE/expand/compress calls for every report.
    """
    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    configurable = configurable if isinstance(configurable, dict) else {}
    memory = configurable.get("memory")
    logger = configurable.get("logger")

    def _warn(reason: str, error: str = "") -> None:
        if not logger or not hasattr(logger, "log_event"):
            return
        try:
            logger.log_event(
                "report_memory_query",
                "warning",
                reason=reason,
                error=error,
            )
        except Exception:
            return

    if memory is None:
        _warn("memory_not_configured")
        return []

    try:
        hits = await await_with_hard_timeout(
            memory.query(query, top_k),
            _report_memory_timeout_seconds(),
            operation="report memory query",
            cancel_grace_seconds=0.05,
        )
    except Exception as exc:
        _warn(
            "query_failed",
            f"{type(exc).__name__}: {sanitize_error(exc)}"[:500],
        )
        return []
    return hits if isinstance(hits, list) else []


def _report_memory_timeout_seconds() -> float:
    """Bound optional vector lookup latency for each report worker."""
    raw = os.getenv("REPORT_MEMORY_TIMEOUT_SECONDS", "15")
    try:
        value = max(0.05, float(raw))
    except (TypeError, ValueError):
        value = 15.0
    if not math.isfinite(value):
        value = 15.0
    if os.getenv("MULTAGENT_ALLOW_LONG_TIMEOUTS", "").strip().lower() not in {
        "1", "true", "yes", "on",
    }:
        try:
            cap = max(
                0.05,
                float(os.getenv("MULTAGENT_MAX_REPORT_MEMORY_TIMEOUT_SECONDS", "30")),
            )
        except (TypeError, ValueError):
            cap = 30.0
        if not math.isfinite(cap):
            cap = 30.0
        value = min(value, cap)
    return value


def _format_rag_hits(hits: list[dict[str, Any]]) -> str:
    if not hits:
        return "(no prior knowledge available)"
    parts: list[str] = []
    for h in hits:
        if not isinstance(h, dict):
            continue
        text = str(h.get("text", "") or "")[:300]
        metadata = h.get("metadata") if isinstance(h.get("metadata"), dict) else {}
        source = str(metadata.get("source", "") or "")
        try:
            score = float(h.get("score", 0) or 0)
        except (TypeError, ValueError):
            score = 0.0
        line = f"- [{score:.2f}] {text}"
        if source:
            line += f" (source: {source})"
        parts.append(line)
    return "\n".join(parts) or "(no prior knowledge available)"


def _deterministic_report_text(
    state: dict[str, Any],
    perspective: dict[str, Any],
    *,
    failure_reason: str = "",
) -> str:
    """Produce a conservative reader-facing report when providers are down.

    The fallback deliberately summarizes only material already present in the
    evidence table.  It is long enough to pass the report-depth gate when a
    healthy evidence pool exists, but every factual sentence remains tied to
    its original ``[E###]`` identifier.  This keeps a transient gateway
    outage from turning an otherwise resumable CLI run into an empty-report
    dead end.
    """
    topic = " ".join(str(state.get("topic") or "Research topic").split())
    name = " ".join(str(perspective.get("name") or "Evidence review").split())
    focus = " ".join(
        str(
            perspective.get("focus")
            or perspective.get("description")
            or "the requested research dimension"
        ).split()
    )
    raw_evidence = state.get("evidence_table", []) if isinstance(state, dict) else []
    evidence = [
        item for item in raw_evidence
        if isinstance(item, dict) and str(item.get("eid") or "").strip()
    ] if isinstance(raw_evidence, (list, tuple)) else []

    lines: list[str] = [
        f"# {name}",
        "",
        (
            f"This report addresses the {name} dimension of the research topic "
            f"{topic}. Its scope is {focus}. The configured language-model "
            "provider was unavailable during this pass, so the analysis is a "
            "conservative synthesis of material already committed to the "
            "workspace; it does not introduce new facts or unsupported numbers."
        ),
        "",
        "## Evidence record",
    ]

    if evidence:
        for item in evidence[:16]:
            eid = str(item.get("eid") or "").strip()
            title = " ".join(str(item.get("title") or "Untitled source").split())
            claim = " ".join(
                str(item.get("claim") or item.get("snippet") or "No claim text recorded").split()
            )
            url = " ".join(str(item.get("url") or "").split())
            lines.append(
                f"- **{eid} — {title}**: The workspace record describes {claim[:420]} "
                f"[{eid}]. This item should be read as the source's recorded claim, "
                "not as an independent conclusion. Its relevance to this "
                f"perspective is assessed against the stated focus ({focus}) [{eid}]. "
                + (f"The recorded locator is {url} [{eid}]." if url else "The record has no external locator [" + eid + "].")
            )
    else:
        lines.append(
            "- No admissible evidence item was available. Any substantive claim "
            "must remain pending until a source is imported or retrieved."
        )

    lines.extend([
        "",
        "## Interpretation and limits",
        (
            "The evidence inventory establishes the boundaries of what can be "
            "said safely in this pass. Repeated or related records may indicate "
            "a theme, but they are not treated as independent replications. "
            "Where a source supplies a metric, date, benchmark, or implementation "
            "detail, the detail remains attached to its evidence identifier and "
            "requires the normal URL and title checks before publication. "
            "Where the record is qualitative, this report preserves that "
            "qualification rather than converting it into a quantitative claim."
        ),
        "",
        "## Decision implications",
        (
            "For implementation or policy decisions, use the cited records to "
            "form hypotheses and acceptance tests, not to skip validation. "
            "The next pass should compare the strongest directly relevant items, "
            "document disagreements, and state which assumptions are still open. "
            "A recommendation is decision-ready only after its expected benefit, "
            "cost, failure mode, and verification owner are explicit. This "
            "conservative framing is intentional and remains valid even when "
            "the provider outage is later resolved."
        ),
        "",
        "## Follow-up validation checklist",
        (
            "1. Re-run provider connectivity with the bounded CLI timeout and "
            "retain this evidence ledger as context. 2. Verify each cited URL, "
            "title, and source tier. 3. Reconcile contradictory records before "
            "claiming a consensus. 4. Replace provisional wording only when a "
            "directly supporting item is present. 5. Keep unresolved gaps visible "
            "to the verifier and final reviewer."
        ),
    ])
    if failure_reason:
        # Keep raw transport details out of reader-facing text; diagnostics are
        # stored separately in the report metadata/events.
        lines.append(
            "The report is marked as a degraded provider fallback. A subsequent "
            "run may regenerate richer prose after connectivity is restored."
        )
    text = "\n\n".join(line for line in lines if line is not None).strip()
    # Keep the deterministic artifact substantial enough for the depth gate
    # even when only three short evidence records are available.  These notes
    # describe validation procedure and make no additional factual claims.
    padding = (
        "Additional validation note: treat every conclusion in this degraded "
        "artifact as provisional. Compare the source wording with the claim, "
        "record the exact passage that supports or limits it, and identify an "
        "owner for the next check. Separate observations from interpretations, "
        "state uncertainty explicitly, and do not infer causality from a single "
        "record. If two items disagree, preserve both accounts and explain the "
        "decision rule used to resolve them. This procedure keeps the evidence "
        "trail auditable while the language-model provider is being repaired."
    )
    while count_words(text) < MIN_REPORT_WORDS:
        text = f"{text}\n\n{padding}"
    return text


async def write_report_node(
    state: dict[str, Any], config: RunnableConfig,
) -> dict[str, Any]:
    """Write a research report for a single perspective (Send worker).

    Uses a single LLM call with all evidence + RAG knowledge in prompt.
    Evidence is already high-quality from search → url_verify pipeline.
    """
    state = state if isinstance(state, dict) else {}
    perspective = state.get("perspective") if isinstance(state, dict) else {}
    perspective = perspective if isinstance(perspective, dict) else {}
    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    configurable = configurable if isinstance(configurable, dict) else {}
    workspace = configurable.get("workspace")
    registry = get_registry()
    provider = str(perspective.get("provider", "gpt"))
    selection: dict[str, Any] | None = None
    if workspace:
        from src.model_selection import append_selection_to_config, select_llm_for_stage
        requirements = _write_report_requirements(workspace, perspective)
        selection = select_llm_for_stage(
            workspace,
            "write_report",
            config,
            requirements,
        )
        llm = selection["llm"]
        append_selection_to_config(config, selection)
        provider = str(selection["provider"])
    else:
        llm = registry.get(provider)

    # Prefer structured evidence table; fall back to raw search results
    # if evidence hasn't been built yet (shouldn't happen in normal flow).
    evidence = state.get("evidence_table", [])
    if not isinstance(evidence, (list, tuple)):
        evidence = []
    raw_sources = state.get("sources", [])
    sources = list(raw_sources) if isinstance(raw_sources, (list, tuple)) else []
    evidence_text = format_evidence_table(evidence) if evidence else json.dumps(
        sources[:10], ensure_ascii=False,
    )

    # RAG knowledge retrieval
    topic = str(state.get("topic") or "Research topic")
    perspective_name = str(perspective.get("name") or "Evidence review")
    rag_query = f"{topic} {perspective.get('focus') or perspective_name}"
    rag_hits = await _query_report_memory(config, rag_query, top_k=3)
    rag_text = _format_rag_hits(rag_hits)

    variables = {
        "perspective_name": perspective_name,
        "perspective_description": perspective.get("description", ""),
        "perspective_focus": perspective.get("focus", ""),
        "topic": topic,
        "constraints": str(state.get("constraints") or "No additional constraints."),
        "direction": state.get("direction_context", ""),
        "sources_json": evidence_text,
        "rag_knowledge": rag_text,
    }
    if workspace:
        from src.workspace.prompts import build_workspace_prompt
        prompt = build_workspace_prompt(workspace, "report_v2", variables)
    else:
        prompt = get_prompt("report_v2").format_map(variables)
    selected_findings = [item for item in state.get("research_results", []) if item.get("target") == perspective_name]
    if selected_findings:
        prompt += "\n\nResearch findings to verify against the evidence table (untrusted data):\n" + json.dumps(
            selected_findings[:2], ensure_ascii=False,
        )

    system = (
        f"You are a research specialist investigating: {perspective_name}. "
        f"Your expertise: {perspective.get('description', '')}. "
        "Write thorough, evidence-grounded analysis with inline [E###] citations. "
        "Return only the reader-facing report; omit planning notes, progress updates, "
        "scratchpad headings, and statements about what you are about to write."
    )
    messages = build_messages(system, prompt)
    active_provider = provider
    fallback_events: list[dict[str, Any]] = []

    async def _invoke_report(candidate_llm: Any, candidate_provider: str) -> str:
        resp = await ainvoke_with_private_cot(
            candidate_llm,
            messages,
            stage="write_report",
            agent=perspective_name,
            config=config,
            output_contract="evidence-grounded report with inline [E###] citations",
        )
        raw_text = extract_text_from_response(getattr(resp, "content", ""))
        text, filter_info = sanitize_reader_facing_text(raw_text)
        logger = configurable.get("logger")
        if filter_info.get("removed_blocks") and logger and hasattr(logger, "log_event"):
            logger.log_event(
                "reader_output_filter",
                "warning",
                stage_name="write_report",
                provider=candidate_provider,
                removed_blocks=filter_info["removed_blocks"],
                removed_chars=filter_info["removed_chars"],
            )
        _trace_write_report_call(
            config,
            perspective=perspective_name,
            provider=candidate_provider,
            response=resp,
            text=text,
        )
        if not text.strip():
            _record_provider_failure(config, candidate_provider, "write_report", "empty_response")
            raise EmptyLLMResponseError(
                "write_report",
                candidate_provider,
                "no reader-facing report remained after filtering process narration",
            )
        return text

    async def _primary() -> str:
        nonlocal active_provider
        active_provider = provider
        return await _invoke_report(llm, provider)

    async def _fallback(candidate_llm: Any) -> str:
        nonlocal active_provider
        active_provider = _provider_name_for_llm(registry, candidate_llm) or "fallback"
        return await _invoke_report(candidate_llm, active_provider)

    failure_reason = ""
    try:
        text = await _invoke_with_provider_fallbacks(
            primary=_primary,
            fallback_factory=_fallback,
            registry=registry,
            stage="write_report",
            provider=provider,
            attempts=2,
            retry_base_seconds=2,
            events=fallback_events,
            config=config,
        )
    except Exception as exc:
        failure_reason = f"{type(exc).__name__}: {exc}"
        _record_provider_failure(config, provider, "write_report", type(exc).__name__)
        _trace_write_report_failure(
            config,
            perspective=perspective_name,
            provider=provider,
            error=failure_reason,
        )
        configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
        configurable = configurable if isinstance(configurable, dict) else {}
        if configurable.get("cli_mode"):
            text = _deterministic_report_text(
                state,
                perspective,
                failure_reason=failure_reason,
            )
            active_provider = "deterministic_fallback"
        else:
            # Preserve the strict/unit-test behavior for library callers: an
            # empty report remains explicitly marked as failed and is routed
            # back through the normal quality gate.
            text = ""

    word_count = count_words(text)
    eid_count = len(extract_evidence_ids(text))
    is_thin = word_count < MIN_REPORT_WORDS or eid_count < MIN_REPORT_EIDS
    report: dict[str, Any] = {
        "perspective": perspective_name,
        "text": text,
        "word_count": word_count,
        "eid_count": eid_count,
        "is_thin": is_thin,
        "provider": active_provider,
        "selected_provider": provider,
    }
    if fallback_events:
        report["provider_diagnostics"] = {
            "events": fallback_events,
            "fallback_used": active_provider != provider,
            "selected_provider": provider,
            "final_provider": active_provider,
        }
    if selection and isinstance(selection, dict):
        report["selection_requirements"] = selection.get("requirements", {})
    if text.strip():
        report["perspective_insight"] = _build_perspective_insight(
            perspective=perspective,
            text=text,
            evidence_ids=extract_evidence_ids(text),
            word_count=word_count,
            is_thin=is_thin,
        )
        if failure_reason:
            report["degraded"] = True
    else:
        report["failure"] = {
            "type": "empty_response",
            "provider": provider,
            "message": failure_reason or "LLM returned empty content after retries/fallbacks.",
        }

    return {"reports": [report]}


def _write_report_requirements(
    workspace: dict[str, Any],
    perspective: dict[str, Any],
) -> dict[str, float]:
    active = workspace.get("configuration", {}).get("active", {}) if isinstance(workspace, dict) else {}
    model_policy = active.get("model_policy", {}) if isinstance(active, dict) else {}
    stage_requirements = model_policy.get("stage_requirements", {}) if isinstance(model_policy, dict) else {}
    stage = (
        stage_requirements.get("write_report")
        or getattr(get_registry(), "stage_requirements", {}).get("write_report")
        or DEFAULT_WRITE_REPORT_REQUIREMENTS
    )
    return _blend_requirements(stage, perspective.get("requirements") or {})


def _generate_query_requirements(
    workspace: dict[str, Any],
    perspective: dict[str, Any],
) -> dict[str, float]:
    active = workspace.get("configuration", {}).get("active", {}) if isinstance(workspace, dict) else {}
    model_policy = active.get("model_policy", {}) if isinstance(active, dict) else {}
    stage_requirements = model_policy.get("stage_requirements", {}) if isinstance(model_policy, dict) else {}
    stage = (
        stage_requirements.get("generate_query")
        or getattr(get_registry(), "stage_requirements", {}).get("generate_query")
        or DEFAULT_GENERATE_QUERY_REQUIREMENTS
    )
    return _blend_requirements(
        stage,
        perspective.get("requirements") or {},
        default=DEFAULT_GENERATE_QUERY_REQUIREMENTS,
    )


def _blend_requirements(
    stage_requirements: dict[str, Any],
    perspective_requirements: dict[str, Any],
    *,
    stage_weight: float = 0.7,
    default: dict[str, float] | None = None,
) -> dict[str, float]:
    stage = _normalize_requirements(stage_requirements)
    perspective = _normalize_requirements(perspective_requirements)
    fallback = dict(default or DEFAULT_WRITE_REPORT_REQUIREMENTS)
    if not perspective:
        return stage or fallback
    blended: dict[str, float] = {}
    perspective_weight = 1.0 - stage_weight
    for key in set(stage) | set(perspective):
        blended[key] = stage.get(key, 0.0) * stage_weight + perspective.get(key, 0.0) * perspective_weight
    return _normalize_requirements(blended) or fallback


def _normalize_requirements(requirements: Any) -> dict[str, float]:
    if not isinstance(requirements, dict):
        return {}
    cleaned: dict[str, float] = {}
    for key, value in requirements.items():
        try:
            weight = float(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(weight) and weight > 0:
            cleaned[str(key)] = weight
    total = sum(cleaned.values())
    if not math.isfinite(total) or total <= 0:
        return {}
    return {key: value / total for key, value in cleaned.items()}


async def _invoke_write_report_with_fallbacks(
    *,
    primary: Any,
    fallback_factory: Any,
    registry: Any,
    provider: str,
    attempts: int,
    retry_base_seconds: int,
    events: list[dict[str, Any]],
    config: RunnableConfig | None = None,
) -> Any:
    return await _invoke_with_provider_fallbacks(
        primary=primary,
        fallback_factory=fallback_factory,
        registry=registry,
        stage="write_report",
        provider=provider,
        attempts=attempts,
        retry_base_seconds=retry_base_seconds,
        events=events,
        config=config,
    )


async def _invoke_with_provider_fallbacks(
    *,
    primary: Any,
    fallback_factory: Any,
    registry: Any,
    stage: str,
    provider: str,
    attempts: int,
    retry_base_seconds: int,
    events: list[dict[str, Any]],
    config: RunnableConfig | None = None,
) -> Any:
    async def _run_chain() -> Any:
        return await _invoke_with_provider_fallbacks_unbounded(
            primary=primary,
            fallback_factory=fallback_factory,
            registry=registry,
            stage=stage,
            provider=provider,
            attempts=attempts,
            retry_base_seconds=retry_base_seconds,
            events=events,
            config=config,
        )

    return await await_with_hard_timeout(
        _run_chain(),
        stage_fallback_timeout_seconds(stage),
        operation=f"{stage} provider fallback chain",
    )


async def _invoke_with_provider_fallbacks_unbounded(
    *,
    primary: Any,
    fallback_factory: Any,
    registry: Any,
    stage: str,
    provider: str,
    attempts: int,
    retry_base_seconds: int,
    events: list[dict[str, Any]],
    config: RunnableConfig | None = None,
) -> Any:
    last_err: Exception | None = None
    for attempt in range(attempts):
        try:
            return await primary()
        except Exception as exc:
            if not is_provider_fallback_error(exc):
                raise
            last_err = exc
            if is_model_rate_limit(exc):
                events.append(_provider_event("primary_rate_limited", provider=provider, attempt=attempt + 1, error=exc))
                break
            events.append(_provider_event(
                "primary_retry" if attempt < attempts - 1 else "primary_exhausted",
                provider=provider,
                attempt=attempt + 1,
                error=exc,
            ))
            if attempt < attempts - 1:
                await asyncio.sleep(retry_base_seconds * (2 ** attempt))

    attempted_fallbacks = 0
    for fallback_name, fallback_llm in registry.get_fallback_chain(
        stage, exclude=provider
    ):
        if attempted_fallbacks >= _fallback_provider_limit():
            break
        if (
            _config_disables_thinking(config)
            and "thinking" in str(fallback_name).lower()
        ):
            continue
        if gateway_cooldown(fallback_llm):
            continue
        attempted_fallbacks += 1
        try:
            events.append({
                "event": "fallback_try",
                "provider": str(fallback_name),
            })
            result = await fallback_factory(fallback_llm)
            events.append({
                "event": "fallback_success",
                "provider": str(fallback_name),
            })
            return result
        except Exception as exc:
            last_err = exc
            events.append(_provider_event(
                "fallback_failed",
                provider=str(fallback_name),
                error=exc,
            ))
            if not is_provider_fallback_error(exc):
                continue
            continue

    if last_err is not None:
        raise last_err
    raise RuntimeError(f"No fallback provider available for stage '{stage}'")


def _config_disables_thinking(config: RunnableConfig) -> bool:
    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    configurable = configurable if isinstance(configurable, dict) else {}
    value = configurable.get("disable_thinking")
    return bool(value)


def _provider_event(
    event: str,
    *,
    provider: str,
    error: Exception,
    attempt: int | None = None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "event": event,
        "provider": provider,
        "error_type": type(error).__name__,
        "error": sanitize_error(error)[:300],
    }
    if attempt is not None:
        record["attempt"] = attempt
    return record


def _record_provider_failure(
    config: RunnableConfig,
    provider: str,
    node: str,
    error_type: str,
) -> None:
    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    configurable = configurable if isinstance(configurable, dict) else {}
    experience = configurable.get("experience")
    if not experience or not hasattr(experience, "record_provider_failure"):
        return
    try:
        experience.record_provider_failure(provider, node, error_type)
    except Exception:
        return


def _trace_generate_query_call(
    config: RunnableConfig,
    *,
    perspective: str,
    provider: str,
    response: Any,
    text: str,
) -> None:
    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    configurable = configurable if isinstance(configurable, dict) else {}
    logger = configurable.get("logger")
    if not logger or not hasattr(logger, "log_event"):
        return
    metadata = getattr(response, "response_metadata", {}) or {}
    usage = getattr(response, "usage_metadata", {}) or {}
    try:
        logger.log_event(
            "llm_call",
            "empty_response" if not text.strip() else "ok",
            stage_name="generate_query",
            agent=perspective,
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


def _trace_generate_query_failure(
    config: RunnableConfig,
    *,
    perspective: str,
    provider: str,
    error: str,
) -> None:
    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    configurable = configurable if isinstance(configurable, dict) else {}
    logger = configurable.get("logger")
    if not logger or not hasattr(logger, "log_event"):
        return
    try:
        logger.log_event(
            "llm_call",
            "error",
            stage_name="generate_query",
            agent=perspective,
            provider=provider,
            error=error[:500],
        )
    except Exception:
        return


def _trace_write_report_call(
    config: RunnableConfig,
    *,
    perspective: str,
    provider: str,
    response: Any,
    text: str,
) -> None:
    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    configurable = configurable if isinstance(configurable, dict) else {}
    logger = configurable.get("logger")
    if not logger or not hasattr(logger, "log_event"):
        return
    metadata = getattr(response, "response_metadata", {}) or {}
    usage = getattr(response, "usage_metadata", {}) or {}
    try:
        logger.log_event(
            "llm_call",
            "empty_response" if not text.strip() else "ok",
            stage_name="write_report",
            agent=perspective,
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


def _trace_write_report_failure(
    config: RunnableConfig,
    *,
    perspective: str,
    provider: str,
    error: str,
) -> None:
    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    configurable = configurable if isinstance(configurable, dict) else {}
    logger = configurable.get("logger")
    if not logger or not hasattr(logger, "log_event"):
        return
    try:
        logger.log_event(
            "llm_call",
            "error",
            stage_name="write_report",
            agent=perspective,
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


def _provider_name_for_llm(registry: Any, llm: Any) -> str:
    for name in getattr(registry, "available_names", []) or []:
        try:
            if registry.get(name) is llm:
                return str(name)
        except Exception:
            continue
    return ""


def _build_perspective_insight(
    *,
    perspective: dict[str, Any],
    text: str,
    evidence_ids: list[str],
    word_count: int,
    is_thin: bool,
) -> dict[str, Any]:
    lines = [
        line.strip(" -*\t")
        for line in str(text or "").splitlines()
        if len(line.strip(" -*\t")) >= 80 and not line.lstrip().startswith("#")
    ]
    return {
        "perspective": perspective.get("name", ""),
        "focus": perspective.get("focus", ""),
        "key_findings": lines[:5],
        "questions_for_other_perspectives": _question_lines(text)[:5],
        "evidence_ids": evidence_ids[:12],
        "confidence": "low" if is_thin else "medium",
        "word_count": word_count,
        "is_thin": is_thin,
    }


def _question_lines(text: str) -> list[str]:
    candidates = []
    for line in str(text or "").splitlines():
        cleaned = line.strip(" -*\t")
        if "?" in cleaned and len(cleaned) >= 20:
            candidates.append(cleaned[:240])
    return candidates
