"""Private chain-of-thought helpers.

The shared workspace blackboard must never store private scratchpads. This
module provides a small boundary around LLM calls: private deliberation can be
logged to run-local files, while only a compact public brief may flow back into
normal agent output.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage

from src.constants import (
    LLM_CALL_HARD_TIMEOUT_SECONDS,
    PRIVATE_COT_HARD_TIMEOUT_SECONDS,
)
from src.llm_rate_limit import pace_model_request
from src.utils import (
    await_with_hard_timeout,
    build_messages,
    extract_json_from_response,
    extract_text_from_response,
)

PRIVATE_COT_KEYS = {
    "_cot",
    "cot",
    "chain_of_thought",
    "private_chain_of_thought",
    "private_cot",
    "private_reasoning",
    "reasoning_chain",
    "scratchpad",
    "thinking",
}
PRIVATE_COT_MARKERS = (
    "<private_cot",
    "</private_cot>",
    "<thesis",
    "</thesis>",
    "<antithesis",
    "</antithesis>",
    "<synthesis",
    "</synthesis>",
    "begin_private_cot",
    "end_private_cot",
    "begin_thesis",
    "end_thesis",
    "begin_antithesis",
    "end_antithesis",
    "private_cot:",
    '"private_cot"',
    "'private_cot'",
)
_PRIVATE_XML_RE = re.compile(
    r"<private_cot\b[^>]*>.*?</private_cot>",
    flags=re.IGNORECASE | re.DOTALL,
)
_THINK_RE = re.compile(
    r"<think(?:ing)?>.*?</think(?:ing)?>",
    flags=re.IGNORECASE | re.DOTALL,
)
_DIALECTICAL_RE = re.compile(
    r"<(?:thesis|antithesis|synthesis)\b[^>]*>.*?</(?:thesis|antithesis|synthesis)>",
    flags=re.IGNORECASE | re.DOTALL,
)


@dataclass
class PrivateCotResult:
    private_cot: str = ""
    shared_decision_brief: dict[str, Any] = field(default_factory=dict)
    raw_text: str = ""
    warnings: list[str] = field(default_factory=list)


def _configured_timeout(
    explicit: Any,
    env_name: str,
    default: float,
) -> float:
    raw = explicit if explicit is not None else os.getenv(env_name, str(default))
    try:
        value = max(0.01, float(raw))
    except (TypeError, ValueError):
        value = float(default)
    if not math.isfinite(value):
        value = float(default)

    # A stale ``.env`` containing very large request deadlines can make one
    # unavailable gateway hold the whole CLI for many minutes.  Keep an upper
    # bound by default; operators that truly need longer calls can opt out
    # explicitly (and still retain the provider's own transport timeout).
    if str(os.getenv("MULTAGENT_ALLOW_LONG_TIMEOUTS", "")).strip().lower() not in {
        "1", "true", "yes", "on",
    }:
        cap_env = (
            "MULTAGENT_MAX_PRIVATE_COT_TIMEOUT_SECONDS"
            if "PRIVATE" in env_name.upper()
            else "MULTAGENT_MAX_LLM_TIMEOUT_SECONDS"
        )
        default_cap = 45.0 if "PRIVATE" in env_name.upper() else 180.0
        try:
            cap = max(0.01, float(os.getenv(cap_env, str(default_cap))))
        except (TypeError, ValueError):
            cap = default_cap
        if not math.isfinite(cap):
            cap = default_cap
        value = min(value, cap)
    return value


async def astream_to_ai_message(
    llm: Any,
    messages: list[Any],
    *,
    hard_timeout_seconds: float | None = None,
    operation: str = "LLM call",
    allow_non_streaming_retry: bool = True,
    cancel_grace_seconds: float = 0.25,
    **kwargs: Any,
) -> AIMessage:
    """Consume a chat stream within a total wall-clock deadline."""
    timeout = hard_timeout_seconds
    if timeout is None:
        timeout = _configured_timeout(None, "LLM_CALL_TIMEOUT_SECONDS", LLM_CALL_HARD_TIMEOUT_SECONDS)

    async def _consume() -> AIMessage:
        # Custom Anthropic-compatible gateways frequently emit an event shape
        # that langchain-anthropic cannot deserialize while streaming
        # (notably a plain ``context_management`` mapping).  Builders mark
        # those clients with ``disable_streaming=True``; honor that marker and
        # use the stable non-streaming endpoint instead.
        force_non_streaming = getattr(llm, "disable_streaming", False) is True
        if str(os.getenv("MULTAGENT_FORCE_NON_STREAMING", "")).strip().lower() in {
            "1", "true", "yes", "on",
        }:
            force_non_streaming = True
        if force_non_streaming or not hasattr(llm, "astream"):
            return await llm.ainvoke(messages, **kwargs)

        chunks = []
        try:
            async for chunk in llm.astream(messages, **kwargs):
                chunks.append(chunk)

            if not chunks:
                return AIMessage(content="")

            merged = chunks[0]
            for chunk in chunks[1:]:
                merged = merged + chunk

            return AIMessage(
                content=merged.content,
                additional_kwargs=getattr(merged, "additional_kwargs", {}) or {},
                response_metadata=getattr(merged, "response_metadata", {}) or {},
                tool_calls=getattr(merged, "tool_calls", []) or [],
                invalid_tool_calls=getattr(merged, "invalid_tool_calls", []) or [],
                usage_metadata=getattr(merged, "usage_metadata", None),
            )
        except asyncio.CancelledError:
            raise
        except Exception as stream_exc:
            # Only downgrade an explicit protocol rejection before receiving
            # chunks. Retrying rate limits, auth failures, or partial output
            # here would spend an extra request outside provider routing.
            if (
                chunks
                or not allow_non_streaming_retry
                or not hasattr(llm, "ainvoke")
                or not _streaming_unsupported(stream_exc)
            ):
                raise
            try:
                return await llm.ainvoke(messages, **kwargs)
            except asyncio.CancelledError:
                raise
            except Exception as invoke_exc:
                raise RuntimeError(
                    "streaming and non-streaming LLM calls failed: "
                    f"{type(stream_exc).__name__}: {stream_exc}; "
                    f"{type(invoke_exc).__name__}: {invoke_exc}"
                ) from invoke_exc

    async def _invoke() -> AIMessage:
        return await await_with_hard_timeout(
            _consume(),
            timeout,
            operation=operation,
            cancel_grace_seconds=cancel_grace_seconds,
        )

    return await pace_model_request(llm, _invoke)


def _streaming_unsupported(error: Exception) -> bool:
    if isinstance(error, NotImplementedError):
        return True
    status = getattr(error, "status_code", None)
    if status not in {400, 415, 422, 501}:
        return False
    message = str(error).lower()
    return bool(re.search(r"\bstream(?:ing)?\b", message)) and any(
        phrase in message for phrase in ("not supported", "unsupported", "not implemented", "disabled")
    )


def contains_private_cot(value: Any) -> bool:
    """Return true if a value appears to contain private CoT material."""
    if isinstance(value, dict):
        return any(_is_private_key(k) or contains_private_cot(v) for k, v in value.items())
    if isinstance(value, (list, tuple, set)):
        return any(contains_private_cot(v) for v in value)
    if isinstance(value, str):
        lowered = value.lower()
        return any(marker in lowered for marker in PRIVATE_COT_MARKERS)
    return False


def scrub_private_cot(value: Any) -> tuple[Any, list[str]]:
    """Remove private CoT keys and marked text from arbitrary JSON-like data."""
    warnings: list[str] = []
    scrubbed = _scrub(value, warnings, path="$")
    return scrubbed, warnings


def assert_no_private_cot(value: Any) -> None:
    """Raise if private CoT material is present."""
    if contains_private_cot(value):
        raise ValueError("private CoT material cannot be written to the shared workspace")


def split_private_cot(raw_text: str) -> PrivateCotResult:
    """Parse a private deliberation response.

    Preferred shape is JSON:
      {"private_cot": "...", "shared_decision_brief": {...}}
    Fallbacks keep the raw response private and produce a small warning brief.
    """
    raw = str(raw_text or "")
    if not raw.strip():
        return PrivateCotResult(warnings=["empty private CoT response"])

    json_text = extract_json_from_response(raw)
    try:
        data = json.loads(json_text)
    except json.JSONDecodeError:
        data = {}
    if isinstance(data, dict) and data:
        private = str(
            data.get("private_cot")
            or data.get("private_reasoning")
            or data.get("chain_of_thought")
            or ""
        )
        brief = data.get("shared_decision_brief")
        if not isinstance(brief, dict):
            brief = {}
        warnings = []
        if not private:
            warnings.append("private_cot field missing")
        return PrivateCotResult(
            private_cot=private or raw,
            shared_decision_brief=brief,
            raw_text=raw,
            warnings=warnings,
        )

    xml_match = _PRIVATE_XML_RE.search(raw)
    if xml_match:
        private = re.sub(
            r"</?private_cot\b[^>]*>",
            "",
            xml_match.group(0),
            flags=re.IGNORECASE,
        ).strip()
        public = _PRIVATE_XML_RE.sub("", raw).strip()
        return PrivateCotResult(
            private_cot=private,
            shared_decision_brief={"summary": public[:1000]} if public else {},
            raw_text=raw,
            warnings=["parsed private_cot XML fallback"],
        )

    return PrivateCotResult(
        private_cot=raw,
        shared_decision_brief={},
        raw_text=raw,
        warnings=["private CoT response was not structured JSON"],
    )


async def ainvoke_with_private_cot(
    llm: Any,
    messages: list[Any],
    *,
    stage: str,
    agent: str,
    config: dict[str, Any] | None = None,
    output_contract: str = "",
    final_invoke: Any | None = None,
    private_llm: Any | None = None,
    private_timeout_seconds: float | None = None,
    final_timeout_seconds: float | None = None,
    **kwargs: Any,
) -> Any:
    """Run a best-effort private deliberation before the normal LLM call.

    The private result is only written through RunLogger.save_private_cot when a
    logger is present. The final response is produced by the original call path.
    """
    raw_cfg = (config or {}).get("configurable", {}) if isinstance(config, dict) else {}
    cfg = raw_cfg if isinstance(raw_cfg, dict) else {}
    logger = cfg.get("logger")
    workspace = cfg.get("workspace") or {}
    private_timeout = _configured_timeout(
        private_timeout_seconds
        if private_timeout_seconds is not None
        else cfg.get("private_cot_timeout_seconds"),
        "PRIVATE_COT_TIMEOUT_SECONDS",
        PRIVATE_COT_HARD_TIMEOUT_SECONDS,
    )
    final_timeout = _configured_timeout(
        final_timeout_seconds
        if final_timeout_seconds is not None
        else cfg.get("llm_call_timeout_seconds"),
        "LLM_CALL_TIMEOUT_SECONDS",
        LLM_CALL_HARD_TIMEOUT_SECONDS,
    )
    enabled = bool(logger) and not cfg.get("disable_private_cot", False)
    if enabled:
        await _record_private_deliberation(
            private_llm or llm,
            messages,
            stage=stage,
            agent=agent,
            logger=logger,
            workspace=workspace if isinstance(workspace, dict) else {},
            output_contract=output_contract,
            timeout_seconds=private_timeout,
        )
    try:
        if final_invoke is not None:
            resp = await await_with_hard_timeout(
                final_invoke(),
                final_timeout,
                operation=f"{stage}/{agent} final LLM call",
            )
        else:
            resp = await astream_to_ai_message(
                llm,
                messages,
                hard_timeout_seconds=final_timeout,
                operation=f"{stage}/{agent} final LLM call",
                **kwargs,
            )
    except Exception as exc:
        log_final_llm_call(
            logger,
            stage=stage,
            agent=agent,
            status="error",
            error=f"{type(exc).__name__}: {exc}",
        )
        raise
    text = extract_text_from_response(getattr(resp, "content", ""))
    log_final_llm_call(
        logger,
        stage=stage,
        agent=agent,
        status="empty_response" if not text.strip() else "ok",
        response=resp,
        content_length=len(text),
    )
    return resp


def _scrub(value: Any, warnings: list[str], *, path: str) -> Any:
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            child_path = f"{path}.{key_str}"
            if _is_private_key(key_str):
                warnings.append(f"removed private CoT field at {child_path}")
                continue
            cleaned[key_str] = _scrub(item, warnings, path=child_path)
        return cleaned
    if isinstance(value, list):
        return [_scrub(item, warnings, path=f"{path}[]") for item in value]
    if isinstance(value, tuple):
        return [_scrub(item, warnings, path=f"{path}[]") for item in value]
    if isinstance(value, str):
        scrubbed = _PRIVATE_XML_RE.sub("", value)
        scrubbed = _THINK_RE.sub("", scrubbed)
        scrubbed = _DIALECTICAL_RE.sub("", scrubbed)
        lowered = scrubbed.lower()
        if scrubbed != value:
            warnings.append(f"removed private CoT text at {path}")
        if any(marker in lowered for marker in PRIVATE_COT_MARKERS):
            warnings.append(f"redacted private CoT marker at {path}")
            return "[PRIVATE_COT_REDACTED]"
        return scrubbed
    return value


def _is_private_key(key: Any) -> bool:
    normalized = str(key or "").strip().lower()
    return normalized in PRIVATE_COT_KEYS or normalized.startswith("_private_cot")


async def _record_private_deliberation(
    llm: Any,
    messages: list[Any],
    *,
    stage: str,
    agent: str,
    logger: Any,
    workspace: dict[str, Any],
    output_contract: str,
    timeout_seconds: float,
) -> None:
    prompt = _private_cot_prompt(messages, stage=stage, agent=agent, output_contract=output_contract)
    record: dict[str, Any] = {
        "stage": stage,
        "agent": agent,
        "workspace_version": 0,
        "input_digest": _digest_messages(messages),
    }
    try:
        record["workspace_version"] = max(0, int(workspace.get("version", 0) or 0))
    except (TypeError, ValueError):
        record["workspace_version"] = 0
    try:
        resp = await astream_to_ai_message(
            llm,
            build_messages(_PRIVATE_SYSTEM, prompt),
            hard_timeout_seconds=timeout_seconds,
            operation=f"{stage}/{agent} private deliberation",
        )
        raw = extract_text_from_response(resp.content)
        parsed = split_private_cot(raw)
        warnings = list(parsed.warnings)
        if not raw.strip():
            warnings.append("private CoT diagnostic returned empty response")
        record.update({
            "private_cot": parsed.private_cot,
            "shared_decision_brief": parsed.shared_decision_brief,
            "raw_response": raw if parsed.private_cot != raw else "",
            "warnings": warnings,
            "response_metadata": _compact_response_metadata(
                getattr(resp, "response_metadata", {}) or {}
            ),
        })
    except Exception as exc:
        record.update({
            "private_cot": "",
            "shared_decision_brief": {},
            "warnings": [f"{type(exc).__name__}: {exc}"],
        })
    try:
        logger.save_private_cot(record)
    except Exception:
        return


def log_final_llm_call(
    logger: Any,
    *,
    stage: str,
    agent: str,
    status: str,
    response: Any | None = None,
    content_length: int = 0,
    error: str = "",
    provider: str | None = None,
) -> None:
    if not logger or not hasattr(logger, "log_event"):
        return
    metadata = getattr(response, "response_metadata", {}) or {}
    usage = getattr(response, "usage_metadata", {}) or {}
    try:
        input_details = usage.get("input_token_details", {}) or {}
        cache_reads = [
            count for key, count in input_details.items()
            if (key == "cache_read" or key.endswith("_cache_read")) and isinstance(count, int)
        ]
        logger.log_event(
            "llm_final_call",
            status,
            stage_name=stage,
            agent=agent,
            content_length=content_length,
            finish_reason=(
                metadata.get("finish_reason")
                or metadata.get("stop_reason")
                or ""
                if isinstance(metadata, dict) else ""
            ),
            response_metadata=_compact_response_metadata(metadata),
            usage_metadata=usage,
            cached_input_tokens=sum(cache_reads) if cache_reads else None,
            **({"provider": provider} if provider else {}),
            error=error[:500],
        )
    except Exception:
        return


def _compact_response_metadata(metadata: Any) -> dict[str, Any]:
    if not isinstance(metadata, dict):
        return {}
    keep = {
        "finish_reason",
        "stop_reason",
        "model",
        "model_name",
        "id",
        "system_fingerprint",
    }
    return {str(k): v for k, v in metadata.items() if k in keep}


_PRIVATE_SYSTEM = (
    "You are a private deliberation helper. Return only JSON. "
    "The private_cot is for private run logs only and must never be copied "
    "into shared workspace outputs."
)


def _private_cot_prompt(
    messages: list[Any],
    *,
    stage: str,
    agent: str,
    output_contract: str,
) -> str:
    return (
        "Privately reason about the upcoming blackboard agent action.\n"
        f"Stage: {stage}\n"
        f"Agent: {agent}\n"
        f"Expected final output contract: {output_contract or '(same as the user prompt)'}\n\n"
        "Return JSON exactly with this shape:\n"
        "{\n"
        '  "private_cot": "private scratchpad reasoning; do not quote in shared output",\n'
        '  "shared_decision_brief": {\n'
        '    "goal": "short public goal",\n'
        '    "intended_blackboard_changes": ["short public change"],\n'
        '    "evidence_ids": ["E001"],\n'
        '    "risks_checked": ["short public risk"],\n'
        '    "output_constraints": ["short public constraint"]\n'
        "  }\n"
        "}\n\n"
        "Original messages for context:\n"
        f"{_messages_text(messages)[:20000]}"
    )


def _messages_text(messages: list[Any]) -> str:
    parts: list[str] = []
    for msg in messages:
        content = getattr(msg, "content", msg)
        parts.append(extract_text_from_response(content))
    return "\n\n".join(parts)


def _digest_messages(messages: list[Any]) -> str:
    text = _messages_text(messages)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]
