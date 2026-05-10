"""Private chain-of-thought helpers.

The shared workspace blackboard must never store private scratchpads. This
module provides a small boundary around LLM calls: private deliberation can be
logged to run-local files, while only a compact public brief may flow back into
normal agent output.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any

from src.utils import build_messages, extract_json_from_response, extract_text_from_response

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
    **kwargs: Any,
) -> Any:
    """Run a best-effort private deliberation before the normal LLM call.

    The private result is only written through RunLogger.save_private_cot when a
    logger is present. The final response is produced by the original call path.
    """
    cfg = (config or {}).get("configurable", {}) if isinstance(config, dict) else {}
    logger = cfg.get("logger")
    workspace = cfg.get("workspace") or {}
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
        )
    if final_invoke is not None:
        return await final_invoke()
    return await llm.ainvoke(messages, **kwargs)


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
) -> None:
    prompt = _private_cot_prompt(messages, stage=stage, agent=agent, output_contract=output_contract)
    record: dict[str, Any] = {
        "stage": stage,
        "agent": agent,
        "workspace_version": int(workspace.get("version", 0) or 0),
        "input_digest": _digest_messages(messages),
    }
    try:
        resp = await llm.ainvoke(build_messages(_PRIVATE_SYSTEM, prompt))
        raw = extract_text_from_response(resp.content)
        parsed = split_private_cot(raw)
        record.update({
            "private_cot": parsed.private_cot,
            "shared_decision_brief": parsed.shared_decision_brief,
            "raw_response": raw if parsed.private_cot != raw else "",
            "warnings": parsed.warnings,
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
