import hashlib
import re
import sys
import asyncio
import math
import os
from datetime import datetime, timezone
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

from langchain_core.messages import HumanMessage

from src.llm_rate_limit import gateway_cooldown, is_model_rate_limit, rate_limit_wait_seconds

class EmptyLLMResponseError(RuntimeError):
    """Raised when a provider returns successfully with no usable text."""

    def __init__(self, stage: str, provider: str, message: str = "empty LLM response") -> None:
        self.stage = stage
        self.provider = provider
        super().__init__(f"{message} for stage '{stage}' from provider '{provider}'")


_T = TypeVar("_T")


def _consume_task_result(task: asyncio.Future[Any]) -> None:
    """Retrieve a detached task result so late cancellation cannot warn."""
    try:
        task.result()
    except BaseException:
        return


async def await_with_hard_timeout(
    awaitable: Awaitable[_T],
    timeout_seconds: float,
    *,
    operation: str,
    cancel_grace_seconds: float = 0.25,
) -> _T:
    """Bound total wall-clock time even when a stream keeps sending heartbeats.

    ``asyncio.wait_for`` waits for cancellation cleanup and can therefore run
    past its deadline. This helper cancels the child task, gives cooperative
    transports a short cleanup window, then returns control unconditionally.
    """
    try:
        timeout = max(0.01, float(timeout_seconds))
    except (TypeError, ValueError, OverflowError):
        # A malformed environment/config value must not disable the deadline.
        timeout = 180.0
    if not math.isfinite(timeout):
        timeout = 180.0
    task = asyncio.ensure_future(awaitable)
    try:
        done, _ = await asyncio.wait({task}, timeout=timeout)
    except BaseException:
        task.cancel()
        task.add_done_callback(_consume_task_result)
        raise

    if task in done:
        return task.result()

    task.cancel()
    try:
        cancel_grace = float(cancel_grace_seconds)
    except (TypeError, ValueError, OverflowError):
        cancel_grace = 0.25
    if not math.isfinite(cancel_grace):
        cancel_grace = 0.25
    cleanup_done, _ = await asyncio.wait(
        {task},
        timeout=max(0.0, cancel_grace),
    )
    if task in cleanup_done:
        _consume_task_result(task)
    else:
        task.add_done_callback(_consume_task_result)
    raise TimeoutError(f"{operation} exceeded {timeout:g}s hard timeout")


def clean_text(text: str | None, limit: int = 320) -> str:
    return " ".join(str(text or "").split())[:limit]


_SEARCH_QUERY_SELF_NARRATION_RE = re.compile(
    r"^(?:"
    r"thinking|exploring|focusing|surveying|targeting|considering|"
    r"let me|here(?:['’]s| are| is)|as (?:a|an)|"
    r"i(?:['’]m| am|['’]ve| have| will)|my (?:focus|goal)|the goal"
    r")\b",
    re.IGNORECASE,
)
_SEARCH_QUERY_META_RE = re.compile(
    r"\b(?:initial request|defined role|search query specialist|"
    r"craft(?:ing)?\s+(?:three|3)\s+(?:precise\s+)?(?:web\s+)?search queries|"
    r"planned approach for (?:the )?queries|task at hand|"
    r"working through the request|taking on the role)\b",
    re.IGNORECASE,
)
_SEARCH_QUERY_PROGRESS_PREFIX_RE = re.compile(
    r"^(?:defining|analyzing|refining|reviewing|initiating|prioritizing|"
    r"structuring|developing|finalizing|outlining|formulating|confirming|"
    r"expanding|generating|constructing)\b",
    re.IGNORECASE,
)
_SEARCH_QUERY_GENERIC_HEADING_RE = re.compile(
    r"^(?:defining|analyzing|refining|reviewing|evaluating|initiating|generating|constructing|"
    r"prioritizing|exploring|structuring|developing|finalizing|outlining|"
    r"formulating|confirming|expanding)\s+(?:the\s+)?(?:"
    r"parameters?|protocol(?: vulnerabilities)?|scope|objective|context|"
    r"(?:specific\s+)?benchmarks?|evaluation landscape|statistical angle|"
    r"query(?: focus| generation| parameters?| formulations?)?|queries(?: now)?|"
    r"search(?: strategies| queries| terms| iterations)?|review(?: scope)?|"
    r"report(?: scope| expansion)?|boundaries|final lines|task|"
    r"specificity(?: refinement)?|methodology|requirements?|framework"
    r")$",
    re.IGNORECASE,
)
_MARKDOWN_ONLY_EMPHASIS_RE = re.compile(
    r"^(?:\*{1,3}[^*\n]+\*{1,3}|_{1,3}[^_\n]+_{1,3})$"
)


def sanitize_search_query(value: Any, *, max_chars: int = 320) -> str:
    """Return one executable search query, or ``""`` for model meta-output.

    Thinking providers sometimes emit progress headings such as
    ``**Defining the Scope**`` instead of queries. Those strings are valid text
    to a search API and therefore need a hard admission gate before dispatch.
    """
    raw = str(value or "").strip()
    if not raw or "\n" in raw or "\r" in raw:
        return ""
    if raw.startswith("#"):
        return ""
    if _MARKDOWN_ONLY_EMPHASIS_RE.fullmatch(raw):
        raw = raw.strip("*_").strip()
    query = raw.strip("`\"'")
    query = re.sub(r"^\s*(?:[-*+]\s+|\d{1,2}[.)]\s*)", "", query)
    query = " ".join(query.split()).strip()
    if len(query) < 10 or len(query) > max(10, int(max_chars)):
        return ""
    if _SEARCH_QUERY_SELF_NARRATION_RE.match(query):
        return ""
    if _SEARCH_QUERY_META_RE.search(query):
        return ""
    if _SEARCH_QUERY_GENERIC_HEADING_RE.fullmatch(query):
        return ""
    if (
        _SEARCH_QUERY_PROGRESS_PREFIX_RE.match(query)
        and len(re.findall(r"[A-Za-z0-9\u4e00-\u9fff]+", query)) <= 6
    ):
        return ""
    if not re.search(r"[A-Za-z0-9\u4e00-\u9fff]", query):
        return ""
    return query


_PROCESS_HEADING_RE = re.compile(
    r"^(?:defining|analyzing|refining|reviewing|evaluating|expanding|"
    r"developing|structuring|outlining|integrating|finalizing|formulating|"
    r"confirming|prioritizing|amplifying|bridging|formalizing|synthesizing)\b",
    re.IGNORECASE,
)
_PROCESS_NARRATION_RE = re.compile(
    r"(?:\b(?:i(?:['’]m| am) (?:now|currently)|i(?:['’]ve| have) been|"
    r"i(?:['’]m| am) (?:focusing|working|planning|aiming|ensuring|checking|"
    r"verifying|integrating|drafting|outlining|structuring|reviewing|"
    r"analyzing|assessing)|i will (?:now|begin)|my focus is)\b|"
    r"(?:我(?:现在|正在|会|将)(?:重点|开始|继续|把|进行|整理|分析|撰写|生成|完善)))",
    re.IGNORECASE,
)
_BOLD_HEADING_RE = re.compile(r"^\*\*(.+?)\*\*$", re.DOTALL)


def _is_process_heading(block: str) -> bool:
    stripped = str(block or "").strip()
    match = _BOLD_HEADING_RE.fullmatch(stripped)
    return bool(match and _PROCESS_HEADING_RE.match(match.group(1).strip()))


def _is_process_narration(block: str) -> bool:
    stripped = " ".join(str(block or "").split())
    if not stripped:
        return False
    return bool(_PROCESS_NARRATION_RE.search(stripped))


def sanitize_reader_facing_text(value: Any) -> tuple[str, dict[str, int]]:
    """Remove visible model progress narration from long-form public output.

    This is not a semantic rewrite. It only drops clearly marked progress
    headings/paragraphs that thinking providers occasionally flatten into the
    same text channel as the requested report.
    """
    original = str(value or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not original:
        return "", {"removed_blocks": 0, "removed_chars": 0}

    text = original
    process_matches = list(_PROCESS_NARRATION_RE.finditer(text))
    removed_prefix_blocks = 0
    if process_matches:
        last_process_end = process_matches[-1].end()
        heading_positions = [
            match.start()
            for match in re.finditer(r"(?m)^# (?!#)", text)
        ]
        heading_positions.extend(
            match.start()
            for match in re.finditer(r"(?<=[。！？.!?])# (?!#)", text)
        )
        next_heading = min(
            (position for position in heading_positions if position >= last_process_end),
            default=-1,
        )
        if next_heading > 0:
            prefix = text[:next_heading]
            removed_prefix_blocks = max(
                1,
                len(_PROCESS_NARRATION_RE.findall(prefix)),
            )
            text = text[next_heading:]

    blocks = re.split(r"\n\s*\n+", text)
    kept: list[str] = []
    removed_blocks = removed_prefix_blocks
    skipping_process_section = False
    for raw_block in blocks:
        block = raw_block.strip()
        if not block or block in {r"\n", r"\n\n"}:
            continue
        if _is_process_heading(block):
            removed_blocks += 1
            skipping_process_section = True
            continue
        if _is_process_narration(block):
            removed_blocks += 1
            continue
        if skipping_process_section:
            skipping_process_section = False
        kept.append(block)

    cleaned = "\n\n".join(kept).strip()
    return cleaned, {
        "removed_blocks": removed_blocks,
        "removed_chars": max(0, len(original) - len(cleaned)),
    }


_INTERNAL_EVIDENCE_AUDIT_HEADING_RE = re.compile(
    r"^(?:evidence accountability|证据责任清单|section_allocation|"
    r"cross-section evidence allocation|跨章节证据分配计划)\b",
    re.IGNORECASE,
)


def strip_internal_evidence_audit_sections(value: Any) -> tuple[str, dict[str, int]]:
    """Remove internal citation-allocation appendices from public drafts."""
    original = str(value or "").strip()
    if not original:
        return "", {"removed_sections": 0, "removed_chars": 0}

    lines = original.splitlines()
    kept: list[str] = []
    skipped_level = 0
    removed_sections = 0
    for line in lines:
        heading = re.match(r"^(#{1,6})\s+(.+?)\s*$", line.strip())
        if heading:
            level = len(heading.group(1))
            title = heading.group(2).strip(" *_`：:")
            if _INTERNAL_EVIDENCE_AUDIT_HEADING_RE.match(title):
                skipped_level = level
                removed_sections += 1
                continue
            if skipped_level and level <= skipped_level:
                skipped_level = 0
        if not skipped_level:
            kept.append(line)

    cleaned = "\n".join(kept).strip()
    return cleaned, {
        "removed_sections": removed_sections,
        "removed_chars": max(0, len(original) - len(cleaned)),
    }


def count_words(text: str) -> int:
    """CJK-aware word count: each CJK character = 1 word, plus English words."""
    cjk = sum(
        1 for c in text
        if '\u4e00' <= c <= '\u9fff'
        or '\u3040' <= c <= '\u30ff'
        or '\uac00' <= c <= '\ud7af'
    )
    ascii_words = len(re.findall(r'[a-zA-Z0-9]+', text))
    return cjk + ascii_words


def extract_text_from_response(content: Any) -> str:
    """Extract text from an LLM response, handling thinking model output.

    Thinking models return content as a list of blocks:
      [{"type": "thinking", "thinking": "..."}, {"type": "text", "text": "..."}]
    Regular models return a plain string.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        block_type = content.get("type")
        if block_type in {"thinking", "reasoning"}:
            return ""
        for key in ("text", "output_text", "content"):
            value = content.get(key)
            text = extract_text_from_response(value)
            if text:
                return text
        return ""
    if isinstance(content, (list, tuple)):
        parts: list[str] = []
        for block in content:
            if hasattr(block, "type") and block.type in {"text", "output_text"}:
                value = getattr(block, "text", "")
                if value is not None:
                    parts.append(str(value))
            elif hasattr(block, "text") and not hasattr(block, "thinking"):
                value = getattr(block, "text", "")
                if value is not None:
                    parts.append(str(value))
            else:
                text = extract_text_from_response(block)
                if text:
                    parts.append(text)
        return "\n".join(part for part in parts if part)
    if hasattr(content, "type") and content.type in {"thinking", "reasoning"}:
        return ""
    if hasattr(content, "type") and content.type in {"text", "output_text"}:
        value = getattr(content, "text", "")
        return str(value or "")
    if hasattr(content, "text") and not hasattr(content, "thinking"):
        value = getattr(content, "text", "")
        return str(value or "")
    return str(content)


def stable_hash(value: str) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()[:16]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def json_safe(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, set):
        return [json_safe(v) for v in sorted(value, key=lambda item: str(item))]
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return str(value)


def normalize_openai_base_url(base_url: str) -> str:
    normalized = (base_url or "").strip().rstrip("/")
    if not normalized:
        raise ValueError(
            "OpenAI base_url is empty. Set the corresponding *_BASE_URL env var "
            "in .env (e.g. OPENAI_BASE_URL=https://your-proxy/v1)."
        )
    if normalized.endswith("/v1"):
        return normalized
    return f"{normalized}/v1"


def is_provider_fallback_error(exc: Exception) -> bool:
    """Return true when a provider failure should try another configured LLM.

    Some OpenAI-compatible distributors report unavailable models/channels as
    HTTP 503 InternalServerError. Retrying the same model does not help, but a
    stage-level fallback often can continue the run.
    """
    if is_model_rate_limit(exc):
        return True
    try:
        import httpx
        if isinstance(exc, httpx.RequestError):
            return True
    except Exception:
        pass
    text = f"{type(exc).__name__}: {exc}".lower()
    status_code = getattr(exc, "status_code", None)
    if status_code in (408, 409, 429, 500, 502, 503, 504, 529):
        return True
    if isinstance(exc, EmptyLLMResponseError):
        return True
    return any(
        marker in text
        for marker in (
            "apiconnectionerror",
            "connectionerror",
            "connectionreseterror",
            "brokenpipeerror",
            "eoferror",
            "api connection",
            "connecterror",
            "connect error",
            "connection error",
            "transporterror",
            "internalservererror",
            "network is unreachable",
            "ratelimiterror",
            "timeout",
            "timed out",
            "start_tls",
            "proxy",
            "tls",
            "sslerror",
            "temporarily unavailable",
            "service unavailable",
            "upstream",
            "model_not_found",
            "model not found",
            "no available channel",
            "no such model",
            "empty llm response",
            "rate limit",
            "502",
            "503",
            "504",
            "529",
            # Anthropic-compatible gateways occasionally deserialize a raw
            # context_management object where the SDK expects a typed event.
            # This is an endpoint/protocol incompatibility, not an application
            # bug, so another provider should be tried.
            "model_dump",
            "context_management",
            "remoteprotocolerror",
            "remote protocol error",
            "incomplete chunked read",
            "peer closed connection",
            "server disconnected",
            "incomplete read",
            "readerror",
            "bad gateway",
            "gateway timeout",
            "no usable candidates",
        )
    )


async def ainvoke_with_stage_fallbacks(
    *,
    primary: Callable[[], Awaitable[Any]],
    fallback_factory: Callable[[Any], Awaitable[Any]],
    registry: Any,
    stage: str,
    provider: str,
    attempts: int = 2,
    retry_base_seconds: int = 4,
    log_prefix: str | None = None,
    total_timeout_seconds: float | None = None,
    config: Any | None = None,
    retry_after_rate_limit: bool = False,
) -> Any:
    """Retry a primary provider, then try capability-ranked stage fallbacks.

    The complete fallback chain has a wall-clock budget.  Without one, a
    gateway outage is multiplied by the number of aliases and retries, making
    a deterministic fallback appear to hang for tens of minutes.
    """
    try:
        attempts = max(1, int(attempts))
    except (TypeError, ValueError):
        attempts = 2

    async def _run_chain() -> Any:
        return await _run_stage_fallback_chain(
            primary=primary,
            fallback_factory=fallback_factory,
            registry=registry,
            stage=stage,
            provider=provider,
            attempts=attempts,
            retry_base_seconds=retry_base_seconds,
            log_prefix=log_prefix,
            disable_thinking=_thinking_disabled_for_config(config),
            prefer_rate_limit_error=retry_after_rate_limit,
        )

    timeout = stage_fallback_timeout_seconds(stage, total_timeout_seconds)
    clock = asyncio.get_running_loop()
    deadline = clock.time() + timeout
    operation = f"{stage} provider fallback chain"
    try:
        return await await_with_hard_timeout(_run_chain(), timeout, operation=operation)
    except Exception as error:
        if not retry_after_rate_limit or not is_model_rate_limit(error):
            raise
        delay = rate_limit_wait_seconds(error)
        if delay >= deadline - clock.time():
            raise
        configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
        logger = configurable.get("logger") if isinstance(configurable, dict) else None
        if logger and hasattr(logger, "log_event"):
            try:
                logger.log_event("gateway_cooldown", "waiting", stage_name=stage, retry_after=delay)
            except Exception:
                pass
        retry_at = clock.time() + delay
        while (wait := retry_at - clock.time()) > 0:
            await asyncio.sleep(wait)
        remaining = deadline - clock.time()
        if remaining <= 0:
            raise
        try:
            return await await_with_hard_timeout(_run_chain(), remaining, operation=operation)
        except TimeoutError as timeout_error:
            raise error from timeout_error


async def _run_stage_fallback_chain(
    *,
    primary: Callable[[], Awaitable[Any]],
    fallback_factory: Callable[[Any], Awaitable[Any]],
    registry: Any,
    stage: str,
    provider: str,
    attempts: int,
    retry_base_seconds: int,
    log_prefix: str | None,
    disable_thinking: bool = False,
    prefer_rate_limit_error: bool = False,
) -> Any:
    last_err: Exception | None = None
    rate_limit_error: Exception | None = None
    for attempt in range(attempts):
        try:
            return await primary()
        except Exception as exc:
            if not is_provider_fallback_error(exc):
                raise
            last_err = exc
            if is_model_rate_limit(exc):
                rate_limit_error = exc
                break
            if attempt < attempts - 1:
                wait = retry_base_seconds * (2 ** attempt)
                if log_prefix and _fallback_stderr_enabled():
                    print(
                        f"[WARN] {log_prefix}: provider error, retrying in {wait}s...",
                        file=sys.stderr,
                        flush=True,
                    )
                await asyncio.sleep(wait)

    if log_prefix and _fallback_stderr_enabled():
        print(
            f"[WARN] {log_prefix}: primary {provider} failed, trying fallbacks",
            file=sys.stderr,
            flush=True,
        )
    fallback_limit = _fallback_provider_limit()
    attempted_fallbacks = 0
    for fallback_name, fallback_llm in registry.get_fallback_chain(
        stage, exclude=provider
    ):
        if disable_thinking and _is_thinking_provider(fallback_name, registry):
            continue
        if cooldown := gateway_cooldown(fallback_llm):
            rate_limit_error = rate_limit_error or cooldown
            continue
        if attempted_fallbacks >= fallback_limit:
            break
        attempted_fallbacks += 1
        try:
            if log_prefix and _fallback_stderr_enabled():
                print(
                    f"[INFO] {log_prefix}: trying {fallback_name}",
                    file=sys.stderr,
                    flush=True,
                )
            return await fallback_factory(fallback_llm)
        except Exception as exc:
            last_err = exc
            if is_model_rate_limit(exc):
                rate_limit_error = rate_limit_error or exc

    if prefer_rate_limit_error and rate_limit_error is not None:
        raise rate_limit_error
    if last_err is not None:
        raise last_err
    raise RuntimeError(f"No fallback provider available for stage '{stage}'")


def _thinking_disabled_for_config(config: Any | None) -> bool:
    if isinstance(config, dict):
        configurable = config.get("configurable", {})
        if isinstance(configurable, dict) and "disable_thinking" in configurable:
            return bool(configurable.get("disable_thinking"))
    raw = os.getenv("MULTAGENT_DISABLE_THINKING")
    return bool(raw and raw.strip().lower() in {"1", "true", "yes", "on"})


def _is_thinking_provider(name: Any, registry: Any) -> bool:
    checker = getattr(registry, "is_thinking_provider", None)
    if callable(checker):
        try:
            return bool(checker(str(name)))
        except Exception:
            pass
    return "thinking" in str(name or "").lower()


def stage_fallback_timeout_seconds(stage: str, explicit: float | None = None) -> float:
    defaults = {
        "controller": 45.0,
        "plan_research": 90.0,
        "configuration_patch": 90.0,
        "meta_planner": 60.0,
        "generate_query": 60.0,
        "generate_queries": 180.0,
        "search": 180.0,
        "url_verify": 180.0,
        "verify_sources": 180.0,
        "write_report": 240.0,
        "write_reports": 300.0,
        "deep_analysis": 180.0,
        "draft": 240.0,
        "verify_draft": 240.0,
        "self_refine": 180.0,
        "verify": 150.0,
        "review": 180.0,
        "finalize": 240.0,
        "markdown": 150.0,
        "report_augment": 180.0,
    }
    default = defaults.get(str(stage or "").lower(), 180.0)
    env_stage = re.sub(r"[^A-Z0-9]+", "_", str(stage or "").upper()).strip("_")
    raw = explicit
    if raw is None and env_stage:
        raw = os.getenv(f"{env_stage}_STAGE_TIMEOUT_SECONDS")
    if raw is None:
        raw = os.getenv("LLM_STAGE_TIMEOUT_SECONDS", str(default))
    try:
        value = max(0.05, float(raw))
    except (TypeError, ValueError):
        value = default

    # ``.env`` files often retain an old 600/900-second request timeout.  That
    # value is reasonable for an interactive single request but disastrous for
    # a fallback chain multiplied across several providers.  Keep stage
    # deadlines bounded unless an operator explicitly opts into long calls.
    if os.getenv("MULTAGENT_ALLOW_LONG_TIMEOUTS", "").strip().lower() not in {
        "1", "true", "yes", "on",
    }:
        try:
            cap = max(
                0.05,
                float(os.getenv("MULTAGENT_MAX_STAGE_TIMEOUT_SECONDS", "300")),
            )
        except (TypeError, ValueError):
            cap = 300.0
        if not math.isfinite(cap):
            cap = 300.0
        value = min(value, cap)
    if not math.isfinite(value):
        value = default
    return value


def _fallback_provider_limit() -> int:
    raw = os.getenv("MULTAGENT_MAX_PROVIDER_FALLBACKS", "4")
    try:
        return max(0, min(int(raw), 20))
    except (TypeError, ValueError):
        return 4


def fallback_stderr_enabled() -> bool:
    return str(os.getenv("MULTAGENT_FALLBACK_STDERR", "")).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _fallback_stderr_enabled() -> bool:
    return fallback_stderr_enabled()


def _has_cjk(text: str) -> bool:
    return any('\u4e00' <= c <= '\u9fff' for c in text)


def query_tokens(text: str) -> list[str]:
    """Extract meaningful tokens from a query for relevance scoring.

    Uses jieba word segmentation for Chinese text, standard regex for English.
    Mixed text (Chinese + English) is handled by segmenting the whole string
    so cross-language terms stay intact.
    Single-char tokens are excluded — too common to be meaningful signals.
    """
    if not text:
        return []

    if _has_cjk(text):
        try:
            import jieba
            # cut_for_search mode adds bigrams on top of normal segmentation,
            # which improves recall for compound terms.
            words = list(jieba.cut_for_search(text.lower()))
            return list(dict.fromkeys(w for w in words if len(w) >= 2 and w.strip()))
        except ImportError:
            # jieba not available: fall back to bigram splitting
            raw = re.findall(r"[\w]+", text.lower(), flags=re.UNICODE)
            tokens: list[str] = []
            for tok in raw:
                if len(tok) >= 2:
                    tokens.append(tok)
                    if not tok.isascii():
                        for i in range(len(tok) - 1):
                            tokens.append(tok[i:i+2])
            return list(dict.fromkeys(tokens))

    # Pure ASCII / Latin text
    return list(dict.fromkeys(
        t for t in re.findall(r"[\w]+", text.lower())
        if len(t) >= 2
    ))


# ---------------------------------------------------------------------------
# Reciprocal Rank Fusion (RRF)
# ---------------------------------------------------------------------------
# Standard RRF damping constant. Higher K reduces the influence of high-ranked
# items, making fusion more uniform. 60 is the standard from Cormack et al.
RRF_K = 60


def _string_set(value: Any) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, str):
        return {value}
    try:
        return {str(item) for item in value}
    except TypeError:
        return {str(value)}


def rrf_fusion(
    ranked_lists: list[list[dict[str, Any]]],
    key: str = "url",
) -> list[dict[str, Any]]:
    """Merge multiple ranked lists using Reciprocal Rank Fusion.

    Each item is identified by *key* (default "url"). The fused score
    for an item is sum(1 / (k + rank)) across all lists where it appears.
    Returns items sorted by descending fused score.
    """
    scores: dict[str, float] = {}
    items: dict[str, dict[str, Any]] = {}
    if not isinstance(ranked_lists, (list, tuple)):
        return []
    for ranked in ranked_lists:
        if not isinstance(ranked, (list, tuple)):
            continue
        for rank, item in enumerate(ranked, start=1):
            if not isinstance(item, dict):
                continue
            uid = item.get(key, "")
            if uid is None or not str(uid).strip():
                continue
            uid = str(uid)
            scores[uid] = scores.get(uid, 0.0) + 1.0 / (RRF_K + rank)
            if uid not in items:
                items[uid] = dict(item)
            else:
                existing = items[uid]
                item_snippet = str(item.get("snippet", "") or "")
                existing_snippet = str(existing.get("snippet", "") or "")
                if len(item_snippet) > len(existing_snippet):
                    existing["snippet"] = item_snippet
                item_title = str(item.get("title", "") or "")
                existing_title = str(existing.get("title", "") or "")
                if len(item_title) > len(existing_title):
                    existing["title"] = item_title
                provs = _string_set(existing.get("providers"))
                provs.update(_string_set(item.get("providers")))
                existing["providers"] = provs
    result = []
    for uid, score in sorted(scores.items(), key=lambda x: x[1], reverse=True):
        entry = items[uid]
        if "providers" in entry:
            entry["providers"] = sorted(_string_set(entry.get("providers")))
        entry["rrf_score"] = round(score, 6)
        result.append(entry)
    return result


# ---------------------------------------------------------------------------
# Evidence Table formatting
# ---------------------------------------------------------------------------
_EVIDENCE_ITEM_RE = re.compile(
    r'EVIDENCE_ITEM:\s*claim="([^"]+)"\s*\|\s*source="([^"]+)"\s*\|\s*url="([^"]+)"\s*\|\s*metric="([^"]+)"\s*\|\s*confidence=(\w+)',
)


def parse_evidence_items(text: Any) -> list[dict[str, Any]]:
    """Extract EVIDENCE_ITEM lines from report text into structured dicts."""
    text = extract_text_from_response(text)
    items: list[dict[str, Any]] = []
    for m in _EVIDENCE_ITEM_RE.finditer(text):
        url = m.group(3).strip()
        items.append({
            "claim": m.group(1).strip(),
            "title": m.group(2).strip(),
            "url": url if url != "none" else "",
            "snippet": m.group(4).strip(),
            "confidence": m.group(5).strip().upper(),
        })
    return items


_EVIDENCE_ID_RE = re.compile(r"\[E(\d{3})\]")


def extract_evidence_ids(text: Any) -> list[str]:
    """Extract all [E###] references from text, preserving order."""
    text = extract_text_from_response(text)
    return list(dict.fromkeys(f"E{m.group(1)}" for m in _EVIDENCE_ID_RE.finditer(text)))


def _format_evidence_item_full(item: dict[str, Any]) -> str:
    """Format a single evidence item with all fields (for citation-critical nodes).

    extracted_text is only included when title_match=True (page content matches
    the claimed title). When title_match=False, extracted_text is typically from
    a wrong page (redirects, paywalls) and would mislead downstream LLMs.
    """
    item = item if isinstance(item, dict) else {}
    eid = str(item.get("eid", "?"))
    title = str(item.get("title", "") or "")
    url = str(item.get("url", "") or "")
    snippet = str(item.get("snippet", "") or "")[:200]
    claim = str(item.get("claim", "") or "")
    confidence = str(item.get("confidence", "") or "")
    origin = str(item.get("query_origin", "") or "")
    line = f"[{eid}] {title}"
    if claim:
        line += f"\n    Claim: {claim}"
    if url:
        line += f"\n    URL: {url}"
    if snippet:
        line += f"\n    Detail: {snippet}"
    if confidence:
        line += f"  [{confidence}]"
    verified = item.get("url_verified")
    if verified is not None:
        tag = "REACHABLE" if verified else "UNREACHABLE"
        line += f"  [{tag}]"
        if item.get("title_match"):
            line += " [TITLE_MATCH]"
    source_tier = item.get("source_tier")
    if source_tier:
        line += f"  [{source_tier.upper()}]"
    if item.get("citable") is False and verified is not None:
        line += "  [UNCITABLE]"
    if origin:
        line += f"\n    Source: {origin}"
    # Only include extracted_text when title actually matches page content
    if item.get("title_match"):
        extracted = str(item.get("extracted_text", "") or "")
        if extracted:
            line += f"\n    Content: {extracted[:150]}"
    return line


def _format_evidence_item_compact(item: dict[str, Any]) -> str:
    """Format a single evidence item compactly (eid + title + snippet prefix)."""
    item = item if isinstance(item, dict) else {}
    eid = str(item.get("eid", "?"))
    title = str(item.get("title", "") or "")
    snippet = str(item.get("snippet") or item.get("claim") or "")[:80]
    line = f"[{eid}] {title}"
    if snippet:
        line += f" — {snippet}"
    return line


def evidence_is_admissible(item: dict[str, Any]) -> bool:
    """Return whether a verified evidence item may support final claims.

    Older/offline callers may provide evidence without verification metadata, so
    missing fields remain admissible. Explicit verification failures and source
    tiers that the verifier marks as non-citable are never admissible.
    """
    if not isinstance(item, dict):
        return False
    query_origin = str(item.get("query_origin") or "").strip()
    if (
        query_origin
        and query_origin != "fallback"
        and not sanitize_search_query(query_origin)
    ):
        return False
    if item.get("citable") is False:
        return False
    if str(item.get("source_tier") or "").lower() in {"blog", "noise"}:
        return False
    if "url_verified" in item and item.get("url_verified") is not True:
        return False
    if "title_match" in item and item.get("title_match") is not True:
        return False
    return True


def format_evidence_table(evidence: list[dict[str, Any]], max_items: int = 300) -> str:
    """Format evidence items into a numbered reference table for prompts.

    Args:
        evidence: List of evidence items
        max_items: Maximum items to format (default 300, prevents hang on huge tables)
    """
    if not isinstance(evidence, (list, tuple)):
        return "(no evidence available)"
    evidence = [item for item in evidence if isinstance(item, dict)]
    if not evidence:
        return "(no evidence available)"
    if len(evidence) > max_items:
        import sys
        print(f"[WARN] format_evidence_table: truncating {len(evidence)} items to {max_items}", file=sys.stderr)
        evidence = evidence[:max_items]
    return "\n\n".join(_format_evidence_item_full(item) for item in evidence)


def format_evidence_compact(evidence: list[dict[str, Any]]) -> str:
    """Format evidence items compactly — eid + title + short snippet only.

    ~3-4x smaller than full format. Use for nodes that need awareness
    of available evidence but not detailed claim/URL/content fields.
    """
    if not isinstance(evidence, (list, tuple)):
        return "(no evidence available)"
    evidence = [item for item in evidence if isinstance(item, dict)]
    if not evidence:
        return "(no evidence available)"
    return "\n".join(_format_evidence_item_compact(item) for item in evidence)


def format_evidence_split(
    evidence: list[dict[str, Any]],
    cited_eids: set[str],
) -> str:
    """Two-tier evidence formatting: full detail for cited, compact for uncited.

    This saves ~60% tokens compared to full-detail for all items, while still
    letting review nodes verify cited evidence in depth and spot uncited items
    that should have been referenced.
    """
    if not isinstance(evidence, (list, tuple)):
        return "(no evidence available)"
    evidence = [item for item in evidence if isinstance(item, dict)]
    if not evidence:
        return "(no evidence available)"
    cited_lines: list[str] = []
    uncited_lines: list[str] = []
    for item in evidence:
        eid = item.get("eid", "")
        if eid in cited_eids:
            cited_lines.append(_format_evidence_item_full(item))
        else:
            uncited_lines.append(_format_evidence_item_compact(item))
    parts: list[str] = []
    if cited_lines:
        parts.append("### Cited Evidence (full detail)\n" + "\n\n".join(cited_lines))
    if uncited_lines:
        parts.append("### Uncited Evidence (available for coverage)\n" + "\n".join(uncited_lines))
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# JSON extraction from LLM responses (shared by finalizer + meta_planner)
# ---------------------------------------------------------------------------
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?\s*```", re.DOTALL)
_THINK_TAG_RE = re.compile(r"<think(?:ing)?>\s*.*?\s*</think(?:ing)?>", re.DOTALL)


def extract_json_from_response(text: Any) -> str:
    """Extract JSON from LLM response, stripping code fences and <think> tags."""
    # Compatibility gateways occasionally hand this helper a content block,
    # list, or ``None``.  Normalize before applying regexes so a malformed
    # response cannot raise a secondary ``TypeError`` while handling the
    # original provider failure.
    text = extract_text_from_response(text)
    m = _JSON_FENCE_RE.search(text)
    if m:
        return m.group(1).strip()
    # Handle truncated code fence (opening ``` without closing)
    open_fence = re.search(r"```(?:json)?\s*\n?", text)
    if open_fence:
        text = text[open_fence.end():]
    text = _THINK_TAG_RE.sub("", text).strip()
    return text


# ---------------------------------------------------------------------------
# Report text helpers (shared by analyst, planner, reviewer)
# ---------------------------------------------------------------------------


def build_all_reports_text(state: dict[str, Any]) -> str:
    """Build combined report text from the reports list."""
    parts = []
    reports = state.get("reports", []) if isinstance(state, dict) else []
    if not isinstance(reports, (list, tuple)):
        return ""
    for r in reports:
        if not isinstance(r, dict):
            continue
        name = str(r.get("perspective", "Report") or "Report")
        text = str(r.get("text", "") or "")
        parts.append(f"## {name} Report\n{text}")
    return "\n\n".join(parts)


def extract_agent_text(messages: list, min_length: int = 200) -> str:
    """Extract the final substantial text from a ReAct agent's message history.

    Walks backwards through messages to find the last AI message
    longer than min_length characters.
    """
    for msg in reversed(messages):
        content = getattr(msg, "content", "")
        if isinstance(content, list):
            parts = [
                b.get("text", "") if isinstance(b, dict) else str(b)
                for b in content
                if isinstance(b, dict) and b.get("type") == "text"
            ]
            content = "\n".join(parts)
        if isinstance(content, str) and len(content) > min_length:
            return content
    # Fallback: return last message's content regardless of length
    if messages:
        return extract_text_from_response(getattr(messages[-1], "content", ""))
    return ""


def build_messages(system: str, user: str) -> list:
    """Build message list with system prompt merged into a single HumanMessage.

    Why not use SystemMessage? Some third-party Claude proxy endpoints reject
    the `system` parameter when passed as a separate message. Embedding it
    in a <system> XML tag within the user message works universally.
    """
    return [HumanMessage(content=f"<system>\n{system}\n</system>\n\n{user}")]
