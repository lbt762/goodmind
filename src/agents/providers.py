"""Provider system — loads providers.json, builds LLM instances, tag-based matching."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI

from src.llm_rate_limit import is_shared_gateway
from src.utils import normalize_openai_base_url

load_dotenv()

# Long-lived httpx.AsyncClient shared by all ChatOpenAI instances.
# Prevents the OpenAI SDK from creating/closing its own client on GC,
# which causes "Cannot send a request, as the client has been closed"
# when multiple Send workers call ainvoke() concurrently.
_shared_async_client = httpx.AsyncClient(
    timeout=httpx.Timeout(connect=30, read=120, write=30, pool=60),
    limits=httpx.Limits(max_connections=50),
)

# Third-party OpenAI proxies reject X-Stainless-* headers injected by the SDK.
# Override them with empty strings to suppress without patching the SDK.
_CLEAN_HEADERS = {
    "User-Agent": "ResearchPlanner/2.0",
    "X-Stainless-Lang": "",
    "X-Stainless-Package-Version": "",
    "X-Stainless-OS": "",
    "X-Stainless-Arch": "",
    "X-Stainless-Runtime": "",
    "X-Stainless-Runtime-Version": "",
}

_CLAUDE_HEADERS = {
    "User-Agent": "ResearchPlanner/2.0",
}


def _provider_request_timeout(default: float = 120.0) -> float:
    """Return a bounded transport timeout for SDK-backed providers."""
    raw = os.getenv("PROVIDER_REQUEST_TIMEOUT_SECONDS", str(default))
    try:
        value = float(raw)
    except (TypeError, ValueError):
        value = default
    if not math.isfinite(value):
        value = default
    return max(5.0, min(value, 600.0))


def _provider_max_retries(default: int = 0) -> int:
    """Prefer coordinator-level retries over nested SDK retry storms."""
    raw = os.getenv("PROVIDER_MAX_RETRIES", str(default))
    try:
        value = int(raw)
    except (TypeError, ValueError):
        value = default
    return max(0, min(value, 3))


def _anthropic_disable_streaming(cfg: dict[str, Any], base_url: str) -> bool:
    """Choose whether an Anthropic client should use the streaming endpoint.

    A number of Anthropic-compatible gateways return ``context_management``
    as a plain JSON mapping in ``message_delta`` events.  Recent
    ``langchain-anthropic`` releases expect the SDK's typed object there and
    call ``.model_dump()``, which makes the streaming path fail after an
    otherwise valid response.  Non-streaming calls use the same API contract
    without that event conversion and are therefore the safe default for
    custom gateways.

    Set ``CLAUDE_DISABLE_STREAMING=false`` (or configure
    ``disable_streaming: false`` for a provider) once the endpoint is known to
    emit SDK-compatible events.  Official Anthropic endpoints keep streaming
    enabled by default.
    """
    configured = cfg.get("disable_streaming")
    raw = os.getenv("CLAUDE_DISABLE_STREAMING")
    if raw is not None and raw.strip():
        return raw.strip().lower() not in {"0", "false", "no", "off"}
    if configured is not None:
        if isinstance(configured, str):
            return configured.strip().lower() not in {"0", "false", "no", "off"}
        return bool(configured)

    normalized = (base_url or "").strip().lower().rstrip("/")
    return bool(normalized and "api.anthropic.com" not in normalized)


_WEB_SEARCH_TOOL = {
    "type": "web_search_20250305",
    "name": "web_search",
    "max_uses": 10,
}

_CONFIG_PATH = Path(__file__).resolve().parent.parent.parent / "providers.json"


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def _load_config() -> dict[str, Any]:
    """Load providers.json from project root."""
    if not _CONFIG_PATH.exists():
        raise FileNotFoundError(f"providers.json not found at {_CONFIG_PATH}")
    try:
        config = json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in providers.json: {e}") from e
    if not isinstance(config, dict):
        raise ValueError("providers.json must contain a top-level JSON object")
    models = config.get("models", {})
    if not isinstance(models, dict):
        raise ValueError("providers.json 'models' must be a JSON object")
    _resolve_extends(models)
    return config


def _resolve_extends(models: dict[str, Any]) -> None:
    """Resolve `extends` inheritance: child inherits parent fields it doesn't override.

    Allows defining multiple models on the same API endpoint without repeating
    api_key_env, base_url_env, backend, etc. Example:

        "deepseek": {
            "extends": "gpt",
            "default_model": "deepseek-chat",
            "default_tags": ["reasoning"],
            "context_window": 64000
        }

    This inherits gpt's api_key_env, base_url_env, backend — only model and
    tags differ. Inheritance is single-level (no chaining).
    """
    if not isinstance(models, dict):
        return
    for name, cfg in list(models.items()):
        if name.startswith("_"):
            continue
        if not isinstance(cfg, dict):
            raise ValueError(f"providers.json: model '{name}' must be an object")
        parent_name = cfg.get("extends")
        if parent_name is None:
            continue
        parent = models.get(parent_name)
        if not isinstance(parent, dict):
            raise ValueError(
                f"providers.json: '{name}' extends '{parent_name}' which doesn't exist"
            )
        if parent.get("extends"):
            raise ValueError(
                f"providers.json: '{name}' extends '{parent_name}' which also uses extends (chaining not supported)"
            )
        if parent.get("extends") == name:
            raise ValueError(
                f"providers.json: circular extends between '{name}' and '{parent_name}'"
            )
        # Parent fields are defaults; child fields take priority.
        merged = {**parent, **cfg}
        # A child with its own default model must not inherit the parent's
        # model_env, otherwise a parent-level env override silently replaces
        # the child's model (for example gpt_fast becoming the same model as
        # gpt). Endpoint-only aliases without a model declaration intentionally
        # keep the parent's model_env.
        if "default_model" in cfg and "model_env" not in cfg:
            merged.pop("model_env", None)
        merged.pop("extends", None)
        models[name] = merged


def _is_available(cfg: dict[str, Any]) -> bool:
    """Check the provider's required credentials and endpoint configuration."""
    if not isinstance(cfg, dict):
        return False
    if cfg.get("enabled", True) is False:
        return False
    key_env = cfg.get("api_key_env", "")
    if not isinstance(key_env, str) or not os.getenv(key_env.strip(), "").strip():
        return False
    if not cfg.get("require_base_url"):
        return True
    endpoint_env = cfg.get("base_url_env")
    if not isinstance(endpoint_env, str):
        return False
    try:
        endpoint = urlsplit(os.getenv(endpoint_env, "").strip())
        return bool(endpoint.scheme in {"http", "https"} and endpoint.hostname and not endpoint.username
                    and not endpoint.password and not endpoint.query and not endpoint.fragment)
    except ValueError:
        return False


def _resolve_tags(cfg: dict[str, Any]) -> list[str]:
    """Resolve tags: .env *_TAGS overrides providers.json default_tags.

    Example: CLAUDE_TAGS=reasoning,strongest in .env overrides
    the default_tags from providers.json. This way users only
    need to edit .env to configure everything.
    """
    if not isinstance(cfg, dict):
        return []
    tags_env = cfg.get("tags_env", "")
    if not isinstance(tags_env, str):
        tags_env = ""
    env_val = os.getenv(tags_env, "") if tags_env else ""
    if env_val:
        return [t.strip() for t in env_val.split(",") if t.strip()]
    tags = cfg.get("default_tags", cfg.get("tags", []))
    if isinstance(tags, str):
        return [item.strip() for item in tags.split(",") if item.strip()]
    if isinstance(tags, (list, tuple, set)):
        return [str(item).strip() for item in tags if str(item).strip()]
    return []


def _resolve_context_window(cfg: dict[str, Any]) -> int:
    """Resolve context_window: .env *_CONTEXT_WINDOW overrides providers.json.

    Example: CLAUDE_CONTEXT_WINDOW=200000 in .env overrides the default.
    Allows users to configure new models without editing providers.json.
    """
    if not isinstance(cfg, dict):
        return 128_000
    window_env = cfg.get("context_window_env", "")
    if not isinstance(window_env, str):
        window_env = ""
    env_val = os.getenv(window_env, "") if window_env else ""
    if env_val and env_val.isdigit():
        try:
            return max(1, min(int(env_val), 10_000_000))
        except (TypeError, ValueError, OverflowError):
            pass
    try:
        return max(1, int(cfg.get("context_window", 128_000) or 128_000))
    except (TypeError, ValueError):
        return 128_000


def _normalize_weight_map(value: Any) -> dict[str, float]:
    """Coerce capability weights from permissive JSON into finite numbers."""
    if isinstance(value, (list, tuple, set)):
        names = [str(item).strip() for item in value if str(item).strip()]
        return {names[0]: 1.0} if names else {}
    if not isinstance(value, dict):
        return {}
    cleaned: dict[str, float] = {}
    for key, raw in value.items():
        name = str(key or "").strip()
        if not name:
            continue
        try:
            weight = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(weight) and weight > 0:
            cleaned[name] = weight
    total = sum(cleaned.values())
    if not cleaned or not math.isfinite(total) or total <= 0:
        return {}
    return {key: weight / total for key, weight in cleaned.items()}


def _normalize_rankings(value: Any) -> dict[str, list[dict[str, Any]]]:
    """Normalize optional capability ranking data without trusting its shape."""
    if not isinstance(value, dict):
        return {}
    normalized: dict[str, list[dict[str, Any]]] = {}
    for capability, raw_entries in value.items():
        if not isinstance(raw_entries, (list, tuple)):
            continue
        entries: list[dict[str, Any]] = []
        for raw in raw_entries:
            if not isinstance(raw, dict):
                continue
            model = str(raw.get("model") or "").strip()
            if not model:
                continue
            try:
                score = float(raw.get("score", 0) or 0)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(score):
                continue
            entries.append({"model": model, "score": score})
        if entries:
            normalized[str(capability)] = entries
    return normalized


# ---------------------------------------------------------------------------
# LLM builders (one per backend type)
# ---------------------------------------------------------------------------

def _claude_headers(api_key: str) -> dict[str, str]:
    return {**_CLAUDE_HEADERS, "x-api-key": api_key}


def _build_openai(cfg: dict[str, Any]) -> ChatOpenAI:
    api_key = os.getenv(cfg["api_key_env"], "")
    if not api_key:
        raise ValueError(f"Missing API key: {cfg['api_key_env']} not set in environment")
    base_url = os.getenv(cfg.get("base_url_env", ""), "")
    model = os.getenv(cfg.get("model_env", ""), cfg.get("default_model", "gpt-4o"))
    max_retries = 0 if is_shared_gateway(base_url) else _provider_max_retries()

    primary = ChatOpenAI(
        api_key=api_key,
        base_url=normalize_openai_base_url(base_url) if base_url else None,
        model=model,
        reasoning_effort=cfg.get("reasoning_effort"),
        stream_usage=cfg.get("stream_usage"),
        temperature=0,
        max_tokens=16384,
        default_headers=_CLEAN_HEADERS,
        max_retries=max_retries,
        timeout=_provider_request_timeout(),
        http_async_client=_shared_async_client,
    )

    # Handle fallback models (e.g., Gemini)
    fallback_env = cfg.get("fallback_models_env")
    default_fallbacks = cfg.get("default_fallback_models", [])
    if isinstance(default_fallbacks, str):
        default_fallbacks = [item.strip() for item in default_fallbacks.split(",") if item.strip()]
    elif not isinstance(default_fallbacks, (list, tuple, set)):
        default_fallbacks = []
    if not fallback_env and not default_fallbacks:
        return primary

    raw = os.getenv(fallback_env, "") if fallback_env else ""
    env_models = [m.strip() for m in raw.split(",") if m.strip()]
    # Deduplicate while preserving priority order: primary > env > config defaults
    all_models = list(dict.fromkeys([model, *env_models, *default_fallbacks]))
    fallback_models = [m for m in all_models if m != model]

    if not fallback_models:
        return primary

    fallbacks = [
        ChatOpenAI(
            api_key=api_key,
            base_url=normalize_openai_base_url(base_url) if base_url else None,
            model=m,
            reasoning_effort=cfg.get("reasoning_effort"),
            stream_usage=cfg.get("stream_usage"),
            temperature=0,
            max_tokens=16384,
            default_headers=_CLEAN_HEADERS,
            max_retries=max_retries,
            timeout=_provider_request_timeout(),
            http_async_client=_shared_async_client,
        )
        for m in fallback_models
    ]
    return primary.with_fallbacks(fallbacks)


def _normalize_anthropic_base_url(base_url: str) -> str:
    """Strip trailing /v1 from Anthropic base URL.

    The Anthropic SDK appends /v1/messages internally. If the user's
    env has e.g. https://proxy.com/v1, we'd get /v1/v1/messages → 404.
    """
    normalized = (base_url or "https://api.anthropic.com").strip().rstrip("/")
    if not normalized:
        normalized = "https://api.anthropic.com"
    if normalized.endswith("/v1"):
        normalized = normalized[:-3]
    return normalized


def _build_anthropic(cfg: dict[str, Any]) -> ChatAnthropic:
    api_key = os.getenv(cfg["api_key_env"], "")
    if not api_key:
        raise ValueError(f"Missing API key: {cfg['api_key_env']} not set in environment")
    base_url = os.getenv(cfg.get("base_url_env", ""), "")
    model = os.getenv(cfg.get("model_env", ""), cfg.get("default_model", "claude-sonnet-4-6"))

    return ChatAnthropic(
        anthropic_api_key=api_key,
        anthropic_api_url=_normalize_anthropic_base_url(base_url),
        model_name=model,
        disable_streaming=_anthropic_disable_streaming(cfg, base_url),
        temperature=0,
        max_tokens=int(cfg.get("max_output_tokens", 64000)),
        max_retries=_provider_max_retries(),
        timeout=_provider_request_timeout(),
        default_headers=_CLAUDE_HEADERS,
    )


def _build_anthropic_thinking(cfg: dict[str, Any]) -> ChatAnthropic:
    api_key = os.getenv(cfg["api_key_env"], "")
    if not api_key:
        raise ValueError(f"Missing API key: {cfg['api_key_env']} not set in environment")
    base_url = os.getenv(cfg.get("base_url_env", ""), "")
    model = os.getenv(cfg.get("model_env", ""), cfg.get("default_model", "claude-sonnet-4-6"))

    # linkapi.ai uses separate model ID for thinking mode
    if cfg.get("append_thinking_suffix", True) and not model.endswith("-thinking"):
        model = f"{model}-thinking"

    return ChatAnthropic(
        anthropic_api_key=api_key,
        anthropic_api_url=_normalize_anthropic_base_url(base_url),
        model_name=model,
        disable_streaming=_anthropic_disable_streaming(cfg, base_url),
        temperature=1,
        max_tokens=int(cfg.get("max_output_tokens", 128000)),
        max_retries=_provider_max_retries(),
        timeout=_provider_request_timeout(),
        default_headers=_CLAUDE_HEADERS,
    )


def _build_anthropic_websearch(cfg: dict[str, Any]) -> Any:
    api_key = os.getenv(cfg["api_key_env"], "")
    if not api_key:
        raise ValueError(f"Missing API key: {cfg['api_key_env']} not set in environment")
    base_url = os.getenv(cfg.get("base_url_env", ""), "")
    model = os.getenv(cfg.get("model_env", ""), cfg.get("default_model", "claude-sonnet-4-6"))

    claude = ChatAnthropic(
        anthropic_api_key=api_key,
        anthropic_api_url=_normalize_anthropic_base_url(base_url),
        model_name=model,
        disable_streaming=_anthropic_disable_streaming(cfg, base_url),
        temperature=0,
        max_tokens=64000,
        max_retries=_provider_max_retries(),
        timeout=_provider_request_timeout(),
        default_headers=_CLAUDE_HEADERS,
    )
    return claude.bind(tools=[_WEB_SEARCH_TOOL])


class GeminiNativeLLM:
    """Lightweight wrapper around the native Gemini REST API.

    Implements just enough of the LangChain chat-model interface (``ainvoke`` /
    ``astream``) to be used in pipeline nodes. Calls the native
    ``{base}/v1beta/models/{model}:generateContent`` (or ``streamGenerateContent``)
    endpoint instead of the OpenAI-compatible ``/v1/chat/completions`` route to
    avoid OpenAI→Gemini translation on the gateway side.

    ``enable_search=True`` attaches the ``google_search`` tool and surfaces
    grounding source URLs in ``additional_kwargs['grounding_sources']``.
    """

    # base URL suffixes that should be stripped before appending /v1beta/...
    _STRIP_SUFFIXES = ("/v1beta", "/v1")
    _DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com"

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        *,
        enable_search: bool = False,
        thinking: bool = False,
        max_output_tokens: int | None = None,
        temperature: float = 0.0,
    ) -> None:
        self._api_key = api_key
        # Native Gemini endpoint: {base}/v1beta/models/{model}:generateContent
        # Strip /v1 or /v1beta if the env value already includes it, since the
        # native path always re-appends /v1beta.
        stripped = (base_url or self._DEFAULT_BASE_URL).rstrip("/")
        for suffix in self._STRIP_SUFFIXES:
            if stripped.endswith(suffix):
                stripped = stripped[: -len(suffix)]
                break
        self._base = stripped
        self._model = model
        self.model_name = model  # for summary/introspection
        self._enable_search = enable_search
        self._thinking = thinking
        self._max_output_tokens = max_output_tokens
        self._temperature = temperature
        self._client: Any = None  # lazy-init httpx.AsyncClient

    async def _get_client(self) -> Any:
        import httpx
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(
                    connect=30,
                    read=_provider_request_timeout(),
                    write=30,
                    pool=60,
                )
            )
        return self._client

    def _build_body(self, messages: Any) -> dict[str, Any]:
        contents = []
        system_text = ""
        if not isinstance(messages, (list, tuple)):
            messages = [messages]
        for msg in messages:
            role = getattr(msg, "type", "user")
            text = msg.content if hasattr(msg, "content") else str(msg)
            if isinstance(text, (list, tuple)):
                text = "\n".join(
                    str(
                        block.get("text", "")
                        if isinstance(block, dict)
                        else getattr(block, "text", block)
                    )
                    for block in text
                    if block is not None
                )
            elif isinstance(text, dict):
                text = str(text.get("text") or text.get("content") or text)
            else:
                text = str(text or "")
            if role == "system":
                system_text = text
                continue
            gemini_role = "model" if role == "ai" else "user"
            contents.append({"role": gemini_role, "parts": [{"text": text}]})

        body: dict[str, Any] = {"contents": contents}
        if self._enable_search:
            body["tools"] = [{"google_search": {}}]
        if system_text:
            body["systemInstruction"] = {"parts": [{"text": system_text}]}

        generation_config: dict[str, Any] = {"temperature": self._temperature}
        if self._max_output_tokens:
            generation_config["maxOutputTokens"] = self._max_output_tokens
        if self._thinking:
            # Native Gemini thinking config; gateways that don't recognise this
            # will ignore unknown fields.
            generation_config["thinkingConfig"] = {"includeThoughts": True}
        body["generationConfig"] = generation_config
        return body

    @staticmethod
    def _extract_grounding_sources(candidate: dict[str, Any]) -> list[dict[str, str]]:
        grounding = candidate.get("groundingMetadata", {})
        if not isinstance(grounding, dict):
            return []
        chunks = grounding.get("groundingChunks", [])
        if not isinstance(chunks, list):
            return []
        sources = []
        for chunk in chunks:
            if not isinstance(chunk, dict):
                continue
            web = chunk.get("web", {})
            if not isinstance(web, dict):
                continue
            if web.get("uri"):
                sources.append({
                    "url": str(web["uri"]),
                    "title": str(web.get("title", "") or ""),
                })
        return sources

    async def astream(self, messages: Any, **kwargs: Any) -> Any:
        import asyncio
        import httpx
        from langchain_core.messages import AIMessageChunk

        body = self._build_body(messages)
        if kwargs.get("max_tokens") is not None:
            requested = int(kwargs["max_tokens"])
            configured = body["generationConfig"].get("maxOutputTokens", requested)
            body["generationConfig"]["maxOutputTokens"] = min(configured, requested)
        url = f"{self._base}/v1beta/models/{self._model}:streamGenerateContent?alt=sse"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json",
        }

        seen_sources: set[tuple[str, str]] = set()
        # Preserve a small native retry window for connection resets (the
        # native endpoint is not wrapped by an SDK).  The stage coordinator
        # still owns the larger fallback/retry policy; operators can set
        # ``PROVIDER_MAX_RETRIES`` to reduce this to one attempt.
        max_retries = max(1, int(kwargs.get("request_max_retries", _provider_max_retries(2))) + 1)
        for attempt in range(max_retries):
            try:
                client = await self._get_client()
                emitted = False
                async with client.stream("POST", url, json=body, headers=headers) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        raw_line = str(line or "").strip()
                        if raw_line.startswith("data:"):
                            raw_payload = raw_line[5:].strip()
                        else:
                            # A few OpenAI-compatible Gemini gateways ignore
                            # ``alt=sse`` and return newline-delimited JSON.
                            raw_payload = raw_line
                        if not raw_payload or raw_payload == "[DONE]":
                            continue
                        try:
                            payload = json.loads(raw_payload)
                        except json.JSONDecodeError:
                            continue
                        payloads = payload if isinstance(payload, list) else [payload]
                        for item in payloads:
                            if not isinstance(item, dict):
                                continue
                            candidates = item.get("candidates") or []
                            if not isinstance(candidates, list):
                                candidates = []
                            for candidate in candidates:
                                if not isinstance(candidate, dict):
                                    continue
                                parts = (candidate.get("content") or {}).get("parts", [])
                                if not isinstance(parts, list):
                                    parts = []
                                text_parts = [
                                    str(part.get("text") or "")
                                    for part in parts
                                    if isinstance(part, dict) and not part.get("thought")
                                ]
                                text = "".join(text_parts)
                                new_sources = []
                                for source in self._extract_grounding_sources(candidate):
                                    key = (source.get("url", ""), source.get("title", ""))
                                    if key in seen_sources:
                                        continue
                                    seen_sources.add(key)
                                    new_sources.append(source)
                                additional_kwargs = (
                                    {"grounding_sources": new_sources}
                                    if new_sources else {}
                                )
                                if text or additional_kwargs:
                                    emitted = True
                                    yield AIMessageChunk(
                                        content=text,
                                        additional_kwargs=additional_kwargs,
                                    )
                    if not emitted:
                        raise ValueError("Gemini stream returned no usable candidates")
                    return
            except httpx.HTTPStatusError as e:
                if e.response.status_code in {408, 429, 500, 502, 503, 504, 529} and attempt < max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                raise
            except httpx.RequestError:
                if attempt < max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                raise

    async def ainvoke(self, messages: Any, **kwargs: Any) -> Any:
        from langchain_core.messages import AIMessage

        chunks = []
        async for chunk in self.astream(messages, **kwargs):
            chunks.append(chunk)
        if not chunks:
            return AIMessage(content="", additional_kwargs={"grounding_sources": []})
        merged = chunks[0]
        for chunk in chunks[1:]:
            merged = merged + chunk

        return AIMessage(
            content=merged.content,
            additional_kwargs=getattr(merged, "additional_kwargs", {}) or {},
            response_metadata=getattr(merged, "response_metadata", {}) or {},
        )

    def invoke(self, messages: Any, **kwargs: Any) -> Any:
        """Synchronous LangChain-compatible invoke for standalone scripts."""
        import asyncio

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.ainvoke(messages, **kwargs))

        raise RuntimeError(
            "GeminiNativeLLM.invoke() cannot run inside an active event loop; "
            "use await GeminiNativeLLM.ainvoke(...) instead."
        )


# Backwards-compat alias: existing imports / type checks expect GeminiSearchLLM.
GeminiSearchLLM = GeminiNativeLLM


def _build_gemini_native(cfg: dict[str, Any]) -> GeminiNativeLLM:
    api_key = os.getenv(cfg["api_key_env"], "")
    if not api_key:
        raise ValueError(f"Missing API key: {cfg['api_key_env']} not set in environment")
    base_url = os.getenv(
        cfg.get("base_url_env", ""),
        GeminiNativeLLM._DEFAULT_BASE_URL,
    ) or GeminiNativeLLM._DEFAULT_BASE_URL
    model = os.getenv(cfg.get("model_env", ""), cfg.get("default_model", "gemini-3.1-pro-preview"))
    return GeminiNativeLLM(
        api_key,
        base_url,
        model,
        enable_search=bool(cfg.get("enable_search", False)),
        thinking=bool(cfg.get("thinking", False)),
        max_output_tokens=cfg.get("max_output_tokens"),
    )


def _build_gemini_search(cfg: dict[str, Any]) -> GeminiNativeLLM:
    api_key = os.getenv(cfg["api_key_env"], "")
    if not api_key:
        raise ValueError(f"Missing API key: {cfg['api_key_env']} not set in environment")
    base_url = os.getenv(
        cfg.get("base_url_env", ""),
        GeminiNativeLLM._DEFAULT_BASE_URL,
    ) or GeminiNativeLLM._DEFAULT_BASE_URL
    model = os.getenv(cfg.get("model_env", ""), cfg.get("default_model", "gemini-3.1-pro-preview-search"))
    return GeminiNativeLLM(api_key, base_url, model, enable_search=True)


_BACKEND_BUILDERS = {
    "openai": _build_openai,
    "anthropic": _build_anthropic,
    "anthropic_thinking": _build_anthropic_thinking,
    "anthropic_websearch": _build_anthropic_websearch,
    "gemini": _build_gemini_native,
    "gemini_search": _build_gemini_search,
}


# ---------------------------------------------------------------------------
# ProviderRegistry — the new core
# ---------------------------------------------------------------------------

class ProviderRegistry:
    """Registry of all configured providers with capability-based matching."""

    def __init__(self) -> None:
        config = _load_config()
        model_defs = config.get("models", {})
        if not isinstance(model_defs, dict):
            model_defs = {}
        raw_requirements = config.get("stage_requirements", {})
        if not isinstance(raw_requirements, dict):
            raw_requirements = {}
        self.stage_requirements = {
            str(stage): _normalize_weight_map(requirements)
            for stage, requirements in raw_requirements.items()
            if _normalize_weight_map(requirements)
        }
        self.capability_rankings = _normalize_rankings(
            config.get("capability_rankings", {})
        )

        self._instances: dict[str, Any] = {}
        self._tags: dict[str, list[str]] = {}
        self._context_windows: dict[str, int] = {}
        self._available: set[str] = set()
        self._thinking_names: set[str] = set()
        self._fallback_name: str | None = None

        # Build capability score lookup: {capability: {model: score}}
        self._capability_scores: dict[str, dict[str, float]] = {}
        for capability, rankings in self.capability_rankings.items():
            self._capability_scores[capability] = {
                str(item["model"]): float(item["score"]) for item in rankings
            }

        # Prefer GPT as fallback when configured, but do not require it.
        # Some deployments only configure Claude/Gemini/Mimo/etc.; model
        # selection should still use whatever providers are actually available.
        gpt_cfg = model_defs.get("gpt")
        if gpt_cfg:
            self._tags["gpt"] = _resolve_tags(gpt_cfg)
            self._context_windows["gpt"] = _resolve_context_window(gpt_cfg)
            if _is_available(gpt_cfg):
                try:
                    self._instances["gpt"] = _build_openai(gpt_cfg)
                    self._available.add("gpt")
                    self._fallback_name = "gpt"
                except Exception as e:
                    import logging
                    from src.security import sanitize_error
                    logging.getLogger(__name__).warning(
                        f"Failed to build provider 'gpt': {sanitize_error(e)}"
                    )

        fallback = self._instances.get(self._fallback_name) if self._fallback_name else None

        # Build all other providers (skip _comment keys)
        for name, cfg in model_defs.items():
            if name == "gpt" or name.startswith("_"):
                continue
            self._tags[name] = _resolve_tags(cfg)
            self._context_windows[name] = _resolve_context_window(cfg)
            if bool(cfg.get("thinking")) or "thinking" in str(name).lower():
                self._thinking_names.add(str(name))

            if not _is_available(cfg):
                # Not configured → use GPT fallback
                if fallback:
                    self._instances[name] = fallback
                continue

            backend = cfg.get("backend", "openai")
            builder = _BACKEND_BUILDERS.get(backend)
            if builder is None:
                if fallback:
                    self._instances[name] = fallback
                continue

            try:
                self._instances[name] = builder(cfg)
                self._available.add(name)
                if self._fallback_name is None:
                    self._fallback_name = name
                    fallback = self._instances[name]
            except Exception as e:
                import logging
                from src.security import sanitize_error
                logging.getLogger(__name__).warning(
                    f"Failed to build provider '{name}': {sanitize_error(e)}, using fallback"
                )
                if fallback:
                    self._instances[name] = fallback

        if self._fallback_name is None:
            raise ValueError(
                "No LLM providers are available. Set at least one provider API key in .env."
            )

    def get(self, name: str) -> Any:
        """Get a provider instance by name. Falls back to the active fallback."""
        if name in self._instances:
            return self._instances[name]
        if self._fallback_name:
            return self._instances.get(self._fallback_name)
        return None

    def match(
        self,
        requirements: dict[str, float] | list[str] | tuple[str, ...] | Any,
        context: str = "",
        *,
        exclude_thinking: bool = False,
    ) -> str:
        """Match requirements to the best available provider by weighted capability scores.

        Args:
            requirements: {capability: weight}, e.g. {"reasoning": 0.6, "speed": 0.4}
            context: Optional context for logging (e.g., "perspective: 深度分析")

        Returns:
            Best model name based on weighted score * reliability
        """
        requirements = _normalize_weight_map(requirements)
        if not requirements:
            requirements = {"reasoning": 0.5, "structured_output": 0.5}
        from src.policy import get_policy
        policy = get_policy()

        names = list(self._available)
        if exclude_thinking:
            non_thinking = [
                name for name in names
                if not self.is_thinking_provider(str(name))
            ]
            # If every configured provider is a thinking alias, retaining the
            # available set is safer than returning an unusable null provider.
            if non_thinking:
                names = non_thinking

        best_name = (
            next(iter(sorted(names)), None)
            or self._fallback_name
            or "gpt"
        )
        best_score = 0.0
        all_scores = {}

        for name in names:
            total_score = 0.0
            breakdown = {}
            for capability, weight in requirements.items():
                capability_scores = self._capability_scores.get(capability, {})
                model_score = capability_scores.get(name, 0.0)
                contribution = model_score * weight
                total_score += contribution
                breakdown[capability] = {"score": model_score, "weight": weight, "contribution": contribution}

            # Apply experience-based reliability penalty
            reliability = policy.get_provider_reliability(name) if hasattr(policy, 'get_provider_reliability') else 1.0
            final_score = total_score * reliability

            all_scores[name] = {
                "raw_score": round(total_score, 2),
                "reliability": round(reliability, 3),
                "final_score": round(final_score, 2),
                "breakdown": breakdown
            }

            if final_score > best_score:
                best_name = name
                best_score = final_score

        # Log decision
        self._log_selection(requirements, best_name, all_scores, context)

        return best_name

    def _log_selection(self, requirements: dict[str, float], selected: str,
                       all_scores: dict, context: str) -> None:
        """Log model selection decision to run logger if available."""
        try:
            from src.context import get_current_run_logger
            logger = get_current_run_logger()
            if logger:
                logger.log_event(
                    stage="model_selection",
                    status="ok",
                    context=context,
                    requirements=requirements,
                    selected=selected,
                    scores=all_scores
                )
        except Exception:
            pass  # Logging is optional, don't break on failure

    def match_instance(
        self,
        requirements: dict[str, float],
        *,
        exclude_thinking: bool = False,
    ) -> Any:
        """Match requirements and return the LLM instance directly."""
        return self.get(self.match(requirements, exclude_thinking=exclude_thinking))

    def get_for_stage(
        self,
        stage: str,
        custom_requirements: dict[str, float] | None = None,
        *,
        exclude_thinking: bool = False,
    ) -> Any:
        """Get provider for a pipeline stage.

        Args:
            stage: Pipeline stage name
            custom_requirements: Optional custom requirements from meta_planner
        """
        requirements = custom_requirements or self.stage_requirements.get(stage, {})
        if not requirements:
            # Fallback to default if stage not configured
            requirements = {"reasoning": 0.5, "structured_output": 0.5}
        return self.match_instance(requirements, exclude_thinking=exclude_thinking)

    def get_stage_provider_name(
        self,
        stage: str,
        custom_requirements: dict[str, float] | None = None,
        *,
        exclude_thinking: bool = False,
    ) -> str:
        """Get the provider name for a pipeline stage (for budget checks)."""
        requirements = custom_requirements or self.stage_requirements.get(stage, {})
        if not requirements:
            requirements = {"reasoning": 0.5, "structured_output": 0.5}
        return self.match(requirements, exclude_thinking=exclude_thinking)

    def get_fallback_chain(
        self,
        stage: str,
        *,
        exclude: str | None = None,
        custom_requirements: dict[str, float] | None = None,
    ) -> list[tuple[str, Any]]:
        """Return available providers ranked by capability score for a stage.

        Excludes the primary provider (or ``exclude``) so callers can iterate
        through fallbacks in quality order without hardcoded lists.

        Returns:
            List of (provider_name, llm_instance) sorted by descending score.
        """
        requirements = _normalize_weight_map(
            custom_requirements or self.stage_requirements.get(stage, {})
        )
        if not requirements:
            requirements = {"reasoning": 0.5, "structured_output": 0.5}

        scored: list[tuple[float, str]] = []
        for name in self._available:
            if name == exclude:
                continue
            total = 0.0
            for cap, weight in requirements.items():
                cap_scores = self._capability_scores.get(cap, {})
                total += cap_scores.get(name, 0.0) * weight
            scored.append((total, name))

        # Descending by score
        scored.sort(key=lambda t: (-t[0], t[1]))
        result: list[tuple[str, Any]] = []
        seen_fingerprints: set[tuple[Any, ...]] = set()
        for _, name in scored:
            llm = self._instances.get(name)
            if llm is None:
                continue
            fingerprint = self._provider_fingerprint(name, llm)
            if fingerprint in seen_fingerprints:
                continue
            seen_fingerprints.add(fingerprint)
            result.append((name, llm))
        return result

    @staticmethod
    def _provider_fingerprint(name: str, llm: Any) -> tuple[Any, ...]:
        """Identify equivalent fallback aliases without making network calls.

        A providers.json file commonly exposes several aliases for the same
        endpoint.  Trying every alias after one timeout multiplies outage time
        and can exhaust rate limits.  Keep genuinely different model/mode
        combinations while collapsing exact aliases and the same object.
        """
        if llm is None:
            return ("none", name)
        # Object identity is the safest signal for shared fallback instances.
        identity = id(llm)
        cls = type(llm).__name__
        base = (
            getattr(llm, "_base", None)
            or getattr(llm, "base_url", None)
            or getattr(llm, "openai_api_base", None)
            or getattr(llm, "anthropic_api_url", None)
            or ""
        )
        model = (
            getattr(llm, "_model", None)
            or getattr(llm, "model_name", None)
            or getattr(llm, "model", None)
            or ""
        )
        mode = tuple(
            repr(value)
            for value in (
                getattr(llm, "_thinking", None),
                getattr(llm, "_enable_search", None),
                getattr(llm, "disable_streaming", None),
            )
        )
        # For opaque test/custom clients there is no stable endpoint metadata;
        # identity still prevents duplicate aliases of the same instance.
        if not base and not model:
            return (cls, identity)
        return (cls, str(base), str(model), *mode)

    @property
    def available_names(self) -> list[str]:
        return sorted(self._available)

    def is_thinking_provider(self, name: str) -> bool:
        """Whether a configured alias is a private/thinking model endpoint."""
        return str(name) in self._thinking_names or "thinking" in str(name).lower()

    @property
    def available_tags(self) -> dict[str, list[str]]:
        """Return tags for available providers only (for meta_planner prompt)."""
        return {n: self._tags[n] for n in self._available}

    def get_context_window(self, name: str) -> int:
        """Return context window size for a provider (from providers.json)."""
        return self._context_windows.get(name, 128_000)

    def summary(self) -> dict[str, str]:
        """Human-readable summary of configured providers."""
        def _desc(llm: Any) -> str:
            bound = getattr(llm, "bound", None)
            inner = bound if bound is not None else llm
            model = getattr(inner, "model_name", None) or getattr(inner, "model", "?")
            base = (
                getattr(inner, "openai_api_base", None)
                or getattr(inner, "base_url", None)
                or getattr(inner, "anthropic_api_url", None)
                or "?"
            )
            return f"{model}@{base}"

        result = {}
        for name in sorted(self._instances):
            tags = self._tags.get(name, [])
            is_avail = name in self._available
            desc = _desc(self._instances[name])
            status = "active" if is_avail else "fallback→gpt"
            if not is_avail:
                status = f"fallback->{self._fallback_name or 'none'}"
            result[name] = f"{desc} [{','.join(tags)}] ({status})"
        return result


# ---------------------------------------------------------------------------
# Backward compatibility — Providers dataclass + build_providers()
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Providers:
    """Legacy dataclass wrapping ProviderRegistry for nodes that still use
    roles.get_llm(providers, role). Will be removed when all nodes migrate
    to direct ProviderRegistry / tag matching."""
    gpt: Any
    gemini: Any
    claude: Any
    claude_thinking: Any
    claude_websearch: Any
    grok: Any
    gemini_search: Any = None
    _registry: Any = None  # hidden ref to ProviderRegistry

    def get_for_stage(self, stage: str) -> Any:
        """Get provider for a pipeline stage via tag matching."""
        if self._registry:
            return self._registry.get_for_stage(stage)
        return self.gpt


# Singleton registry
_REGISTRY: ProviderRegistry | None = None


def get_registry() -> ProviderRegistry:
    """Get or create the singleton ProviderRegistry."""
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = ProviderRegistry()
    return _REGISTRY


def build_providers() -> Providers:
    """Build Providers dataclass (backward compatible) backed by ProviderRegistry."""
    reg = get_registry()
    claude = reg.get("claude")
    return Providers(
        gpt=reg.get("gpt"),
        gemini=reg.get("gemini"),
        claude=claude,
        claude_thinking=(
            reg.get("claude_thinking")
            if "claude_thinking" in reg.available_names
            else claude
        ),
        claude_websearch=(
            reg.get("claude_websearch")
            if "claude_websearch" in reg.available_names
            else claude
        ),
        grok=reg.get("grok"),
        gemini_search=reg.get("gemini_search"),
        _registry=reg,
    )


def match_provider(needs: list[str]) -> str:
    """Match needs to the best available provider name."""
    requirements = (
        {str(need): 1.0 for need in needs}
        if isinstance(needs, (list, tuple, set))
        else needs
    )
    return get_registry().match(requirements)


def match_provider_instance(needs: list[str]) -> Any:
    """Match needs and return the LLM instance."""
    requirements = (
        {str(need): 1.0 for need in needs}
        if isinstance(needs, (list, tuple, set))
        else needs
    )
    return get_registry().match_instance(requirements)
