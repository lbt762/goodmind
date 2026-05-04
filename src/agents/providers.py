"""Provider system — loads providers.json, builds LLM instances, tag-based matching."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI

from src.utils import normalize_openai_base_url

# Long-lived httpx.AsyncClient shared by all ChatOpenAI instances.
# Prevents the OpenAI SDK from creating/closing its own client on GC,
# which causes "Cannot send a request, as the client has been closed"
# when multiple Send workers call ainvoke() concurrently.
_shared_async_client = httpx.AsyncClient(timeout=600, limits=httpx.Limits(max_connections=50))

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
    _resolve_extends(config.get("models", {}))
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
    for name, cfg in list(models.items()):
        if name.startswith("_"):
            continue
        parent_name = cfg.get("extends")
        if parent_name is None:
            continue
        parent = models.get(parent_name)
        if parent is None:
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
        # Parent fields are defaults; child fields take priority
        merged = {**parent, **cfg}
        # Don't inherit parent's extends or model_env (child should specify its own model)
        merged.pop("extends", None)
        models[name] = merged


def _is_available(cfg: dict[str, str]) -> bool:
    """Check if a provider has its API key configured in env."""
    key_env = cfg.get("api_key_env", "")
    return bool(os.getenv(key_env))


def _resolve_tags(cfg: dict[str, Any]) -> list[str]:
    """Resolve tags: .env *_TAGS overrides providers.json default_tags.

    Example: CLAUDE_TAGS=reasoning,strongest in .env overrides
    the default_tags from providers.json. This way users only
    need to edit .env to configure everything.
    """
    tags_env = cfg.get("tags_env", "")
    env_val = os.getenv(tags_env, "") if tags_env else ""
    if env_val:
        return [t.strip() for t in env_val.split(",") if t.strip()]
    return cfg.get("default_tags", cfg.get("tags", []))


def _resolve_context_window(cfg: dict[str, Any]) -> int:
    """Resolve context_window: .env *_CONTEXT_WINDOW overrides providers.json.

    Example: CLAUDE_CONTEXT_WINDOW=200000 in .env overrides the default.
    Allows users to configure new models without editing providers.json.
    """
    window_env = cfg.get("context_window_env", "")
    env_val = os.getenv(window_env, "") if window_env else ""
    if env_val and env_val.isdigit():
        return int(env_val)
    return cfg.get("context_window", 128_000)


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

    primary = ChatOpenAI(
        api_key=api_key,
        base_url=normalize_openai_base_url(base_url) if base_url else None,
        model=model,
        temperature=0,
        max_tokens=16384,
        default_headers=_CLEAN_HEADERS,
        max_retries=5,
        timeout=600,
        http_async_client=_shared_async_client,
    )

    # Handle fallback models (e.g., Gemini)
    fallback_env = cfg.get("fallback_models_env")
    default_fallbacks = cfg.get("default_fallback_models", [])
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
            temperature=0,
            max_tokens=16384,
            default_headers=_CLEAN_HEADERS,
            timeout=600,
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
    normalized = (base_url or "").strip().rstrip("/")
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
        temperature=0,
        max_tokens=64000,
        max_retries=3,
        timeout=900,
        default_headers=_CLAUDE_HEADERS,
    )


def _build_anthropic_thinking(cfg: dict[str, Any]) -> ChatAnthropic:
    api_key = os.getenv(cfg["api_key_env"], "")
    if not api_key:
        raise ValueError(f"Missing API key: {cfg['api_key_env']} not set in environment")
    base_url = os.getenv(cfg.get("base_url_env", ""), "")
    model = os.getenv(cfg.get("model_env", ""), cfg.get("default_model", "claude-sonnet-4-6"))

    # linkapi.ai uses separate model ID for thinking mode
    if not model.endswith("-thinking"):
        model = f"{model}-thinking"

    return ChatAnthropic(
        anthropic_api_key=api_key,
        anthropic_api_url=_normalize_anthropic_base_url(base_url),
        model_name=model,
        temperature=1,
        max_tokens=128000,
        max_retries=3,
        timeout=1200,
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
        temperature=0,
        max_tokens=64000,
        max_retries=3,
        timeout=900,
        default_headers=_CLAUDE_HEADERS,
    )
    return claude.bind(tools=[_WEB_SEARCH_TOOL])


class GeminiSearchLLM:
    """Lightweight wrapper around native Gemini API with Google Search grounding.

    Implements enough of the LangChain LLM interface (ainvoke) to be usable
    in pipeline nodes. Under the hood calls the native Gemini generateContent
    endpoint with google_search tool enabled, returning grounded responses
    with source URLs in additional_kwargs.
    """

    def __init__(self, api_key: str, base_url: str, model: str) -> None:
        self._api_key = api_key
        # Native Gemini endpoint: {base}/v1beta/models/{model}:generateContent
        # base_url from env includes /v1, strip it for native path
        self._base = base_url.rstrip("/").removesuffix("/v1")
        self._model = model
        self.model_name = model  # for summary/introspection
        self._client: Any = None  # lazy-init httpx.AsyncClient

    async def _get_client(self) -> Any:
        import httpx
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=300)
        return self._client

    async def ainvoke(self, messages: Any, **kwargs: Any) -> Any:
        import httpx
        from langchain_core.messages import AIMessage

        # Convert LangChain messages to Gemini format
        contents = []
        system_text = ""
        for msg in messages:
            role = getattr(msg, "type", "user")
            text = msg.content if hasattr(msg, "content") else str(msg)
            if role == "system":
                system_text = text
                continue
            gemini_role = "model" if role == "ai" else "user"
            contents.append({"role": gemini_role, "parts": [{"text": text}]})

        body: dict[str, Any] = {
            "contents": contents,
            "tools": [{"google_search": {}}],
        }
        if system_text:
            body["systemInstruction"] = {"parts": [{"text": system_text}]}

        url = f"{self._base}/v1beta/models/{self._model}:generateContent"
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        import asyncio
        max_retries = 3
        for attempt in range(max_retries):
            try:
                client = await self._get_client()
                resp = await client.post(url, json=body, headers=headers)
                resp.raise_for_status()
                data = resp.json()
                break
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 429 and attempt < max_retries - 1:
                    await asyncio.sleep(2 ** attempt)
                    continue
                raise

        # Extract text
        candidate = data.get("candidates", [{}])[0]
        parts = candidate.get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts)

        # Extract grounding sources
        grounding = candidate.get("groundingMetadata", {})
        chunks = grounding.get("groundingChunks", [])
        sources = []
        for chunk in chunks:
            web = chunk.get("web", {})
            if web.get("uri"):
                sources.append({
                    "url": web["uri"],
                    "title": web.get("title", ""),
                })

        return AIMessage(
            content=text,
            additional_kwargs={"grounding_sources": sources},
        )


def _build_gemini_search(cfg: dict[str, Any]) -> GeminiSearchLLM:
    api_key = os.getenv(cfg["api_key_env"], "")
    if not api_key:
        raise ValueError(f"Missing API key: {cfg['api_key_env']} not set in environment")
    base_url = os.getenv(cfg.get("base_url_env", ""), "")
    model = os.getenv(cfg.get("model_env", ""), cfg.get("default_model", "gemini-2.5-pro"))
    return GeminiSearchLLM(api_key, base_url, model)


_BACKEND_BUILDERS = {
    "openai": _build_openai,
    "anthropic": _build_anthropic,
    "anthropic_thinking": _build_anthropic_thinking,
    "anthropic_websearch": _build_anthropic_websearch,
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
        self.stage_requirements: dict[str, dict[str, float]] = config.get("stage_requirements", {})
        self.capability_rankings: dict[str, list[dict[str, Any]]] = config.get("capability_rankings", {})

        self._instances: dict[str, Any] = {}
        self._tags: dict[str, list[str]] = {}
        self._context_windows: dict[str, int] = {}
        self._available: set[str] = set()
        self._fallback_name: str | None = None

        # Build capability score lookup: {capability: {model: score}}
        self._capability_scores: dict[str, dict[str, float]] = {}
        for capability, rankings in self.capability_rankings.items():
            self._capability_scores[capability] = {
                item["model"]: item["score"] for item in rankings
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

    def match(self, requirements: dict[str, float], context: str = "") -> str:
        """Match requirements to the best available provider by weighted capability scores.

        Args:
            requirements: {capability: weight}, e.g. {"reasoning": 0.6, "speed": 0.4}
            context: Optional context for logging (e.g., "perspective: 深度分析")

        Returns:
            Best model name based on weighted score * reliability
        """
        from src.policy import get_policy
        policy = get_policy()

        best_name = self._fallback_name or "gpt"
        best_score = 0.0
        all_scores = {}

        for name in self._available:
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

    def match_instance(self, requirements: dict[str, float]) -> Any:
        """Match requirements and return the LLM instance directly."""
        return self.get(self.match(requirements))

    def get_for_stage(self, stage: str, custom_requirements: dict[str, float] | None = None) -> Any:
        """Get provider for a pipeline stage.

        Args:
            stage: Pipeline stage name
            custom_requirements: Optional custom requirements from meta_planner
        """
        requirements = custom_requirements or self.stage_requirements.get(stage, {})
        if not requirements:
            # Fallback to default if stage not configured
            requirements = {"reasoning": 0.5, "structured_output": 0.5}
        return self.match_instance(requirements)

    def get_stage_provider_name(self, stage: str, custom_requirements: dict[str, float] | None = None) -> str:
        """Get the provider name for a pipeline stage (for budget checks)."""
        requirements = custom_requirements or self.stage_requirements.get(stage, {})
        if not requirements:
            requirements = {"reasoning": 0.5, "structured_output": 0.5}
        return self.match(requirements)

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
        requirements = custom_requirements or self.stage_requirements.get(stage, {})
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
        scored.sort(key=lambda t: t[0], reverse=True)
        return [(name, self._instances[name]) for _, name in scored if name in self._instances]

    @property
    def available_names(self) -> list[str]:
        return sorted(self._available)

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
    return Providers(
        gpt=reg.get("gpt"),
        gemini=reg.get("gemini"),
        claude=reg.get("claude"),
        claude_thinking=reg.get("claude_thinking"),
        claude_websearch=reg.get("claude_websearch"),
        grok=reg.get("grok"),
        gemini_search=reg.get("gemini_search"),
        _registry=reg,
    )


def match_provider(needs: list[str]) -> str:
    """Match needs to the best available provider name."""
    return get_registry().match(needs)


def match_provider_instance(needs: list[str]) -> Any:
    """Match needs and return the LLM instance."""
    return get_registry().match_instance(needs)
