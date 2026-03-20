import os
from dataclasses import dataclass
from typing import Any

from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI

from src.config import (
    DEFAULT_CLAUDE_MODEL,
    DEFAULT_GEMINI_FALLBACK_MODELS,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GROK_MODEL,
    DEFAULT_OPENAI_API_KEY,
    DEFAULT_OPENAI_BASE_URL,
    DEFAULT_OPENAI_MODEL,
    GEMINI_FALLBACKS_ENV,
)
from src.utils import normalize_openai_base_url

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
    "anthropic-beta": "context-1m-2025-08-07",
}

_WEB_SEARCH_TOOL = {
    "type": "web_search_20250305",
    "name": "web_search",
    "max_uses": 10,
}


def _claude_headers(api_key: str) -> dict[str, str]:
    """Build headers for Claude proxy: Bearer auth + beta flags."""
    return {
        **_CLAUDE_HEADERS,
        "Authorization": f"Bearer {api_key}",
    }


@dataclass(frozen=True)
class Providers:
    gpt: Any
    gemini: Any
    claude: Any
    claude_thinking: Any
    claude_websearch: Any
    grok: Any


def _build_gpt() -> ChatOpenAI:
    return ChatOpenAI(
        api_key=os.getenv("OPENAI_API_KEY", DEFAULT_OPENAI_API_KEY),
        base_url=normalize_openai_base_url(
            os.getenv("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL),
        ),
        model=os.getenv("OPENAI_CHAT_MODEL_ID", DEFAULT_OPENAI_MODEL),
        temperature=0,
        max_tokens=16384,
        default_headers=_CLEAN_HEADERS,
    )


def _build_gemini(gpt_fallback: ChatOpenAI) -> ChatOpenAI:
    base_url = os.getenv("GEMINI_BASE_URL")
    api_key = os.getenv("GEMINI_API_KEY")
    if not (base_url and api_key):
        return gpt_fallback

    model = os.getenv("GEMINI_MODEL_ID", DEFAULT_GEMINI_MODEL)
    primary = ChatOpenAI(
        api_key=api_key,
        base_url=normalize_openai_base_url(base_url),
        model=model,
        temperature=0,
        max_tokens=16384,
        default_headers=_CLEAN_HEADERS,
    )
    raw = os.getenv(GEMINI_FALLBACKS_ENV, "")
    env_models = [m.strip() for m in raw.split(",") if m.strip()]
    all_models = list(dict.fromkeys([model, *env_models, *DEFAULT_GEMINI_FALLBACK_MODELS]))
    fallback_models = [m for m in all_models if m != model]

    if not fallback_models:
        return primary

    fallbacks = [
        ChatOpenAI(
            api_key=api_key,
            base_url=normalize_openai_base_url(base_url),
            model=m,
            temperature=0,
            max_tokens=16384,
            default_headers=_CLEAN_HEADERS,
        )
        for m in fallback_models
    ]
    return primary.with_fallbacks(fallbacks)


def _build_claude(gpt_fallback: ChatOpenAI) -> Any:
    base_url = os.getenv("CLAUDE_BASE_URL")
    api_key = os.getenv("CLAUDE_API_KEY")
    if not (base_url and api_key):
        return gpt_fallback

    return ChatAnthropic(
        anthropic_api_key="bearer-via-header",
        anthropic_api_url=base_url.rstrip("/"),
        model_name=os.getenv("CLAUDE_MODEL", DEFAULT_CLAUDE_MODEL),
        temperature=0,
        max_tokens=32768,
        max_retries=3,
        timeout=600,
        default_headers=_claude_headers(api_key),
    )


def _build_claude_thinking(gpt_fallback: ChatOpenAI) -> Any:
    base_url = os.getenv("CLAUDE_BASE_URL")
    api_key = os.getenv("CLAUDE_API_KEY")
    if not (base_url and api_key):
        return gpt_fallback

    return ChatAnthropic(
        anthropic_api_key="bearer-via-header",
        anthropic_api_url=base_url.rstrip("/"),
        model_name=os.getenv("CLAUDE_MODEL", DEFAULT_CLAUDE_MODEL),
        temperature=1,  # required for thinking
        max_tokens=32768,
        max_retries=3,
        timeout=900,
        thinking={"type": "adaptive"},
        default_headers=_claude_headers(api_key),
    )


def _build_claude_websearch(gpt_fallback: ChatOpenAI) -> Any:
    """Claude with server-side web_search."""
    base_url = os.getenv("CLAUDE_BASE_URL")
    api_key = os.getenv("CLAUDE_API_KEY")
    if not (base_url and api_key):
        return gpt_fallback

    claude = ChatAnthropic(
        anthropic_api_key="bearer-via-header",
        anthropic_api_url=base_url.rstrip("/"),
        model_name=os.getenv("CLAUDE_MODEL", DEFAULT_CLAUDE_MODEL),
        temperature=0,
        max_tokens=32768,
        max_retries=3,
        timeout=900,
        default_headers=_claude_headers(api_key),
    )
    return claude.bind(tools=[_WEB_SEARCH_TOOL])


def _build_grok(gpt_fallback: ChatOpenAI) -> ChatOpenAI:
    base_url = os.getenv("GROK_BASE_URL")
    api_key = os.getenv("GROK_API_KEY")
    if not (base_url and api_key):
        return gpt_fallback

    return ChatOpenAI(
        api_key=api_key,
        base_url=normalize_openai_base_url(base_url),
        model=os.getenv("GROK_MODEL_ID", DEFAULT_GROK_MODEL),
        temperature=0,
        max_tokens=16384,
        streaming=True,
        default_headers=_CLEAN_HEADERS,
    )


def build_providers() -> Providers:
    gpt = _build_gpt()
    return Providers(
        gpt=gpt,
        gemini=_build_gemini(gpt),
        claude=_build_claude(gpt),
        claude_thinking=_build_claude_thinking(gpt),
        claude_websearch=_build_claude_websearch(gpt),
        grok=_build_grok(gpt),
    )
