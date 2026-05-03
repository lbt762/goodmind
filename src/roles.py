"""Role-to-provider mapping — tag-based matching with backward-compatible API.

This module bridges the legacy ROLE_MAP (role → provider name) with the new
tag-based ProviderRegistry. The `get_llm()` function is the only public API
that existing nodes use — its signature is unchanged.

In v2 (dynamic perspectives), this module will be removed entirely.
Nodes will receive their LLM instance via the perspective dict or stage_needs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.agents.providers import Providers

# Legacy role → provider name mapping.
# Kept for backward compatibility; new code should use tag matching via
# ProviderRegistry.get_for_stage() or match_provider() instead.
# fmt: off
ROLE_MAP: dict[str, str] = {
    "engineering_query":    "claude",
    "product_query":        "gemini",
    "trend_query":          "grok",
    "risk_query":           "gpt",
    "engineering_report":   "claude_websearch",
    "product_report":       "gemini",
    "trend_report":         "grok",
    "risk_report":          "gpt",
    "deep_analysis":        "claude_thinking",
    "planner":              "claude",
    "self_refiner":         "gpt",
    "verifier":             "gpt",
    "technical_reviewer":   "claude_thinking",
    "product_reviewer":     "gemini",
    "finalizer":            "gpt",
    "markdown_writer":      "claude",
}
# fmt: on


def get_llm(providers: Providers, role: str) -> Any:
    """Return the LLM instance assigned to *role*.

    Lookup order:
    1. ROLE_MAP → provider name → getattr(providers, name)
    2. If not found, fall back to providers.gpt
    """
    provider_name = ROLE_MAP.get(role)
    if provider_name is None:
        raise ValueError(f"Unknown role: {role!r}")
    llm = getattr(providers, provider_name, None)
    if llm is None:
        return providers.gpt
    return llm
