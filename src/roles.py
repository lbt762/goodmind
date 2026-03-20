"""Role-to-provider mapping — edit this file to change which model handles which role.

Provider values: "gpt" | "gemini" | "claude" | "claude_thinking" | "claude_websearch" | "grok"
API keys and model IDs are configured in .env (see .env.example).

RECOMMENDED MODEL TYPES PER ROLE
─────────────────────────────────
Each role has different demands. When replacing models, pick providers
that match the capability profile:

  engineering_query / engineering_report
    Needs: strong reasoning, long-context analysis
    Best:  Claude, GPT    Why: citation coverage analysis, evidence chain architecture

  product_query / product_report
    Needs: creativity + structured output
    Best:  Gemini, Claude  Why: quantitative data extraction, structured information

  trend_query / trend_report
    Needs: real-time web knowledge
    Best:  Grok, Gemini    Why: tracking latest multi-agent architectures

  risk_query / risk_report
    Needs: precision, critical thinking
    Best:  GPT, Claude     Why: identifying self-referential loops, failure modes

  deep_analysis
    Needs: STRONGEST reasoning — cross-referencing + contradiction detection
    Best:  Claude thinking  Why: comparing 4 reports for contradictions requires
           deep multi-step reasoning; thinking mode provides explicit chain-of-thought

  planner
    Needs: strong synthesis + long context
    Best:  Claude, GPT (high-tier)
    Why:   must integrate 4 research reports into a coherent plan

  self_refiner
    Needs: fast model for self-critique
    Best:  GPT             Why: one-round critique doesn't need strongest reasoning

  verifier
    Needs: careful claim-level checking with evidence cross-reference
    Best:  GPT             Why: systematic claim-by-claim verification

  technical_reviewer
    Needs: deep critical analysis of the draft
    Best:  Claude thinking  Why: challenging technical proposals requires deep reasoning

  product_reviewer / finalizer / markdown_writer
    Needs: standard instruction following
    Best:  Gemini / GPT    Why: structured output, not heavy reasoning
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Any

    from src.agents.providers import Providers

# fmt: off
ROLE_MAP: dict[str, str] = {
    # ── Stage 1 — Query generation (4 parallel) ──────────────
    "engineering_query":    "claude",            # Engineering query
    "product_query":        "gemini",            # Product / UX query
    "trend_query":          "grok",              # Trend / frontier query
    "risk_query":           "gpt",               # Risk & compliance query

    # ── Stage 3 — Report writing (4 parallel, merged brief+spec) ──
    "engineering_report":   "claude_websearch",  # Engineering report + live web search
    "product_report":       "gemini",            # Product report
    "trend_report":         "grok",              # Trend report (brief only)
    "risk_report":          "gpt",               # Risk report (avoid Claude concurrency with engineering_report)

    # ── Stage 4 — Deep analysis ──────────────────────────────
    "deep_analysis":        "claude_thinking",   # Cross-reference with deep reasoning

    # ── Stage 5 — Planning + Self-Refine ──────────────────────
    "planner":              "claude",            # Draft plan synthesis
    "self_refiner":         "gpt",               # Draft self-critique (fast)

    # ── Stage 6 — Verification ────────────────────────────────
    "verifier":             "gpt",               # Claim-level evidence verification

    # ── Stage 7 — Review (2 parallel) ────────────────────────
    "technical_reviewer":   "claude_thinking",   # Technical critique with deep reasoning
    "product_reviewer":     "gemini",            # Product / UX critique

    # ── Stage 8 — Final output ───────────────────────────────
    "finalizer":            "gpt",               # Structured JSON metadata (short fields only)
    "markdown_writer":      "claude",            # Markdown rendering
}
# fmt: on


def get_llm(providers: Providers, role: str) -> Any:
    """Return the LLM instance assigned to *role* in ROLE_MAP."""
    provider_name = ROLE_MAP.get(role)
    if provider_name is None:
        raise ValueError(f"Unknown role: {role!r}")
    llm = getattr(providers, provider_name, None)
    if llm is None:
        raise ValueError(f"Unknown provider: {provider_name!r}")
    return llm
