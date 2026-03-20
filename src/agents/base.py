"""Base agent infrastructure — node factories that eliminate boilerplate.

All agent nodes follow the same pattern:
  1. Load role config + prompt template from project.yaml
  2. Format prompt with state variables
  3. Call LLM via roles.get_llm()
  4. Extract text from response (handling thinking model output)
  5. Optionally track reasoning chain steps

This module provides factories that encode this pattern once, so individual
agent files only declare *what* varies (role name, prompt name, state mappings).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

from langchain_core.messages import HumanMessage

if TYPE_CHECKING:
    from src.agents.providers import Providers
    from src.graph import PipelineState
    from src.reasoning_chain import ReasoningChain

from src.project import get_prompt, get_role_config
from src.roles import get_llm
from src.utils import (
    build_messages,
    extract_evidence_ids,
    extract_text_from_response,
    format_evidence_table,
)

# Type alias for the prompt-variable builder function
StateMapper = Callable[["PipelineState"], dict[str, str]]


def _invoke_with_chain(
    chain: "ReasoningChain | None",
    node_name: str,
    text: str,
    pre_label: str = "",
) -> None:
    """Log reasoning chain steps if chain tracking is active."""
    if chain is None:
        return
    eids = extract_evidence_ids(text)
    word_count = len(text.split())
    chain.add_step(
        node_name, "synthesize", "LLM response",
        f"{word_count} words, {len(eids)} citations",
        evidence_ids=eids,
    )


def make_simple_node(
    role: str,
    prompt_name: str,
    state_mapper: StateMapper,
    output_key: str,
    *,
    track_chain: bool = False,
    extract_text: bool = True,
):
    """Factory: create an async node that formats a prompt, calls LLM, returns text.

    Args:
        role: Key in ROLE_MAP (e.g. "planner", "verifier")
        prompt_name: Key in prompts.yaml (e.g. "draft", "verify")
        state_mapper: Function that extracts prompt variables from PipelineState
        output_key: State key to write the result into
        track_chain: Whether to log reasoning chain steps
        extract_text: Whether to run extract_text_from_response on the result
    """
    cfg = get_role_config(_role_config_name(role))

    async def _node(
        state: "PipelineState", providers: Providers,
    ) -> dict[str, Any]:
        llm = get_llm(providers, role)
        variables = state_mapper(state)
        prompt_text = get_prompt(prompt_name).format_map(variables)
        messages = build_messages(cfg["system"], prompt_text)

        chain = state.get("reasoning_chain") if track_chain else None
        if chain:
            chain.add_step(role, "query", output_key, f"Generating {output_key}")

        resp = await llm.ainvoke(messages)
        text = extract_text_from_response(resp.content) if extract_text else resp.content

        if chain:
            _invoke_with_chain(chain, role, text)

        return {output_key: text}

    _node.__name__ = f"{role}_node"
    _node.__qualname__ = f"{role}_node"
    return _node


def _role_config_name(role: str) -> str:
    """Map ROLE_MAP keys to project.yaml role config names.

    ROLE_MAP uses keys like 'engineering_query', 'engineering_report', 'planner'.
    project.yaml uses 'engineering_researcher', 'planner', etc.
    """
    # Direct matches (planner, verifier, etc.)
    _DIRECT = {
        "deep_analysis": "deep_analyst",
        "planner": "planner",
        "self_refiner": "planner",  # shares planner config
        "verifier": "verifier",
        "technical_reviewer": "technical_reviewer",
        "product_reviewer": "product_reviewer",
        "finalizer": "finalizer",
        "markdown_writer": "markdown_writer",
    }
    if role in _DIRECT:
        return _DIRECT[role]
    # Researcher roles: engineering_query -> engineering_researcher
    for prefix in ("engineering", "product", "trend", "risk"):
        if role.startswith(prefix):
            return f"{prefix}_researcher"
    return role
