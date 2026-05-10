"""Base agent infrastructure — node factory using RunnableConfig.

All agent nodes follow the same pattern:
  1. Extract providers/logger from RunnableConfig
  2. Load role config + prompt template
  3. Format prompt with state variables
  4. Call LLM via roles.get_llm()
  5. Extract text and optionally track reasoning chain

This module encodes the pattern once via make_simple_node().
"""

from __future__ import annotations

from typing import Any, Callable

from langchain_core.runnables import RunnableConfig

from src.cot import ainvoke_with_private_cot
from src.project import get_prompt, get_role_config
from src.roles import get_llm
from src.utils import (
    build_messages,
    extract_text_from_response,
)

StateMapper = Callable[[Any], dict[str, str]]


def make_simple_node(
    role: str,
    prompt_name: str,
    state_mapper: StateMapper,
    output_key: str,
    *,
    track_chain: bool = False,
    extract_text: bool = True,
):
    """Factory: create a LangGraph node that reads dependencies from RunnableConfig.

    The generated node has signature (state, config: RunnableConfig) -> dict,
    which LangGraph calls automatically with the config passed to astream/ainvoke.
    """
    cfg = get_role_config(_role_config_name(role))

    async def _node(state: Any, config: RunnableConfig) -> dict[str, Any]:
        providers = config["configurable"]["providers"]
        llm = get_llm(providers, role)
        variables = state_mapper(state)
        prompt_text = get_prompt(prompt_name).format_map(variables)
        messages = build_messages(cfg["system"], prompt_text)

        resp = await ainvoke_with_private_cot(
            llm,
            messages,
            stage=role,
            agent=role,
            config=config,
            output_contract=f"produce {output_key}",
        )
        text = extract_text_from_response(resp.content) if extract_text else resp.content

        result: dict[str, Any] = {output_key: text}
        return result

    _node.__name__ = f"{role}_node"
    _node.__qualname__ = f"{role}_node"
    return _node


def _role_config_name(role: str) -> str:
    """Map ROLE_MAP keys to project.yaml role config names."""
    _DIRECT = {
        "deep_analysis": "deep_analyst",
        "planner": "planner",
        "self_refiner": "planner",
        "verifier": "verifier",
        "technical_reviewer": "technical_reviewer",
        "product_reviewer": "product_reviewer",
        "finalizer": "finalizer",
        "markdown_writer": "markdown_writer",
    }
    if role in _DIRECT:
        return _DIRECT[role]
    for prefix in ("engineering", "product", "trend", "risk"):
        if role.startswith(prefix):
            return f"{prefix}_researcher"
    return role
