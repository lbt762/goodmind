"""Reusable workspace-aware stage runners."""

from __future__ import annotations

import asyncio
from typing import Any, Callable, TypedDict

from langchain_core.runnables import RunnableConfig

from src.model_selection import consume_pending_selections
from src.workspace.commit import (
    attach_workspace,
    commit_update,
    latest_state,
    sync_runtime_update,
)
from src.workspace.runtime import complete_action, node_input_state
from src.workspace.state import WorkspacePatch, WorkspaceState


class AgentPatchResult(TypedDict, total=False):
    """Patch-only result shape for new agents."""

    patches: list[WorkspacePatch]


def make_flat_stage_runner(
    name: str,
    fn: Callable[..., Any],
    *,
    complete_as: str | None = None,
) -> Callable[[WorkspaceState, RunnableConfig], Any]:
    async def _node(state: WorkspaceState, config: RunnableConfig) -> dict[str, Any]:
        state = await latest_state(state, config)
        attach_workspace(config, state)
        flat = node_input_state(state)
        result = fn(flat, config)
        if asyncio.iscoroutine(result):
            result = await result
        result = result or {}
        committed = await commit_update(state, config, result, node=name)
        update = consume_pending_selections(committed, config)
        update.update(complete_action({**committed, **update}, complete_as or name))
        return await sync_runtime_update(committed, config, update)

    _node.__name__ = f"{name}_native_workspace_node"
    return _node
