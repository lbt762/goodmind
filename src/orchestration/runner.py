"""Reusable workspace-aware stage runners."""

from __future__ import annotations

import asyncio
import inspect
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
from src.security import sanitize_error
from src.utils import await_with_hard_timeout, stage_fallback_timeout_seconds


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
        try:
            result = fn(flat, config)
            if inspect.isawaitable(result):
                timeout = _stage_timeout_seconds(name, config)
                result = await await_with_hard_timeout(
                    result,
                    timeout,
                    operation=f"{name} stage",
                )
            if not isinstance(result, dict):
                raise TypeError(
                    f"stage '{name}' returned {type(result).__name__}; expected a mapping"
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # A single malformed provider response or optional adapter must
            # not tear down the whole LangGraph stream.  Return a conservative
            # stage-shaped update; the controller sees the unchanged quality
            # signals and can retry within its bounded iteration budget.
            configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
            configurable = configurable if isinstance(configurable, dict) else {}
            logger = configurable.get("logger")
            message = f"{type(exc).__name__}: {sanitize_error(exc)}"[:700]
            if logger and hasattr(logger, "log_event"):
                try:
                    logger.log_event(
                        name,
                        "error",
                        message="stage failed; committed a resumable degraded update",
                        error=message,
                    )
                except Exception:
                    pass
            result = _degraded_stage_update(name, flat, message)
        committed = await commit_update(state, config, result, node=name)
        update = consume_pending_selections(committed, config)
        update.update(complete_action({**committed, **update}, complete_as or name))
        return await sync_runtime_update(committed, config, update)

    _node.__name__ = f"{name}_native_workspace_node"
    return _node


def _stage_timeout_seconds(name: str, config: RunnableConfig) -> float:
    """Resolve a bounded wall-clock budget for ordinary flat stages."""
    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    configurable = configurable if isinstance(configurable, dict) else {}
    overrides = configurable.get("stage_timeout_seconds")
    explicit: Any | None = None
    if isinstance(overrides, dict):
        explicit = overrides.get(name) or overrides.get(str(name).lower())
    elif overrides is not None:
        explicit = overrides
    return stage_fallback_timeout_seconds(name, explicit)


def _degraded_stage_update(
    name: str,
    flat: dict[str, Any],
    error: str,
) -> dict[str, Any]:
    """Build a shape-safe update after an unexpected flat-stage exception."""
    diagnostics = [{
        "stage": str(name),
        "status": "error",
        "error": str(error)[:700],
        "degraded": True,
    }]
    result: dict[str, Any] = {
        "messages": [{
            "role": "stage",
            "stage": str(name),
            "content": f"{name} failed and was recorded for retry: {error[:500]}",
            "degraded": True,
        }],
    }
    if name == "search":
        result.update({
            "sources": [],
            "evidence_table": [],
            "search_diagnostics": diagnostics,
        })
    elif name == "meta_planner":
        result.update({"perspectives": [], "review_angles": [], "interactions": []})
    elif name == "generate_query":
        result["queries"] = []
    elif name == "url_verify":
        # Preserve the existing pool; the next controller pass can retry URL
        # verification without silently deleting evidence.
        existing = flat.get("evidence_table", [])
        result["evidence_table"] = (
            list(existing) if isinstance(existing, (list, tuple)) else []
        )
    elif name == "deep_analysis":
        result["deep_analysis"] = ""
    elif name == "draft":
        try:
            from src.agents.planner import _build_deterministic_draft
            result["draft"] = _build_deterministic_draft(
                flat,
                failure_reason=error,
            )
        except Exception:
            result["draft"] = ""
    return result
