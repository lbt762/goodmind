"""Runtime tools for the transactional workspace blackboard."""

from __future__ import annotations

from typing import Any

from src.context import ContextPacketBuilder
from src.ports.workspace_store import WorkspaceStorePort
from src.workspace.state import PatchResult, WorkspacePatch, WorkspaceState

DEFAULT_SESSION_MAX_READS = 6
DEFAULT_SESSION_MAX_WRITES = 4
SESSION_HARD_MAX_READS = 12
SESSION_HARD_MAX_WRITES = 8
_STAGE_SESSION_BUDGETS: dict[str, tuple[int, int]] = {
    "controller": (3, 1),
    "configure": (4, 2),
    "configuration_patch": (4, 2),
    "revise_configuration": (4, 2),
    "generate_query": (6, 4),
    "generate_queries": (6, 4),
    "write_report": (6, 4),
    "write_reports": (6, 4),
    "report_depth_gate": (4, 2),
    "report_augment": (6, 4),
    "deep_analysis": (6, 4),
    "analyze": (6, 4),
    "draft": (8, 5),
    "verify": (6, 4),
    "verify_draft": (6, 4),
    "review": (6, 4),
    "finalize": (8, 5),
    "coverage_audit": (4, 2),
    "markdown": (8, 5),
}


def session_budget_for_stage(stage: str) -> dict[str, int]:
    reads, writes = _STAGE_SESSION_BUDGETS.get(
        str(stage or ""),
        (DEFAULT_SESSION_MAX_READS, DEFAULT_SESSION_MAX_WRITES),
    )
    return {
        "max_reads": min(max(1, int(reads)), SESSION_HARD_MAX_READS),
        "max_writes": min(max(1, int(writes)), SESSION_HARD_MAX_WRITES),
    }


async def read_blackboard(
    store: WorkspaceStorePort,
    run_id: str,
    *,
    purpose: str = "agent",
    filters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Read the latest workspace and return a bounded context packet."""
    filters = filters or {}
    workspace = await store.get_snapshot(run_id)
    packet = ContextPacketBuilder(workspace).build(str(filters.get("stage") or purpose) if filters else purpose)
    packet["workspace_version"] = int(workspace.get("version", 0) or 0)
    session_id = str(filters.get("session_id") or "")
    if session_id:
        session = await store.record_session_read(
            run_id,
            session_id,
            workspace_version=packet["workspace_version"],
            memory_update=filters.get("memory_update")
            if isinstance(filters.get("memory_update"), dict)
            else None,
        )
        packet["session"] = _session_brief(session)
    if filters.get("include_snapshot"):
        packet["snapshot"] = workspace
    return packet


async def submit_workspace_patch(
    store: WorkspaceStorePort,
    run_id: str,
    patch: WorkspacePatch,
    *,
    expected_version: int | None = None,
) -> PatchResult:
    """Submit a workspace patch through the transactional store."""
    return await store.apply_patch(
        run_id,
        patch,
        expected_version=expected_version,
    )


async def begin_workspace_session(
    store: WorkspaceStorePort,
    run_id: str,
    *,
    agent: str,
    stage: str,
    lock_scope: str,
    session_id: str | None = None,
    task_brief: str = "",
    working_memory: dict[str, Any] | None = None,
    max_reads: int | None = None,
    max_writes: int | None = None,
) -> dict[str, Any]:
    budget = session_budget_for_stage(stage)
    return await store.begin_session(
        run_id,
        agent=agent,
        stage=stage,
        lock_scope=lock_scope,
        session_id=session_id,
        task_brief=task_brief,
        working_memory=working_memory,
        max_reads=max_reads if max_reads is not None else budget["max_reads"],
        max_writes=max_writes if max_writes is not None else budget["max_writes"],
    )


async def submit_session_patch(
    store: WorkspaceStorePort,
    run_id: str,
    session_id: str,
    patch: WorkspacePatch,
    *,
    expected_version: int | None = None,
) -> PatchResult:
    return await store.apply_session_patch(
        run_id,
        session_id,
        patch,
        expected_version=expected_version,
    )


async def update_session_memory(
    store: WorkspaceStorePort,
    run_id: str,
    session_id: str,
    memory_update: dict[str, Any],
) -> dict[str, Any]:
    return await store.update_session_memory(run_id, session_id, memory_update)


async def end_workspace_session(
    store: WorkspaceStorePort,
    run_id: str,
    session_id: str,
    *,
    status: str = "completed",
) -> None:
    await store.end_session(run_id, session_id, status=status)


def get_workspace_store(config: dict[str, Any]) -> WorkspaceStorePort | None:
    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    return configurable.get("workspace_store")


def get_run_id(config: dict[str, Any], workspace: WorkspaceState | None = None) -> str:
    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    if configurable.get("thread_id"):
        return str(configurable["thread_id"])
    if workspace:
        return str(workspace.get("run", {}).get("run_id", ""))
    return ""


async def latest_workspace_from_config(
    config: dict[str, Any],
    fallback: WorkspaceState,
) -> WorkspaceState:
    store = get_workspace_store(config)
    run_id = get_run_id(config, fallback)
    if store and run_id:
        return await store.get_snapshot(run_id)
    return fallback


def _session_brief(session: dict[str, Any]) -> dict[str, Any]:
    return {
        "session_id": session.get("session_id", ""),
        "agent": session.get("agent", ""),
        "stage": session.get("stage", ""),
        "lock_scope": session.get("lock_scope", ""),
        "task_brief": session.get("task_brief", ""),
        "working_memory": session.get("working_memory", {}),
        "last_seen_version": session.get("last_seen_version", 0),
        "last_sequence": session.get("last_sequence", 0),
        "read_count": session.get("read_count", 0),
        "write_count": session.get("write_count", 0),
        "max_reads": session.get("max_reads", 0),
        "max_writes": session.get("max_writes", 0),
    }

