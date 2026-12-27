"""Transactional workspace blackboard persistence port."""

from __future__ import annotations

from typing import Any, Protocol

from src.workspace.state import PatchResult, WorkspacePatch, WorkspaceState


class WorkspaceStorePort(Protocol):
    async def init_run(
        self,
        run_id: str,
        user_id: str,
        workspace: WorkspaceState,
    ) -> None:
        """Create or replace the initial workspace snapshot for a run."""
        ...

    async def resume_run(
        self,
        run_id: str,
        user_id: str,
        workspace: WorkspaceState,
    ) -> int:
        """Restore a checkpoint with a fresh version and retain events and sessions."""
        ...

    async def update_snapshot(
        self,
        run_id: str,
        workspace: WorkspaceState,
        *,
        status: str | None = None,
    ) -> None:
        """Update the run snapshot without deleting events or sessions."""
        ...

    async def get_snapshot(self, run_id: str) -> WorkspaceState:
        """Return the latest workspace snapshot."""
        ...

    async def begin_session(
        self,
        run_id: str,
        *,
        agent: str,
        stage: str,
        lock_scope: str,
        session_id: str | None = None,
        task_brief: str = "",
        working_memory: dict[str, Any] | None = None,
        max_reads: int = 6,
        max_writes: int = 4,
    ) -> dict[str, Any]:
        """Open a workspace session and acquire its write lock scope."""
        ...

    async def get_session(
        self,
        run_id: str,
        session_id: str,
    ) -> dict[str, Any]:
        """Return one workspace session, including working memory."""
        ...

    async def record_session_read(
        self,
        run_id: str,
        session_id: str,
        *,
        workspace_version: int,
        memory_update: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record a blackboard observation and return updated session memory."""
        ...

    async def update_session_memory(
        self,
        run_id: str,
        session_id: str,
        memory_update: dict[str, Any],
    ) -> dict[str, Any]:
        """Merge session working-memory fields without applying a patch."""
        ...

    async def apply_session_patch(
        self,
        run_id: str,
        session_id: str,
        patch: WorkspacePatch,
        *,
        expected_version: int | None = None,
    ) -> PatchResult:
        """Apply one sequenced patch through an active workspace session."""
        ...

    async def end_session(
        self,
        run_id: str,
        session_id: str,
        *,
        status: str = "completed",
    ) -> None:
        """Close a workspace session and release its lock scope."""
        ...

    async def apply_patch(
        self,
        run_id: str,
        patch: WorkspacePatch,
        *,
        expected_version: int | None = None,
    ) -> PatchResult:
        """Apply one workspace patch transactionally."""
        ...

    async def list_events(
        self,
        run_id: str,
        *,
        after_version: int = 0,
    ) -> list[dict[str, Any]]:
        """Return committed patch events after a workspace version."""
        ...

