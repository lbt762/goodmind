"""RunStorePort — abstract interface for run/task persistence.

Legacy task persistence port retained for older integrations across process
restarts. CLI runtime primarily uses RunLogger and WorkspaceStore.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol


@dataclass
class RunRecord:
    run_id: str
    user_id: str
    status: str               # queued | running | completed | failed
    topic: str
    constraints: str
    created_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc),
    )
    result: dict[str, Any] | None = None
    error: str | None = None


class RunStorePort(Protocol):
    async def create(self, run: RunRecord) -> None:
        """Persist a new run record (status=queued)."""
        ...

    async def set_status(
        self,
        run_id: str,
        status: str,
        result: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        """Update run status and optionally set result/error."""
        ...

    async def get(self, run_id: str) -> RunRecord | None:
        """Return run by ID, or None if not found."""
        ...

    async def list(self, limit: int = 20) -> list[RunRecord]:
        """List most recent runs, newest first."""
        ...
