"""PostgreSQL run store — durably persists run metadata across restarts."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from src.ports.run_store import RunRecord


class PgRunStore:
    def __init__(self, pool, user_id: str) -> None:
        self._pool = pool
        self._user_id = user_id

    async def create(self, run: RunRecord) -> None:
        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO runs(id, user_id, status, topic, constraints)
                VALUES ($1, $2, $3, $4, $5)
                """,
                run.run_id, run.user_id, run.status,
                run.topic, run.constraints,
            )

    async def set_status(
        self,
        run_id: str,
        status: str,
        result: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        result_json = json.dumps(result, ensure_ascii=False) if result else None
        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE runs
                SET status=$2, result=$3::jsonb, error=$4,
                    updated_at=now()
                WHERE id=$1 AND user_id=$5
                """,
                run_id, status, result_json, error, self._user_id,
            )

    async def get(self, run_id: str) -> RunRecord | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM runs WHERE id=$1 AND user_id=$2",
                run_id, self._user_id,
            )
        if row is None:
            return None
        return _row_to_record(row)

    async def list(self, limit: int = 20) -> list[RunRecord]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM runs WHERE user_id=$1 "
                "ORDER BY created_at DESC LIMIT $2",
                self._user_id, limit,
            )
        return [_row_to_record(r) for r in rows]


def _row_to_record(row) -> RunRecord:
    result = None
    if row["result"]:
        result = json.loads(row["result"]) if isinstance(row["result"], str) else dict(row["result"])
    created_at = row["created_at"]
    if isinstance(created_at, str):
        created_at = datetime.fromisoformat(created_at)
    return RunRecord(
        run_id=row["id"],
        user_id=str(row["user_id"]),
        status=row["status"],
        topic=row["topic"] or "",
        constraints=row["constraints"] or "",
        created_at=created_at,
        result=result,
        error=row["error"],
    )
