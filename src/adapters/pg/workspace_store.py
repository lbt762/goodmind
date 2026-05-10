"""PostgreSQL transactional workspace store."""

from __future__ import annotations

import json
import uuid
from typing import Any

from src.cot import contains_private_cot, scrub_private_cot
from src.evidence_highlight import scrub_highlight_tags
from src.utils import json_safe
from src.workspace.blackboard import DEFAULT_SESSION_MAX_READS, DEFAULT_SESSION_MAX_WRITES
from src.workspace.reducer import apply_workspace_patch
from src.workspace.state import PatchResult, WorkspacePatch, WorkspaceState

_FINAL_SESSION_STATUSES = {"completed", "failed", "cancelled"}
_SESSION_MEMORY_KEYS = {
    "current_goal",
    "observations",
    "decisions",
    "changes_made",
    "open_questions",
    "next_intent",
}


def _scrub_workspace_value(value: Any) -> tuple[Any, list[str]]:
    clean, warnings = scrub_private_cot(value)
    clean, highlight_warnings = scrub_highlight_tags(clean)
    return clean, [*warnings, *highlight_warnings]


class PgWorkspaceStore:
    def __init__(self, *, pool: Any, user_id: str) -> None:
        self.pool = pool
        self.user_id = user_id

    async def init_run(
        self,
        run_id: str,
        user_id: str,
        workspace: WorkspaceState,
    ) -> None:
        owner = user_id or self.user_id
        snapshot, _warnings = _scrub_workspace_value(dict(workspace))
        snapshot = json_safe(snapshot)
        snapshot["version"] = int(snapshot.get("version", 0) or 0)
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(
                    """
                    DELETE FROM workspace_events
                    WHERE run_id = $1 AND user_id = $2::uuid
                    """,
                    run_id,
                    owner,
                )
                await conn.execute(
                    """
                    DELETE FROM workspace_sessions
                    WHERE run_id = $1 AND user_id = $2::uuid
                    """,
                    run_id,
                    owner,
                )
                await conn.execute(
                    """
                    INSERT INTO workspace_runs
                    (run_id, user_id, version, snapshot, status, updated_at)
                    VALUES ($1, $2::uuid, $3, $4::jsonb, $5, now())
                    ON CONFLICT (run_id) DO UPDATE SET
                        version = EXCLUDED.version,
                        snapshot = EXCLUDED.snapshot,
                        status = EXCLUDED.status,
                        updated_at = now()
                    WHERE workspace_runs.user_id = EXCLUDED.user_id
                    """,
                    run_id,
                    owner,
                    snapshot["version"],
                    json.dumps(snapshot, ensure_ascii=False),
                    snapshot.get("run", {}).get("status", "initialized"),
                )

    async def update_snapshot(
        self,
        run_id: str,
        workspace: WorkspaceState,
        *,
        status: str | None = None,
    ) -> None:
        snapshot, _warnings = _scrub_workspace_value(dict(workspace))
        snapshot = json_safe(snapshot)
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT version
                FROM workspace_runs
                WHERE run_id = $1 AND user_id = $2::uuid
                """,
                run_id,
                self.user_id,
            )
            if row is None:
                raise KeyError(f"workspace run not found: {run_id}")
            version = int(snapshot.get("version", row["version"]) or row["version"])
            snapshot["version"] = version
            await conn.execute(
                """
                UPDATE workspace_runs
                SET version = $1, snapshot = $2::jsonb, status = $3, updated_at = now()
                WHERE run_id = $4 AND user_id = $5::uuid
                """,
                version,
                json.dumps(snapshot, ensure_ascii=False),
                status or snapshot.get("run", {}).get("status", "running"),
                run_id,
                self.user_id,
            )

    async def get_snapshot(self, run_id: str) -> WorkspaceState:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT snapshot
                FROM workspace_runs
                WHERE run_id = $1 AND user_id = $2::uuid
                """,
                run_id,
                self.user_id,
            )
        if row is None:
            raise KeyError(f"workspace run not found: {run_id}")
        snapshot = row["snapshot"]
        if isinstance(snapshot, str):
            return json.loads(snapshot)
        return dict(snapshot)

    async def get_session(
        self,
        run_id: str,
        session_id: str,
    ) -> dict[str, Any]:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT session_id, agent, stage, lock_scope, status,
                       base_version, last_seen_version, last_sequence,
                       task_brief, working_memory, read_count, write_count,
                       max_reads, max_writes, created_at, updated_at, ended_at
                FROM workspace_sessions
                WHERE run_id = $1 AND user_id = $2::uuid AND session_id = $3
                """,
                run_id,
                self.user_id,
                session_id,
            )
        return _session_from_row(row)

    async def record_session_read(
        self,
        run_id: str,
        session_id: str,
        *,
        workspace_version: int,
        memory_update: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                session = await self._load_active_session(conn, run_id, session_id)
                if int(session.get("read_count", 0) or 0) >= int(session.get("max_reads", DEFAULT_SESSION_MAX_READS) or DEFAULT_SESSION_MAX_READS):
                    raise ValueError(
                        f"session read budget exceeded: {session_id} "
                        f"({session.get('read_count')}/{session.get('max_reads')})"
                    )
                memory = _merge_session_memory(
                    session.get("working_memory", {}),
                    memory_update,
                    task_brief=str(session.get("task_brief") or ""),
                )
                read_count = int(session.get("read_count", 0) or 0) + 1
                await conn.execute(
                    """
                    UPDATE workspace_sessions
                    SET read_count = $1, last_seen_version = $2,
                        working_memory = $3::jsonb, updated_at = now()
                    WHERE run_id = $4 AND user_id = $5::uuid AND session_id = $6
                    """,
                    read_count,
                    int(workspace_version),
                    json.dumps(memory, ensure_ascii=False),
                    run_id,
                    self.user_id,
                    session_id,
                )
                return await self._load_active_session(conn, run_id, session_id)

    async def update_session_memory(
        self,
        run_id: str,
        session_id: str,
        memory_update: dict[str, Any],
    ) -> dict[str, Any]:
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                session = await self._load_active_session(conn, run_id, session_id)
                memory = _merge_session_memory(
                    session.get("working_memory", {}),
                    memory_update,
                    task_brief=str(session.get("task_brief") or ""),
                )
                await conn.execute(
                    """
                    UPDATE workspace_sessions
                    SET working_memory = $1::jsonb, updated_at = now()
                    WHERE run_id = $2 AND user_id = $3::uuid AND session_id = $4
                    """,
                    json.dumps(memory, ensure_ascii=False),
                    run_id,
                    self.user_id,
                    session_id,
                )
                return await self._load_active_session(conn, run_id, session_id)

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
        max_reads: int = DEFAULT_SESSION_MAX_READS,
        max_writes: int = DEFAULT_SESSION_MAX_WRITES,
    ) -> dict[str, Any]:
        session_id = session_id or f"sess-{uuid.uuid4().hex[:12]}"
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                run = await conn.fetchrow(
                    """
                    SELECT version
                    FROM workspace_runs
                    WHERE run_id = $1 AND user_id = $2::uuid
                    FOR UPDATE
                    """,
                    run_id,
                    self.user_id,
                )
                if run is None:
                    raise KeyError(f"workspace run not found: {run_id}")
                existing = await conn.fetchrow(
                    """
                    SELECT session_id, agent, stage, lock_scope, status,
                           base_version, last_seen_version, last_sequence,
                           task_brief, working_memory, read_count, write_count,
                           max_reads, max_writes,
                           created_at, updated_at, ended_at
                    FROM workspace_sessions
                    WHERE run_id = $1 AND user_id = $2::uuid AND session_id = $3
                    """,
                    run_id,
                    self.user_id,
                    session_id,
                )
                if existing is not None:
                    session = _session_from_row(existing)
                    if session.get("status") == "active":
                        return session
                    raise ValueError(f"workspace session is not active: {session_id}")
                conflict = await conn.fetchrow(
                    """
                    SELECT session_id
                    FROM workspace_sessions
                    WHERE run_id = $1 AND user_id = $2::uuid
                      AND lock_scope = $3 AND status = 'active'
                    """,
                    run_id,
                    self.user_id,
                    lock_scope,
                )
                if conflict is not None:
                    raise ValueError(
                        f"lock_scope '{lock_scope}' is already held by session "
                        f"{conflict['session_id']}"
                    )
                version = int(run["version"])
                await conn.execute(
                    """
                    INSERT INTO workspace_sessions
                    (run_id, user_id, session_id, agent, stage, lock_scope, status,
                     base_version, last_seen_version, last_sequence,
                     task_brief, working_memory, read_count, write_count,
                     max_reads, max_writes)
                    VALUES ($1, $2::uuid, $3, $4, $5, $6, 'active', $7, $8, 0,
                            $9, $10::jsonb, 0, 0, $11, $12)
                    """,
                    run_id,
                    self.user_id,
                    session_id,
                    agent,
                    stage,
                    lock_scope,
                    version,
                    version,
                    task_brief,
                    json.dumps(_normalize_session_memory(
                        working_memory,
                        task_brief=task_brief,
                    ), ensure_ascii=False),
                    int(max_reads),
                    int(max_writes),
                )
                row = await conn.fetchrow(
                    """
                    SELECT session_id, agent, stage, lock_scope, status,
                           base_version, last_seen_version, last_sequence,
                           task_brief, working_memory, read_count, write_count,
                           max_reads, max_writes,
                           created_at, updated_at, ended_at
                    FROM workspace_sessions
                    WHERE run_id = $1 AND user_id = $2::uuid AND session_id = $3
                    """,
                    run_id,
                    self.user_id,
                    session_id,
                )
                return _session_from_row(row)

    async def apply_patch(
        self,
        run_id: str,
        patch: WorkspacePatch,
        *,
        expected_version: int | None = None,
    ) -> PatchResult:
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                return await self._apply_patch_in_transaction(
                    conn,
                    run_id,
                    patch,
                    expected_version=expected_version,
                    session_id=None,
                )

    async def apply_session_patch(
        self,
        run_id: str,
        session_id: str,
        patch: WorkspacePatch,
        *,
        expected_version: int | None = None,
    ) -> PatchResult:
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                return await self._apply_patch_in_transaction(
                    conn,
                    run_id,
                    patch,
                    expected_version=expected_version,
                    session_id=session_id,
                )

    async def _apply_patch_in_transaction(
        self,
        conn: Any,
        run_id: str,
        patch: WorkspacePatch,
        *,
        expected_version: int | None,
        session_id: str | None,
    ) -> PatchResult:
        if contains_private_cot(patch):
            return _rejected_patch_result(
                patch,
                run_id,
                "private CoT material cannot be written to the shared workspace",
                op="private_cot",
            )
        patch, _highlight_warnings = scrub_highlight_tags(patch)
        if session_id:
            session = await self._load_active_session(conn, run_id, session_id)
            if int(session.get("write_count", 0) or 0) >= int(session.get("max_writes", DEFAULT_SESSION_MAX_WRITES) or DEFAULT_SESSION_MAX_WRITES):
                return _rejected_patch_result(
                    patch,
                    run_id,
                    (
                        f"session write budget exceeded: {session_id} "
                        f"({session.get('write_count')}/{session.get('max_writes')})"
                    ),
                )
            sequence_error = _session_sequence_error(patch, session)
            if sequence_error:
                return _rejected_patch_result(patch, run_id, sequence_error)
            patch = dict(patch)
            patch["session_id"] = session_id
            patch["sequence"] = int(patch.get("sequence", 0) or 0)
            patch["base_version"] = int(
                patch.get("base_version", session["last_seen_version"]) or 0
            )
            patch["lock_scope"] = str(patch.get("lock_scope") or session["lock_scope"])
        else:
            lock_error = await self._legacy_lock_error(conn, run_id, patch)
            if lock_error:
                return _rejected_patch_result(patch, run_id, lock_error)

        row = await conn.fetchrow(
            """
            SELECT user_id, version, snapshot
            FROM workspace_runs
            WHERE run_id = $1 AND user_id = $2::uuid
            FOR UPDATE
            """,
            run_id,
            self.user_id,
        )
        if row is None:
            raise KeyError(f"workspace run not found: {run_id}")
        version = int(row["version"])
        if expected_version is not None and expected_version != version:
            return _rejected_patch_result(
                patch,
                run_id,
                f"version conflict: expected {expected_version}, found {version}",
                op="workspace_version",
            )
        snapshot = row["snapshot"]
        workspace: WorkspaceState = (
            json.loads(snapshot) if isinstance(snapshot, str) else dict(snapshot)
        )
        update = apply_workspace_patch(workspace, patch)
        next_workspace = _merge_patch_update(workspace, update)
        next_version = version + 1
        next_workspace["version"] = next_version
        next_workspace = json_safe(next_workspace)
        patch = json_safe(patch)
        result = json_safe(update["patch_history"][0])
        await conn.execute(
            """
            UPDATE workspace_runs
            SET version = $1, snapshot = $2::jsonb, status = $3, updated_at = now()
            WHERE run_id = $4 AND user_id = $5::uuid
            """,
            next_version,
            json.dumps(next_workspace, ensure_ascii=False),
            next_workspace.get("run", {}).get("status", "running"),
            run_id,
            self.user_id,
        )
        if session_id:
            next_memory = _memory_after_patch(
                session.get("working_memory", {}) if session else {},
                patch,
                result,
                task_brief=str(session.get("task_brief") or "") if session else "",
            )
            await conn.execute(
                """
                UPDATE workspace_sessions
                SET last_seen_version = $1, last_sequence = $2, write_count = $3,
                    working_memory = $4::jsonb, updated_at = now()
                WHERE run_id = $5 AND user_id = $6::uuid AND session_id = $7
                """,
                next_version,
                int(patch.get("sequence", 0) or 0),
                int(session.get("write_count", 0) or 0) + 1 if session else 1,
                json.dumps(next_memory, ensure_ascii=False),
                run_id,
                self.user_id,
                session_id,
            )
        await conn.execute(
            """
            INSERT INTO workspace_events
            (run_id, user_id, version, patch_id, author, session_id, sequence,
             base_version, lock_scope, patch, result)
            VALUES ($1, $2::uuid, $3, $4, $5, $6, $7, $8, $9, $10::jsonb, $11::jsonb)
            """,
            run_id,
            self.user_id,
            next_version,
            patch.get("patch_id", ""),
            patch.get("author", ""),
            patch.get("session_id", ""),
            patch.get("sequence"),
            patch.get("base_version"),
            patch.get("lock_scope", ""),
            json.dumps(patch, ensure_ascii=False),
            json.dumps(result, ensure_ascii=False),
        )
        return result

    async def _load_active_session(
        self,
        conn: Any,
        run_id: str,
        session_id: str,
    ) -> dict[str, Any]:
        row = await conn.fetchrow(
            """
            SELECT session_id, agent, stage, lock_scope, status, base_version,
                   last_seen_version, last_sequence, task_brief, working_memory,
                   read_count, write_count, max_reads, max_writes,
                   created_at, updated_at, ended_at
            FROM workspace_sessions
            WHERE run_id = $1 AND user_id = $2::uuid AND session_id = $3
            FOR UPDATE
            """,
            run_id,
            self.user_id,
            session_id,
        )
        if row is None:
            raise KeyError(f"workspace session not found: {session_id}")
        session = _session_from_row(row)
        if session.get("status") != "active":
            raise ValueError(f"workspace session is not active: {session_id}")
        return session

    async def _legacy_lock_error(
        self,
        conn: Any,
        run_id: str,
        patch: WorkspacePatch,
    ) -> str:
        lock_scope = str(patch.get("lock_scope") or "")
        session_id = str(patch.get("session_id") or "")
        if not lock_scope:
            return ""
        row = await conn.fetchrow(
            """
            SELECT session_id
            FROM workspace_sessions
            WHERE run_id = $1 AND user_id = $2::uuid
              AND lock_scope = $3 AND status = 'active'
            """,
            run_id,
            self.user_id,
            lock_scope,
        )
        if row is None or str(row["session_id"]) == session_id:
            return ""
        return (
            f"lock_scope '{lock_scope}' is held by active session "
            f"{row['session_id']}"
        )

    async def end_session(
        self,
        run_id: str,
        session_id: str,
        *,
        status: str = "completed",
    ) -> None:
        if status not in _FINAL_SESSION_STATUSES:
            raise ValueError(f"invalid session end status: {status}")
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE workspace_sessions
                SET status = $1, ended_at = now(), updated_at = now()
                WHERE run_id = $2 AND user_id = $3::uuid AND session_id = $4
                """,
                status,
                run_id,
                self.user_id,
                session_id,
            )

    async def list_events(
        self,
        run_id: str,
        *,
        after_version: int = 0,
    ) -> list[dict[str, Any]]:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT version, patch_id, author, session_id, sequence,
                       base_version, lock_scope, patch, result, created_at
                FROM workspace_events
                WHERE run_id = $1 AND user_id = $2::uuid AND version > $3
                ORDER BY version ASC
                """,
                run_id,
                self.user_id,
                after_version,
            )
        return [
            {
                "version": int(row["version"]),
                "patch_id": row["patch_id"],
                "author": row["author"],
                "session_id": row["session_id"] or "",
                "sequence": row["sequence"],
                "base_version": row["base_version"],
                "lock_scope": row["lock_scope"] or "",
                "patch": (
                    row["patch"] if isinstance(row["patch"], dict)
                    else json.loads(row["patch"])
                ),
                "result": (
                    row["result"] if isinstance(row["result"], dict)
                    else json.loads(row["result"])
                ),
                "created_at": row["created_at"].isoformat(),
            }
            for row in rows
        ]


def _merge_patch_update(
    workspace: WorkspaceState,
    update: dict[str, Any],
) -> WorkspaceState:
    merged: WorkspaceState = {**workspace, **update}  # type: ignore[assignment]
    if "patch_history" in update:
        merged["patch_history"] = [
            *(workspace.get("patch_history", []) or []),
            *(update.get("patch_history", []) or []),
        ]
    return merged


def _session_from_row(row: Any | None) -> dict[str, Any]:
    if row is None:
        raise KeyError("workspace session not found")
    return {
        "session_id": row["session_id"],
        "agent": row["agent"],
        "stage": row["stage"],
        "lock_scope": row["lock_scope"],
        "status": row["status"],
        "base_version": int(row["base_version"]),
        "last_seen_version": int(row["last_seen_version"]),
        "last_sequence": int(row["last_sequence"]),
        "task_brief": row["task_brief"],
        "working_memory": _decode_session_memory(row["working_memory"], task_brief=row["task_brief"]),
        "read_count": int(row["read_count"]),
        "write_count": int(row["write_count"]),
        "max_reads": int(row["max_reads"]),
        "max_writes": int(row["max_writes"]),
        "created_at": row["created_at"].isoformat() if row["created_at"] else "",
        "updated_at": row["updated_at"].isoformat() if row["updated_at"] else "",
        "ended_at": row["ended_at"].isoformat() if row["ended_at"] else "",
    }


def _decode_session_memory(raw: Any, *, task_brief: str = "") -> dict[str, Any]:
    if isinstance(raw, dict):
        return _normalize_session_memory(raw, task_brief=task_brief)
    try:
        parsed = json.loads(raw or "{}")
    except Exception:
        parsed = {}
    return _normalize_session_memory(parsed if isinstance(parsed, dict) else {}, task_brief=task_brief)


def _normalize_session_memory(
    memory: dict[str, Any] | None,
    *,
    task_brief: str = "",
) -> dict[str, Any]:
    memory = dict(memory or {})
    normalized = {
        "current_goal": str(memory.get("current_goal") or task_brief or ""),
        "observations": _string_list(memory.get("observations")),
        "decisions": _string_list(memory.get("decisions")),
        "changes_made": _string_list(memory.get("changes_made")),
        "open_questions": _string_list(memory.get("open_questions")),
        "next_intent": str(memory.get("next_intent") or ""),
    }
    for key, value in memory.items():
        if key not in normalized:
            normalized[key] = value
    return normalized


def _merge_session_memory(
    current: dict[str, Any] | None,
    update: dict[str, Any] | None,
    *,
    task_brief: str = "",
) -> dict[str, Any]:
    memory = _normalize_session_memory(current, task_brief=task_brief)
    update = dict(update or {})
    for key in ("current_goal", "next_intent"):
        if key in update and update[key] is not None:
            memory[key] = str(update[key])
    for key in ("observations", "decisions", "changes_made", "open_questions"):
        if key in update:
            memory[key] = _append_unique(memory.get(key, []), _string_list(update[key]))[-20:]
    for key, value in update.items():
        if key not in _SESSION_MEMORY_KEYS:
            memory[key] = value
    return memory


def _memory_after_patch(
    current: dict[str, Any] | None,
    patch: WorkspacePatch,
    result: PatchResult,
    *,
    task_brief: str = "",
) -> dict[str, Any]:
    memory = _merge_session_memory(
        current,
        patch.get("session_update") if isinstance(patch.get("session_update"), dict) else {},
        task_brief=task_brief,
    )
    if result.get("applied_ops"):
        summary = (
            f"{patch.get('patch_id', '') or 'patch'} applied "
            f"{len(result.get('applied_ops', []) or [])} ops"
        )
        memory["changes_made"] = _append_unique(memory.get("changes_made", []), [summary])[-20:]
    if result.get("rejected_ops"):
        memory["open_questions"] = _append_unique(
            memory.get("open_questions", []),
            [
                str(item.get("reason") or item)
                for item in result.get("rejected_ops", []) or []
                if isinstance(item, dict)
            ],
        )[-20:]
    if not memory.get("next_intent"):
        memory["next_intent"] = "Read the latest workspace state and continue from the last committed change."
    return memory


def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, list):
        return [str(item) for item in value if str(item)]
    return [str(value)]


def _append_unique(existing: Any, new_items: list[str]) -> list[str]:
    items = _string_list(existing)
    for item in new_items:
        if item and item not in items:
            items.append(item)
    return items


def _session_sequence_error(
    patch: WorkspacePatch,
    session: dict[str, Any],
) -> str:
    patch_session = str(patch.get("session_id") or session["session_id"])
    if patch_session != session["session_id"]:
        return (
            f"patch session_id '{patch_session}' does not match active session "
            f"'{session['session_id']}'"
        )
    patch_scope = str(patch.get("lock_scope") or session["lock_scope"])
    if patch_scope != session["lock_scope"]:
        return (
            f"patch lock_scope '{patch_scope}' does not match session lock_scope "
            f"'{session['lock_scope']}'"
        )
    sequence = int(patch.get("sequence", 0) or 0)
    expected = int(session.get("last_sequence", 0) or 0) + 1
    if sequence != expected:
        return f"session sequence conflict: expected {expected}, found {sequence}"
    return ""


def _rejected_patch_result(
    patch: WorkspacePatch,
    target_id: str,
    reason: str,
    *,
    op: str = "workspace_session",
) -> PatchResult:
    return {
        "patch_id": patch.get("patch_id", ""),
        "author": patch.get("author", ""),
        "session_id": patch.get("session_id", ""),
        "sequence": int(patch.get("sequence", 0) or 0),
        "base_version": int(patch.get("base_version", 0) or 0),
        "lock_scope": patch.get("lock_scope", ""),
        "applied_ops": [],
        "rejected_ops": [{
            "op": op,
            "target_id": target_id,
            "reason": reason,
        }],
        "created_issue_ids": [],
        "resolved_issue_ids": [],
        "status": "rejected",
    }
