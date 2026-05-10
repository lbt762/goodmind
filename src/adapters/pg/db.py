"""asyncpg connection pool + schema initialisation for the pg backend.

Call get_pool() to obtain a shared pool. Call init_schema(pool) once at
server startup to create tables and indexes if they don't exist.
"""

from __future__ import annotations

import asyncio
import os
from typing import Any

from src.constants import IVFFLAT_LISTS

_pool = None
_lock = asyncio.Lock()


async def get_pool():
    """Return a shared asyncpg connection pool (created on first call)."""
    global _pool
    if _pool is not None:
        return _pool

    async with _lock:
        if _pool is not None:
            return _pool

        import asyncpg
        dsn = os.environ["DATABASE_URL"]  # required; fail fast if not set
        _pool = await asyncpg.create_pool(dsn, min_size=2, max_size=10)
        return _pool


async def init_schema(pool) -> None:
    """Idempotent schema creation. Safe to call on every server start."""
    async with pool.acquire() as conn:
        await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                name       TEXT NOT NULL,
                api_key    TEXT UNIQUE NOT NULL,
                created_at TIMESTAMPTZ DEFAULT now(),
                is_active  BOOLEAN DEFAULT true
            )
        """)
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS runs (
                id          TEXT PRIMARY KEY,
                user_id     UUID NOT NULL REFERENCES users(id),
                status      TEXT NOT NULL DEFAULT 'queued',
                topic       TEXT,
                constraints TEXT,
                result      JSONB,
                error       TEXT,
                created_at  TIMESTAMPTZ DEFAULT now(),
                updated_at  TIMESTAMPTZ DEFAULT now()
            )
        """)
        await conn.execute(
            "CREATE INDEX IF NOT EXISTS runs_user_created "
            "ON runs(user_id, created_at DESC)"
        )
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS workspace_runs (
                run_id     TEXT PRIMARY KEY,
                user_id    UUID NOT NULL REFERENCES users(id),
                version    INTEGER NOT NULL DEFAULT 0,
                snapshot   JSONB NOT NULL,
                status     TEXT NOT NULL DEFAULT 'initialized',
                updated_at TIMESTAMPTZ DEFAULT now(),
                UNIQUE (run_id, user_id)
            )
        """)
        await conn.execute(
            "CREATE INDEX IF NOT EXISTS workspace_runs_user "
            "ON workspace_runs(user_id, updated_at DESC)"
        )
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS workspace_events (
                run_id     TEXT NOT NULL,
                user_id    UUID NOT NULL REFERENCES users(id),
                version    INTEGER NOT NULL,
                patch_id   TEXT,
                author     TEXT,
                session_id TEXT,
                sequence   INTEGER,
                base_version INTEGER,
                lock_scope TEXT,
                patch      JSONB NOT NULL,
                result     JSONB NOT NULL,
                created_at TIMESTAMPTZ DEFAULT now(),
                PRIMARY KEY (run_id, user_id, version),
                FOREIGN KEY (run_id, user_id)
                    REFERENCES workspace_runs(run_id, user_id) ON DELETE CASCADE
            )
        """)
        await _ensure_column(conn, "workspace_events", "session_id", "TEXT")
        await _ensure_column(conn, "workspace_events", "sequence", "INTEGER")
        await _ensure_column(conn, "workspace_events", "base_version", "INTEGER")
        await _ensure_column(conn, "workspace_events", "lock_scope", "TEXT")
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS workspace_sessions (
                run_id     TEXT NOT NULL,
                user_id    UUID NOT NULL REFERENCES users(id),
                session_id TEXT NOT NULL,
                agent      TEXT NOT NULL,
                stage      TEXT NOT NULL,
                lock_scope TEXT NOT NULL,
                status     TEXT NOT NULL,
                base_version INTEGER NOT NULL,
                last_seen_version INTEGER NOT NULL,
                last_sequence INTEGER NOT NULL DEFAULT 0,
                task_brief TEXT NOT NULL DEFAULT '',
                working_memory JSONB NOT NULL DEFAULT '{}',
                read_count INTEGER NOT NULL DEFAULT 0,
                write_count INTEGER NOT NULL DEFAULT 0,
                max_reads INTEGER NOT NULL DEFAULT 6,
                max_writes INTEGER NOT NULL DEFAULT 4,
                created_at TIMESTAMPTZ DEFAULT now(),
                updated_at TIMESTAMPTZ DEFAULT now(),
                ended_at   TIMESTAMPTZ,
                PRIMARY KEY (run_id, user_id, session_id),
                FOREIGN KEY (run_id, user_id)
                    REFERENCES workspace_runs(run_id, user_id) ON DELETE CASCADE
            )
        """)
        await conn.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS workspace_sessions_active_lock
            ON workspace_sessions(run_id, user_id, lock_scope)
            WHERE status = 'active'
        """)
        await _ensure_column(conn, "workspace_sessions", "task_brief", "TEXT NOT NULL DEFAULT ''")
        await _ensure_column(conn, "workspace_sessions", "working_memory", "JSONB NOT NULL DEFAULT '{}'")
        await _ensure_column(conn, "workspace_sessions", "read_count", "INTEGER NOT NULL DEFAULT 0")
        await _ensure_column(conn, "workspace_sessions", "write_count", "INTEGER NOT NULL DEFAULT 0")
        await _ensure_column(conn, "workspace_sessions", "max_reads", "INTEGER NOT NULL DEFAULT 6")
        await _ensure_column(conn, "workspace_sessions", "max_writes", "INTEGER NOT NULL DEFAULT 4")
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS memory_items (
                id          TEXT NOT NULL,
                user_id     UUID NOT NULL REFERENCES users(id),
                collection  TEXT NOT NULL DEFAULT 'pipeline',
                text        TEXT NOT NULL,
                embedding   vector(1024),
                metadata    JSONB DEFAULT '{}',
                scope       TEXT DEFAULT 'cross_run',
                created_at  TIMESTAMPTZ DEFAULT now(),
                PRIMARY KEY (id, user_id, collection)
            )
        """)
        await conn.execute(
            "CREATE INDEX IF NOT EXISTS memory_items_vec "
            "ON memory_items USING ivfflat (embedding vector_cosine_ops) "
            f"WITH (lists = {IVFFLAT_LISTS})"
        )
        await conn.execute(
            "CREATE INDEX IF NOT EXISTS memory_items_user_col "
            "ON memory_items(user_id, collection, scope)"
        )
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS experience (
                id          BIGSERIAL PRIMARY KEY,
                user_id     UUID NOT NULL REFERENCES users(id),
                run_id      TEXT NOT NULL,
                kind        TEXT NOT NULL,
                recorded_at TIMESTAMPTZ DEFAULT now(),
                data        JSONB NOT NULL
            )
        """)
        await conn.execute(
            "CREATE INDEX IF NOT EXISTS experience_user "
            "ON experience(user_id, recorded_at DESC)"
        )


async def get_user_by_api_key(pool, api_key: str) -> dict[str, Any] | None:
    """Look up a user by API key. Returns {id, name} or None."""
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT id, name FROM users WHERE api_key = $1 AND is_active = true",
            api_key,
        )
    if row is None:
        return None
    return {"id": str(row["id"]), "name": row["name"]}


async def _ensure_column(conn: Any, table: str, column: str, ddl_type: str) -> None:
    exists = await conn.fetchval(
        """
        SELECT 1
        FROM information_schema.columns
        WHERE table_name = $1 AND column_name = $2
        """,
        table,
        column,
    )
    if not exists:
        await conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl_type}")


async def create_user(pool, name: str, api_key: str) -> str:
    """Insert a new user. Returns the new UUID as a string."""
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "INSERT INTO users(name, api_key) VALUES($1, $2) RETURNING id",
            name, api_key,
        )
    return str(row["id"])
