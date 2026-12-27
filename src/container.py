"""AppContainer — dependency injection factory.

Reads STORAGE_BACKEND env var to select the adapter set:
  file (default) → ChromaDB + JSON files, single/multi-user via subdirs
  pg             → PostgreSQL + pgvector, full multi-user with row isolation

Usage:
    container = build("user-uuid-or-default")
    config = {
        "configurable": {
            "providers": providers,
            "logger": logger,
            "memory": container.memory,
            "experience": container.experience,
        }
    }

The container is cheap to construct per-request; adapters may cache
internal connections (pool, ChromaDB client) at the module level.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.ports.experience import ExperiencePort
    from src.ports.memory import MemoryPort
    from src.ports.run_store import RunStorePort
    from src.ports.workspace_store import WorkspaceStorePort


@dataclass
class AppContainer:
    memory: "MemoryPort"           # injected into nodes via config["configurable"]
    experience: "ExperiencePort"   # injected into nodes via config["configurable"]
    run_store: "RunStorePort"      # legacy task persistence; CLI primarily uses RunLogger/workspace_store
    workspace_store: "WorkspaceStorePort"
    user_id: str
    run_base_dir: Path             # base dir for RunLogger (user-scoped)


def build(user_id: str) -> AppContainer:
    """Build a container for the given user using the configured backend."""
    backend = os.getenv("STORAGE_BACKEND", "file").lower()

    if backend == "pg":
        raise RuntimeError(
            "PostgreSQL AppContainer requires async initialization; "
            "use await src.container.build_async(user_id)."
        )
    return _build_file(user_id)


async def build_async(user_id: str) -> AppContainer:
    """Build a container from async runtime code."""
    backend = os.getenv("STORAGE_BACKEND", "file").lower()

    if backend == "pg":
        return await _build_pg_async(user_id)
    return _build_file(user_id)


def _build_file(user_id: str) -> AppContainer:
    from src.adapters.file.experience import FileExperience
    from src.adapters.file.memory import DualFileMemory, UnavailableMemory
    from src.adapters.file.run_store import FileRunStore
    from src.adapters.file.workspace_store import SQLiteWorkspaceStore

    run_store = FileRunStore(user_id=user_id)
    try:
        memory = DualFileMemory(user_id=user_id)
    except Exception as exc:
        # Chroma is optional runtime memory.  Keep the durable run/workspace
        # stores usable when its package or on-disk index is unavailable.
        import logging
        logging.getLogger(__name__).warning(
            "Vector memory unavailable; continuing without RAG: %s: %s",
            type(exc).__name__,
            str(exc)[:500],
        )
        memory = UnavailableMemory(
            f"{type(exc).__name__}: {str(exc)[:450]}"
        )
    return AppContainer(
        memory=memory,
        experience=FileExperience(user_id=user_id),
        run_store=run_store,
        workspace_store=SQLiteWorkspaceStore(user_id=user_id),
        user_id=user_id,
        run_base_dir=run_store.base_dir,
    )


async def _build_pg_async(user_id: str) -> AppContainer:
    from src.adapters.pg.db import get_pool

    pool = await get_pool()
    container = _build_pg_from_pool(user_id, pool)
    experience = container.experience
    if hasattr(experience, "load_cache"):
        await experience.load_cache()
    return container


def _build_pg_from_pool(user_id: str, pool) -> AppContainer:
    from src.adapters.pg.experience import PgExperience
    from src.adapters.pg.memory import DualPgMemory
    from src.adapters.pg.run_store import PgRunStore
    from src.adapters.pg.workspace_store import PgWorkspaceStore

    project_root = Path(__file__).resolve().parent.parent
    run_base = project_root / "runs" / user_id

    return AppContainer(
        memory=DualPgMemory(pool=pool, user_id=user_id),
        experience=PgExperience(pool=pool, user_id=user_id),
        run_store=PgRunStore(pool=pool, user_id=user_id),
        workspace_store=PgWorkspaceStore(pool=pool, user_id=user_id),
        user_id=user_id,
        run_base_dir=run_base,
    )
