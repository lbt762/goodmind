"""Shared path resolution for workspace-scoped runtime files."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_workspace_state(root: Path | None = None) -> dict[str, Any]:
    """Return workspace.json state, or an empty dict when it is absent/invalid."""
    state_file = (root or PROJECT_ROOT) / "workspace.json"
    if not state_file.exists():
        return {}
    try:
        state = json.loads(state_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return state if isinstance(state, dict) else {}


def active_project(root: Path | None = None) -> str | None:
    active = load_workspace_state(root).get("active")
    return str(active) if active else None


def project_config_path(root: Path | None = None) -> Path:
    """Resolve project.yaml: env override, active workspace, root fallback."""
    root = root or PROJECT_ROOT
    env_path = os.getenv("PROJECT_YAML")
    if env_path:
        return Path(env_path)
    active = active_project(root)
    if active:
        candidate = root / "projects" / active / "project.yaml"
        if candidate.exists():
            return candidate
    return root / "project.yaml"


def run_log_dir(root: Path | None = None) -> Path:
    """Resolve runs directory: env override, active workspace, root fallback."""
    root = root or PROJECT_ROOT
    env_dir = os.getenv("RUN_LOG_DIR")
    if env_dir:
        return Path(env_dir)
    active = active_project(root)
    if active:
        return root / "projects" / active / "runs"
    return root / "runs"


def chroma_data_dir(user_id: str = "default", root: Path | None = None) -> Path:
    """Resolve ChromaDB path for legacy default user or isolated user storage."""
    root = root or PROJECT_ROOT
    if user_id == "default":
        active = active_project(root)
        if active:
            return root / "projects" / active / "data" / "chromadb"
        return root / "data" / "chromadb"
    return root / "data" / "users" / user_id / "chromadb"


def user_run_log_dir(user_id: str = "default", root: Path | None = None) -> Path:
    """Resolve run metadata directory, preserving legacy default-user layout."""
    base = run_log_dir(root)
    if user_id == "default":
        return base
    return base / user_id
