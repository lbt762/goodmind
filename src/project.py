"""Loads project.yaml + prompts.yaml — full pipeline configuration."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import yaml

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_PROMPTS_PATH = _PROJECT_ROOT / "prompts.yaml"

_cache: dict[str, Any] | None = None
_lock = threading.Lock()


def _resolve_config_path() -> Path:
    """Resolve project.yaml path: workspace project or root-level."""
    # Check environment variable first (set by workspace.py configure)
    import os
    env_path = os.getenv("PROJECT_YAML")
    if env_path:
        return Path(env_path)
    # Check workspace.json for active project
    state_file = _PROJECT_ROOT / "workspace.json"
    if state_file.exists():
        try:
            state = json.loads(state_file.read_text(encoding="utf-8"))
            active = state.get("active")
            if active:
                project_config = _PROJECT_ROOT / "projects" / active / "project.yaml"
                if project_config.exists():
                    return project_config
        except (json.JSONDecodeError, OSError):
            pass
    # Fallback to root-level
    return _PROJECT_ROOT / "project.yaml"


def load_project_config() -> dict[str, Any]:
    """Load and cache project.yaml + prompts.yaml merged config."""
    global _cache
    if _cache is None:
        with _lock:
            if _cache is None:
                config_path = _resolve_config_path()
                try:
                    with open(config_path, encoding="utf-8") as f:
                        _cache = yaml.safe_load(f) or {}
                except FileNotFoundError:
                    raise FileNotFoundError(f"project.yaml not found at {config_path}")
                except yaml.YAMLError as e:
                    raise ValueError(f"Invalid YAML in {config_path}: {e}")
                if _PROMPTS_PATH.exists():
                    try:
                        with open(_PROMPTS_PATH, encoding="utf-8") as f:
                            prompts_data = yaml.safe_load(f)
                    except yaml.YAMLError as e:
                        raise ValueError(f"Invalid YAML in {_PROMPTS_PATH}: {e}")
                    if prompts_data and "prompts" in prompts_data:
                        _cache["prompts"] = prompts_data["prompts"]
    return _cache


def get_role_config(role: str) -> dict[str, Any]:
    """Shortcut: load_project_config()["roles"][role]."""
    return load_project_config()["roles"][role]


def get_prompt(name: str) -> str:
    """Load a prompt template from prompts.yaml."""
    return load_project_config()["prompts"][name]
