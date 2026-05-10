"""Configuration patch schema and application helpers."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from src.workspace.state import ConfigPatch, WorkspaceState


def get_active_config(workspace: WorkspaceState) -> dict[str, Any]:
    return workspace.get("configuration", {}).get("active", {})


def apply_config_patch(
    workspace: WorkspaceState,
    patch: ConfigPatch,
) -> dict[str, Any]:
    """Apply one patch to workspace.configuration.active.

    Supported operations are intentionally small and deterministic so LLM
    generated patches cannot execute arbitrary behavior.
    """
    configuration = deepcopy(workspace.get("configuration", {}))
    active = configuration.setdefault("active", {})
    history = configuration.setdefault("patch_history", [])

    target = patch.get("target", "")
    path = patch.get("path", "")
    operation = patch.get("operation", "merge")
    value = patch.get("value")
    patch = dict(patch)
    patch.setdefault("iteration", workspace.get("run", {}).get("iteration", 0))
    full_path = ".".join(part for part in (target, path) if part)

    if not target:
        return {"configuration": configuration}

    _apply(active, full_path, operation, value)
    history.append(patch)
    return {
        "configuration": configuration,
        "messages": [{
            "role": "configurator",
            "content": patch.get("reason", ""),
            "patch": patch,
        }],
    }


def apply_config_patches(
    workspace: WorkspaceState,
    patches: list[ConfigPatch],
) -> dict[str, Any]:
    merged: WorkspaceState = dict(workspace)  # type: ignore[assignment]
    update: dict[str, Any] = {}
    messages: list[dict[str, Any]] = []
    for patch in patches:
        patch_update = apply_config_patch(merged, patch)
        merged.update({k: v for k, v in patch_update.items() if k != "messages"})
        update.update({k: v for k, v in patch_update.items() if k != "messages"})
        messages.extend(patch_update.get("messages", []))
    if messages:
        update["messages"] = messages
    return update


def _apply(root: dict[str, Any], dotted_path: str, operation: str, value: Any) -> None:
    parts = [p for p in dotted_path.split(".") if p]
    if not parts:
        return
    parent = root
    for part in parts[:-1]:
        existing = parent.get(part)
        if not isinstance(existing, dict):
            existing = {}
            parent[part] = existing
        parent = existing
    key = parts[-1]

    if operation == "set":
        parent[key] = value
    elif operation == "append":
        existing = parent.setdefault(key, [])
        if not isinstance(existing, list):
            parent[key] = [existing]
            existing = parent[key]
        if isinstance(value, list):
            existing.extend(value)
        else:
            existing.append(value)
    elif operation == "increase":
        parent[key] = float(parent.get(key, 0) or 0) + float(value or 0)
    elif operation == "decrease":
        parent[key] = float(parent.get(key, 0) or 0) - float(value or 0)
    else:
        existing = parent.get(key)
        if isinstance(existing, dict) and isinstance(value, dict):
            existing.update(value)
        elif isinstance(existing, list) and isinstance(value, list):
            existing.extend(value)
        else:
            parent[key] = value
