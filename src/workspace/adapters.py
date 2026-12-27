"""Compatibility adapters for legacy node outputs.

New agents should return first-class WorkspacePatch objects. These helpers keep
older flat-node outputs working while the graph migrates to patch-only stages.
"""

from __future__ import annotations

from typing import Any, TypedDict

from src.workspace.state import WorkspacePatch


class AgentPatchResult(TypedDict, total=False):
    """Patch-only agent result shape for new workspace-native agents."""

    patches: list[WorkspacePatch]


def extract_workspace_patches(update: dict[str, Any] | None) -> list[WorkspacePatch]:
    """Remove and return explicit workspace patches from a legacy update."""
    if not isinstance(update, dict):
        return []
    raw_patches = update.pop("_workspace_patches", []) or []
    if isinstance(raw_patches, dict):
        raw_patches = [raw_patches]
    if not isinstance(raw_patches, list):
        return []
    return [patch for patch in raw_patches if isinstance(patch, dict)]


def extract_agent_patches(update: dict[str, Any] | None) -> list[WorkspacePatch]:
    """Remove and return patches from new and legacy agent result fields."""
    if not isinstance(update, dict):
        return []
    patches: list[WorkspacePatch] = []
    for key in ("patches", "_workspace_patches"):
        raw_patches = update.pop(key, []) or []
        if isinstance(raw_patches, dict):
            raw_patches = [raw_patches]
        if isinstance(raw_patches, list):
            patches.extend(patch for patch in raw_patches if isinstance(patch, dict))
    return patches


def strip_workspace_patch_field(update: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(update, dict):
        return {}
    return {
        key: value for key, value in update.items()
        if key not in {"patches", "_workspace_patches"}
    }


def native_update_for_explicit_patches(
    update: dict[str, Any],
    explicit: list[WorkspacePatch],
) -> dict[str, Any]:
    """Drop flat mirror fields already represented by explicit patches."""
    native = strip_workspace_patch_field(update)
    if not explicit:
        return native
    artifact_types = {
        str((op.get("value") or {}).get("type") or "")
        for patch in explicit
        for op in patch.get("ops", []) or []
        if isinstance(op, dict)
        and op.get("op") == "create_artifact"
        and isinstance(op.get("value"), dict)
    }
    native = dict(native)
    if "review" in artifact_types:
        native.pop("reviews", None)
        native.pop("critique_technical", None)
        native.pop("critique_product", None)
    if "verification" in artifact_types:
        native.pop("verification_report", None)
    if "final_plan" in artifact_types:
        native.pop("final_plan", None)
    return native
