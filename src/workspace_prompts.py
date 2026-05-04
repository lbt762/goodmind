"""Workspace-aware prompt composition."""

from __future__ import annotations

from typing import Any

from src.project import get_prompt
from src.workspace_state import WorkspaceState


def build_workspace_prompt(
    workspace: WorkspaceState,
    prompt_name: str,
    variables: dict[str, Any],
) -> str:
    base = get_prompt(prompt_name).format_map(variables)
    active = workspace.get("configuration", {}).get("active", {})
    additions: list[str] = []
    controller_guidance = active.get("controller_guidance")
    if controller_guidance:
        additions.append(f"Controller guidance:\n{controller_guidance}")
    query_guidance = active.get("query_guidance")
    if query_guidance and prompt_name in {"meta_planner", "query", "report_v2", "draft"}:
        additions.append(f"Runtime query guidance:\n{query_guidance}")
    overrides = active.get("prompt_overrides", {})
    override = overrides.get(prompt_name)
    if override:
        additions.append(f"Runtime prompt override for {prompt_name}:\n{override}")
    patch_history = workspace.get("configuration", {}).get("patch_history", [])[-3:]
    if patch_history:
        lines = [
            f"- {p.get('target', '')}.{p.get('path', '')}: {p.get('expected_effect', '')}"
            for p in patch_history
        ]
        additions.append("Recent configuration patches:\n" + "\n".join(lines))
    if not additions:
        return base
    return base + "\n\n--- WORKSPACE RUNTIME CONFIG ---\n" + "\n\n".join(additions)

