"""Backend-neutral helpers for transactional workspace stores."""

from __future__ import annotations

import json
from typing import Any

from src.cot import scrub_private_cot
from src.evidence_highlight import scrub_highlight_tags
from src.utils import json_safe
from src.workspace.state import WorkspaceState, merge_patch_history, merge_work_items

ACTIVE_SESSION_STATUSES = {"active"}
FINAL_SESSION_STATUSES = {"completed", "failed", "cancelled"}
SESSION_MEMORY_KEYS = {
    "current_goal",
    "observations",
    "decisions",
    "changes_made",
    "open_questions",
    "next_intent",
}


def scrub_workspace_value(value: Any) -> tuple[Any, list[str]]:
    clean, warnings = scrub_private_cot(value)
    clean, highlight_warnings = scrub_highlight_tags(clean)
    return clean, [*warnings, *highlight_warnings]


def snapshot_for_storage(workspace: WorkspaceState) -> WorkspaceState:
    snapshot, _warnings = scrub_workspace_value(dict(workspace))
    snapshot["work_items"] = merge_work_items([], snapshot.get("work_items", []))
    snapshot["patch_history"] = merge_patch_history([], snapshot.get("patch_history", []))
    return json_safe(snapshot)


def merge_patch_update(
    workspace: WorkspaceState,
    update: dict[str, Any],
) -> WorkspaceState:
    merged: WorkspaceState = {**workspace, **update}  # type: ignore[assignment]
    if "patch_history" in update:
        merged["patch_history"] = merge_patch_history(workspace.get("patch_history", []), update["patch_history"])
    return merged


def decode_session_memory(raw: Any, *, task_brief: str = "") -> dict[str, Any]:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            raw = {}
    if not isinstance(raw, dict):
        raw = {}
    return normalize_session_memory(raw, task_brief=task_brief)


def normalize_session_memory(
    memory: dict[str, Any] | None,
    *,
    task_brief: str = "",
) -> dict[str, Any]:
    raw = memory or {}
    normalized = {
        "current_goal": str(raw.get("current_goal") or task_brief or ""),
        "observations": string_list(raw.get("observations")),
        "decisions": string_list(raw.get("decisions")),
        "changes_made": string_list(raw.get("changes_made")),
        "open_questions": string_list(raw.get("open_questions")),
        "next_intent": str(raw.get("next_intent") or ""),
    }
    for key, value in raw.items():
        if key not in normalized:
            normalized[key] = value
    return normalized


def merge_session_memory(
    existing: dict[str, Any] | None,
    update: dict[str, Any] | None,
    *,
    task_brief: str = "",
) -> dict[str, Any]:
    memory = normalize_session_memory(existing, task_brief=task_brief)
    update = dict(update or {})
    if not update:
        return memory
    for key in ("current_goal", "next_intent"):
        if key in update and update[key] is not None:
            memory[key] = str(update[key])
    for key in ("observations", "decisions", "changes_made", "open_questions"):
        if key in update:
            memory[key] = append_unique(memory.get(key), string_list(update[key]))[-20:]
    for key, value in update.items():
        if key not in SESSION_MEMORY_KEYS:
            memory[key] = value
    return memory


def memory_after_patch(
    existing: dict[str, Any] | None,
    patch: dict[str, Any],
    result: dict[str, Any],
    *,
    task_brief: str = "",
) -> dict[str, Any]:
    patch = patch if isinstance(patch, dict) else {}
    result = result if isinstance(result, dict) else {}
    memory = merge_session_memory(
        existing,
        patch.get("session_update") if isinstance(patch.get("session_update"), dict) else {},
        task_brief=task_brief,
    )
    if result.get("applied_ops"):
        summary = (
            f"{patch.get('patch_id', '') or 'patch'} applied "
            f"{len(result.get('applied_ops', []) or [])} ops"
        )
        memory["changes_made"] = append_unique(memory.get("changes_made", []), [summary])[-20:]
    if result.get("rejected_ops"):
        memory["open_questions"] = append_unique(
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


def string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, list):
        return [str(item) for item in value if str(item)]
    text = str(value).strip()
    return [text] if text else []


def append_unique(existing: Any, new_items: list[str]) -> list[str]:
    values = string_list(existing)
    for item in new_items:
        if item and item not in values:
            values.append(item)
    return values
