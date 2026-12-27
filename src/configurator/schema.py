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

    if not _scope_patch_allowed(active, patch):
        rejected = dict(patch)
        rejected["status"] = "rejected_scope"
        rejected["rejection_reason"] = (
            "The declared primary research scope is immutable; this patch would "
            "broaden or disable the scope guard."
        )
        history.append(rejected)
        return {
            "configuration": configuration,
            "messages": [{
                "role": "configurator",
                "content": rejected["rejection_reason"],
                "patch": rejected,
            }],
        }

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


def _scope_patch_allowed(active: dict[str, Any], patch: ConfigPatch) -> bool:
    """Prevent runtime patches from disabling or bypassing a hard scope.

    The guard is intentionally conservative only for the fields that can
    expand retrieval. Projects without ``scope_policy.enforce_query_scope``
    retain the historical patch behavior.
    """
    policy = active.get("scope_policy")
    if not isinstance(policy, dict) or not bool(policy.get("enforce_query_scope")):
        return True

    target = str(patch.get("target") or "").strip()
    path = str(patch.get("path") or "").strip().strip(".")
    if target == "scope_policy":
        return False
    if target != "search":
        return True

    # A fallback URL has no query context and cannot be audited as in-scope at
    # patch time. Keep fallback sources project-authored instead.
    if path == "fallback_sources" or path.startswith("fallback_sources."):
        return False
    if path != "enrichment_queries" and not path.startswith("enrichment_queries."):
        return True

    values = patch.get("value")
    candidates = values if isinstance(values, list) else [values]
    required_terms = [
        str(item).strip().lower()
        for item in policy.get("required_context_terms", [])
        if str(item).strip()
    ]
    excluded_terms = [
        str(item).strip().lower()
        for item in policy.get("excluded_query_terms", [])
        if str(item).strip()
    ]
    for candidate in candidates:
        text = str(candidate or "").strip().lower()
        if not text:
            continue
        has_context = any(term in text for term in required_terms)
        has_excluded = any(term in text for term in excluded_terms)
        if has_excluded and not has_context:
            return False
    return True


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
