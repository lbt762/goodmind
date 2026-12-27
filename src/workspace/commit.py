"""Workspace commit, session, and snapshot synchronization helpers."""

from __future__ import annotations

import asyncio
from typing import Any

from langchain_core.runnables import RunnableConfig

from src.content_index import build_content_index, compact_content_index
from src.cot import contains_private_cot
from src.workspace.adapters import extract_agent_patches, native_update_for_explicit_patches
from src.workspace.blackboard import session_budget_for_stage
from src.workspace.reducer import apply_workspace_patch
from src.workspace.runtime import (
    build_workspace_patches_from_update,
    compute_quality,
    default_lock_scope,
)
from src.workspace.state import WorkspacePatch, WorkspaceState, merge_patch_history, merge_work_items


def _safe_list(value: Any) -> list[Any]:
    if isinstance(value, (list, tuple)):
        return list(value)
    return []


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def apply_workspace_patches(
    state: WorkspaceState,
    patches: list[WorkspacePatch],
) -> dict[str, Any]:
    state = state if isinstance(state, dict) else {}  # type: ignore[assignment]
    if not isinstance(patches, (list, tuple)):
        return {}
    patches = [patch for patch in patches if isinstance(patch, dict)]
    if not patches:
        return {}

    full_update: dict[str, Any] = {}
    graph_update: dict[str, Any] = {}
    patch_history_delta: list[dict[str, Any]] = []
    messages_delta: list[dict[str, Any]] = []
    for patch in patches:
        patch_state = {**state, **full_update}
        patch_update = apply_workspace_patch(patch_state, patch)
        previous_messages = _safe_list(patch_state.get("messages", []))
        for key, value in patch_update.items():
            if key == "patch_history":
                patch_history_delta.extend(value)
            elif key == "messages":
                next_messages = _safe_list(value)
                if next_messages[:len(previous_messages)] == previous_messages:
                    messages_delta.extend(next_messages[len(previous_messages):])
                else:
                    messages_delta.extend(next_messages)
                full_update[key] = next_messages
            else:
                full_update[key] = value
                graph_update[key] = value

    updated_state = {**state, **full_update}
    graph_update["quality"] = compute_quality(
        updated_state,
        updated_state.get("quality", {}),
        issues=updated_state.get("issues", {}),
        sections=updated_state.get("sections", {}),
        evidence_links=updated_state.get("evidence_links", {}),
    )
    if patch_history_delta:
        graph_update["patch_history"] = patch_history_delta
    if messages_delta:
        graph_update["messages"] = messages_delta
    return graph_update


async def latest_state(state: WorkspaceState, config: RunnableConfig) -> WorkspaceState:
    config = config if isinstance(config, dict) else {}  # type: ignore[assignment]
    configurable = config.get("configurable", {})
    if not isinstance(configurable, dict) or configurable.get("_workspace_store_disabled"):
        return state
    store = configurable.get("workspace_store")
    run_id = configurable.get("thread_id")
    if store and run_id:
        try:
            snapshot = await store.get_snapshot(run_id)
            return snapshot if isinstance(snapshot, dict) else state
        except KeyError:
            return state
        except Exception:
            # A damaged/temporarily unavailable store must not prevent a
            # resumed graph from using the state already in memory.  The
            # caller's sync path will disable the store if writes fail.
            return state
    return state


async def commit_update(
    state: WorkspaceState,
    config: RunnableConfig,
    update: dict[str, Any],
    *,
    node: str,
) -> WorkspaceState:
    config = config if isinstance(config, dict) else {}  # type: ignore[assignment]
    if not isinstance(update, dict):
        update = {}
    explicit = extract_agent_patches(update)
    native_update = native_update_for_explicit_patches(update, explicit)
    patches = build_workspace_patches_from_update(state, native_update, node=node)
    return await commit_patches(state, config, [*patches, *explicit], node=node)


def _commit_patches_locally(
    state: WorkspaceState, config: RunnableConfig, patches: list[WorkspacePatch], *, node: str,
) -> WorkspaceState:
    update = apply_workspace_patches(state, patches)
    version = _safe_int(state.get("version", 0), 0)
    log_model_write_trace(
        config, node=node, patch_results=update.get("patch_history", []),
        patches=[patch for patch in patches if not contains_private_cot(patch)],
        before_version=version, after_version=version,
    )
    committed: WorkspaceState = {**state, **update}  # type: ignore[assignment]
    if "patch_history" in update:
        committed["patch_history"] = merge_patch_history(state.get("patch_history", []), update["patch_history"])
    return committed


async def commit_patches(
    state: WorkspaceState,
    config: RunnableConfig,
    patches: list[WorkspacePatch],
    *,
    node: str = "workspace",
    session: dict[str, Any] | None = None,
) -> WorkspaceState:
    config = config if isinstance(config, dict) else {}  # type: ignore[assignment]
    if not isinstance(patches, (list, tuple)):
        patches = []
    patches = [patch for patch in patches if isinstance(patch, dict)]
    configurable = config.get("configurable", {})
    if not isinstance(configurable, dict):
        configurable = {}
    store = configurable.get("workspace_store")
    run_id = configurable.get("thread_id")
    if configurable.get("_workspace_store_disabled"):
        store = None
    if not store or not run_id:
        return _commit_patches_locally(state, config, patches, node=node)

    current = state
    sequence = _safe_int((session or {}).get("last_sequence", 0), 0)
    active_session = session
    close_session = session is None
    success = False
    applied_count = 0
    try:
        for patch in patches:
            patch = dict(patch)
            lock_scope = default_lock_scope(node, patch=patch)
            if hasattr(store, "apply_session_patch"):
                if active_session is None or active_session.get("lock_scope") != lock_scope:
                    if active_session is not None and close_session and hasattr(store, "end_session"):
                        await store.end_session(run_id, active_session["session_id"])
                        active_session = None
                    active_session = await store.begin_session(
                        run_id,
                        agent=str(patch.get("author") or node),
                        stage=node,
                        lock_scope=lock_scope,
                        session_id=None,
                        task_brief=session_task_brief(node, patch, lock_scope),
                        working_memory={
                            "current_goal": session_task_brief(node, patch, lock_scope),
                            "next_intent": "Apply the prepared workspace patch, then read back the latest state if continuing.",
                        },
                        **session_budget_for_stage(node),
                    )
                    sequence = _safe_int(active_session.get("last_sequence", 0), 0)
                sequence += 1
                patch["session_id"] = active_session["session_id"]
                patch["sequence"] = sequence
                patch["base_version"] = _safe_int(current.get("version", 0), 0)
                patch["lock_scope"] = lock_scope
                result = await store.apply_session_patch(
                    run_id,
                    active_session["session_id"],
                    patch,
                )
                if result.get("status") == "rejected":
                    raise RuntimeError(format_patch_rejection(result))
                current = await store.get_snapshot(run_id)
                log_model_write_trace(
                    config,
                    node=node,
                    patch_results=[result],
                    patches=[patch],
                    before_version=_safe_int(patch.get("base_version", 0), 0),
                    after_version=_safe_int(current.get("version", 0), 0),
                )
                active_session["last_sequence"] = sequence
                active_session["last_seen_version"] = _safe_int(
                    current.get("version", 0), 0
                )
            else:
                patch.setdefault("lock_scope", lock_scope)
                result = await store.apply_patch(run_id, patch)
                current = await store.get_snapshot(run_id)
                log_model_write_trace(
                    config,
                    node=node,
                    patch_results=[result],
                    patches=[patch],
                    before_version=_safe_int(
                        patch.get("base_version", current.get("version", 0)),
                        _safe_int(current.get("version", 0), 0),
                    ),
                    after_version=_safe_int(current.get("version", 0), 0),
                )
            applied_count += 1
        success = True
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        # Persistence is durable enhancement, not a reason to discard a
        # running research job.  Disable the unhealthy adapter for the rest
        # of this run and continue with a conservative in-memory projection.
        # Explicit patch rejections are not applied locally: retrying them
        # through the controller is safer than bypassing revision/private-data
        # checks performed by the store.
        configurable["_workspace_store_disabled"] = True
        logger = configurable.get("logger")
        if logger and hasattr(logger, "log_event"):
            try:
                logger.log_event(
                    "workspace_store",
                    "warning",
                    message="workspace patch persistence failed; continuing in memory",
                    node=node,
                    error=f"{type(exc).__name__}: {exc}"[:500],
                )
            except Exception:
                pass
        if "workspace patch rejected" not in str(exc).lower():
            pending = patches[applied_count:]
            if pending:
                try:
                    current = _commit_patches_locally(current, config, pending, node=node)
                except Exception:
                    pass
        return current
    finally:
        if active_session is not None and close_session and hasattr(store, "end_session"):
            status = "completed" if success else "failed"
            try:
                await store.end_session(run_id, active_session["session_id"], status=status)
            except Exception:
                # Cleanup must not mask the provider/patch error that caused
                # the session to unwind.  The next run can reconcile the
                # stale session from its persisted snapshot.
                pass
    try:
        snapshot = await store.get_snapshot(run_id)
        return snapshot if isinstance(snapshot, dict) else current
    except Exception:
        configurable["_workspace_store_disabled"] = True
        return current


async def sync_runtime_update(
    state: WorkspaceState,
    config: RunnableConfig,
    update: dict[str, Any],
) -> WorkspaceState:
    config = config if isinstance(config, dict) else {}  # type: ignore[assignment]
    configurable = config.get("configurable", {})
    if not isinstance(configurable, dict):
        configurable = {}
    store = configurable.get("workspace_store")
    run_id = configurable.get("thread_id")
    next_state = merge_for_snapshot(state, update)
    if store and run_id and not configurable.get("_workspace_store_disabled"):
        try:
            if hasattr(store, "get_snapshot"):
                try:
                    persisted = await store.get_snapshot(run_id)
                    if isinstance(persisted, dict):
                        next_state["version"] = _safe_int(
                            persisted.get("version", next_state.get("version", 0)),
                            _safe_int(next_state.get("version", 0), 0),
                        )
                except KeyError:
                    pass
            if hasattr(store, "update_snapshot"):
                run = next_state.get("run", {}) if isinstance(next_state.get("run", {}), dict) else {}
                await store.update_snapshot(
                    run_id,
                    next_state,
                    status=run.get("status", "running"),
                )
            else:
                await store.init_run(
                    run_id,
                    str(configurable.get("user_id", "default")),
                    next_state,
                )
            saved = await store.get_snapshot(run_id)
            if not isinstance(saved, dict):
                raise ValueError("workspace store returned a non-object snapshot")
            saved["quality"] = compute_quality(
                saved,
                saved.get("quality", {}),
                issues=saved.get("issues", {}),
                sections=saved.get("sections", {}),
                evidence_links=saved.get("evidence_links", {}),
            )
            if hasattr(store, "update_snapshot"):
                run = saved.get("run", {}) if isinstance(saved.get("run", {}), dict) else {}
                await store.update_snapshot(
                    run_id,
                    saved,
                    status=run.get("status", "running"),
                )
            graph_update: dict[str, Any] = dict(saved)
            old_messages = _safe_list(state.get("messages", []))
            saved_messages = _safe_list(saved.get("messages", []))
            graph_update["messages"] = (
                saved_messages[len(old_messages):]
                if saved_messages[:len(old_messages)] == old_messages
                else _safe_list(update.get("messages", []))
            )
            return graph_update  # type: ignore[return-value]
        except Exception as exc:
            # A transient/locked/corrupt persistence adapter should not erase
            # the in-memory graph progress.  Main's per-node snapshots remain
            # available for recovery; disable this adapter for the remainder
            # of the run so later nodes do not repeatedly fail on the same
            # backend operation.
            configurable["_workspace_store_disabled"] = True
            logger = configurable.get("logger")
            if logger and hasattr(logger, "log_event"):
                try:
                    logger.log_event(
                        "workspace_store",
                        "warning",
                        message="workspace persistence failed; continuing in memory",
                        error=f"{type(exc).__name__}: {exc}"[:500],
                    )
                except Exception:
                    pass
            return next_state
    return next_state


def merge_for_snapshot(
    state: WorkspaceState,
    update: dict[str, Any],
) -> WorkspaceState:
    state = state if isinstance(state, dict) else {}  # type: ignore[assignment]
    update = update if isinstance(update, dict) else {}
    next_state: WorkspaceState = {**state, **update}  # type: ignore[assignment]
    if "messages" in update:
        next_state["messages"] = [*_safe_list(state.get("messages", [])), *_safe_list(update["messages"])]
    if "work_items" in update:
        next_state["work_items"] = merge_work_items(state.get("work_items", []), update["work_items"])
    if "patch_history" in update:
        next_state["patch_history"] = merge_patch_history(state.get("patch_history", []), update["patch_history"])
    return next_state


def attach_workspace(config: RunnableConfig, state: WorkspaceState) -> None:
    if not isinstance(config, dict):
        return
    configurable = config.setdefault("configurable", {})
    configurable["workspace"] = state
    logger = configurable.get("logger")
    if logger:
        try:
            from src.context import set_current_run_logger
            set_current_run_logger(logger)
        except Exception:
            pass


def log_model_write_trace(
    config: RunnableConfig,
    *,
    node: str,
    patch_results: list[dict[str, Any]],
    patches: list[WorkspacePatch],
    before_version: int,
    after_version: int,
) -> None:
    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    configurable = configurable if isinstance(configurable, dict) else {}
    logger = configurable.get("logger")
    if not logger or not hasattr(logger, "save_model_write"):
        return
    patch_by_id = {
        str(patch.get("patch_id") or ""): patch
        for patch in patches
        if isinstance(patch, dict)
    }
    selection = latest_model_selection_for_node(config, node)
    for result in patch_results:
        if not isinstance(result, dict):
            continue
        patch_id = str(result.get("patch_id") or "")
        patch = patch_by_id.get(patch_id, {})
        record = {
            "stage": node,
            "provider": selection.get("provider", ""),
            "model_selection": selection,
            "patch_id": patch_id,
            "author": result.get("author", patch.get("author", "")),
            "session_id": result.get("session_id", patch.get("session_id", "")),
            "sequence": result.get("sequence", patch.get("sequence", 0)),
            "lock_scope": result.get("lock_scope", patch.get("lock_scope", "")),
            "base_version": result.get("base_version", before_version),
            "workspace_version_before": before_version,
            "workspace_version_after": after_version,
            "status": result.get("status", ""),
            "applied_ops": result.get("applied_ops", []),
            "rejected_ops": result.get("rejected_ops", []),
            "created_issue_ids": result.get("created_issue_ids", []),
            "resolved_issue_ids": result.get("resolved_issue_ids", []),
            "write_summary": summarize_patch_write(patch),
        }
        logger.save_model_write(record)


def latest_model_selection_for_node(
    config: RunnableConfig,
    node: str,
) -> dict[str, Any]:
    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    configurable = configurable if isinstance(configurable, dict) else {}
    pending = configurable.get("_workspace_model_selections", []) or []
    if not isinstance(pending, list):
        return {}
    aliases = selection_stage_aliases(node)
    for selection in reversed(pending):
        if not isinstance(selection, dict):
            continue
        if str(selection.get("stage") or "") in aliases:
            return {k: v for k, v in selection.items() if k != "scores"}
    return {}


def selection_stage_aliases(node: str) -> set[str]:
    aliases = {str(node or "")}
    aliases.update({
        "meta_planner": "meta_planner",
        "generate_queries": "generate_query",
        "write_reports": "write_report",
        "deep_analysis": "deep_analysis",
        "analyze": "deep_analysis",
        "draft": "draft",
        "verify": "verify",
        "verify_draft": "verify",
        "review": "review",
        "finalize": "finalize",
        "markdown": "markdown",
        "configuration_patch": "configure",
        "revise_configuration": "configure",
    }.get(str(node or ""), ""))
    aliases.discard("")
    return aliases


def summarize_patch_write(patch: WorkspacePatch) -> dict[str, Any]:
    ops = [op for op in patch.get("ops", []) or [] if isinstance(op, dict)]
    artifacts: list[str] = []
    sections: list[str] = []
    issues: list[str] = []
    queries: list[str] = []
    evidence_items: list[str] = []
    evidence_sources = 0
    content_indexes: list[dict[str, Any]] = []
    for op in ops:
        value = op.get("value")
        name = str(op.get("op") or "")
        if name in {"create_artifact", "update_artifact", "supersede_artifact"}:
            target = str(op.get("target_id") or (value or {}).get("id") or "")
            if target:
                artifacts.append(target)
            index = content_index_from_value(value)
            if not index and isinstance(value, dict) and value.get("content"):
                index = compact_content_index(build_content_index(
                    str(value.get("content") or ""),
                    target_type="artifact",
                    target_id=target,
                ))
            if index:
                content_indexes.append({
                    "target_type": "artifact",
                    "target_id": target,
                    **index,
                })
        elif name in {"create_section", "update_section_content"}:
            target = str(op.get("target_id") or (value or {}).get("id") or "")
            if target:
                sections.append(target)
            index = content_index_from_value(value)
            if not index and isinstance(value, dict) and value.get("content"):
                index = compact_content_index(build_content_index(
                    str(value.get("content") or ""),
                    target_type="section",
                    target_id=target,
                ))
            if index:
                content_indexes.append({
                    "target_type": "section",
                    "target_id": target,
                    **index,
                })
        elif name in {"create_issue", "resolve_issue"}:
            target = str(op.get("target_id") or (value or {}).get("id") or value or "")
            if target:
                issues.append(target)
        elif name in {"create_query", "update_query_status"}:
            target = str(op.get("target_id") or (value or {}).get("id") or "")
            if target:
                queries.append(target)
        elif name == "upsert_evidence_item":
            eid = str((value or {}).get("eid") or "")
            if eid:
                evidence_items.append(eid)
        elif name == "upsert_evidence_source":
            evidence_sources += 1
        elif name == "replace_evidence_set" and isinstance(value, dict):
            evidence_sources += len(value.get("sources", []) or [])
            for item in value.get("table", []) or []:
                if isinstance(item, dict) and item.get("eid"):
                    evidence_items.append(str(item.get("eid")))
    return {
        "op_count": len(ops),
        "op_types": [str(op.get("op") or "") for op in ops],
        "artifact_ids": artifacts,
        "section_ids": sections,
        "issue_ids": issues,
        "query_ids": queries,
        "evidence_ids": evidence_items,
        "evidence_source_count": evidence_sources,
        "content_indexes": content_indexes,
        "rationale": patch.get("rationale", ""),
    }


def content_index_from_value(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    metadata = value.get("metadata") if isinstance(value.get("metadata"), dict) else {}
    return compact_content_index(metadata.get("content_index"), max_blocks=4, max_claims=6)


def format_patch_rejection(result: dict[str, Any]) -> str:
    rejected = result.get("rejected_ops", []) or []
    if not rejected:
        return f"workspace patch rejected: {result.get('patch_id', '')}"
    reasons = "; ".join(
        str(item.get("reason") or item)
        for item in rejected
        if isinstance(item, dict)
    )
    return f"workspace patch rejected: {result.get('patch_id', '')}: {reasons}"


def session_task_brief(node: str, patch: WorkspacePatch, lock_scope: str) -> str:
    rationale = str(patch.get("rationale") or "").strip()
    patch_id = str(patch.get("patch_id") or "patch")
    author = str(patch.get("author") or node)
    if rationale:
        return f"{author} working on {lock_scope}: {rationale}"
    return f"{author} working on {lock_scope} via {patch_id}."
