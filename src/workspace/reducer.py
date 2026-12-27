"""Patch reducer for the shared workspace blackboard.

Agents should propose WorkspacePatch objects. This reducer is the only place
that mutates first-class workspace objects, so conflicts and audit trail entries
stay deterministic.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from src.content_index import build_content_index
from src.cot import contains_private_cot, scrub_private_cot
from src.evidence_highlight import scrub_highlight_tags
from src.workspace.state import (
    Artifact,
    EvidenceLink,
    Issue,
    PatchOp,
    PatchResult,
    Query,
    Section,
    WorkItem,
    WorkspacePatch,
    WorkspaceState,
    issue_id,
    merge_work_items,
)


def _scrub_workspace_value(value: Any) -> tuple[Any, list[str]]:
    clean, warnings = scrub_private_cot(value)
    clean, highlight_warnings = scrub_highlight_tags(clean)
    return clean, [*warnings, *highlight_warnings]


def _safe_int(value: Any, default: int = 0, *, minimum: int | None = None) -> int:
    """Coerce persisted/LLM values without letting one bad field abort a patch."""
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        parsed = default
    if minimum is not None:
        parsed = max(minimum, parsed)
    return parsed


def _next_revision(item: dict[str, Any]) -> int:
    return _safe_int(item.get("revision", 0), 0, minimum=0) + 1


def apply_workspace_patch(
    workspace: WorkspaceState,
    patch: WorkspacePatch,
) -> dict[str, Any]:
    """Apply a structured workspace patch with revision conflict checks."""
    workspace = workspace if isinstance(workspace, dict) else {}
    patch = patch if isinstance(patch, dict) else {}

    def _mapping(key: str) -> dict[str, Any]:
        value = workspace.get(key, {})
        return deepcopy(value) if isinstance(value, dict) else {}

    def _dict_list(key: str) -> list[dict[str, Any]]:
        value = workspace.get(key, [])
        return [deepcopy(item) for item in value if isinstance(item, dict)] \
            if isinstance(value, (list, tuple)) else []

    artifacts = _mapping("artifacts")
    sections = _mapping("sections")
    evidence_links = _mapping("evidence_links")
    issues = _mapping("issues")
    queries = _mapping("queries")
    evidence = _mapping("evidence")
    plan = _mapping("plan")
    control = _mapping("control")
    messages = _dict_list("messages")
    work_items = merge_work_items([], _dict_list("work_items"))

    raw_ops = patch.get("ops", [])
    ops = [op for op in raw_ops if isinstance(op, dict)] \
        if isinstance(raw_ops, (list, tuple)) else []

    result: PatchResult = {
        "patch_id": patch.get("patch_id", ""),
        "author": patch.get("author", ""),
        "session_id": patch.get("session_id", ""),
        "sequence": _safe_int(patch.get("sequence", 0)),
        "base_version": _safe_int(patch.get("base_version", 0)),
        "lock_scope": str(patch.get("lock_scope", "") or ""),
        "applied_ops": [],
        "rejected_ops": [],
        "created_issue_ids": [],
        "resolved_issue_ids": [],
        "status": "applied",
    }

    base_revisions = patch.get("base_revisions", {})
    base_revisions = base_revisions if isinstance(base_revisions, dict) else {}
    for op in ops:
        if contains_private_cot(op):
            _reject_op(result, op, "private CoT material cannot be written to the shared workspace")
            continue
        op, _highlight_warnings = scrub_highlight_tags(op)
        rejection = _revision_rejection(op, base_revisions, artifacts, sections, patch)
        if rejection:
            _reject_op(result, op, rejection)
            conflict_id = _create_conflict_issue(issues, op, patch)
            result["created_issue_ids"].append(conflict_id)
            continue

        applied = _apply_op(
            op,
            artifacts,
            sections,
            evidence_links,
            issues,
            queries,
            evidence,
            plan,
            control,
            messages,
            work_items,
            result,
            patch,
        )
        if applied:
            result["applied_ops"].append({
                "op": op.get("op", ""),
                "target_id": op.get("target_id", ""),
            })
        else:
            _reject_op(result, op, "unsupported or invalid patch operation")

    raw_resolved = patch.get("resolves_issue_ids", [])
    raw_resolved = raw_resolved if isinstance(raw_resolved, (list, tuple, set)) else []
    for iid in raw_resolved:
        issue = issues.get(iid)
        if isinstance(issue, dict) and issue.get("status") != "resolved":
            issue["status"] = "resolved"
            issue["resolved_by"] = patch.get("author", "")
            result["resolved_issue_ids"].append(iid)

    if result["rejected_ops"]:
        result["status"] = "partial" if result["applied_ops"] else "rejected"

    return {
        "artifacts": artifacts,
        "sections": sections,
        "evidence_links": evidence_links,
        "issues": issues,
        "queries": queries,
        "evidence": evidence,
        "plan": plan,
        "control": control,
        "messages": messages,
        "work_items": work_items,
        "patch_history": [result],
    }


def _revision_rejection(
    op: PatchOp,
    base_revisions: dict[str, int],
    artifacts: dict[str, Artifact],
    sections: dict[str, Section],
    patch: WorkspacePatch,
) -> str:
    target_id = str(op.get("target_id") or "")
    if not target_id or target_id not in base_revisions:
        return ""

    target_type = op.get("target_type")
    if target_type == "section":
        current = sections.get(target_id)
    elif target_type == "artifact":
        current = artifacts.get(target_id)
    else:
        current = None
    if current is None:
        return ""

    try:
        expected = int(base_revisions.get(target_id, 0) or 0)
    except (TypeError, ValueError, OverflowError):
        expected = 0
    try:
        actual = int(current.get("revision", 0) or 0)
    except (TypeError, ValueError, OverflowError):
        actual = 0
    if expected != actual:
        if _same_session_update(current, patch, expected, actual):
            return ""
        return f"revision conflict: expected {expected}, found {actual}"
    return ""


def _same_session_update(
    current: Artifact | Section,
    patch: WorkspacePatch,
    expected: int,
    actual: int,
) -> bool:
    session_id = str(patch.get("session_id") or "")
    if not session_id:
        return False
    if str(current.get("last_session_id") or "") != session_id:
        return False
    try:
        sequence = int(patch.get("sequence", 0) or 0)
    except (TypeError, ValueError, OverflowError):
        sequence = 0
    try:
        last_sequence = int(current.get("last_sequence", 0) or 0)
    except (TypeError, ValueError, OverflowError):
        last_sequence = 0
    return sequence > last_sequence and expected <= actual


def _apply_op(
    op: PatchOp,
    artifacts: dict[str, Artifact],
    sections: dict[str, Section],
    evidence_links: dict[str, EvidenceLink],
    issues: dict[str, Issue],
    queries: dict[str, Query],
    evidence: dict[str, Any],
    plan: dict[str, Any],
    control: dict[str, Any],
    messages: list[dict[str, Any]],
    work_items: list[WorkItem],
    result: PatchResult,
    patch: WorkspacePatch,
) -> bool:
    name = op.get("op")
    value = op.get("value")

    def _safe_list(raw: Any) -> list[Any]:
        return list(raw) if isinstance(raw, (list, tuple, set)) else []

    if name == "create_query" and isinstance(value, dict):
        clean_value, _warnings = _scrub_workspace_value(value)
        query: Query = dict(clean_value)
        qid = query.get("id")
        if not qid:
            return False
        query.setdefault("status", "active")
        query.setdefault("metadata", {})
        queries[qid] = query
        return True

    if name == "update_query_status":
        qid = str(op.get("target_id") or "")
        if qid not in queries:
            return False
        queries[qid]["status"] = str(value or "")
        return True

    if name == "replace_evidence_set" and isinstance(value, dict):
        value, _warnings = _scrub_workspace_value(value)
        evidence["sources"] = [
            source
            for source in _safe_list(value.get("sources", []))
            if isinstance(source, dict)
        ]
        evidence["table"] = [
            item
            for item in _safe_list(value.get("table", []))
            if isinstance(item, dict) and item.get("eid")
        ]
        return True

    if name == "upsert_evidence_source" and isinstance(value, dict):
        value, _warnings = _scrub_workspace_value(value)
        sources = [
            source for source in _safe_list(evidence.get("sources", []))
            if isinstance(source, dict)
        ]
        key = str(value.get("url") or value.get("id") or "")
        replaced = False
        if key:
            for idx, source in enumerate(sources):
                if str(source.get("url") or source.get("id") or "") == key:
                    sources[idx] = {**source, **value}
                    replaced = True
                    break
        if not replaced:
            sources.append(value)
        evidence["sources"] = sources
        return True

    if name == "upsert_evidence_item" and isinstance(value, dict):
        value, _warnings = _scrub_workspace_value(value)
        table = [
            item for item in _safe_list(evidence.get("table", []))
            if isinstance(item, dict)
        ]
        eid = str(value.get("eid") or "")
        if not eid:
            return False
        for idx, item in enumerate(table):
            if str(item.get("eid") or "") == eid:
                table[idx] = {**item, **value}
                break
        else:
            table.append(value)
        evidence["table"] = table
        return True

    if name == "append_evidence_diagnostic" and isinstance(value, dict):
        value, _warnings = _scrub_workspace_value(value)
        diagnostics = [
            item for item in _safe_list(evidence.get("diagnostics", []))
            if isinstance(item, dict)
        ]
        diagnostics.append(value)
        evidence["diagnostics"] = diagnostics
        return True

    if name == "update_plan" and isinstance(value, dict):
        value, _warnings = _scrub_workspace_value(value)
        plan.update(value)
        return True

    if name == "update_research_task" and isinstance(value, dict) and op.get("target_id"):
        execution = plan.setdefault("research_execution", {"tasks": {}, "usage": {}})
        task_id = str(op["target_id"])
        tasks = execution.setdefault("tasks", {})
        fields, _warnings = _scrub_workspace_value(value)
        usage = fields.pop("run_usage", None)
        tasks[task_id] = {**tasks.get(task_id, {}), **fields}
        if isinstance(usage, dict):
            execution["usage"] = usage
        return True

    if name == "update_control" and isinstance(value, dict):
        value, _warnings = _scrub_workspace_value(value)
        control.update(value)
        return True

    if name == "append_message" and isinstance(value, dict):
        value, _warnings = _scrub_workspace_value(value)
        messages.append(value)
        return True

    if name == "create_artifact" and isinstance(value, dict):
        clean_value, _warnings = _scrub_workspace_value(value)
        artifact: Artifact = dict(clean_value)
        aid = artifact.get("id")
        if not aid:
            return False
        artifact.setdefault("revision", 0)
        artifact["section_ids"] = [
            str(item) for item in _safe_list(artifact.get("section_ids", []))
        ]
        artifact["evidence_ids"] = [
            str(item) for item in _safe_list(artifact.get("evidence_ids", []))
        ]
        _attach_content_index(artifact, target_type="artifact", target_id=str(aid))
        _mark_patch_owner(artifact, patch)
        artifacts[aid] = artifact
        return True

    if name == "create_section" and isinstance(value, dict):
        clean_value, _warnings = _scrub_workspace_value(value)
        section: Section = dict(clean_value)
        sid = section.get("id")
        aid = section.get("artifact_id")
        if not sid or not aid:
            return False
        section.setdefault("revision", 0)
        section["evidence_ids"] = [
            str(item) for item in _safe_list(section.get("evidence_ids", []))
        ]
        section["issue_ids"] = [
            str(item) for item in _safe_list(section.get("issue_ids", []))
        ]
        _attach_content_index(section, target_type="section", target_id=str(sid))
        _mark_patch_owner(section, patch)
        sections[sid] = section
        if aid in artifacts:
            section_ids = _safe_list(artifacts[aid].get("section_ids", []))
            if sid not in section_ids:
                section_ids.append(sid)
            artifacts[aid]["section_ids"] = section_ids
            artifacts[aid]["revision"] = _next_revision(artifacts[aid])
            _mark_patch_owner(artifacts[aid], patch)
        return True

    if name == "update_artifact" and isinstance(value, dict):
        value, _warnings = _scrub_workspace_value(value)
        aid = str(op.get("target_id") or "")
        if aid not in artifacts:
            return False
        for key in (
            "title", "content", "summary", "status", "metadata",
            "evidence_ids", "section_ids", "provenance",
        ):
            if key in value:
                artifacts[aid][key] = value[key]
        if "content" in value:
            _attach_content_index(artifacts[aid], target_type="artifact", target_id=aid)
        artifacts[aid]["revision"] = _next_revision(artifacts[aid])
        _mark_patch_owner(artifacts[aid], patch)
        return True

    if name == "update_section_content":
        sid = str(op.get("target_id") or "")
        if sid not in sections:
            return False
        clean_value, _warnings = _scrub_workspace_value(value)
        content = str(clean_value if clean_value is not None else "")
        sections[sid]["content"] = content
        _attach_content_index(sections[sid], target_type="section", target_id=sid)
        sections[sid]["revision"] = _next_revision(sections[sid])
        _mark_patch_owner(sections[sid], patch)
        return True

    if name == "replace_section_evidence_links" and isinstance(value, list):
        value, _warnings = _scrub_workspace_value(value)
        sid = str(op.get("target_id") or "")
        if sid not in sections:
            return False
        for link_id, link in list(evidence_links.items()):
            if not isinstance(link, dict):
                continue
            if link.get("target_type") == "section" and link.get("target_id") == sid:
                evidence_links.pop(link_id, None)
        eids: list[str] = []
        for raw_link in value:
            if not isinstance(raw_link, dict):
                continue
            link: EvidenceLink = dict(raw_link)
            link_id = link.get("id")
            eid = link.get("evidence_id")
            if not link_id or not eid:
                continue
            evidence_links[link_id] = link
            eids.append(eid)
        sections[sid]["evidence_ids"] = sorted(set(eids))
        _mark_patch_owner(sections[sid], patch)
        return True

    if name == "create_issue" and isinstance(value, dict):
        clean_value, _warnings = _scrub_workspace_value(value)
        issue: Issue = dict(clean_value)
        iid = issue.get("id")
        if not iid:
            return False
        issue.setdefault("status", "open")
        issues[iid] = issue
        result["created_issue_ids"].append(iid)
        target_id = issue.get("target_id")
        if issue.get("target_type") == "section" and target_id in sections:
            ids = _safe_list(sections[target_id].get("issue_ids", []))
            if iid not in ids:
                ids.append(iid)
            sections[target_id]["issue_ids"] = ids
        return True

    if name == "resolve_issue":
        iid = str(op.get("target_id") or value or "")
        if iid not in issues:
            return False
        issues[iid]["status"] = "resolved"
        issues[iid]["resolved_by"] = patch.get("author", "")
        rationale = str(op.get("rationale") or "")
        if rationale:
            issues[iid]["resolution_rationale"] = rationale
        result["resolved_issue_ids"].append(iid)
        return True

    if name == "create_work_item" and isinstance(value, dict):
        clean_value, _warnings = _scrub_workspace_value(value)
        item: WorkItem = dict(clean_value)
        if not isinstance(item.get("id"), str) or not item["id"]:
            return False
        item.setdefault("status", "queued")
        work_items[:] = merge_work_items(work_items, [item])
        return True

    if name == "supersede_artifact":
        aid = str(op.get("target_id") or "")
        if aid not in artifacts:
            return False
        artifacts[aid]["status"] = "superseded"
        artifacts[aid]["revision"] = _next_revision(artifacts[aid])
        _mark_patch_owner(artifacts[aid], patch)
        # Sections and citation links are projections of the artifact.  Keep
        # them out of downstream context/quality calculations once their
        # parent revision is superseded; otherwise every draft rewrite leaves
        # an additional active section and the prompt grows on each retry.
        for sid, section in sections.items():
            if not isinstance(section, dict) or str(section.get("artifact_id") or "") != aid:
                continue
            section["status"] = "superseded"
            section["revision"] = _next_revision(section)
            _mark_patch_owner(section, patch)
            for link_id, link in list(evidence_links.items()):
                if (
                    isinstance(link, dict)
                    and link.get("target_type") == "section"
                    and str(link.get("target_id") or "") == str(sid)
                ):
                    evidence_links.pop(link_id, None)
        return True

    return False


def _mark_patch_owner(item: dict[str, Any], patch: WorkspacePatch) -> None:
    session_id = str(patch.get("session_id") or "")
    patch_id = str(patch.get("patch_id") or "")
    sequence = _safe_int(patch.get("sequence", 0), 0, minimum=0)
    if session_id:
        item["last_session_id"] = session_id
    if patch_id:
        item["last_patch_id"] = patch_id
    if sequence:
        item["last_sequence"] = sequence


def _attach_content_index(
    item: dict[str, Any],
    *,
    target_type: str,
    target_id: str,
) -> None:
    content, _warnings = scrub_highlight_tags(str(item.get("content") or ""))
    if content != item.get("content"):
        item["content"] = content
    if not content.strip():
        return
    raw_metadata = item.get("metadata")
    metadata = dict(raw_metadata) if isinstance(raw_metadata, dict) else {}
    metadata["content_index"] = build_content_index(
        content,
        target_id=target_id,
        target_type=target_type,
    )
    item["metadata"] = metadata


def _reject_op(result: PatchResult, op: PatchOp, reason: str) -> None:
    result["rejected_ops"].append({
        "op": op.get("op", ""),
        "target_id": op.get("target_id", ""),
        "reason": reason,
    })


def _create_conflict_issue(
    issues: dict[str, Issue],
    op: PatchOp,
    patch: WorkspacePatch,
) -> str:
    target_id = str(op.get("target_id") or "workspace")
    iid = issue_id("merge_conflict", target_id)
    issues[iid] = {
        "id": iid,
        "type": "merge_conflict",
        "severity": "blocker",
        "target_type": str(op.get("target_type") or "workspace"),
        "target_id": target_id,
        "status": "open",
        "rationale": (
            f"Patch {patch.get('patch_id', '')} from {patch.get('author', '')} "
            "was rejected because the target revision changed."
        ),
        "created_by": "workspace_reducer",
        "metadata": {"patch_id": patch.get("patch_id", ""), "op": op},
    }
    if patch.get("session_id"):
        issues[iid]["metadata"]["session_id"] = patch.get("session_id")
    if patch.get("sequence"):
        issues[iid]["metadata"]["sequence"] = patch.get("sequence")
    return iid

