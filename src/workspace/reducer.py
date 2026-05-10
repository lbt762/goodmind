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
)


def _scrub_workspace_value(value: Any) -> tuple[Any, list[str]]:
    clean, warnings = scrub_private_cot(value)
    clean, highlight_warnings = scrub_highlight_tags(clean)
    return clean, [*warnings, *highlight_warnings]


def apply_workspace_patch(
    workspace: WorkspaceState,
    patch: WorkspacePatch,
) -> dict[str, Any]:
    """Apply a structured workspace patch with revision conflict checks."""
    artifacts = deepcopy(workspace.get("artifacts", {}))
    sections = deepcopy(workspace.get("sections", {}))
    evidence_links = deepcopy(workspace.get("evidence_links", {}))
    issues = deepcopy(workspace.get("issues", {}))
    queries = deepcopy(workspace.get("queries", {}))
    evidence = deepcopy(workspace.get("evidence", {}))
    plan = deepcopy(workspace.get("plan", {}))
    control = deepcopy(workspace.get("control", {}))
    messages = list(workspace.get("messages", []))
    work_items = list(workspace.get("work_items", []))

    result: PatchResult = {
        "patch_id": patch.get("patch_id", ""),
        "author": patch.get("author", ""),
        "session_id": patch.get("session_id", ""),
        "sequence": int(patch.get("sequence", 0) or 0),
        "base_version": int(patch.get("base_version", 0) or 0),
        "lock_scope": patch.get("lock_scope", ""),
        "applied_ops": [],
        "rejected_ops": [],
        "created_issue_ids": [],
        "resolved_issue_ids": [],
        "status": "applied",
    }

    base_revisions = patch.get("base_revisions", {}) or {}
    for op in patch.get("ops", []) or []:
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

    for iid in patch.get("resolves_issue_ids", []) or []:
        if iid in issues and issues[iid].get("status") != "resolved":
            issues[iid]["status"] = "resolved"
            issues[iid]["resolved_by"] = patch.get("author", "")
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

    expected = int(base_revisions.get(target_id, 0))
    actual = int(current.get("revision", 0))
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
    sequence = int(patch.get("sequence", 0) or 0)
    last_sequence = int(current.get("last_sequence", 0) or 0)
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
            for source in value.get("sources", []) or []
            if isinstance(source, dict)
        ]
        evidence["table"] = [
            item
            for item in value.get("table", []) or []
            if isinstance(item, dict) and item.get("eid")
        ]
        return True

    if name == "upsert_evidence_source" and isinstance(value, dict):
        value, _warnings = _scrub_workspace_value(value)
        sources = list(evidence.get("sources", []) or [])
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
        table = list(evidence.get("table", []) or [])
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
        diagnostics = list(evidence.get("diagnostics", []) or [])
        diagnostics.append(value)
        evidence["diagnostics"] = diagnostics
        return True

    if name == "update_plan" and isinstance(value, dict):
        value, _warnings = _scrub_workspace_value(value)
        plan.update(value)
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
        artifact.setdefault("section_ids", [])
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
        section.setdefault("evidence_ids", [])
        section.setdefault("issue_ids", [])
        _attach_content_index(section, target_type="section", target_id=str(sid))
        _mark_patch_owner(section, patch)
        sections[sid] = section
        if aid in artifacts:
            section_ids = list(artifacts[aid].get("section_ids", []))
            if sid not in section_ids:
                section_ids.append(sid)
            artifacts[aid]["section_ids"] = section_ids
            artifacts[aid]["revision"] = int(artifacts[aid].get("revision", 0)) + 1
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
        artifacts[aid]["revision"] = int(artifacts[aid].get("revision", 0)) + 1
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
        sections[sid]["revision"] = int(sections[sid].get("revision", 0)) + 1
        _mark_patch_owner(sections[sid], patch)
        return True

    if name == "replace_section_evidence_links" and isinstance(value, list):
        value, _warnings = _scrub_workspace_value(value)
        sid = str(op.get("target_id") or "")
        if sid not in sections:
            return False
        for link_id, link in list(evidence_links.items()):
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
            ids = list(sections[target_id].get("issue_ids", []))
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
        result["resolved_issue_ids"].append(iid)
        return True

    if name == "create_work_item" and isinstance(value, dict):
        clean_value, _warnings = _scrub_workspace_value(value)
        item: WorkItem = dict(clean_value)
        if not item.get("id"):
            return False
        work_items.append(item)
        return True

    if name == "supersede_artifact":
        aid = str(op.get("target_id") or "")
        if aid not in artifacts:
            return False
        artifacts[aid]["status"] = "superseded"
        artifacts[aid]["revision"] = int(artifacts[aid].get("revision", 0)) + 1
        _mark_patch_owner(artifacts[aid], patch)
        return True

    return False


def _mark_patch_owner(item: dict[str, Any], patch: WorkspacePatch) -> None:
    session_id = str(patch.get("session_id") or "")
    patch_id = str(patch.get("patch_id") or "")
    sequence = int(patch.get("sequence", 0) or 0)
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
    metadata = dict(item.get("metadata") or {})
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

