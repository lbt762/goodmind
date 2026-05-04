"""Patch reducer for the shared workspace blackboard.

Agents should propose WorkspacePatch objects. This reducer is the only place
that mutates first-class workspace objects, so conflicts and audit trail entries
stay deterministic.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from src.workspace_state import (
    Artifact,
    EvidenceLink,
    Issue,
    PatchOp,
    PatchResult,
    Section,
    WorkItem,
    WorkspacePatch,
    WorkspaceState,
    issue_id,
)


def apply_workspace_patch(
    workspace: WorkspaceState,
    patch: WorkspacePatch,
) -> dict[str, Any]:
    """Apply a structured workspace patch with revision conflict checks."""
    artifacts = deepcopy(workspace.get("artifacts", {}))
    sections = deepcopy(workspace.get("sections", {}))
    evidence_links = deepcopy(workspace.get("evidence_links", {}))
    issues = deepcopy(workspace.get("issues", {}))
    work_items = list(workspace.get("work_items", []))

    result: PatchResult = {
        "patch_id": patch.get("patch_id", ""),
        "author": patch.get("author", ""),
        "applied_ops": [],
        "rejected_ops": [],
        "created_issue_ids": [],
        "resolved_issue_ids": [],
        "status": "applied",
    }

    base_revisions = patch.get("base_revisions", {}) or {}
    for op in patch.get("ops", []) or []:
        rejection = _revision_rejection(op, base_revisions, artifacts, sections)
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
        "work_items": work_items,
        "patch_history": [result],
    }


def _revision_rejection(
    op: PatchOp,
    base_revisions: dict[str, int],
    artifacts: dict[str, Artifact],
    sections: dict[str, Section],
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
        return f"revision conflict: expected {expected}, found {actual}"
    return ""


def _apply_op(
    op: PatchOp,
    artifacts: dict[str, Artifact],
    sections: dict[str, Section],
    evidence_links: dict[str, EvidenceLink],
    issues: dict[str, Issue],
    work_items: list[WorkItem],
    result: PatchResult,
    patch: WorkspacePatch,
) -> bool:
    name = op.get("op")
    value = op.get("value")
    if name == "create_artifact" and isinstance(value, dict):
        artifact: Artifact = dict(value)
        aid = artifact.get("id")
        if not aid:
            return False
        artifact.setdefault("revision", 0)
        artifact.setdefault("section_ids", [])
        artifacts[aid] = artifact
        return True

    if name == "create_section" and isinstance(value, dict):
        section: Section = dict(value)
        sid = section.get("id")
        aid = section.get("artifact_id")
        if not sid or not aid:
            return False
        section.setdefault("revision", 0)
        section.setdefault("evidence_ids", [])
        section.setdefault("issue_ids", [])
        sections[sid] = section
        if aid in artifacts:
            section_ids = list(artifacts[aid].get("section_ids", []))
            if sid not in section_ids:
                section_ids.append(sid)
            artifacts[aid]["section_ids"] = section_ids
            artifacts[aid]["revision"] = int(artifacts[aid].get("revision", 0)) + 1
        return True

    if name == "update_artifact" and isinstance(value, dict):
        aid = str(op.get("target_id") or "")
        if aid not in artifacts:
            return False
        for key in (
            "title", "content", "summary", "status", "metadata",
            "evidence_ids", "section_ids", "provenance",
        ):
            if key in value:
                artifacts[aid][key] = value[key]
        artifacts[aid]["revision"] = int(artifacts[aid].get("revision", 0)) + 1
        return True

    if name == "update_section_content":
        sid = str(op.get("target_id") or "")
        if sid not in sections:
            return False
        content = str(value if value is not None else "")
        sections[sid]["content"] = content
        sections[sid]["revision"] = int(sections[sid].get("revision", 0)) + 1
        return True

    if name == "replace_section_evidence_links" and isinstance(value, list):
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
        sections[sid]["revision"] = int(sections[sid].get("revision", 0)) + 1
        return True

    if name == "create_issue" and isinstance(value, dict):
        issue: Issue = dict(value)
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
        item: WorkItem = dict(value)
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
        return True

    return False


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
    return iid
