"""Read and submit research results through the workspace store."""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
from collections.abc import Iterable
from typing import Any, Literal
from urllib.parse import urlsplit

from src.cot import contains_private_cot
from src.document_fingerprints import FingerprintIndex
from src.nodes.search import _evidence_identity, _evidence_number
from src.ports.workspace_store import WorkspaceStorePort
from src.utils import evidence_is_admissible, query_tokens, stable_hash
from src.workspace.blackboard import submit_workspace_patch
from src.workspace.research import normalize_research_text, research_execution, research_result_id
from src.workspace.state import PatchOp, WorkspaceState, extract_evidence_ids, issue_id

BlackboardKind = Literal["any", "evidence", "artifact", "issue"]


def relevant_excerpt(text: str, query: str, limit: int = 500) -> str:
    text = " ".join(text.split())
    if len(text) <= limit or not query:
        return text[:limit]
    searchable = text.lower()
    terms = query_tokens(query)
    match = searchable.find(query.lower())
    if match < 0:
        match = next((position for term in terms if (position := searchable.find(term)) >= 0), 0)
    start = max(0, match - limit // 4)
    return text[start:start + limit]


def source_text(evidence: dict) -> str:
    return " ".join(str(evidence.get("extracted_text") or evidence.get("snippet") or "").split())


def _mentions_terms(text: str, terms: list[str]) -> bool:
    normalized = normalize_research_text(text)
    for term in terms:
        term = normalize_research_text(term)
        if term and (f" {term} " in f" {normalized} " if term.isascii() else term in normalized):
            return True
    return False


def _current_passages(passages: list[dict], evidence: dict[str, dict]) -> list[dict]:
    return [
        row for row in passages
        if (record := evidence.get(row["ref"])) and evidence_is_admissible(record)
        and row["text"] and row["text"] in source_text(record)
    ]


def _has_scope(item: dict, text: str) -> bool:
    return not item.get("scope_terms") or _mentions_terms(text, item["scope_terms"])


def needs_corroboration(text: str) -> bool:
    return bool(re.search(r"\d\s*(?:%|％|percent\b|个百分点)", text, re.IGNORECASE))


def source_origin_count(items: Iterable[dict[str, Any]]) -> int:
    fingerprints = FingerprintIndex()
    origins = set()
    for item in items:
        fingerprint = str(item.get("document_fingerprint") or "")
        if fingerprints.contains(fingerprint):
            continue
        fingerprints.add(fingerprint)
        try:
            host = urlsplit(str(item.get("final_url") or item.get("url") or "")).hostname or ""
        except ValueError:
            host = ""
        if item.get("local_source"):
            origin = re.sub(r"\s*\(chunk \d+\)$", "", str(item.get("title") or ""))
        else:
            origin = host.removeprefix("www.")
        if origin:
            origins.add(origin.casefold())
    return len(origins)


def recover_research_deliveries(items: list[dict], passages: list[dict], evidence: dict[str, dict]) -> list[dict]:
    """Use a current, unambiguous observed passage for each recoverable item."""
    current = _current_passages(passages, evidence)
    deliveries = []
    for item in items:
        eligible = {
            row["text"]: row["ref"] for row in current
            if _mentions_terms(row["text"], item["evidence_terms"]) and _has_scope(item, row["text"])
        }
        passage = max(eligible, key=len, default="")
        if passage and all(other in passage for other in eligible) and not needs_corroboration(passage):
            deliveries.append({"item_id": item["id"], "evidence_ref": eligible[passage], "quote": passage})
        else:
            deliveries.append({"item_id": item["id"], "gap":
                               "The inspected evidence did not establish a single result with the required scope and support."})
    return deliveries


def search_snapshot(
    workspace: WorkspaceState, query: str, kind: BlackboardKind, limit: int,
) -> list[dict[str, Any]]:
    """Rank active workspace records and return bounded excerpts."""
    query = query.strip().lower()
    terms = set(query_tokens(query))
    ranked: list[tuple[int, dict[str, Any]]] = []
    groups = (
        ("evidence", workspace.get("evidence", {}).get("table", [])),
        ("artifact", workspace.get("artifacts", {}).values()),
        ("issue", workspace.get("issues", {}).values()),
    )
    for record_kind, records in groups:
        if kind not in ("any", record_kind):
            continue
        for item in records:
            if not isinstance(item, dict) or item.get("status") in {
                "superseded", "failed", "resolved", "waived",
            }:
                continue
            record_id = str(item.get("eid") or item.get("id") or "")
            title = str(item.get("title") or item.get("type") or "")
            body = "\n".join(str(item.get(key) or "") for key in (
                "summary", "snippet", "content", "extracted_text", "rationale",
            ))
            headline = f"{record_id} {title}".lower()
            body_text = body.lower()
            if query:
                score = 6 * int(query in headline) + 3 * int(query in body_text)
                score += sum(2 * (term in headline) + (term in body_text) for term in terms)
                if not score:
                    continue
            else:
                score = 0
            result = {
                "id": record_id,
                "kind": record_kind,
                "title": title[:160],
                "excerpt": relevant_excerpt(body, query),
                "status": str(item.get("status") or ""),
            }
            if record_kind == "evidence":
                result.update(url=item.get("url"), citable=evidence_is_admissible(item))
            ranked.append((score, result))
    ranked.sort(key=lambda match: (-match[0], match[1]["id"]))
    return [result for _, result in ranked[:limit]]


def _prepare_evidence(
    current: list[dict[str, Any]],
    refs: list[str],
    candidates: dict[str, dict[str, Any]],
) -> tuple[dict[str, str], list[PatchOp]]:
    by_id = {str(item["eid"]): item for item in current if item.get("eid")}
    by_identity = {_evidence_identity(item): item for item in by_id.values()}
    by_fingerprint = {
        item["document_fingerprint"]: item
        for item in by_id.values()
        if item.get("document_fingerprint") and evidence_is_admissible(item)
    }
    number = max((_evidence_number(eid) for eid in by_id), default=0)
    ids: dict[str, str] = {}
    ops: list[PatchOp] = []
    for ref in refs:
        if ref in by_id:
            if not evidence_is_admissible(by_id[ref]):
                raise ValueError(f"Evidence is not citable: {ref}")
            ids[ref] = ref
            continue
        candidate = candidates.get(ref)
        if candidate is None or not candidate.get("citable") or not evidence_is_admissible(candidate):
            raise ValueError(f"Use a citable evidence ID or an inspected candidate: {ref}")
        identity = _evidence_identity(candidate)
        fingerprint = candidate.get("document_fingerprint")
        existing = by_fingerprint.get(fingerprint) or by_identity.get(identity)
        if existing and evidence_is_admissible(existing) and existing.get("citable") is True:
            ids[ref] = existing["eid"]
            continue
        if existing:
            eid = existing["eid"]
        else:
            number += 1
            eid = f"E{number:03d}"
        item = {**candidate, "eid": eid}
        by_identity[identity] = item
        if fingerprint:
            by_fingerprint[fingerprint] = item
        ids[ref] = eid
        ops.extend([
            {"op": "upsert_evidence_source", "value": item},
            {"op": "upsert_evidence_item", "value": item},
        ])
    return ids, ops


def _check_deliveries(
    items: list[dict], deliveries: list[dict] | None, passages: list[dict],
    evidence: dict[str, dict], cited: list[str],
) -> list[dict]:
    required = {item["id"]: item for item in items}
    supplied = {row["item_id"]: row for row in deliveries or []}
    if not deliveries or len(supplied) != len(deliveries) or supplied.keys() != required.keys():
        raise ValueError("Submit one delivery or gap for each assigned item.")
    if {row["evidence_ref"] for row in deliveries if row["evidence_ref"]} != set(cited):
        raise ValueError("Match evidence_refs to the references in the deliveries.")
    current = _current_passages(passages, evidence)
    validated = []
    for item_id, item in required.items():
        row = supplied[item_id]
        label = item["label"]
        if row["gap"]:
            validated.append({"item_id": item_id, "label": label, "gap": row["gap"].strip()})
            continue
        ref = row["evidence_ref"]
        quote = " ".join((row["quote"] or "").split())
        surrounding = [row["text"] for row in current if row["ref"] == ref and quote and quote in row["text"]]
        if not surrounding:
            raise ValueError(f"{item_id}: quote the inspected text from a current citable source.")
        if not _mentions_terms(quote, item["evidence_terms"]):
            raise ValueError(f"{item_id}: quote a passage that discusses the assigned item or report a gap.")
        applicable = [text for text in surrounding if _has_scope(item, text)]
        if not applicable:
            raise ValueError(f"{item_id}: the inspected passage must include the required applicability conditions.")
        validated.append({"item_id": item_id, "label": label, "evidence_ref": ref,
                          "quote": max(applicable, key=len)})
    return validated


def _retryable_store_error(error: Exception) -> bool:
    if isinstance(error, (ConnectionError, TimeoutError)):
        return True
    if isinstance(error, sqlite3.OperationalError):
        code = getattr(error, "sqlite_errorcode", 0)
        return (code & 0xff) in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}
    sqlstate = str(getattr(error, "sqlstate", ""))
    return sqlstate.startswith("08") or sqlstate in {"40001", "40P01", "55P03"}


async def submit_research_result(
    store: WorkspaceStorePort,
    run_id: str,
    *,
    agent: str,
    task_id: str,
    findings: str,
    evidence_refs: list[str],
    open_questions: list[str],
    candidates: dict[str, dict[str, Any]],
    deliveries: list[dict] | None = None,
) -> dict[str, Any]:
    """Publish one result per task. Rebuild evidence IDs if the snapshot changes."""
    result_id = research_result_id(agent, task_id)
    identity = [findings, evidence_refs, open_questions]
    if deliveries is not None:
        identity.append(deliveries)
    fingerprint = stable_hash(json.dumps(identity))

    for _ in range(3):
        try:
            workspace = await store.get_snapshot(run_id)
        except Exception as error:
            if not _retryable_store_error(error):
                raise
            await asyncio.sleep(0.05)
            continue
        version = workspace["version"]
        existing = workspace["artifacts"].get(result_id)
        if existing is not None:
            metadata = existing.get("metadata", {})
            if metadata.get("submission_fingerprint") != fingerprint:
                return {"status": "conflict", "artifact_id": result_id, "error": "Task already submitted."}
            return {
                "status": "applied",
                "artifact_id": result_id,
                "evidence_ids": existing["evidence_ids"],
                "issue_ids": metadata.get("issue_ids") or [
                    issue_id("research_gap", f"{result_id}-{index}") for index in range(len(open_questions))
                ],
                "unresolved_items": metadata.get("unresolved_items", []),
            }
        task = research_execution(workspace)["tasks"].get(task_id, {})
        specification = task.get("specification") or {}
        items = specification.get("acceptance_items") or []
        current = workspace["evidence"]["table"]
        if specification.get("assignee", agent) != agent:
            return {"status": "rejected", "error": "The result must be submitted by the assigned Agent."}
        if deliveries is not None and not items:
            return {"status": "rejected", "error": "This task has no structured items. Use findings and evidence_refs."}
        rows = []
        try:
            ids, ops = _prepare_evidence(current, evidence_refs, candidates)
            if items:
                by_id = {item["eid"]: item for item in current if item.get("eid")}
                by_id.update({op["value"]["eid"]: op["value"] for op in ops if op["op"] == "upsert_evidence_item"})
                effective = {ref: by_id[eid] for ref, eid in ids.items()}
                rows = _check_deliveries(
                    items, deliveries, task.get("inspected_passages", []),
                    effective, evidence_refs,
                )
                if not open_questions and any(needs_corroboration(row.get("quote", "")) for row in rows):
                    if source_origin_count(effective.values()) < 2:
                        raise ValueError("Record a corroboration gap for a quantitative claim with one origin.")
        except ValueError as error:
            return {"status": "rejected", "error": str(error)}
        evidence_ids = list(dict.fromkeys(ids.values()))
        missing_refs = set(extract_evidence_ids(findings)) - set(evidence_ids) if not rows else set()
        if missing_refs:
            return {"status": "rejected", "error": f"Include cited IDs in evidence_refs: {sorted(missing_refs)}"}
        content = findings
        questions = list(open_questions)
        unresolved = []
        if rows:
            content = "\n".join(
                f"- {row['label']} [{ids[row['evidence_ref']]}] {row['quote']}" if "quote" in row
                else f"- {row['label']} (open) {row['gap']}"
                for row in rows
            )
            questions.extend(f"{row['label']} — {row['gap']}" for row in rows if "gap" in row)
            unresolved = [row["item_id"] for row in rows if "gap" in row]
        questions = list(dict.fromkeys(questions))
        issue_ids = [issue_id("research_gap", f"{result_id}-{index}") for index in range(len(questions))]
        if ops:
            pending = workspace.get("plan", {}).get("research_memory_pending", [])
            new_ids = [op["value"]["eid"] for op in ops if op["op"] == "upsert_evidence_item"]
            ops.append({"op": "update_plan", "value": {
                "research_evidence_pending": True, "research_memory_pending": list(dict.fromkeys([*pending, *new_ids])),
            }})
        ops.append({"op": "create_artifact", "value": {
            "id": result_id,
            "type": "research_result",
            "title": f"Research result for {task_id}",
            "content": content,
            "created_by": agent,
            "iteration": workspace["run"]["iteration"],
            "status": "active",
            "evidence_ids": evidence_ids,
            "metadata": {"task_id": task_id, "submission_fingerprint": fingerprint,
                         "issue_ids": issue_ids, "unresolved_items": unresolved,
                         **({"recovered_from_observations": True} if task.get("evidence_recovery") else {})},
        }})
        for question_id, question in zip(issue_ids, questions):
            ops.append({"op": "create_issue", "value": {
                "id": question_id,
                "type": "research_gap",
                "target_type": "artifact",
                "target_id": result_id,
                "severity": "warning",
                "status": "open",
                "rationale": question,
                "created_by": agent,
            }})
        if contains_private_cot(ops):
            return {"status": "rejected", "error": "Submit public findings and evidence only."}

        try:
            patch_result = await submit_workspace_patch(
                store, run_id,
                {
                    "patch_id": result_id,
                    "author": agent,
                    "base_version": version,
                    "lock_scope": "evidence" if any(op["op"] == "upsert_evidence_item" for op in ops) else result_id,
                    "ops": ops,
                },
                expected_version=version,
            )
        except Exception as error:
            if not _retryable_store_error(error):
                raise
            # A lost response may hide a successful commit. Re-read the receipt first.
            await asyncio.sleep(0.05)
            continue
        if patch_result["status"] == "applied":
            return {
                "status": "applied", "artifact_id": result_id,
                "evidence_ids": evidence_ids, "issue_ids": issue_ids,
                "unresolved_items": unresolved,
            }
        rejected = patch_result.get("rejected_ops", [])
        if not rejected or any(op.get("op") != "workspace_version" for op in rejected):
            return {"status": patch_result["status"], "rejected_ops": rejected}
    return {
        "status": "conflict", "retryable": True,
        "error": "Workspace was unavailable or changed during submission. Retry with the same result.",
    }
