"""Transient evidence highlighting for model-visible workspace context.

Highlights are derived attention hints. They must never become native
workspace content, patch data, snapshots, or final artifacts.
"""

from __future__ import annotations

import re
from typing import Any

from src.utils import clean_text

HIGHLIGHT_START = "<start_important"
HIGHLIGHT_END = "</end_important>"
HIGHLIGHT_TAG_MARKERS = (
    "<start_important",
    "</start_important>",
    "<end_important",
    "</end_important>",
)

_HIGHLIGHT_BLOCK_RE = re.compile(
    r"<start_important\b[^>]*>(.*?)</end_important>",
    flags=re.IGNORECASE | re.DOTALL,
)
_HIGHLIGHT_TAG_RE = re.compile(
    r"</?(?:start_important|end_important)\b[^>]*>",
    flags=re.IGNORECASE,
)

_STAGE_TERMS: dict[str, tuple[str, ...]] = {
    "generate_query": ("question", "gap", "unknown", "source", "search"),
    "write_report": ("reports", "found", "shows", "evidence", "because"),
    "report_v2": ("reports", "found", "shows", "evidence", "because"),
    "deep_analysis": ("trade-off", "risk", "because", "therefore", "conflict"),
    "draft": ("should", "must", "recommend", "risk", "therefore"),
    "review": ("risk", "unsupported", "missing", "verify", "concern"),
    "verify": ("claim", "evidence", "unsupported", "verify", "citation"),
    "finalize": ("recommend", "should", "risk", "because", "therefore"),
    "finalize_meta": ("summary", "question", "recommend", "risk", "because"),
    "markdown": ("recommend", "summary", "evidence", "risk"),
    "controller": ("issue", "next", "risk", "blocked", "quality"),
}

_DEFAULT_MAX_BLOCKS = 8
_DEFAULT_BUDGET_RATIO = 0.15


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        parsed = float(value)
        return parsed if parsed == parsed and parsed not in {float("inf"), float("-inf")} else default
    except (TypeError, ValueError, OverflowError):
        return default


def contains_highlight_tags(value: Any) -> bool:
    """Return true when a JSON-like value contains evidence highlight tags."""
    if isinstance(value, dict):
        return any(contains_highlight_tags(k) or contains_highlight_tags(v) for k, v in value.items())
    if isinstance(value, (list, tuple, set)):
        return any(contains_highlight_tags(item) for item in value)
    if isinstance(value, str):
        lowered = value.lower()
        return any(marker in lowered for marker in HIGHLIGHT_TAG_MARKERS)
    return False


def scrub_highlight_tags(value: Any) -> tuple[Any, list[str]]:
    """Remove transient highlight tags from arbitrary JSON-like data."""
    warnings: list[str] = []
    return _scrub(value, warnings, path="$"), warnings


def build_evidence_highlights(
    workspace: dict[str, Any],
    purpose: str,
    *,
    max_blocks: int | None = None,
    budget_ratio: float = _DEFAULT_BUDGET_RATIO,
) -> dict[str, Any]:
    """Select a compact set of important indexed blocks for a model call."""
    workspace = workspace if isinstance(workspace, dict) else {}
    purpose = str(purpose or "agent")
    max_blocks = (
        _max_blocks_for_purpose(purpose)
        if max_blocks is None else max(1, _safe_int(max_blocks, _DEFAULT_MAX_BLOCKS))
    )
    budget_ratio = max(0.01, min(1.0, _safe_float(budget_ratio, _DEFAULT_BUDGET_RATIO)))
    candidates = _candidate_blocks(workspace)
    try:
        workspace_version = max(0, _safe_int(workspace.get("version", 0), 0))
    except AttributeError:
        workspace_version = 0
    if not candidates:
        return _empty_result(purpose, workspace_version=workspace_version)

    open_targets = _open_issue_targets(workspace)
    recent_targets = _recent_write_targets(workspace)
    evidence_ids = _known_evidence_ids(workspace)
    stage_terms = _stage_terms(purpose)

    scored: list[dict[str, Any]] = []
    for candidate in candidates:
        score, reasons = _score_candidate(
            candidate,
            open_targets=open_targets,
            recent_targets=recent_targets,
            evidence_ids=evidence_ids,
            stage_terms=stage_terms,
        )
        if score <= 0:
            continue
        row = dict(candidate)
        row["score"] = round(score, 3)
        row["reasons"] = reasons
        scored.append(row)

    if not scored:
        return _empty_result(
            purpose,
            workspace_version=workspace_version,
            candidate_count=len(candidates),
        )

    limit = min(
        max(1, int(max_blocks)),
        max(1, int(round(len(candidates) * max(0.01, float(budget_ratio))))),
    )
    selected = sorted(
        scored,
        key=lambda item: (
            -float(item.get("score", 0.0)),
            str(item.get("target_type") or ""),
            str(item.get("target_id") or ""),
            _safe_int(item.get("ordinal", 0), 0),
        ),
    )[:limit]
    selected = sorted(
        selected,
        key=lambda item: (
            str(item.get("target_type") or ""),
            str(item.get("target_id") or ""),
            _safe_int(item.get("ordinal", 0), 0),
        ),
    )
    highlighted_text = "\n\n".join(_format_highlight(item) for item in selected)
    return {
        "schema_version": 1,
        "purpose": purpose,
        "workspace_version": workspace_version,
        "budget": {
            "max_blocks": max_blocks,
            "budget_ratio": budget_ratio,
            "candidate_count": len(candidates),
            "selected_count": len(selected),
        },
        "selected_blocks": [_public_block(item) for item in selected],
        "text": highlighted_text,
    }


def _candidate_blocks(workspace: dict[str, Any]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for target_type, collection_name in (("artifact", "artifacts"), ("section", "sections")):
        collection = workspace.get(collection_name, {}) or {}
        if not isinstance(collection, dict):
            continue
        for item in collection.values():
            if not isinstance(item, dict):
                continue
            if item.get("status") in {"superseded", "failed"}:
                continue
            metadata = item.get("metadata")
            metadata = metadata if isinstance(metadata, dict) else {}
            index = metadata.get("content_index")
            if not isinstance(index, dict):
                content = str(item.get("content") or "")
                if not content.strip():
                    continue
                try:
                    from src.content_index import build_content_index
                    index = build_content_index(
                        content,
                        target_id=str(item.get("id") or ""),
                        target_type=target_type,
                    )
                except Exception:
                    continue
            raw_blocks = index.get("blocks", [])
            raw_blocks = raw_blocks if isinstance(raw_blocks, (list, tuple)) else []
            for block in raw_blocks:
                if not isinstance(block, dict):
                    continue
                summary = str(block.get("summary") or "").strip()
                if not summary:
                    continue
                candidates.append({
                    "target_type": target_type,
                    "target_id": str(item.get("id") or block.get("target_id") or ""),
                    "title": str(item.get("title") or ""),
                    "block_id": str(block.get("id") or ""),
                    "ordinal": _safe_int(block.get("ordinal", 0), 0),
                    "summary": summary,
                    "evidence_ids": _string_list(block.get("evidence_ids")),
                    "has_citation": bool(block.get("has_citation")),
                    "last_patch_id": str(item.get("last_patch_id") or ""),
                    "last_session_id": str(item.get("last_session_id") or ""),
                    "created_by": str(item.get("created_by") or ""),
                    "revision": _safe_int(item.get("revision", 0), 0),
                })
    return candidates


def _score_candidate(
    candidate: dict[str, Any],
    *,
    open_targets: set[str],
    recent_targets: set[str],
    evidence_ids: set[str],
    stage_terms: tuple[str, ...],
) -> tuple[float, list[str]]:
    score = 0.0
    reasons: list[str] = []
    target_id = str(candidate.get("target_id") or "")
    block_id = str(candidate.get("block_id") or "")
    eids = [eid for eid in _string_list(candidate.get("evidence_ids")) if eid]
    summary = str(candidate.get("summary") or "")
    lowered = summary.lower()

    if eids:
        matched = [eid for eid in eids if not evidence_ids or eid in evidence_ids]
        score += 3.0 + min(len(matched or eids), 4) * 0.25
        reasons.append("cited_evidence")
    if target_id in open_targets or block_id in open_targets:
        score += 2.5
        reasons.append("open_issue_target")
    if target_id in recent_targets or block_id in recent_targets:
        score += 1.5
        reasons.append("recent_model_write")
    if any(term in lowered for term in stage_terms):
        score += 1.0
        reasons.append("stage_relevant_terms")
    if _looks_claim_like(summary):
        score += 0.75
        reasons.append("claim_like")
    if int(candidate.get("revision", 0) or 0) > 0:
        score += 0.25
        reasons.append("revised_content")
    return score, reasons


def _format_highlight(item: dict[str, Any]) -> str:
    attrs = [
        f'block_id="{_attr(item.get("block_id"))}"',
        f'target_type="{_attr(item.get("target_type"))}"',
        f'target_id="{_attr(item.get("target_id"))}"',
    ]
    eids = " ".join(_string_list(item.get("evidence_ids")))
    if eids:
        attrs.append(f'evidence_ids="{_attr(eids)}"')
    title = clean_text(str(item.get("title") or item.get("target_id") or ""), 120)
    prefix = f"{title}: " if title else ""
    return (
        f"<start_important {' '.join(attrs)}>"
        f"{prefix}{str(item.get('summary') or '').strip()}"
        "</end_important>"
    )


def _public_block(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "target_type": item.get("target_type", ""),
        "target_id": item.get("target_id", ""),
        "title": item.get("title", ""),
        "block_id": item.get("block_id", ""),
        "ordinal": item.get("ordinal", 0),
        "evidence_ids": item.get("evidence_ids", []),
        "score": item.get("score", 0.0),
        "reasons": item.get("reasons", []),
        "summary": clean_text(str(item.get("summary") or ""), 220),
    }


def _open_issue_targets(workspace: dict[str, Any]) -> set[str]:
    targets: set[str] = set()
    issues = workspace.get("issues", {}) or {}
    if not isinstance(issues, dict):
        return targets
    for issue in issues.values():
        if not isinstance(issue, dict):
            continue
        if issue.get("status", "open") not in {"open", "assigned"}:
            continue
        target_id = str(issue.get("target_id") or "")
        if target_id:
            targets.add(target_id)
        metadata = issue.get("metadata") if isinstance(issue.get("metadata"), dict) else {}
        for key in ("block_id", "section_id", "artifact_id"):
            value = str(metadata.get(key) or "")
            if value:
                targets.add(value)
    return targets


def _recent_write_targets(workspace: dict[str, Any]) -> set[str]:
    targets: set[str] = set()
    raw_history = workspace.get("patch_history", []) if isinstance(workspace, dict) else []
    history = raw_history if isinstance(raw_history, (list, tuple)) else []
    for result in history[-8:]:
        if not isinstance(result, dict):
            continue
        raw_ops = result.get("applied_ops", [])
        raw_ops = raw_ops if isinstance(raw_ops, (list, tuple)) else []
        for op in raw_ops:
            if not isinstance(op, dict):
                continue
            target_id = str(op.get("target_id") or "")
            if target_id:
                targets.add(target_id)
    return targets


def _known_evidence_ids(workspace: dict[str, Any]) -> set[str]:
    evidence = workspace.get("evidence", {}) or {}
    table = evidence.get("table", []) if isinstance(evidence, dict) else []
    return {
        str(item.get("eid") or "")
        for item in (table if isinstance(table, (list, tuple)) else [])
        if isinstance(item, dict) and item.get("eid")
    }


def _stage_terms(purpose: str) -> tuple[str, ...]:
    purpose = str(purpose or "").lower()
    terms: list[str] = []
    for key, values in _STAGE_TERMS.items():
        if key in purpose:
            terms.extend(values)
    if not terms:
        terms.extend(("evidence", "risk", "because", "should", "claim"))
    return tuple(dict.fromkeys(terms))


def _max_blocks_for_purpose(purpose: str) -> int:
    purpose = str(purpose or "").lower()
    if purpose in {"controller", "configuration_patch", "configure", "revise_configuration"}:
        return 3
    if purpose in {"generate_query", "query"}:
        return 4
    return _DEFAULT_MAX_BLOCKS


def _looks_claim_like(text: str) -> bool:
    text = clean_text(text, 500)
    if len(text) < 30:
        return False
    lowered = text.lower()
    return bool(re.search(r"\d|%|20\d{2}|19\d{2}", text)) or any(
        marker in lowered
        for marker in (
            "shows",
            "found",
            "reports",
            "because",
            "therefore",
            "should",
            "must",
            "risk",
            "trade-off",
            "[e",
        )
    )


def _empty_result(
    purpose: str,
    *,
    workspace_version: int = 0,
    candidate_count: int = 0,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "purpose": purpose,
        "workspace_version": workspace_version,
        "budget": {
            "max_blocks": _DEFAULT_MAX_BLOCKS,
            "budget_ratio": _DEFAULT_BUDGET_RATIO,
            "candidate_count": candidate_count,
            "selected_count": 0,
        },
        "selected_blocks": [],
        "text": "",
    }


def _scrub(value: Any, warnings: list[str], *, path: str) -> Any:
    if isinstance(value, dict):
        return {
            str(key): _scrub(item, warnings, path=f"{path}.{key}")
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_scrub(item, warnings, path=f"{path}[]") for item in value]
    if isinstance(value, tuple):
        return [_scrub(item, warnings, path=f"{path}[]") for item in value]
    if isinstance(value, str):
        cleaned = _HIGHLIGHT_BLOCK_RE.sub(lambda match: match.group(1), value)
        cleaned = _HIGHLIGHT_TAG_RE.sub("", cleaned)
        if cleaned != value:
            warnings.append(f"removed evidence highlight tag at {path}")
        return cleaned
    return value


def _string_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value if str(item)]
    return [str(value)]


def _attr(value: Any) -> str:
    return (
        str(value or "")
        .replace("&", "&amp;")
        .replace('"', "&quot;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
