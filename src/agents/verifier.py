"""Verifier node for bounded shared-state draft verification.

The previous verifier ran one full-draft ReAct loop with evidence, RAG, and web
tools. That gives good recall, but a single tool-heavy invocation can hang for a
long time. This verifier turns verification into a recoverable state machine:
extract a deterministic claim manifest, then verify one small claim batch per
`verify_draft` graph action using the shared evidence table.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any

from langchain_core.runnables import RunnableConfig
from tenacity import retry, stop_after_attempt, wait_exponential

from src.error_handling import safe_json_loads
from src.utils import (
    ainvoke_with_stage_fallbacks,
    build_messages,
    extract_json_from_response,
    extract_text_from_response,
    format_evidence_table,
)

_BATCH_SIZE = 6
_MAX_CLAIMS = 40
_MAX_CLAIM_CHARS = 420
_MAX_SENTENCE_CHARS = 700
_MIN_SENTENCE_CHARS = 20
_SENTENCE_RE = re.compile(r"[^。！？.!?\n]+[。！？.!?]?")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_EID_RE = re.compile(r"\[E(\d{3})\]")
_VALID_VERDICTS = {
    "SUPPORTED",
    "PARTIAL",
    "UNSUPPORTED",
    "FABRICATED",
    "UNVERIFIED",
    "NEEDS_EXTERNAL_CHECK",
    "ENGINEERING_OK",
    "PROPOSAL_OK",
}


async def verify_node(
    state: dict[str, Any], config: RunnableConfig,
) -> dict[str, Any]:
    """Verify one bounded draft claim batch against the shared evidence table."""
    from src.agents.providers import get_registry
    from src.reasoning_chain import ReasoningChain

    registry = get_registry()
    workspace = config["configurable"].get("workspace")
    if workspace:
        from src.model_selection import append_selection_to_config, select_llm_for_stage
        selection = select_llm_for_stage(workspace, "verify", config)
        llm = selection["llm"]
        append_selection_to_config(config, selection)
    else:
        selection = {}
        llm = registry.get_for_stage("verify")

    from src.node_logger import log_stage_model
    provider = selection["provider"] if workspace else registry.get_stage_provider_name("verify")
    log_stage_model("verify", provider)

    draft = str(state.get("draft") or "")
    evidence_table = state.get("evidence_table", []) or []
    chain = ReasoningChain.from_list(state.get("reasoning_chain") or [])
    iteration = int((workspace or {}).get("run", {}).get("iteration", 0))
    progress = _get_verification_progress(state)
    draft_fingerprint = _draft_fingerprint(draft)
    workspace_patches = []

    if not draft.strip():
        text = "Verification skipped: no draft is available."
        progress = _new_progress(
            claims=[],
            draft_fingerprint=draft_fingerprint,
            batch_size=_BATCH_SIZE,
            complete=True,
            summary=text,
        )
        chain.add_step(
            node="verify",
            action="manifest",
            input_summary="No draft",
            output_summary=text,
            status="warning",
        )
        return {
            "verification_state": progress,
            "verification_report": text,
            "reasoning_chain": chain.to_list(),
            "_workspace_patches": workspace_patches,
        }

    if _manifest_needs_refresh(progress, draft_fingerprint):
        claims = _extract_claims_from_draft(draft)
        progress = _new_progress(
            claims=claims,
            draft_fingerprint=draft_fingerprint,
            batch_size=_BATCH_SIZE,
            complete=not claims,
        )
        if workspace:
            from src.workspace_patches import build_verification_manifest_patch
            workspace_patches.append(build_verification_manifest_patch(
                workspace,
                claims=claims,
                draft_fingerprint=draft_fingerprint,
                iteration=iteration,
                batch_size=_BATCH_SIZE,
            ))
        chain.add_step(
            node="verify",
            action="manifest",
            input_summary="Extract draft claims",
            output_summary=f"Extracted {len(claims)} claims for batch verification.",
            status="ok" if claims else "warning",
        )

    pending = _pending_claims(progress)
    if pending:
        batch_index = int(progress.get("next_batch_index", 0))
        batch = pending[:int(progress.get("batch_size", _BATCH_SIZE) or _BATCH_SIZE)]
        verdicts = await _invoke_batch_with_retry(
            llm,
            batch,
            evidence_table,
            topic=str(state.get("topic") or ""),
            provider=provider,
            registry=registry,
            config=config,
        )
        verdicts = _normalize_batch_verdicts(verdicts, batch)
        progress = _merge_batch_verdicts(progress, verdicts, batch_index=batch_index)
        complete = bool(progress.get("complete"))
        if workspace:
            from src.workspace_patches import build_verification_batch_patch
            workspace_patches.append(build_verification_batch_patch(
                workspace,
                verdicts=verdicts,
                batch_index=batch_index,
                iteration=iteration,
                complete=complete,
            ))
        warning_count = sum(
            1 for verdict in verdicts
            if verdict.get("verdict") in {"PARTIAL", "UNVERIFIED", "NEEDS_EXTERNAL_CHECK"}
        )
        blocker_count = sum(
            1 for verdict in verdicts
            if verdict.get("verdict") in {"UNSUPPORTED", "FABRICATED", "UNVERIFIED", "NEEDS_EXTERNAL_CHECK"}
        )
        chain.add_step(
            node="verify",
            action="batch",
            input_summary=f"Batch {batch_index} with {len(batch)} claims",
            output_summary=(
                f"Verified {len(verdicts)} claims; "
                f"{blocker_count} blockers, {warning_count} warnings."
            ),
            status="warning" if blocker_count or warning_count else "ok",
            evidence_ids=sorted({
                eid
                for verdict in verdicts
                for eid in verdict.get("evidence_ids", [])
            }),
            batch_index=batch_index,
        )
    elif not progress.get("summary"):
        progress["summary"] = _synthesize_verification_report(progress)

    result: dict[str, Any] = {
        "verification_state": progress,
        "reasoning_chain": chain.to_list(),
        "_workspace_patches": workspace_patches,
    }
    if progress.get("complete"):
        result["verification_report"] = progress.get("summary") or _synthesize_verification_report(progress)
    else:
        result["verification_report"] = ""
    return result


def _extract_claims_from_draft(draft: str, max_claims: int = _MAX_CLAIMS) -> list[dict[str, Any]]:
    """Deterministically extract checkable paragraph/sentence claims from draft."""
    claims: list[dict[str, Any]] = []
    section = "Draft"
    seen: set[str] = set()
    paragraphs: list[tuple[str, str]] = []
    current: list[str] = []
    for raw_line in str(draft or "").splitlines():
        line = raw_line.strip()
        if not line:
            if current:
                paragraphs.append((section, " ".join(current)))
                current = []
            continue
        heading = _HEADING_RE.match(line)
        if heading:
            if current:
                paragraphs.append((section, " ".join(current)))
                current = []
            section = heading.group(2).strip()
            continue
        if _skip_draft_line(line):
            continue
        current.append(line)
    if current:
        paragraphs.append((section, " ".join(current)))

    for raw_section, paragraph in paragraphs:
        for sentence in _split_claim_sentences(paragraph):
            if not _is_checkable_claim(sentence):
                continue
            normalized = " ".join(sentence.split())
            key = normalized.lower()
            if key in seen:
                continue
            seen.add(key)
            claim_id = f"C{len(claims) + 1:03d}"
            claims.append({
                "claim_id": claim_id,
                "section": raw_section[:120],
                "text": normalized[:_MAX_CLAIM_CHARS],
                "evidence_ids": _extract_eids(normalized),
                "status": "pending",
            })
            if len(claims) >= max_claims:
                return claims
    return claims


def _get_verification_progress(state: dict[str, Any]) -> dict[str, Any]:
    progress = state.get("verification_state")
    if isinstance(progress, dict):
        return dict(progress)
    return {}


def _new_progress(
    *,
    claims: list[dict[str, Any]],
    draft_fingerprint: str,
    batch_size: int,
    complete: bool,
    summary: str = "",
) -> dict[str, Any]:
    batch_total = math.ceil(len(claims) / batch_size) if claims else 0
    return {
        "schema_version": 1,
        "mode": "batch_evidence",
        "draft_fingerprint": draft_fingerprint,
        "claims": claims,
        "verdicts": {},
        "batch_size": batch_size,
        "next_batch_index": 0,
        "batch_total": batch_total,
        "verified_count": 0,
        "claim_count": len(claims),
        "complete": complete,
        "summary": summary,
    }


def _manifest_needs_refresh(progress: dict[str, Any], draft_fingerprint: str) -> bool:
    return (
        not progress
        or progress.get("draft_fingerprint") != draft_fingerprint
        or not isinstance(progress.get("claims"), list)
    )


def _pending_claims(progress: dict[str, Any]) -> list[dict[str, Any]]:
    verdicts = progress.get("verdicts") if isinstance(progress.get("verdicts"), dict) else {}
    return [
        claim for claim in progress.get("claims", []) or []
        if isinstance(claim, dict)
        and claim.get("claim_id") not in verdicts
    ]


async def _invoke_batch_with_retry(
    llm: Any,
    claims: list[dict[str, Any]],
    evidence_table: list[dict[str, Any]],
    *,
    topic: str,
    provider: str,
    registry: Any,
    config: RunnableConfig,
) -> list[dict[str, Any]]:
    prompt = _build_batch_prompt(topic, claims, evidence_table)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=15),
        reraise=True,
    )
    async def _invoke_once() -> list[dict[str, Any]]:
        return await ainvoke_with_stage_fallbacks(
            primary=lambda: _invoke_batch_llm(llm, prompt, config),
            fallback_factory=lambda fb_llm: _invoke_batch_llm(fb_llm, prompt, config),
            registry=registry,
            stage="verify",
            provider=provider,
            attempts=1,
        )

    return await _invoke_once()


async def _invoke_batch_llm(
    llm: Any,
    prompt: str,
    config: RunnableConfig,
) -> list[dict[str, Any]]:
    messages = build_messages(
        "You are a strict evidence verifier. Return only valid JSON.",
        prompt,
    )
    resp = await llm.ainvoke(messages, config=config)
    raw = extract_text_from_response(resp.content)
    data = safe_json_loads(extract_json_from_response(raw), "verification_batch")
    verdicts = data.get("verdicts", [])
    if not isinstance(verdicts, list):
        raise ValueError("verification_batch verdicts must be a list")
    return [v for v in verdicts if isinstance(v, dict)]


def _build_batch_prompt(
    topic: str,
    claims: list[dict[str, Any]],
    evidence_table: list[dict[str, Any]],
) -> str:
    relevant_evidence = _select_evidence_for_claims(claims, evidence_table)
    return (
        "Verify this bounded batch of draft claims against the provided evidence only.\n"
        "Do not browse, do not infer missing support, and do not accept a citation "
        "unless the evidence text directly supports the claim.\n\n"
        f"Topic: {topic}\n\n"
        "Verdicts:\n"
        "- SUPPORTED: cited/provided evidence directly supports the claim.\n"
        "- PARTIAL: evidence supports only part of the claim or is too weak for the wording.\n"
        "- UNSUPPORTED: provided evidence does not support the claim.\n"
        "- FABRICATED: the claim contradicts or invents facts relative to the evidence.\n"
        "- UNVERIFIED: no relevant evidence is available in this batch context.\n"
        "- NEEDS_EXTERNAL_CHECK: evidence table is insufficient and external verification is required.\n"
        "- ENGINEERING_OK or PROPOSAL_OK: for non-factual implementation advice or explicit proposal language.\n\n"
        "Claims JSON:\n"
        f"{json.dumps(claims, ensure_ascii=False, indent=2)}\n\n"
        "Evidence table:\n"
        f"{format_evidence_table(relevant_evidence, max_items=80)}\n\n"
        "Return JSON only with this exact shape:\n"
        "{\n"
        '  "verdicts": [\n'
        "    {\n"
        '      "claim_id": "C001",\n'
        '      "verdict": "SUPPORTED",\n'
        '      "evidence_ids": ["E001"],\n'
        '      "reason": "Concise explanation tied to evidence."\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "Return exactly one verdict for each claim_id in the input batch."
    )


def _select_evidence_for_claims(
    claims: list[dict[str, Any]],
    evidence_table: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not evidence_table:
        return []
    by_eid = {
        item.get("eid"): item
        for item in evidence_table
        if isinstance(item, dict) and item.get("eid")
    }
    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    for claim in claims:
        for eid in claim.get("evidence_ids", []) or []:
            item = by_eid.get(eid)
            if item and eid not in selected_ids:
                selected.append(item)
                selected_ids.add(eid)
    tokens = {
        token
        for claim in claims
        for token in _claim_tokens(str(claim.get("text") or ""))
    }
    scored: list[tuple[int, dict[str, Any]]] = []
    for item in evidence_table:
        if not isinstance(item, dict):
            continue
        eid = str(item.get("eid") or "")
        if eid in selected_ids:
            continue
        blob = " ".join(
            str(item.get(key) or "")
            for key in ("title", "claim", "snippet", "query_origin")
        ).lower()
        score = sum(1 for token in tokens if token in blob)
        if score:
            scored.append((score, item))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    for _score, item in scored[:20]:
        eid = str(item.get("eid") or "")
        if eid and eid not in selected_ids:
            selected.append(item)
            selected_ids.add(eid)
    if not selected:
        selected = [item for item in evidence_table[:20] if isinstance(item, dict)]
    return selected[:80]


def _normalize_batch_verdicts(
    verdicts: list[dict[str, Any]],
    claims: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_claim = {str(v.get("claim_id") or ""): v for v in verdicts if isinstance(v, dict)}
    normalized: list[dict[str, Any]] = []
    for claim in claims:
        claim_id = str(claim.get("claim_id") or "")
        raw = by_claim.get(claim_id, {})
        label = str(raw.get("verdict") or "").upper().strip()
        if label not in _VALID_VERDICTS:
            label = "UNVERIFIED"
        evidence_ids = raw.get("evidence_ids")
        if not isinstance(evidence_ids, list):
            evidence_ids = []
        evidence_ids = [
            str(eid).strip()
            for eid in evidence_ids
            if isinstance(eid, str) and re.fullmatch(r"E\d{3}", eid.strip())
        ]
        if not evidence_ids:
            evidence_ids = list(claim.get("evidence_ids") or [])
        reason = str(raw.get("reason") or "").strip()
        if not reason:
            reason = "Verifier did not provide a reason; claim remains unverified."
            label = "UNVERIFIED" if label == "SUPPORTED" else label
        normalized.append({
            "claim_id": claim_id,
            "section": claim.get("section", "Draft"),
            "claim": claim.get("text", ""),
            "verdict": label,
            "evidence_ids": list(dict.fromkeys(evidence_ids)),
            "reason": reason[:700],
        })
    return normalized


def _merge_batch_verdicts(
    progress: dict[str, Any],
    verdicts: list[dict[str, Any]],
    *,
    batch_index: int,
) -> dict[str, Any]:
    merged = dict(progress)
    existing = dict(merged.get("verdicts") or {})
    for verdict in verdicts:
        claim_id = str(verdict.get("claim_id") or "")
        if claim_id:
            existing[claim_id] = verdict
    merged["verdicts"] = existing
    merged["verified_count"] = len(existing)
    merged["next_batch_index"] = batch_index + 1
    merged["complete"] = len(existing) >= len(merged.get("claims", []) or [])
    if merged["complete"]:
        merged["summary"] = _synthesize_verification_report(merged)
    else:
        remaining = len(merged.get("claims", []) or []) - len(existing)
        merged["summary"] = (
            f"Partial verification: {len(existing)} claims checked, "
            f"{remaining} claims still pending."
        )
    return merged


def _synthesize_verification_report(progress: dict[str, Any]) -> str:
    verdicts = [
        verdict
        for verdict in (progress.get("verdicts") or {}).values()
        if isinstance(verdict, dict)
    ]
    counts: dict[str, int] = {}
    for verdict in verdicts:
        label = str(verdict.get("verdict") or "UNVERIFIED").upper()
        counts[label] = counts.get(label, 0) + 1
    unsupported = [
        verdict for verdict in verdicts
        if verdict.get("verdict") in {"UNSUPPORTED", "FABRICATED", "UNVERIFIED", "NEEDS_EXTERNAL_CHECK"}
    ]
    partial = [
        verdict for verdict in verdicts
        if verdict.get("verdict") == "PARTIAL"
    ]
    lines = [
        "Verification report:",
        f"- Claims checked: {len(verdicts)} / {progress.get('claim_count', len(verdicts))}",
        "- Verdict counts: " + ", ".join(
            f"{label}={count}" for label, count in sorted(counts.items())
        ),
    ]
    if unsupported:
        lines.append("- Blocking issues:")
        for verdict in unsupported[:12]:
            lines.append(
                f"  - {verdict.get('claim_id')}: {verdict.get('verdict')} - "
                f"{verdict.get('reason')}"
            )
    if partial:
        lines.append("- Partial support warnings:")
        for verdict in partial[:12]:
            lines.append(
                f"  - {verdict.get('claim_id')}: {verdict.get('reason')}"
            )
    if not unsupported and not partial:
        lines.append("- No unsupported or weakly supported claims were found in the checked batches.")
    return "\n".join(lines)


def _draft_fingerprint(draft: str) -> str:
    normalized = "\n".join(line.rstrip() for line in str(draft or "").splitlines()).strip()
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:16]


def _extract_eids(text: str) -> list[str]:
    return list(dict.fromkeys(f"E{match.group(1)}" for match in _EID_RE.finditer(text or "")))


def _split_claim_sentences(paragraph: str) -> list[str]:
    paragraph = " ".join(str(paragraph or "").split())
    if not paragraph:
        return []
    if len(paragraph) <= _MAX_SENTENCE_CHARS:
        return [paragraph]
    sentences = [m.group(0).strip() for m in _SENTENCE_RE.finditer(paragraph)]
    if not sentences:
        return [paragraph[:_MAX_SENTENCE_CHARS]]
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if not sentence:
            continue
        if len(sentence) > _MAX_SENTENCE_CHARS:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(sentence[:_MAX_SENTENCE_CHARS])
            continue
        candidate = f"{current} {sentence}".strip()
        if len(candidate) <= _MAX_SENTENCE_CHARS:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = sentence
    if current:
        chunks.append(current)
    return chunks


def _skip_draft_line(line: str) -> bool:
    lowered = line.lower()
    return (
        lowered.startswith("section evidence:")
        or lowered.startswith("evidence accountability")
        or lowered.startswith("key findings")
        or lowered.startswith("|")
        or re.match(r"^[-*]\s*\[[ex ]\]", lowered) is not None
    )


def _is_checkable_claim(text: str) -> bool:
    clean = " ".join(str(text or "").split())
    if len(clean) < _MIN_SENTENCE_CHARS:
        return False
    if _extract_eids(clean):
        return True
    if re.search(r"\d|%|20\d{2}|19\d{2}", clean):
        return True
    if any(marker in clean for marker in ("显示", "表明", "证明", "指出", "根据", "由于")):
        return True
    lowered = clean.lower()
    if any(marker in lowered for marker in ("shows", "found", "reports", "according to", "because", "therefore")):
        return True
    return len(clean) >= 90


def _claim_tokens(text: str) -> set[str]:
    lowered = text.lower()
    ascii_tokens = {
        token for token in re.findall(r"[a-z0-9][a-z0-9_-]{2,}", lowered)
        if token not in {"the", "and", "for", "with", "that", "this", "from"}
    }
    cjk_tokens: set[str] = set()
    cjk_chars = re.findall(r"[\u4e00-\u9fff]+", text)
    for chunk in cjk_chars:
        for i in range(max(0, len(chunk) - 1)):
            cjk_tokens.add(chunk[i:i + 2])
    return ascii_tokens | cjk_tokens
