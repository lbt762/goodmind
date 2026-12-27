"""Context budget management — prevent context overload degradation.

Key insight (Horthy 2026): LLM performance degrades significantly when
context utilization exceeds ~40%. This module provides tools to estimate
token usage, compress inputs, and keep prompts in the "smart zone".
"""

from __future__ import annotations

from typing import Any

from src.content_index import compact_content_index
from src.evidence_highlight import build_evidence_highlights

# Rough token estimation for mixed CJK+English text.
# CJK ≈ 1-2 chars/token, English ≈ 4 chars/token; 3 is a safe average.
CHARS_PER_TOKEN = 3

# Fallback context window when provider is unknown.
DEFAULT_CONTEXT_WINDOW = 128_000

# Maximum context utilization before LLM quality degrades.
# Research pipelines need ~70% for evidence sets; coding agents use ~40%.
SMART_ZONE_RATIO = 0.70

# Global run logger (set by main.py)
_CURRENT_RUN_LOGGER = None


def set_current_run_logger(logger: Any) -> None:
    """Set the global run logger for the current execution."""
    global _CURRENT_RUN_LOGGER
    _CURRENT_RUN_LOGGER = logger


def get_current_run_logger() -> Any:
    """Get the global run logger (returns None if not set)."""
    return _CURRENT_RUN_LOGGER


def _get_context_window(provider_name: str) -> int | None:
    """Read context window from ProviderRegistry (providers.json source of truth).

    Returns None if not configured (user didn't fill context_window).
    """
    try:
        from src.agents.providers import get_registry
        window = get_registry().get_context_window(provider_name)
        # If window is the default fallback (128000) and user didn't configure it,
        # treat as unconfigured. Check if it's explicitly set in providers.json.
        return window if window != 128_000 or _is_explicitly_configured(provider_name) else None
    except Exception:
        return None


def _is_explicitly_configured(provider_name: str) -> bool:
    """Check if context_window is explicitly configured for this provider."""
    try:
        from src.agents.providers import get_registry
        registry = get_registry()
        # If the window is not the default, it's explicitly configured
        return registry._context_windows.get(provider_name, 128_000) != 128_000
    except Exception:
        return False


def estimate_tokens(text: str) -> int:
    """Rough token count estimate for mixed CJK+English text."""
    return max(1, len(str(text or "")) // CHARS_PER_TOKEN)


def check_budget(
    prompt_text: str,
    provider_name: str = "gpt",
    target_ratio: float = SMART_ZONE_RATIO,
) -> dict[str, Any]:
    """Check if prompt fits within the smart zone of the provider's context window.

    If context_window is not configured, returns ok=True (skip budget check).

    Returns:
        {"ok": bool, "tokens": int, "limit": int, "ratio": float, "overflow": int}
    """
    window = _get_context_window(provider_name)
    if window is None:
        # User didn't configure context_window, skip budget check
        return {
            "ok": True,
            "tokens": 0,
            "limit": 0,
            "ratio": 0.0,
            "overflow": 0,
        }

    tokens = estimate_tokens(prompt_text)
    try:
        ratio_target = float(target_ratio)
    except (TypeError, ValueError, OverflowError):
        ratio_target = SMART_ZONE_RATIO
    if not ratio_target == ratio_target or ratio_target in {float("inf"), float("-inf")}:
        ratio_target = SMART_ZONE_RATIO
    ratio_target = max(0.01, min(1.0, ratio_target))
    limit = int(window * ratio_target)
    ratio = tokens / window if window else 0
    return {
        "ok": tokens <= limit,
        "tokens": tokens,
        "limit": limit,
        "ratio": round(ratio, 3),
        "overflow": max(0, tokens - limit),
    }


def trim_evidence_table(
    evidence_text: str,
    max_tokens: int,
) -> str:
    """Trim evidence table to fit within token budget.

    Strategy: keep items from the start (highest relevance, lowest EID numbers)
    and truncate when budget is exceeded.
    """
    if estimate_tokens(evidence_text) <= max_tokens:
        return evidence_text

    lines = evidence_text.split("\n\n")
    kept: list[str] = []
    total = 0
    for block in lines:
        block_tokens = estimate_tokens(block)
        if total + block_tokens > max_tokens:
            break
        kept.append(block)
        total += block_tokens

    if kept:
        kept.append(f"\n... ({len(lines) - len(kept)} evidence items truncated for context budget)")
    return "\n\n".join(kept)


def compact_report(report_text: str, max_chars: int = 2000) -> str:
    """Compress a report to a target length by keeping headings + evidence sentences.

    Strategy: split into sentences, prioritize headings and evidence-cited
    sentences, fill remaining budget with opening sentences of paragraphs.
    This is fast and deterministic (no LLM needed).
    """
    if len(report_text) <= max_chars:
        return report_text

    import re
    # Split into sentences (handles Chinese 。 and English .)
    sentences = re.split(r"(?<=[。.!?！？\n])\s*", report_text)

    headings: list[str] = []
    evidence_sents: list[str] = []
    other_sents: list[str] = []

    for s in sentences:
        s = s.strip()
        if not s:
            continue
        if s.startswith("#"):
            headings.append(s)
        elif "[E" in s and "]" in s:
            evidence_sents.append(s)
        elif s.startswith("EVIDENCE_ITEM:") or s.startswith("TUPLE:"):
            evidence_sents.append(s)
        else:
            other_sents.append(s)

    # Build output: headings first, then evidence, then fill with others
    kept: list[str] = list(headings)
    total = sum(len(s) for s in kept)

    for s in evidence_sents:
        if total + len(s) > max_chars:
            break
        kept.append(s)
        total += len(s)

    for s in other_sents:
        if total + len(s) > max_chars:
            break
        kept.append(s)
        total += len(s)

    return "\n".join(kept)


def compact_reports_for_downstream(
    reports: list[dict[str, Any]],
    max_chars_per_report: int = 2000,
) -> str:
    """Build compacted reports text for downstream nodes (deep_analysis, draft).

    Each report is compressed to max_chars_per_report, preserving headings
    and evidence-cited sentences.
    """
    parts: list[str] = []
    raw_reports = reports if isinstance(reports, (list, tuple)) else []
    for r in raw_reports:
        if not isinstance(r, dict):
            continue
        name = r.get("perspective", "Report")
        text = str(r.get("text", "") or "")
        compacted = compact_report(text, max_chars_per_report)
        parts.append(f"## {name} Report (compacted)\n{compacted}")
    return "\n\n".join(parts)


def fit_reports_and_evidence(
    reports: list[dict[str, Any]], reports_text: str, evidence_text: str, provider: str,
) -> tuple[str, str]:
    budget = check_budget(reports_text + "\n\n" + evidence_text, provider)
    if budget["ok"]:
        return reports_text, evidence_text
    limit = budget["limit"]
    if estimate_tokens(reports_text) >= limit:
        chars = max(1, int(limit * CHARS_PER_TOKEN * 0.75))
        reports_text = compact_reports_for_downstream(reports, max(1, chars // max(1, len(reports))))[:chars]
    evidence_room = max(0, limit - estimate_tokens(reports_text) - 12)
    shortened = trim_evidence_table(evidence_text, evidence_room)
    return reports_text, shortened if estimate_tokens(shortened) <= evidence_room else ""


class ContextPacketBuilder:
    """Build bounded node context from the shared workspace.

    Nodes may inspect the full WorkspaceState for control decisions, but LLM
    prompts should consume context packets. This prevents the shared blackboard
    from turning into unbounded prompt input.
    """

    def __init__(
        self,
        workspace: dict[str, Any],
        *,
        max_artifact_chars: int = 6000,
        max_evidence_items: int = 40,
    ) -> None:
        self.workspace = workspace if isinstance(workspace, dict) else {}
        self.max_artifact_chars = max_artifact_chars
        self.max_evidence_items = max_evidence_items

    def build(self, purpose: str) -> dict[str, Any]:
        goal = self.workspace.get("goal", {})
        goal = goal if isinstance(goal, dict) else {}
        plan = self.workspace.get("plan", {})
        plan = plan if isinstance(plan, dict) else {}
        quality = self.workspace.get("quality", {})
        quality = quality if isinstance(quality, dict) else {}
        evidence = self.workspace.get("evidence", {})
        evidence = evidence if isinstance(evidence, dict) else {}
        purpose = str(purpose or "agent")
        highlights = build_evidence_highlights(self.workspace, purpose)
        _log_evidence_highlights(self.workspace, purpose, highlights)
        try:
            workspace_version = max(0, int(self.workspace.get("version", 0) or 0))
        except (TypeError, ValueError, OverflowError):
            workspace_version = 0
        source_values = evidence.get("sources", [])
        source_values = source_values if isinstance(source_values, (list, tuple)) else []
        table_values = evidence.get("table", [])
        table_values = table_values if isinstance(table_values, (list, tuple)) else []
        control = self.workspace.get("control", {})
        control = control if isinstance(control, dict) else {}
        configuration = self.workspace.get("configuration", {})
        configuration = configuration if isinstance(configuration, dict) else {}
        active_config = configuration.get("active", {})
        active_config = active_config if isinstance(active_config, dict) else {}
        scope_policy = active_config.get("scope_policy", {})
        scope_policy = scope_policy if isinstance(scope_policy, dict) else {}
        decision_values = control.get("decision_history", [])
        decision_values = decision_values if isinstance(decision_values, (list, tuple)) else []
        return {
            "purpose": purpose,
            "workspace_version": workspace_version,
            "goal": {
                "topic": goal.get("topic", ""),
                "constraints": goal.get("constraints", ""),
                "direction_context": goal.get("direction_context", ""),
                "scope_policy": dict(scope_policy),
            },
            "plan": {
                "perspectives": plan.get("perspectives", []),
                "review_angles": plan.get("review_angles", []),
                "open_questions": plan.get("open_questions", []),
                "current_strategy": plan.get("current_strategy", ""),
            },
            "insight_ledger": self._insight_ledger(purpose),
            "interaction_brief": self._interaction_brief(purpose),
            "quality": quality,
            "evidence": {
                "source_count": len([item for item in source_values if isinstance(item, dict)]),
                "table": [item for item in table_values if isinstance(item, dict)][: self.max_evidence_items],
            },
            "artifacts": self._artifact_summaries(purpose),
            "sections": self._section_summaries(),
            "open_issues": self._open_issue_summaries(),
            "evidence_links": self._evidence_link_summaries(),
            "evidence_highlights": highlights,
            "recent_decisions": (
                [item for item in decision_values if isinstance(item, dict)][-5:]
            ),
        }

    def _artifact_summaries(self, purpose: str) -> list[dict[str, Any]]:
        artifacts_raw = self.workspace.get("artifacts", {})
        artifacts = artifacts_raw if isinstance(artifacts_raw, dict) else {}
        packets: list[dict[str, Any]] = []
        total_chars = 0
        for item in artifacts.values():
            if not isinstance(item, dict):
                continue
            if item.get("status") not in (None, "active", "draft"):
                continue
            if not self._artifact_allowed_for_purpose(item, purpose):
                continue
            content = str(item.get("content", "") or "")
            summary = str(item.get("summary") or content[:500])
            total_chars += len(summary)
            if total_chars > self.max_artifact_chars:
                packets.append({
                    "id": item.get("id"),
                    "type": item.get("type"),
                    "title": item.get("title"),
                    "summary": "(truncated from context packet)",
                })
                break
            packets.append({
                "id": item.get("id"),
                "type": item.get("type"),
                "title": item.get("title"),
                "summary": summary,
                "evidence_ids": item.get("evidence_ids", []),
                "content_index": compact_content_index(
                    (
                        item.get("metadata")
                        if isinstance(item.get("metadata"), dict) else {}
                    ).get("content_index"),
                    max_blocks=4,
                    max_claims=6,
                ),
            })
        return packets

    def _artifact_allowed_for_purpose(
        self,
        artifact: dict[str, Any],
        purpose: str,
    ) -> bool:
        atype = str(artifact.get("type") or "")
        if purpose in {"write_report", "report_v2"}:
            return atype not in {"report"}
        if purpose in {"draft", "review", "finalize"}:
            return atype in {"analysis", "draft", "verification", "review", "final_plan", "markdown"}
        return True

    def _section_summaries(self) -> list[dict[str, Any]]:
        sections_raw = self.workspace.get("sections", {})
        sections = sections_raw if isinstance(sections_raw, dict) else {}
        packets: list[dict[str, Any]] = []
        for item in sections.values():
            if not isinstance(item, dict):
                continue
            if item.get("status") in {"superseded", "failed"}:
                continue
            content = str(item.get("content", "") or "")
            packets.append({
                "id": item.get("id"),
                "artifact_id": item.get("artifact_id"),
                "title": item.get("title"),
                "role": item.get("role", "body"),
                "status": item.get("status", "active"),
                "revision": item.get("revision", 0),
                "summary": content[:500],
                "evidence_ids": item.get("evidence_ids", []),
                "issue_ids": item.get("issue_ids", []),
                "content_index": compact_content_index(
                    (
                        item.get("metadata")
                        if isinstance(item.get("metadata"), dict) else {}
                    ).get("content_index"),
                    max_blocks=6,
                    max_claims=8,
                ),
            })
            if len(packets) >= 20:
                break
        return packets

    def _open_issue_summaries(self) -> list[dict[str, Any]]:
        issues_raw = self.workspace.get("issues", {})
        issues = issues_raw if isinstance(issues_raw, dict) else {}
        packets: list[dict[str, Any]] = []
        for item in issues.values():
            if not isinstance(item, dict):
                continue
            if item.get("status", "open") not in {"open", "assigned"}:
                continue
            packets.append({
                "id": item.get("id"),
                "type": item.get("type"),
                "severity": item.get("severity"),
                "target_type": item.get("target_type"),
                "target_id": item.get("target_id"),
                "rationale": item.get("rationale", ""),
            })
            if len(packets) >= 20:
                break
        return packets

    def _insight_ledger(self, purpose: str) -> list[dict[str, Any]]:
        plan_raw = self.workspace.get("plan", {})
        plan = plan_raw if isinstance(plan_raw, dict) else {}
        packets: list[dict[str, Any]] = []
        raw_items = plan.get("insight_ledger", [])
        raw_items = raw_items if isinstance(raw_items, (list, tuple)) else []
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            raw_stages = item.get("relevant_stages", [])
            stages = (
                {str(stage) for stage in raw_stages if stage is not None}
                if isinstance(raw_stages, (list, tuple, set))
                else set()
            )
            if stages and purpose not in stages and purpose not in {"agent", "controller"}:
                continue
            packets.append({
                "id": item.get("id", ""),
                "type": item.get("type", ""),
                "perspective": item.get("perspective", ""),
                "summary": item.get("summary", ""),
                "evidence_ids": item.get("evidence_ids", []),
                "confidence": item.get("confidence", ""),
            })
            if len(packets) >= 30:
                break
        return packets

    def _interaction_brief(self, purpose: str) -> list[dict[str, Any]]:
        if purpose not in {"draft", "review", "finalize", "agent", "controller"}:
            return []
        plan_raw = self.workspace.get("plan", {})
        plan = plan_raw if isinstance(plan_raw, dict) else {}
        packets: list[dict[str, Any]] = []
        raw_items = plan.get("interaction_brief", [])
        raw_items = raw_items if isinstance(raw_items, (list, tuple)) else []
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            packets.append({
                "id": item.get("id", ""),
                "type": item.get("type", ""),
                "between": item.get("between", []),
                "description": item.get("description", ""),
                "related_insight_ids": item.get("related_insight_ids", []),
                "draft_instruction": item.get("draft_instruction", ""),
            })
            if len(packets) >= 30:
                break
        return packets

    def _evidence_link_summaries(self) -> list[dict[str, Any]]:
        links_raw = self.workspace.get("evidence_links", {})
        links = links_raw if isinstance(links_raw, dict) else {}
        packets: list[dict[str, Any]] = []
        for item in links.values():
            if not isinstance(item, dict):
                continue
            packets.append({
                "id": item.get("id"),
                "evidence_id": item.get("evidence_id"),
                "target_type": item.get("target_type"),
                "target_id": item.get("target_id"),
                "relation": item.get("relation", "supports"),
                "cited_in_body": item.get("cited_in_body", False),
            })
            if len(packets) >= 40:
                break
        return packets


def _log_evidence_highlights(
    workspace: dict[str, Any],
    purpose: str,
    highlights: dict[str, Any],
) -> None:
    if not highlights.get("selected_blocks"):
        return
    logger = get_current_run_logger()
    if not logger or not hasattr(logger, "save_evidence_highlights"):
        return
    try:
        logger.save_evidence_highlights({
            "stage": purpose,
            "workspace_version": int(workspace.get("version", 0) or 0),
            "budget": highlights.get("budget", {}),
            "selected_blocks": highlights.get("selected_blocks", []),
        })
    except Exception:
        return
