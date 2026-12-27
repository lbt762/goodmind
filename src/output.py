"""Output node — Gemini renders the final plan as polished Markdown."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.graph import PipelineState

from src.agents.providers import get_registry
from src.cot import ainvoke_with_private_cot
from src.project import get_prompt, get_role_config
from langchain_core.runnables import RunnableConfig
from src.utils import build_messages, clean_text

_MW = get_role_config("markdown_writer")

_EID_RE = re.compile(r"\[E(\d{3})\]")

# Internal pipeline markers injected by url_verify / evidence formatting.
# These are useful for debugging but must be stripped from user-facing output.
_ARTIFACT_TAGS = [
    "[UNVERIFIED]", "[NEEDS VALIDATION]", "[NEEDS DATA]",
    "[REACHABLE]", "[UNREACHABLE]", "[TITLE_MATCH]",
    "[CITABLE]", "[UNCITABLE]", "[SELF-REF]",
]
_ARTIFACT_LINE_RE = re.compile(
    r"^(?:EVIDENCE_ITEM:|TUPLE:).*$", re.MULTILINE,
)
_ACCOUNTABILITY_RE = re.compile(
    r"##\s*Evidence Accountability.*?(?=\n## |\Z)", re.DOTALL,
)
# Sources/references section header
_SOURCES_HEADER_RE = re.compile(
    r"^##\s*.*(Sources|References|参考文献|来源|引用)",
    re.MULTILINE | re.IGNORECASE,
)


def _postprocess_markdown(md: str) -> str:
    """Post-process markdown: linkify citations, strip prompt artifacts."""
    # --- 1. Strip prompt artifacts ---
    for tag in _ARTIFACT_TAGS:
        md = md.replace(tag, "")
    md = _ARTIFACT_LINE_RE.sub("", md)
    md = _ACCOUNTABILITY_RE.sub("", md)

    # --- 2. Linkify [E###] citations ---
    # Find sources section boundary
    sources_match = _SOURCES_HEADER_RE.search(md)

    if sources_match:
        # Split at sources section boundary: linkify [E###] in body as
        # clickable refs, and add <a id="ref-eNNN"> anchors in sources.
        body = md[:sources_match.start()]
        sources_section = md[sources_match.start():]

        # Add anchors: find all [E###] in sources section and add anchor before them
        def _add_anchor(m: re.Match) -> str:
            eid_num = m.group(1)
            return f'<a id="ref-e{eid_num}"></a>{m.group(0)}'

        sources_section = _EID_RE.sub(_add_anchor, sources_section)

        # In body only: [E001] → <a href="#ref-e001">[E001]</a>
        body = _EID_RE.sub(
            lambda m: f'<a href="#ref-e{m.group(1)}">[E{m.group(1)}]</a>',
            body,
        )
        md = body + sources_section
    else:
        # No sources section found, linkify everything
        md = _EID_RE.sub(
            lambda m: f'<a href="#ref-e{m.group(1)}">[E{m.group(1)}]</a>',
            md,
        )

    # Clean up excessive blank lines
    md = re.sub(r"\n{3,}", "\n\n", md)
    return md.strip() + "\n"


def _replace_sources_section(md: str, sources: Any) -> str:
    """Replace model-written references with deterministic plan sources."""
    match = _SOURCES_HEADER_RE.search(str(md or ""))
    body = str(md or "")[:match.start()] if match else str(md or "")
    lines = ["## Sources", ""]
    if isinstance(sources, list) and sources:
        for source in sources:
            if not isinstance(source, dict):
                continue
            title = clean_text(str(source.get("title", ""))) or "Untitled"
            url = clean_text(str(source.get("url", "")), limit=500) or "#"
            snippet = clean_text(str(source.get("snippet", "")), limit=500)
            eid_match = _EID_RE.search(snippet)
            eid = f"[E{eid_match.group(1)}] " if eid_match else ""
            detail = _EID_RE.sub("", snippet).strip()
            line = f"- {eid}[{title}]({url})"
            if detail:
                line += f" — {detail}"
            lines.append(line)
    else:
        lines.append("(No sources available)")
    return body.rstrip() + "\n\n" + "\n".join(lines) + "\n"


async def markdown_node(
    state: PipelineState, config: RunnableConfig,
) -> dict[str, Any]:
    plan = state.get("final_plan")
    if not isinstance(plan, dict) or not plan:
        return {"final_markdown": ""}

    output_policy = state.get("output_policy", {}) or {}
    draft = str(state.get("draft") or "").strip()
    if output_policy.get("preserve_draft_markdown") and draft:
        md = _replace_sources_section(draft, plan.get("sources", []))
        return {"final_markdown": _postprocess_markdown(md)}

    try:
        workspace = config["configurable"].get("workspace")
        if workspace:
            from src.model_selection import append_selection_to_config, select_llm_for_stage
            selection = select_llm_for_stage(workspace, "markdown", config)
            llm = selection["llm"]
            append_selection_to_config(config, selection)
            from src.workspace.prompts import build_workspace_prompt
            prompt = build_workspace_prompt(workspace, "markdown", {
                "plan_json": json.dumps(plan, ensure_ascii=False, indent=2),
            })
        else:
            llm = get_registry().get_for_stage("markdown")
            prompt = get_prompt("markdown").format_map({
                "plan_json": json.dumps(plan, ensure_ascii=False, indent=2),
            })
        messages = build_messages(_MW["system"], prompt)
        resp = await ainvoke_with_private_cot(
            llm,
            messages,
            stage="markdown",
            agent="markdown",
            config=config,
            output_contract="final markdown document only",
        )
        md = _replace_sources_section(resp.content, plan.get("sources", []))
        md = _postprocess_markdown(md)
        return {"final_markdown": md}
    except Exception:
        md = plan_to_markdown_fallback(plan)
        return {"final_markdown": md}


def plan_to_markdown_fallback(plan: dict[str, Any]) -> str:
    """Fallback formatter when Gemini is unavailable."""
    if not isinstance(plan, dict):
        plan = {}
    topic = str(plan.get("topic", "Research Plan")).strip() or "Research Plan"
    generated_at = str(plan.get("generated_at", "")).strip()
    research_q = str(plan.get("research_question", "")).strip()
    summary = str(plan.get("executive_summary", "")).strip()
    sources = plan.get("sources", [])
    sections = plan.get("sections", [])
    challenges = plan.get("challenges", [])
    recommendations = plan.get("recommendations", [])

    lines: list[str] = [
        f"# {topic}",
        "",
        f"*{generated_at}*" if generated_at else "",
        "",
    ]

    if research_q:
        lines.extend([f"> {research_q}", ""])
    if summary:
        lines.extend(["## Executive Summary", "", summary, ""])

    for section in sections:
        if not isinstance(section, dict):
            continue
        lines.extend([f"## {section.get('title', 'Untitled')}", ""])
        lines.append(section.get("content", ""))
        lines.append("")

    if challenges:
        lines.extend(["## Challenges", ""])
        for c in challenges:
            if not isinstance(c, dict):
                continue
            lines.append(f"- **{c.get('problem', '')}** ({c.get('status', '')}): {c.get('impact', '')}")
        lines.append("")

    if recommendations:
        lines.extend(["## Recommendations", ""])
        for i, r in enumerate(recommendations, 1):
            if not isinstance(r, dict):
                continue
            lines.append(f"{i}. **[{r.get('priority', '')}] {r.get('title', '')}** — {r.get('rationale', '')}")
        lines.append("")

    lines.extend(["## Sources", ""])
    if isinstance(sources, list) and sources:
        for source in sources:
            if not isinstance(source, dict):
                continue
            title = clean_text(str(source.get("title", ""))) or "Untitled"
            url = clean_text(str(source.get("url", "")), limit=500) or "#"
            snippet = clean_text(str(source.get("snippet", "")), limit=500)
            # Extract EID from snippet for anchor
            eid_match = _EID_RE.search(snippet)
            anchor = ""
            if eid_match:
                anchor = f'<a id="ref-e{eid_match.group(1)}"></a>'
            if snippet:
                lines.append(f"- {anchor}[{title}]({url}) — {snippet}")
            else:
                lines.append(f"- {anchor}[{title}]({url})")
    else:
        lines.append("(No sources available)")
    lines.append("")

    md = "\n".join(lines)
    return _postprocess_markdown(md)
