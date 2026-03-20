"""Output node — Gemini renders the final plan as polished Markdown."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any

from langchain_core.messages import HumanMessage, SystemMessage

if TYPE_CHECKING:
    from src.graph import PipelineState

from src.agents.providers import Providers
from src.project import get_prompt, get_role_config
from src.roles import get_llm
from src.utils import clean_text

_MW = get_role_config("markdown_writer")

_EID_RE = re.compile(r"\[E(\d{3})\]")

# Internal pipeline markers that should never appear in final output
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
        body = md[:sources_match.start()]
        sources_section = md[sources_match.start():]

        # Add anchors to source lines containing [E###]
        def _add_source_anchor(line_match: re.Match) -> str:
            line = line_match.group(0)
            eid_match = _EID_RE.search(line)
            if eid_match:
                eid_num = eid_match.group(1)
                return f'<a id="ref-e{eid_num}"></a>{line}'
            return line

        sources_section = re.sub(
            r"^[-*]\s+.+$", _add_source_anchor, sources_section, flags=re.MULTILINE,
        )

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


async def markdown_node(
    state: PipelineState, providers: Providers,
) -> dict[str, Any]:
    plan = state.get("final_plan")
    if not plan:
        return {"final_markdown": ""}

    prompt = get_prompt("markdown").format_map({
        "plan_json": json.dumps(plan, ensure_ascii=False, indent=2),
    })
    resp = await get_llm(providers, "markdown_writer").ainvoke([
        SystemMessage(content=_MW["system"]),
        HumanMessage(content=prompt),
    ])
    md = resp.content
    md = _postprocess_markdown(md)
    return {"final_markdown": md}


def plan_to_markdown_fallback(plan: dict[str, Any]) -> str:
    """Fallback formatter when Gemini is unavailable."""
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
        lines.append("- (no sources)")
    lines.append("")

    md = "\n".join(lines)
    return _postprocess_markdown(md)
