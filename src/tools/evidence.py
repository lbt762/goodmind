"""Evidence tools — lookup and cross-reference from evidence table."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool


def build_evidence_tools(evidence_table: list[dict[str, Any]]) -> list:
    """Build evidence tools with the current evidence table bound.

    These tools are created per-invocation because they need access
    to the current run's evidence_table from state.
    """
    # Build EID lookup index
    eid_lookup = {item["eid"]: item for item in evidence_table if item.get("eid")}

    @tool
    def lookup_evidence(eid: str) -> str:
        """Look up a specific evidence item by its [E###] ID.

        Use this to get full details about a cited evidence item,
        including URL, snippet, confidence, and source tier.
        Example: lookup_evidence("E001")
        """
        # Normalize: accept "E001" or "001" or "[E001]"
        clean = eid.strip().strip("[]").upper()
        if not clean.startswith("E"):
            clean = f"E{clean}"

        item = eid_lookup.get(clean)
        if item is None:
            return f"Evidence {clean} not found. Available: {sorted(eid_lookup.keys())[:10]}"

        parts = [f"[{clean}]"]
        if item.get("title"):
            parts.append(f"Title: {item['title']}")
        if item.get("url"):
            verified = "REACHABLE" if item.get("url_verified") else "UNREACHABLE"
            parts.append(f"URL: {item['url']} [{verified}]")
        if item.get("snippet"):
            parts.append(f"Snippet: {item['snippet'][:300]}")
        if item.get("claim"):
            parts.append(f"Claim: {item['claim']}")
        if item.get("source_tier"):
            parts.append(f"Tier: {item['source_tier']}")
        if item.get("confidence"):
            parts.append(f"Confidence: {item['confidence']}")
        return "\n".join(parts)

    @tool
    def list_evidence_ids() -> str:
        """List all available evidence IDs with their titles.

        Use this to discover what evidence is available for citation.
        """
        if not eid_lookup:
            return "No evidence items available."
        lines = []
        for eid in sorted(eid_lookup.keys()):
            item = eid_lookup[eid]
            title = item.get("title", item.get("claim", ""))[:80]
            tier = item.get("source_tier", "")
            verified = "OK" if item.get("url_verified") else "?"
            lines.append(f"[{eid}] [{verified}] {title} ({tier})")
        return "\n".join(lines)

    return [lookup_evidence, list_evidence_ids]
