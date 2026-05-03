"""RAG knowledge base tool — wraps memory.query_enhanced() for agent use."""

from __future__ import annotations

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool


@tool
async def query_rag(query: str, config: RunnableConfig) -> str:
    """Query the knowledge base for prior research findings and stored evidence.

    Use this to find information from previous research runs or seeded knowledge.
    Returns up to 5 relevant knowledge items with their content and metadata.
    """
    from src.ports.memory import MemoryPort
    memory: MemoryPort = config["configurable"]["memory"]

    hits = await memory.query_enhanced(query, top_k=5)
    if not hits:
        return "No relevant knowledge found in the knowledge base."

    lines: list[str] = []
    for h in hits:
        text = h.get("text", "")[:300]
        score = h.get("score", 0)
        source = h.get("metadata", {}).get("source", "")
        line = f"- [{score:.2f}] {text}"
        if source:
            line += f"\n  Source: {source}"
        lines.append(line)
    return "\n\n".join(lines)
