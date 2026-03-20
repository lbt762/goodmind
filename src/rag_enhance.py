"""RAG enhancement layer — summarize, query-expand, result-compress via GPT.

Three capabilities:
1. summarize_for_rag   — compress long text into dense summary before embedding
2. expand_query        — rewrite a single query into multiple diverse queries
3. compress_rag_hits   — merge/distill retrieved hits into focused knowledge
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from src.config import DEFAULT_OPENAI_API_KEY, DEFAULT_OPENAI_BASE_URL, DEFAULT_OPENAI_MODEL
from src.utils import extract_text_from_response, normalize_openai_base_url

logger = logging.getLogger(__name__)

_CLEAN_HEADERS = {
    "User-Agent": "ResearchPlanner/2.0",
    "X-Stainless-Lang": "",
    "X-Stainless-Package-Version": "",
    "X-Stainless-OS": "",
    "X-Stainless-Arch": "",
    "X-Stainless-Runtime": "",
    "X-Stainless-Runtime-Version": "",
}

# Minimum text length worth summarizing (shorter texts are returned as-is)
MIN_SUMMARIZE_LEN = 500

# Maximum concurrent GPT calls for batch summarization
MAX_CONCURRENT = 5

_llm: ChatOpenAI | None = None


def _get_llm() -> ChatOpenAI:
    """Build LLM for RAG enhancement. Uses RAG_* env vars if set, else falls back to OPENAI_*."""
    global _llm
    if _llm is None:
        api_key = os.getenv("RAG_API_KEY") or os.getenv("OPENAI_API_KEY", DEFAULT_OPENAI_API_KEY)
        base_url = os.getenv("RAG_BASE_URL") or os.getenv("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL)
        model = os.getenv("RAG_MODEL_ID") or os.getenv("OPENAI_CHAT_MODEL_ID", DEFAULT_OPENAI_MODEL)
        _llm = ChatOpenAI(
            api_key=api_key,
            base_url=normalize_openai_base_url(base_url),
            model=model,
            temperature=0,
            max_tokens=1024,
            default_headers=_CLEAN_HEADERS,
        )
    return _llm


# ---------------------------------------------------------------------------
# 1. Summarize for RAG — dense summary before embedding
# ---------------------------------------------------------------------------

_SUMMARIZE_SYSTEM = (
    "You are a research summarizer. Given a document, produce a DENSE factual "
    "summary that preserves:\n"
    "- Key claims, findings, and conclusions\n"
    "- Specific numbers, benchmarks, metrics\n"
    "- Author names, paper titles, tool/framework names\n"
    "- URLs if present\n"
    "Output ONLY the summary, no preamble. Keep it under 300 words. "
    "Write in the same language as the input."
)


async def summarize_text(text: str) -> str:
    """Summarize a single text for RAG storage. Returns original if too short."""
    if len(text) < MIN_SUMMARIZE_LEN:
        return text
    llm = _get_llm()
    try:
        resp = await llm.ainvoke([
            SystemMessage(content=_SUMMARIZE_SYSTEM),
            HumanMessage(content=f"Summarize:\n\n{text[:6000]}"),
        ])
        summary = extract_text_from_response(resp.content).strip()
        if len(summary) < 50:
            return text
        return summary
    except Exception as e:
        logger.warning("Summarize failed, using original: %s", e)
        return text


async def summarize_batch(texts: list[str]) -> list[str]:
    """Summarize multiple texts concurrently with rate limiting and progress tracking."""
    sem = asyncio.Semaphore(MAX_CONCURRENT)
    total = len(texts)
    done = 0

    async def _limited(t: str) -> str:
        nonlocal done
        async with sem:
            result = await summarize_text(t)
            done += 1
            if done % 10 == 0 or done == total:
                print(f"  Summarizing... {done}/{total}", flush=True)
            return result

    return await asyncio.gather(*[_limited(t) for t in texts])


async def summarize_rag_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Summarize the 'text' field of RAG items in-place. Returns same list."""
    texts = [item.get("text", "") for item in items]
    summaries = await summarize_batch(texts)
    for item, original, summary in zip(items, texts, summaries):
        if summary != original:
            item["metadata"] = item.get("metadata") or {}
            item["metadata"]["original_len"] = len(original)
            item["metadata"]["summarized"] = True
        item["text"] = summary
    return items


# ---------------------------------------------------------------------------
# 2. Query expansion — single query → multiple diverse queries
# ---------------------------------------------------------------------------

_EXPAND_SYSTEM = (
    "You are a search query expansion specialist. Given a research query, "
    "generate 3 diverse reformulations that cover different angles:\n"
    "- Query 1: More specific (add technical terms, paper names, benchmarks)\n"
    "- Query 2: Broader/related (synonyms, adjacent concepts)\n"
    "- Query 3: Practical/applied (implementations, tools, real-world use)\n\n"
    "Output EXACTLY 3 lines, one query per line. No numbering, no explanation."
)


async def expand_query(query: str) -> list[str]:
    """Expand a single query into 3 diverse reformulations."""
    llm = _get_llm()
    try:
        resp = await llm.ainvoke([
            SystemMessage(content=_EXPAND_SYSTEM),
            HumanMessage(content=f"Query: {query}"),
        ])
        text = extract_text_from_response(resp.content).strip()
        lines = [
            ln.strip().lstrip("0123456789.-) ")
            for ln in text.splitlines()
            if ln.strip() and len(ln.strip()) >= 8
        ]
        if not lines:
            return [query]
        return lines[:3]
    except Exception as e:
        logger.warning("Query expansion failed: %s", e)
        return [query]


# ---------------------------------------------------------------------------
# 3. Compress RAG hits — merge retrieved results into focused knowledge
# ---------------------------------------------------------------------------

_COMPRESS_SYSTEM = (
    "You are a research knowledge synthesizer. Given multiple retrieved "
    "knowledge fragments and a research query, produce a FOCUSED synthesis:\n"
    "- Merge overlapping information, remove redundancy\n"
    "- Preserve specific facts: numbers, URLs, names, benchmarks\n"
    "- Organize by relevance to the query\n"
    "- Flag contradictions between fragments\n"
    "Output a concise knowledge brief (under 500 words). No preamble. "
    "Write in the same language as the query."
)


async def compress_rag_hits(
    query: str,
    hits: list[dict[str, Any]],
) -> str:
    """Compress multiple RAG hits into a focused knowledge brief."""
    if not hits:
        return "(no prior knowledge available)"
    if len(hits) == 1:
        return hits[0].get("text", "")[:800]

    fragments = []
    for i, h in enumerate(hits, 1):
        text = h.get("text", "")[:600]
        score = h.get("score", 0)
        source = h.get("metadata", {}).get("source", "")
        fragments.append(f"[Fragment {i}] (score={score:.2f}, source={source})\n{text}")
    joined = "\n\n".join(fragments)

    llm = _get_llm()
    try:
        resp = await llm.ainvoke([
            SystemMessage(content=_COMPRESS_SYSTEM),
            HumanMessage(content=f"Query: {query}\n\nRetrieved fragments:\n\n{joined}"),
        ])
        result = extract_text_from_response(resp.content).strip()
        if len(result) < 30:
            return joined
        return result
    except Exception as e:
        logger.warning("Compress failed, using raw hits: %s", e)
        return joined
