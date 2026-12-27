"""RAG enhancement layer — summarize, HyDE, query-expand, result-compress via GPT.

Four capabilities:
1. summarize_for_rag    — compress long text into dense summary before embedding
2. generate_hyde_doc    — generate pseudo-answer for better embedding retrieval
3. expand_query         — rewrite a single query into multiple diverse queries
4. compress_rag_hits    — merge/distill retrieved hits into focused knowledge
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import threading
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from src.config import DEFAULT_OPENAI_API_KEY, DEFAULT_OPENAI_BASE_URL, DEFAULT_OPENAI_MODEL
from src.constants import (
    RAG_LLM_HARD_TIMEOUT_SECONDS,
    RAG_MAX_CONCURRENT,
    RAG_SUMMARIZE_MIN_LENGTH,
)
from src.cot import astream_to_ai_message
from src.utils import extract_text_from_response, normalize_openai_base_url

__all__ = [
    "summarize_text", "summarize_batch", "summarize_rag_items",
    "generate_hyde_document",
    "expand_query",
    "compress_rag_hits",
]

logger = logging.getLogger(__name__)

_lock = threading.Lock()

_CLEAN_HEADERS = {
    "User-Agent": "ResearchPlanner/2.0",
    "X-Stainless-Lang": "",
    "X-Stainless-Package-Version": "",
    "X-Stainless-OS": "",
    "X-Stainless-Arch": "",
    "X-Stainless-Runtime": "",
    "X-Stainless-Runtime-Version": "",
}

_llm: ChatOpenAI | None = None


def _rag_timeout_seconds() -> float:
    try:
        value = max(
            0.01,
            float(os.getenv("RAG_LLM_TIMEOUT_SECONDS", RAG_LLM_HARD_TIMEOUT_SECONDS)),
        )
    except (TypeError, ValueError):
        value = RAG_LLM_HARD_TIMEOUT_SECONDS
    if not math.isfinite(value):
        value = RAG_LLM_HARD_TIMEOUT_SECONDS
    if os.getenv("MULTAGENT_ALLOW_LONG_TIMEOUTS", "").strip().lower() not in {
        "1", "true", "yes", "on",
    }:
        try:
            cap = max(
                0.01,
                float(os.getenv("MULTAGENT_MAX_RAG_TIMEOUT_SECONDS", "120")),
            )
        except (TypeError, ValueError):
            cap = 120.0
        if not math.isfinite(cap):
            cap = 120.0
        value = min(value, cap)
    return value


def _rag_max_concurrent() -> int:
    try:
        return max(1, int(os.getenv("RAG_MAX_CONCURRENT", RAG_MAX_CONCURRENT)))
    except (TypeError, ValueError):
        return RAG_MAX_CONCURRENT


def _get_llm() -> ChatOpenAI:
    """Build LLM for RAG enhancement. Uses RAG_* env vars if set, else falls back to OPENAI_*."""
    global _llm
    if _llm is None:
        with _lock:
            if _llm is None:
                api_key = os.getenv("RAG_API_KEY") or os.getenv("OPENAI_API_KEY", DEFAULT_OPENAI_API_KEY)
                base_url = os.getenv("RAG_BASE_URL") or os.getenv("OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL)
                model = os.getenv("RAG_MODEL_ID") or os.getenv("OPENAI_CHAT_MODEL_ID", DEFAULT_OPENAI_MODEL)
                _llm = ChatOpenAI(
                    api_key=api_key,
                    base_url=normalize_openai_base_url(base_url) if base_url else None,
                    model=model,
                    temperature=0,
                    max_tokens=2048,
                    max_retries=1,
                    timeout=_rag_timeout_seconds(),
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
    "Output ONLY the summary, no preamble. Keep it under 500 words. "
    "Write in the same language as the input."
)


async def summarize_text(text: str) -> str:
    """Summarize a single text for RAG storage. Returns original if too short."""
    if len(text) < RAG_SUMMARIZE_MIN_LENGTH:
        return text
    try:
        llm = _get_llm()
        resp = await astream_to_ai_message(
            llm,
            [
                SystemMessage(content=_SUMMARIZE_SYSTEM),
                HumanMessage(content=f"Summarize:\n\n{text[:6000]}"),
            ],
            hard_timeout_seconds=_rag_timeout_seconds(),
            operation="RAG summarization",
        )
        summary = extract_text_from_response(resp.content).strip()
        if len(summary) < 50:
            return text
        return summary
    except Exception as e:
        logger.warning("Summarize failed, using original: %s", e)
        return text


async def summarize_batch(texts: list[str]) -> list[str]:
    """Summarize multiple texts concurrently with rate limiting and progress tracking."""
    sem = asyncio.Semaphore(_rag_max_concurrent())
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
    summarizable = [item for item in items if not (item.get("metadata") or {}).get("preserve_structure")]
    texts = [item.get("text", "") for item in summarizable]
    summaries = await summarize_batch(texts)
    for item, original, summary in zip(summarizable, texts, summaries):
        if summary != original:
            item["metadata"] = item.get("metadata") or {}
            item["metadata"]["original_len"] = len(original)
            item["metadata"]["summarized"] = True
        item["text"] = summary
    return items


# ---------------------------------------------------------------------------
# 2. HyDE — Hypothetical Document Embedding
# ---------------------------------------------------------------------------
# Instead of embedding a short query, generate a hypothetical answer paragraph,
# then use THAT paragraph's embedding for retrieval. Closes the representation
# gap between short queries and long stored documents.

_HYDE_SYSTEM = (
    "You are a research expert. Given a research question, write a detailed "
    "hypothetical paragraph (300-400 words) that would appear in a paper "
    "answering this question. Include specific technical terms, method names, "
    "algorithm details, and plausible benchmark results. Do NOT hedge or say 'I don't know'. "
    "Write as if this is an excerpt from an actual published paper."
)


async def generate_hyde_document(query: str) -> str:
    """Generate a hypothetical answer document for HyDE retrieval.

    The returned text is NOT factual — it's a plausible pseudo-document
    whose embedding is closer to relevant stored documents than the
    short query embedding would be.
    """
    try:
        llm = _get_llm()
        resp = await astream_to_ai_message(
            llm,
            [
                SystemMessage(content=_HYDE_SYSTEM),
                HumanMessage(content=f"Research question: {query}"),
            ],
            hard_timeout_seconds=_rag_timeout_seconds(),
            operation="RAG HyDE generation",
        )
        text = extract_text_from_response(resp.content).strip()
        if len(text) < 50:
            return query  # fallback to original query
        return text
    except Exception as e:
        logger.warning("HyDE generation failed: %s", e)
        return query


# ---------------------------------------------------------------------------
# 3. Query expansion — single query → multiple diverse queries
# ---------------------------------------------------------------------------

_EXPAND_SYSTEM = (
    "You are a search query expansion specialist. Given a research query, "
    "generate 5 diverse reformulations that cover different angles:\n"
    "- Query 1: More specific (add technical terms, paper names, benchmarks)\n"
    "- Query 2: Broader/related (synonyms, adjacent concepts)\n"
    "- Query 3: Practical/applied (implementations, tools, real-world use)\n"
    "- Query 4: Academic/theoretical (formal definitions, mathematical foundations)\n"
    "- Query 5: Alternative perspective (different research community's terminology)\n\n"
    "Output EXACTLY 5 lines, one query per line. No numbering, no explanation."
)


async def expand_query(query: str) -> list[str]:
    """Expand a single query into 3 diverse reformulations."""
    try:
        llm = _get_llm()
        resp = await astream_to_ai_message(
            llm,
            [
                SystemMessage(content=_EXPAND_SYSTEM),
                HumanMessage(content=f"Query: {query}"),
            ],
            hard_timeout_seconds=_rag_timeout_seconds(),
            operation="RAG query expansion",
        )
        text = extract_text_from_response(resp.content).strip()
        lines = [
            ln.strip().lstrip("0123456789.-) ")
            for ln in text.splitlines()
            if ln.strip() and len(ln.strip()) >= 8
        ]
        if not lines:
            return [query]
        return lines[:5]
    except Exception as e:
        logger.warning("Query expansion failed: %s", e)
        return [query]


# ---------------------------------------------------------------------------
# 4. Compress RAG hits — merge retrieved results into focused knowledge
# ---------------------------------------------------------------------------

_COMPRESS_SYSTEM = (
    "You are a research knowledge synthesizer. Given multiple retrieved "
    "knowledge fragments and a research query, produce a FOCUSED synthesis:\n"
    "- Merge overlapping information, remove redundancy\n"
    "- Preserve specific facts: numbers, URLs, names, benchmarks\n"
    "- Organize by relevance to the query\n"
    "- Flag contradictions between fragments\n"
    "Output a detailed knowledge brief (under 800 words). No preamble. "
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

    try:
        llm = _get_llm()
        resp = await astream_to_ai_message(
            llm,
            [
                SystemMessage(content=_COMPRESS_SYSTEM),
                HumanMessage(content=f"Query: {query}\n\nRetrieved fragments:\n\n{joined}"),
            ],
            hard_timeout_seconds=_rag_timeout_seconds(),
            operation="RAG hit compression",
        )
        result = extract_text_from_response(resp.content).strip()
        if len(result) < 30:
            return joined
        return result
    except Exception as e:
        logger.warning("Compress failed, using raw hits: %s", e)
        return joined
