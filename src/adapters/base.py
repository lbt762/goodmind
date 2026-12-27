"""BaseMemory — shared retrieval logic for all memory backends.

Subclasses implement upsert(), query(), count(), get_by_ids().
query_enhanced() is provided here and works for any backend via query().
"""

from __future__ import annotations

import asyncio
import logging
import math
import threading
from typing import Any

from src.chunk_neighbors import select_neighbors, structured_neighbor_ids
from src.rag_embeddings import ColBERTReranker

logger = logging.getLogger(__name__)

# Reranker is backend-agnostic, shared across all adapter instances.
_reranker = None
_reranker_lock = threading.Lock()


def normalize_upsert_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return valid upsert items with unique IDs.

    ChromaDB rejects a single upsert request when the request contains duplicate
    IDs, even though existing stored IDs may be updated. Keep the last item for
    each ID so upstream batches can safely contain repeated evidence rows.
    """
    by_id: dict[str, dict[str, Any]] = {}
    if not isinstance(items, (list, tuple)):
        return []
    for item in items:
        if not isinstance(item, dict):
            continue
        item_id = str(item.get("id", ""))
        text = str(item.get("text", ""))
        if not item_id or not text.strip():
            continue
        normalized = dict(item)
        normalized["id"] = item_id
        normalized["text"] = text
        by_id[item_id] = normalized
    return list(by_id.values())


def _get_reranker():
    global _reranker
    if _reranker is None:
        with _reranker_lock:
            if _reranker is None:
                try:
                    _reranker = ColBERTReranker()
                    logger.info("Loaded BGE-M3 ColBERT reranker")
                except Exception as e:
                    logger.warning("ColBERT reranker unavailable; using dense scores: %s", e)
                    _reranker = False
    return _reranker if _reranker is not False else None


def rerank_hits(query: str, hits: list[dict[str, Any]]) -> None:
    """Replace candidate scores together, or retain dense scores on failure."""
    if len(hits) < 2:
        return
    reranker = _get_reranker()
    if reranker is None:
        return
    try:
        passages = [str(hit.get("text") or "") for hit in hits]
        scores = [round(float(score), 6) for score in reranker.score(query, passages)]
        if len(scores) != len(hits) or not all(math.isfinite(score) for score in scores):
            raise ValueError("Invalid ColBERT scores")
        for hit, score in zip(hits, scores, strict=True):
            hit["score"] = score
    except Exception as exc:
        logger.debug("ColBERT reranking failed; retaining dense scores: %s", exc)


class BaseMemory:
    """Mixin providing query_enhanced() for any backend that implements query()."""

    # Subclasses must implement these four methods.
    async def upsert(self, items: list[dict[str, Any]]) -> None:
        raise NotImplementedError

    async def query(
        self,
        query: str,
        top_k: int,
        scope: str | None = None,
    ) -> list[dict[str, Any]]:
        raise NotImplementedError

    def count(self) -> int:
        raise NotImplementedError

    def get_by_ids(self, ids: list[str]) -> list[dict[str, Any]]:
        raise NotImplementedError

    async def query_candidates(self, queries: list[str], limit_per_query: int) -> list[dict[str, Any]]:
        candidates = []
        for query in queries:
            hits = await self.query(query, limit_per_query)
            if isinstance(hits, (list, tuple)):
                candidates.extend(hits)
        return candidates

    async def get_adjacent_chunks(self, hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
        ids = structured_neighbor_ids(hits)
        return select_neighbors(hits, await asyncio.to_thread(self.get_by_ids, ids)) if ids else []

    # ----------------------------------------------------------------
    # Enhanced retrieval — same for all backends
    # ----------------------------------------------------------------

    async def query_enhanced(
        self,
        query: str,
        top_k: int,
    ) -> list[dict[str, Any]]:
        """HyDE + query expansion + context window + rerank + compress.

        Falls back to plain query() on any error to keep the pipeline running.
        """
        try:
            from src.rag_enhance import (
                compress_rag_hits,
                expand_query,
                generate_hyde_document,
            )
        except ImportError:
            return await self.query(query, top_k)

        try:
            top_k = max(1, int(top_k))
        except (TypeError, ValueError):
            top_k = 5
        seen_ids: set[str] = set()
        all_hits: list[dict[str, Any]] = []
        fetch_k = top_k * 2

        def _collect(hits: list[dict[str, Any]]) -> None:
            if not isinstance(hits, (list, tuple)):
                return
            for h in hits:
                if not isinstance(h, dict):
                    continue
                hid = h.get("id", "")
                if not hid:
                    hid = f"hit-{len(all_hits)}"
                if hid not in seen_ids:
                    seen_ids.add(hid)
                    all_hits.append(h)

        # Step 1: HyDE + query expansion in parallel (2 LLM calls → 1 round trip)
        hyde_doc = query
        queries = [query]
        try:
            hyde_doc, queries = await asyncio.gather(
                generate_hyde_document(query),
                expand_query(query),
            )
        except Exception as e:
            logger.debug(f"HyDE/expansion failed: {type(e).__name__}: {e}")

        # Step 2: Retrieve using HyDE doc + all expanded queries
        variants = list(dict.fromkeys([query, hyde_doc, *queries]))
        _collect(await self.query_candidates(variants, fetch_k))

        if not all_hits:
            return []

        # Step 3: Context window — fetch neighboring chunks for continuity
        await self._expand_context_window(all_hits, seen_ids)

        # Step 4: Rerank against original query
        await asyncio.to_thread(rerank_hits, query, all_hits)

        def _safe_score(item: dict[str, Any]) -> float:
            try:
                value = float(item.get("score", 0) or 0)
                return value if value == value else 0.0
            except (TypeError, ValueError):
                return 0.0
        all_hits.sort(key=_safe_score, reverse=True)
        top_hits = all_hits[:top_k]

        # Step 5: Compress into focused knowledge brief
        try:
            compressed = await compress_rag_hits(query, top_hits)
            return [{
                "id": "compressed_knowledge",
                "text": compressed,
                "metadata": {"kind": "compressed", "source_count": len(top_hits)},
                "score": _safe_score(top_hits[0]) if top_hits else 0,
            }]
        except Exception:
            return top_hits

    async def _expand_context_window(
        self,
        hits: list[dict[str, Any]],
        seen_ids: set[str],
    ) -> None:
        """Append known neighbors once so they can participate in reranking."""
        try:
            neighbors = await self.get_adjacent_chunks(hits)
        except Exception as exc:
            logger.debug("Adjacent RAG chunks unavailable; retaining original hits: %s", exc)
            return
        for item in neighbors:
            if item["id"] not in seen_ids:
                hits.append({**item, "score": 0.0})
                seen_ids.add(item["id"])
