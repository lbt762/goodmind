"""BaseMemory — shared retrieval logic for all memory backends.

Subclasses implement upsert(), query(), count(), get_by_ids().
query_enhanced() is provided here and works for any backend via query().
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

# Reranker is backend-agnostic, shared across all adapter instances.
_reranker = None


def normalize_upsert_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return valid upsert items with unique IDs.

    ChromaDB rejects a single upsert request when the request contains duplicate
    IDs, even though existing stored IDs may be updated. Keep the last item for
    each ID so upstream batches can safely contain repeated evidence rows.
    """
    by_id: dict[str, dict[str, Any]] = {}
    for item in items:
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
        try:
            from sentence_transformers import CrossEncoder
            _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
            logger.info("Loaded reranker: cross-encoder/ms-marco-MiniLM-L-6-v2")
        except Exception as e:
            logger.warning("Reranker unavailable: %s", e)
            _reranker = False
    return _reranker if _reranker is not False else None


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

        import asyncio

        seen_ids: set[str] = set()
        all_hits: list[dict[str, Any]] = []
        fetch_k = top_k * 2

        def _collect(hits: list[dict[str, Any]]) -> None:
            for h in hits:
                hid = h.get("id", "")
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
        _collect(await self.query(hyde_doc, fetch_k))
        for q in queries:
            _collect(await self.query(q, fetch_k))

        if not all_hits:
            return []

        # Step 3: Context window — fetch neighboring chunks for continuity
        await self._expand_context_window(all_hits, seen_ids)

        # Step 4: Rerank against original query
        reranker = _get_reranker()
        if reranker and len(all_hits) > 1:
            pairs = [(query, h["text"][:512]) for h in all_hits]
            scores = reranker.predict(pairs)
            for h, s in zip(all_hits, scores):
                h["score"] = round(float(s), 6)

        all_hits.sort(key=lambda x: x["score"], reverse=True)
        top_hits = all_hits[:top_k]

        # Step 5: Compress into focused knowledge brief
        try:
            compressed = await compress_rag_hits(query, top_hits)
            return [{
                "id": "compressed_knowledge",
                "text": compressed,
                "metadata": {"kind": "compressed", "source_count": len(top_hits)},
                "score": top_hits[0]["score"] if top_hits else 0,
            }]
        except Exception:
            return top_hits

    async def _expand_context_window(
        self,
        hits: list[dict[str, Any]],
        seen_ids: set[str],
    ) -> None:
        """Fetch adjacent chunks for hits that have chunk_index metadata."""
        neighbor_ids: list[str] = []
        for h in list(hits):
            meta = h.get("metadata", {})
            chunk_idx = meta.get("chunk_index")
            source_id = meta.get("source_id", "")
            if chunk_idx is None or not source_id:
                continue
            for offset in (-1, 1):
                nid = f"{source_id}_chunk_{chunk_idx + offset}"
                if nid not in seen_ids:
                    neighbor_ids.append(nid)
                    seen_ids.add(nid)

        if not neighbor_ids:
            return

        fetched = self.get_by_ids(neighbor_ids)
        for item in fetched:
            item["score"] = 0.0  # neighbors get zero; reranker will re-score
            hits.append(item)
