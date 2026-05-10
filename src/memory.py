"""Persistent RAG memory backed by ChromaDB + BGE-M3 embeddings."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Protocol

from src.adapters.base import normalize_upsert_items

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

_lock = threading.Lock()


def _resolve_data_dir() -> Path:
    """Resolve chromadb data dir: workspace project or root-level."""
    state_file = PROJECT_ROOT / "workspace.json"
    if state_file.exists():
        import json
        state = json.loads(state_file.read_text(encoding="utf-8"))
        active = state.get("active")
        if active:
            return PROJECT_ROOT / "projects" / active / "data" / "chromadb"
    return PROJECT_ROOT / "data" / "chromadb"

_MODEL_NAME = "BAAI/bge-m3"


class MemoryBackend(Protocol):
    def upsert(self, items: list[dict[str, Any]]) -> None: ...
    def query(self, query: str, top_k: int) -> list[dict[str, Any]]: ...


class _EmbeddingFn:
    """Lazy-loaded BGE-M3 embedding wrapper for ChromaDB."""

    def __init__(self) -> None:
        self._model = None

    def _load(self):
        if self._model is not None:
            return
        from sentence_transformers import SentenceTransformer
        logger.info("Loading embedding model %s (first call only)...", _MODEL_NAME)
        self._model = SentenceTransformer(_MODEL_NAME)
        logger.info("Embedding model loaded, dim=%d", self._model.get_sentence_embedding_dimension())

    def __call__(self, input: list[str]) -> list[list[float]]:
        self._load()
        embeddings = self._model.encode(input, normalize_embeddings=True)
        return embeddings.tolist()


_embedding_fn = _EmbeddingFn()


class ChromaMemory:
    """ChromaDB-backed persistent vector memory."""

    def __init__(self, collection_name: str = "pipeline") -> None:
        import chromadb
        data_dir = _resolve_data_dir()
        data_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(data_dir))
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._collection_name = collection_name

    def upsert(self, items: list[dict[str, Any]]) -> None:
        items = normalize_upsert_items(items)
        if not items:
            return
        ids = []
        documents = []
        metadatas = []
        for item in items:
            item_id = item["id"]
            text = item["text"]
            ids.append(item_id)
            documents.append(text)
            meta = dict(item.get("metadata") or {})
            # ChromaDB metadata values must be str/int/float/bool
            for k, v in list(meta.items()):
                if not isinstance(v, (str, int, float, bool)):
                    meta[k] = str(v)
            metadatas.append(meta)

        if not ids:
            return

        # Batch embed and upsert
        embeddings = _embedding_fn(documents)
        self._collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    def query(
        self,
        query: str,
        top_k: int,
        scope: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query the collection. Optionally filter by scope (run_local/cross_run/global)."""
        count = self._collection.count()
        if count == 0:
            return []
        top_k = min(top_k, count)
        embeddings = _embedding_fn([query])
        where = {"scope": scope} if scope else None
        results = self._collection.query(
            query_embeddings=embeddings,
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
            where=where,
        )
        hits: list[dict[str, Any]] = []
        for i in range(len(results["ids"][0])):
            hits.append({
                "id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                "score": round(1.0 - results["distances"][0][i], 6),
            })
        return hits

    def count(self) -> int:
        return self._collection.count()

    def get_by_ids(self, ids: list[str]) -> list[dict[str, Any]]:
        """Fetch specific items by ID. Returns list of {id, text, metadata}."""
        if not ids:
            return []
        try:
            result = self._collection.get(ids=ids, include=["documents", "metadatas"])
            items = []
            for i, doc_id in enumerate(result["ids"]):
                items.append({
                    "id": doc_id,
                    "text": result["documents"][i],
                    "metadata": result["metadatas"][i] if result["metadatas"] else {},
                })
            return items
        except Exception:
            return []

    def delete(self, ids: list[str]) -> None:
        if ids:
            self._collection.delete(ids=ids)


def get_memory(collection: str = "pipeline") -> ChromaMemory:
    """Get or create a ChromaMemory instance for the given collection."""
    return ChromaMemory(collection_name=collection)


# Default instances for pipeline use
_pipeline_memory: ChromaMemory | None = None
_user_memory: ChromaMemory | None = None


def _get_pipeline_memory() -> ChromaMemory:
    global _pipeline_memory
    if _pipeline_memory is None:
        with _lock:
            if _pipeline_memory is None:
                _pipeline_memory = ChromaMemory("pipeline")
    return _pipeline_memory


def _get_user_memory() -> ChromaMemory:
    global _user_memory
    if _user_memory is None:
        with _lock:
            if _user_memory is None:
                _user_memory = ChromaMemory("user")
    return _user_memory


def memory_upsert(items: list[dict[str, Any]], scope: str = "cross_run") -> None:
    """Upsert items into the pipeline collection with scope metadata.

    Scopes:
        run_local  — only relevant to the current run (ephemeral context)
        cross_run  — persists across runs within the same project (default)
        global     — persists across all projects/workspaces
    """
    for item in items:
        meta = item.get("metadata") or {}
        if "scope" not in meta:
            meta["scope"] = scope
            item["metadata"] = meta
    _get_pipeline_memory().upsert(items)


_reranker = None


def _get_reranker():
    """Lazy-load cross-encoder reranker for RAG results."""
    global _reranker
    if _reranker is None:
        with _lock:
            if _reranker is None:
                try:
                    from sentence_transformers import CrossEncoder
                    _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
                    logger.info("Loaded reranker: cross-encoder/ms-marco-MiniLM-L-6-v2")
                except Exception as e:
                    logger.warning("Reranker unavailable: %s", e)
                    _reranker = False  # sentinel: tried and failed
    return _reranker if _reranker is not False else None


def memory_query(
    query: str,
    top_k: int = 5,
    scope: str | None = None,
) -> list[dict[str, Any]]:
    """Query across both collections, rerank with cross-encoder, return top k.

    Args:
        scope: Filter by memory scope (run_local/cross_run/global). None = all.
    """
    # Over-fetch for reranking
    fetch_k = top_k * 3
    pipeline_hits = _get_pipeline_memory().query(query, fetch_k, scope=scope)
    user_hits = _get_user_memory().query(query, fetch_k, scope=scope)
    merged = pipeline_hits + user_hits
    if not merged:
        return []

    # Rerank with cross-encoder if available
    reranker = _get_reranker()
    if reranker and len(merged) > 1:
        pairs = [(query, h["text"][:512]) for h in merged]
        scores = reranker.predict(pairs)
        for h, s in zip(merged, scores):
            h["score"] = round(float(s), 6)

    merged.sort(key=lambda x: x["score"], reverse=True)
    return merged[:top_k]


async def memory_query_enhanced(
    query: str,
    top_k: int = 5,
    scope: str | None = None,
) -> list[dict[str, Any]]:
    """Enhanced RAG query with HyDE + expansion + context window + rerank + compress.

    Pipeline:
    1. HyDE: generate pseudo-answer, use its embedding for one retrieval pass
    2. Query expansion: 3 reformulations, each retrieves separately
    3. Merge + dedup all results
    4. Context window: for each hit, also fetch adjacent chunks (if stored with order)
    5. Rerank with cross-encoder
    6. Compress into focused brief

    Falls back to basic memory_query on import/runtime errors.
    """
    try:
        from src.rag_enhance import compress_rag_hits, expand_query, generate_hyde_document
    except ImportError:
        return memory_query(query, top_k, scope)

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

    # Step 1: HyDE + query expansion in PARALLEL (2 LLM calls → 1 round trip)
    hyde_doc = query
    queries = [query]
    try:
        hyde_task = generate_hyde_document(query)
        expand_task = expand_query(query)
        hyde_doc, queries = await asyncio.gather(hyde_task, expand_task)
    except Exception:
        pass  # both are best-effort

    # Step 2: Retrieve using HyDE doc + expanded queries
    _collect(memory_query(hyde_doc, fetch_k, scope))
    for q in queries:
        _collect(memory_query(q, fetch_k, scope))

    if not all_hits:
        # Fallback: try basic query without HyDE/expansion
        basic_hits = memory_query(query, top_k, scope)
        return basic_hits if basic_hits else []

    # Step 3: Context window — fetch neighbors of top hits for continuity
    # Adjacent items share a prefix in their ID (e.g., "src-abc123" chunks).
    # This is a best-effort enhancement; skipped if IDs aren't sequential.
    _expand_context_window(all_hits, seen_ids, scope)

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


def _expand_context_window(
    hits: list[dict[str, Any]],
    seen_ids: set[str],
    scope: str | None,
) -> None:
    """Expand hits with adjacent chunks for context continuity.

    If a stored item has 'chunk_index' in metadata, fetch chunk_index ± 1
    from the same source. This preserves surrounding context that was lost
    during chunking.
    """
    mem = _get_pipeline_memory()
    neighbors_to_fetch: list[tuple[str, int]] = []

    for h in list(hits):  # iterate over copy since we may append
        meta = h.get("metadata", {})
        chunk_idx = meta.get("chunk_index")
        source_id = meta.get("source_id", "")
        if chunk_idx is None or not source_id:
            continue
        # Request adjacent chunks
        for offset in (-1, 1):
            neighbor_id = f"{source_id}_chunk_{chunk_idx + offset}"
            if neighbor_id not in seen_ids:
                neighbors_to_fetch.append((neighbor_id, chunk_idx + offset))
                seen_ids.add(neighbor_id)

    if not neighbors_to_fetch:
        return

    # Batch fetch neighbors via public API
    neighbor_ids = [nid for nid, _ in neighbors_to_fetch]
    fetched = mem.get_by_ids(neighbor_ids)
    for item in fetched:
        item["score"] = 0.0  # neighbors get zero score; reranker will re-score
        hits.append(item)
