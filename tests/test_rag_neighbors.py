import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import rag_enhance
from src.adapters import base
from src.adapters.file import memory
from src.adapters.pg.memory import DualPgMemory


def _add(collection, chunks):
    collection.add(
        ids=[chunk["id"] for chunk in chunks],
        documents=[chunk["text"] for chunk in chunks],
        metadatas=[chunk["metadata"] for chunk in chunks],
        embeddings=[[1.0, 0.0] for _ in chunks],
    )


def _chunk(document, index, *, field="document_id", scope="global", text=None):
    chunk_id = f"{document}_chunk_{index}"
    return {"id": chunk_id, "text": text or chunk_id, "metadata": {field: document, "chunk_index": index, "scope": scope}}


def _legacy(chunk_id, source, index):
    return {
        "id": chunk_id, "text": chunk_id,
        "metadata": {"source": source, "chunk_index": index, "kind": "user_import"},
    }


def test_enhanced_rag_passes_neighbors_from_the_hit_collection_to_reranker(tmp_path):
    with patch.object(memory, "_resolve_data_dir", return_value=tmp_path):
        store = memory.DualFileMemory()
    previous, anchor, following = [_chunk("doc", i) for i in (0, 1, 2)]
    other_anchor = _chunk("web", 0, field="source_id")
    other_next = _chunk("web", 1, field="source_id")
    _add(store.user()._collection, [previous, anchor, following])
    _add(store.pipeline()._collection, [
        _chunk("doc", 1, text="wrong collection anchor"),
        _chunk("doc", 2, text="wrong collection neighbor"),
        other_anchor, other_next, _chunk("web", 2, field="source_id", scope="run_local"),
    ])

    def capture_rerank(query, hits):
        assert query == "question"
        assert sorted(hit["text"] for hit in hits) == sorted(
            hit["text"] for hit in [previous, anchor, following, other_anchor, other_next]
        )

    with (
        patch.object(store, "query_candidates", new=AsyncMock(return_value=[anchor, other_anchor, other_next])),
        patch.object(base, "rerank_hits", side_effect=capture_rerank) as rerank,
        patch.object(rag_enhance, "generate_hyde_document", return_value="question"),
        patch.object(rag_enhance, "expand_query", return_value=[]),
        patch.object(rag_enhance, "compress_rag_hits", side_effect=RuntimeError("keep raw results")),
    ):
        hits = asyncio.run(store.query_enhanced("question", 5))
    rerank.assert_called_once()
    assert len(hits) == 5


def test_legacy_neighbors_skip_ambiguous_sources_and_other_collections(tmp_path):
    with patch.object(memory, "_resolve_data_dir", return_value=tmp_path):
        store = memory.DualFileMemory()
    previous = _legacy("old-a", "notes.md", 0)
    anchor = _legacy("old-b", "notes.md", 1)
    following = _legacy("old-c", "notes.md", 2)
    ambiguous = _legacy("possible-a", "shared.md", 0)
    _add(store.user()._collection, [
        previous, anchor, following, ambiguous, _legacy("possible-duplicate", "shared.md", 0),
        _legacy("possible-b", "shared.md", 1),
    ])
    _add(store.pipeline()._collection, [_legacy("wrong-next", "notes.md", 3)])

    neighbors = asyncio.run(store.get_adjacent_chunks([anchor, following, ambiguous]))
    assert [hit["id"] for hit in neighbors] == ["old-a", "old-c", "old-b"]


def test_pg_neighbors_use_async_collection_scoped_reads():
    previous, anchor = [_chunk("document", index) for index in (0, 1)]
    records = {"pipeline": [_chunk("document", 2, text="wrong collection")], "user": [previous, anchor]}

    def fetch(sql, user_id, collection, ids, sources):
        assert user_id == "test-user" and "user_id = $1 AND collection = $2" in sql
        return [
            {**hit, "metadata": json.dumps(hit["metadata"])}
            for hit in records[collection] if hit["id"] in ids
        ]

    pool = MagicMock()
    pool.acquire.return_value.__aenter__.return_value.fetch.side_effect = fetch
    store = DualPgMemory(pool, "test-user")
    assert asyncio.run(store.get_adjacent_chunks([anchor])) == [previous]
