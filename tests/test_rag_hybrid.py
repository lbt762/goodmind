import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import rag_hybrid
from src.adapters.file.memory import DualFileMemory


def test_index_backfills_and_refreshes_both_lexical_routes(tmp_path):
    keyword_hit = {"id": "same-id", "text": "vector filtering and nearest neighbors"}
    sparse_hit = {"id": "sparse", "text": "passages grouped with metadata"}
    edited_hit = {"id": "same-id", "text": "updated passage"}
    query = "vector filtering"
    vectors = {
        keyword_hit["text"]: {3: 0.2},
        sparse_hit["text"]: {3: 0.9},
        edited_hit["text"]: {4: 1.0},
        query: {3: 1.0},
    }
    docs = {("user", keyword_hit["id"]): keyword_hit, ("pipeline", sparse_hit["id"]): sparse_hit}

    with (
        patch.object(rag_hybrid, "sparse_revision", return_value="test"),
        patch.object(rag_hybrid, "embed_sparse", side_effect=lambda texts: [vectors[text] for text in texts]) as embed,
    ):
        assert rag_hybrid.HybridIndex(tmp_path).prepare(docs) == 2
        assert embed.call_args.args == ([keyword_hit["text"], sparse_hit["text"]],)

        # The persisted features can be queried by another adapter instance.
        index = rag_hybrid.HybridIndex(tmp_path)
        assert index.search(docs, [query], 1) == [[keyword_hit], [sparse_hit]]
        assert embed.call_args.args == ([query],)

        edited = {("user", edited_hit["id"]): edited_hit}
        assert index.prepare(edited) == 1
        assert index.search(edited, [query], 1) == [[], []]
        index.clear_collection("user")
        with index._connect() as db:
            assert db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0
            assert db.execute("SELECT COUNT(*) FROM sparse_terms").fetchone()[0] == 0


def test_bm25_finds_chinese_terms_while_sparse_cache_is_empty(tmp_path):
    hit = {"id": "zh", "text": "倒排索引能够匹配术语"}
    index = rag_hybrid.HybridIndex(tmp_path)
    with (
        patch.object(rag_hybrid, "sparse_revision", return_value="test"),
        patch.object(index, "_start_backfill") as backfill,
    ):
        assert index.search({("user", "zh"): hit}, ["倒排索引"], 3) == [[hit]]
        backfill.assert_called_once()


def test_rrf_combines_lexical_and_dense_with_the_original_candidate_limit():
    dense_first = {"id": "dense", "text": "dense candidate", "score": 0.9}
    shared = {"id": "shared", "text": "agrees across routes", "score": 0.1}
    keyword_only = {"id": "lexical", "text": "exact term"}
    store = DualFileMemory.__new__(DualFileMemory)
    with (
        patch.object(store, "query", new=AsyncMock(return_value=[dense_first, shared])),
        patch.object(store, "_lexical_candidates", return_value=[[keyword_only, shared], [shared]]),
    ):
        candidates = asyncio.run(store.query_candidates(["term"], 2))
    assert [candidate["id"] for candidate in candidates] == ["shared", "dense"]
    assert candidates[0]["score"] > candidates[1]["score"]
