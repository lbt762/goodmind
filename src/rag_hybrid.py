"""Project-local BM25 and BGE-M3 sparse indexes for Chroma documents."""

from __future__ import annotations

import hashlib
import logging
import re
import sqlite3
import threading
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

from src.rag_embeddings import embed_sparse, sparse_revision

logger = logging.getLogger(__name__)
_WORDS = re.compile(r"[^\W_]+", re.UNICODE)
_HAN = re.compile(r"[\u3400-\u9fff]")
_BACKFILL_BATCH = 8
_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    rowid INTEGER PRIMARY KEY AUTOINCREMENT,
    collection TEXT NOT NULL,
    chunk_id TEXT NOT NULL,
    digest TEXT NOT NULL,
    sparse_revision TEXT,
    UNIQUE(collection, chunk_id)
);
CREATE VIRTUAL TABLE IF NOT EXISTS bm25_chunks USING fts5(terms);
CREATE TABLE IF NOT EXISTS sparse_terms (
    chunk INTEGER REFERENCES chunks(rowid) ON DELETE CASCADE,
    token INTEGER NOT NULL,
    weight REAL NOT NULL,
    PRIMARY KEY(token, chunk)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS sparse_by_chunk ON sparse_terms(chunk);
"""


def _terms(text: str) -> list[str]:
    lower = text.lower()
    if _HAN.search(lower):
        import jieba

        return [term for part in jieba.cut_for_search(lower) for term in _WORDS.findall(part)]
    return _WORDS.findall(lower)


class HybridIndex:
    """Derived indexes synchronized from public Chroma collection reads."""

    def __init__(self, data_dir: Path) -> None:
        self._db = data_dir / "rag_hybrid.sqlite3"
        self._worker: threading.Thread | None = None
        self._worker_lock = threading.Lock()
        self._build_lock = threading.Lock()

    @contextmanager
    def _connect(self):
        with closing(sqlite3.connect(self._db)) as db:
            db.execute("PRAGMA foreign_keys = ON")
            db.executescript(_SCHEMA)
            yield db

    def _sync(self, documents: dict[tuple[str, str], dict[str, Any]]) -> dict[int, dict[str, Any]]:
        digests = {key: hashlib.sha256(hit["text"].encode("utf-8")).hexdigest() for key, hit in documents.items()}
        with self._connect() as db, db:
            db.execute("BEGIN IMMEDIATE")
            stored = {
                (collection, chunk_id): (rowid, digest)
                for rowid, collection, chunk_id, digest in db.execute("SELECT rowid, collection, chunk_id, digest FROM chunks")
            }
            live = {}
            for key, (rowid, digest) in stored.items():
                if digests.get(key) == digest:
                    live[rowid] = documents[key]
                else:
                    db.execute("DELETE FROM bm25_chunks WHERE rowid=?", (rowid,))
                    db.execute("DELETE FROM chunks WHERE rowid=?", (rowid,))
            for (collection, chunk_id), digest in digests.items():
                if stored.get((collection, chunk_id), (None, None))[1] == digest:
                    continue
                hit = documents[collection, chunk_id]
                rowid = db.execute(
                    "INSERT INTO chunks(collection, chunk_id, digest) VALUES (?, ?, ?)",
                    (collection, chunk_id, digest),
                ).lastrowid
                db.execute("INSERT INTO bm25_chunks(rowid, terms) VALUES (?, ?)", (rowid, " ".join(_terms(hit["text"]))))
                live[rowid] = hit
        return live

    def _backfill(self, live: dict[int, dict[str, Any]], revision: str) -> None:
        with self._build_lock, self._connect() as db:
            pending = [rowid for (rowid,) in db.execute(
                "SELECT rowid FROM chunks WHERE sparse_revision IS NOT ? ORDER BY rowid", (revision,)
            ) if rowid in live]
            for start in range(0, len(pending), _BACKFILL_BATCH):
                batch = pending[start:start + _BACKFILL_BATCH]
                weights = embed_sparse([live[rowid]["text"] for rowid in batch])
                with db:
                    for rowid, entries in zip(batch, weights, strict=True):
                        # The derived rowid changes when a Chroma document changes or is deleted.
                        updated = db.execute(
                            "UPDATE chunks SET sparse_revision=? WHERE rowid=? AND sparse_revision IS NOT ?",
                            (revision, rowid, revision),
                        ).rowcount
                        if updated:
                            db.execute("DELETE FROM sparse_terms WHERE chunk=?", (rowid,))
                            db.executemany(
                                "INSERT INTO sparse_terms(chunk, token, weight) VALUES (?, ?, ?)",
                                ((rowid, token, weight) for token, weight in entries.items()),
                            )

    def prepare(self, documents: dict[tuple[str, str], dict[str, Any]]) -> int:
        live = self._sync(documents)
        if live:
            self._backfill(live, sparse_revision())
        return len(live)

    def clear_collection(self, collection: str) -> None:
        if not self._db.is_file():
            return
        with self._connect() as db, db:
            db.execute(
                "DELETE FROM bm25_chunks WHERE rowid IN (SELECT rowid FROM chunks WHERE collection=?)",
                (collection,),
            )
            db.execute("DELETE FROM chunks WHERE collection=?", (collection,))

    def _start_backfill(self, live: dict[int, dict[str, Any]], revision: str) -> None:
        def populate() -> None:
            try:
                self._backfill(live, revision)
            except Exception as exc:
                logger.warning("RAG sparse index preparation failed: %s", exc)

        with self._worker_lock:
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=populate, name="rag-sparse-index", daemon=True)
                self._worker.start()

    def search(self, documents: dict[tuple[str, str], dict[str, Any]], queries: list[str], limit: int) -> list[list[dict[str, Any]]]:
        live = self._sync(documents)
        if not live:
            return []
        rankings = []
        with self._connect() as db:
            for query in queries:
                terms = list(dict.fromkeys(_terms(query)))[:64]
                if not terms:
                    continue
                # Terms contain only Unicode word characters. Quoting also makes FTS operators literal.
                expression = " OR ".join(f'"{term}"' for term in terms)
                rows = db.execute(
                    "SELECT rowid FROM bm25_chunks WHERE bm25_chunks MATCH ? ORDER BY rank, rowid LIMIT ?",
                    (expression, limit),
                )
                rankings.append([live[rowid] for (rowid,) in rows if rowid in live])

            try:
                revision = sparse_revision()
                ready = db.execute("SELECT COUNT(*) FROM chunks WHERE sparse_revision=?", (revision,)).fetchone()[0]
                if ready:
                    weights = embed_sparse(queries)
                    db.execute("CREATE TEMP TABLE query_weights (token INTEGER PRIMARY KEY, weight REAL)")
                    for entries in weights:
                        db.execute("DELETE FROM query_weights")
                        db.executemany("INSERT INTO query_weights VALUES (?, ?)", entries.items())
                        rows = db.execute(
                            """SELECT s.chunk FROM query_weights q JOIN sparse_terms s ON s.token=q.token
                            JOIN chunks c ON c.rowid=s.chunk WHERE c.sparse_revision=?
                            GROUP BY s.chunk ORDER BY SUM(q.weight * s.weight) DESC, s.chunk LIMIT ?""",
                            (revision, limit),
                        )
                        rankings.append([live[rowid] for (rowid,) in rows if rowid in live])
                if ready < len(live):
                    self._start_backfill(live, revision)
            except Exception as exc:
                logger.warning("RAG sparse search unavailable; retaining BM25 candidates: %s", exc)
        return rankings
