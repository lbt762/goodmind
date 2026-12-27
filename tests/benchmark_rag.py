"""Score local RAG ranking against graded relevance judgments.

Run with project dependencies and the BGE-M3 model and ColBERT head cached.
Pass --compare-minilm if the previous MiniLM model is also cached.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import shutil
import sqlite3
import sys
import tempfile
from contextlib import closing, nullcontext
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
QRELS = Path(__file__).with_name("fixtures") / "routeaudit_rag_qrels.json"
PUBLIC_FIXTURE = ROOT / "examples" / "rag-benchmark.json"
MINILM_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
sys.path.insert(0, str(ROOT))


def snapshot_chroma(source: Path, snapshot: Path) -> Path:
    database = source / "chroma.sqlite3"
    if not database.is_file():
        raise FileNotFoundError(database)
    for source_db in (database, source / "rag_hybrid.sqlite3"):
        if source_db.is_file():
            with closing(sqlite3.connect(source_db.as_uri() + "?mode=ro", uri=True)) as original:
                with closing(sqlite3.connect(snapshot / source_db.name)) as copy:
                    original.backup(copy)
    for segment in source.iterdir():
        if segment.is_dir():
            shutil.copytree(segment, snapshot / segment.name)
    return snapshot / database.name


def score_ranking(ranking: list[str], grades: dict[str, int], k: int) -> dict[str, float]:
    ranked_grades = [grades.get(chunk_id, 0) for chunk_id in ranking[:k]]
    relevant_ranks = [rank for rank, grade in enumerate(ranked_grades, 1) if grade > 0]
    ideal_grades = sorted(grades.values(), reverse=True)[:k]
    dcg = sum((2**grade - 1) / math.log2(rank + 1) for rank, grade in enumerate(ranked_grades, 1))
    ideal_dcg = sum((2**grade - 1) / math.log2(rank + 1) for rank, grade in enumerate(ideal_grades, 1))
    return {
        f"Recall@{k}": len(relevant_ranks) / len(grades),
        f"MRR@{k}": 1 / relevant_ranks[0] if relevant_ranks else 0.0,
        f"nDCG@{k}": dcg / ideal_dcg,
        f"Hit@{k}": float(bool(relevant_ranks)),
        f"DirectHit@{k}": float(2 in ranked_grades),
    }


def summarize(rows: list[dict]) -> dict:
    methods = rows[0]["results"]
    return {
        "queries": len(rows),
        "metrics": {
            method: {
                metric: mean(row["results"][method]["metrics"][metric] for row in rows)
                for metric in methods[method]["metrics"]
            }
            for method in methods
        },
    }


async def evaluate(snapshot: Path, questions: list[dict], compare_minilm: bool) -> tuple[dict, dict, list[dict], dict]:
    from huggingface_hub import snapshot_download

    from src import rag_embeddings, rag_enhance
    from src.adapters import base
    from src.adapters.file import memory

    with patch.object(memory, "_resolve_data_dir", return_value=snapshot):
        store = memory.DualFileMemory()
    counts = {"user": store.user().count(), "pipeline": store.pipeline().count()}
    expected_ids = {chunk_id for q in questions for chunk_id in q["direct"] + q["support"]}
    found_ids = {
        hit["id"]
        for adapter in (store.user(), store.pipeline())
        for hit in adapter.get_by_ids(sorted(expected_ids))
    }
    if expected_ids != found_ids:
        raise ValueError(f"Judged chunks missing from snapshot: {sorted(expected_ids - found_ids)}")

    # Batch the same query encoder used by FileMemory, then reuse its vectors in both runs.
    texts = [entry["query"] for entry in questions]
    encoder_id = rag_embeddings.EMBEDDING_MODEL
    encoder_path = Path(snapshot_download(encoder_id, local_files_only=True))
    revisions = {encoder_id: encoder_path.name}
    print(f"Encoding {len(texts)} queries with {encoder_id}", file=sys.stderr, flush=True)
    with patch.object(rag_embeddings, "EMBEDDING_MODEL", str(encoder_path)):
        vectors = dict(zip(texts, memory._shared_embedding_fn(texts), strict=True))
        colbert = base._get_reranker()
        indexed = store.prepare_hybrid_index()
        if indexed != sum(counts.values()):
            raise RuntimeError(f"Hybrid index covers {indexed} of {sum(counts.values())} chunks")
        lexical = store._lexical_candidates([texts[0]], 5)
        if len(lexical) != 2 or not all(lexical):
            raise RuntimeError("Expected both BM25 and BGE-M3 sparse results")
    if colbert is None:
        raise RuntimeError("The production ColBERT reranker failed to load")

    scorers = {"colbert": colbert.score, "hybrid_colbert": colbert.score}
    if compare_minilm:
        from sentence_transformers import CrossEncoder

        minilm_path = Path(snapshot_download(MINILM_MODEL, local_files_only=True))
        revisions[MINILM_MODEL] = minilm_path.name
        minilm = CrossEncoder(str(minilm_path))

        def minilm_score(query, passages):
            pairs = [(query, text[:512]) for text in passages]
            return minilm.predict(pairs, show_progress_bar=False).tolist()

        scorers["minilm"] = minilm_score

    def checked_score(scorer, query, passages):
        start = perf_counter()
        scores = scorer(query, passages)
        elapsed_ms = (perf_counter() - start) * 1000
        if len(scores) != len(passages) or not all(math.isfinite(score) for score in scores):
            raise ValueError("Reranker returned invalid scores")
        return scores, elapsed_ms

    print("Ranking both Chroma collections", file=sys.stderr, flush=True)
    candidate_passages = {name: [] for name in scorers}
    first_pass_ms = {name: [] for name in scorers}
    rows = []
    with (
        patch.object(memory, "_shared_embedding_fn", side_effect=lambda batch: [vectors[text] for text in batch]),
        patch.object(rag_enhance, "generate_hyde_document", side_effect=lambda query: query),
        patch.object(rag_enhance, "expand_query", return_value=[]),
        patch.object(rag_enhance, "compress_rag_hits", side_effect=RuntimeError("local ranking evaluation")),
    ):
        for entry in questions:
            grades = dict.fromkeys(entry["support"], 1) | dict.fromkeys(entry["direct"], 2)
            row = {**entry, "results": {}}
            for method in ("vector", "hybrid", *scorers):
                metrics = {}
                rankings = {}
                # The production path fetches candidates based on the requested cutoff.
                for cutoff in (5, 10):
                    query = entry["query"]
                    if method == "vector":
                        hits = await store.query(query, cutoff)
                    elif method == "hybrid":
                        hits = await store.query_candidates([query], cutoff)
                    else:
                        measured = []

                        def score(query, passages):
                            scores, elapsed_ms = checked_score(scorers[method], query, passages)
                            measured.append((passages, elapsed_ms))
                            return scores

                        use_dense = patch.object(
                            store, "query_candidates", base.BaseMemory.query_candidates.__get__(store),
                        ) if method != "hybrid_colbert" else nullcontext()
                        with use_dense, patch.object(base, "_get_reranker", return_value=SimpleNamespace(score=score)):
                            hits = await store.query_enhanced(query, cutoff)
                        if len(measured) != 1:
                            raise RuntimeError(f"{method} did not score {entry['id']} at {cutoff}")
                        if cutoff == 5:
                            passages, elapsed_ms = measured[0]
                            first_pass_ms[method].append(elapsed_ms)
                            candidate_passages[method].append((query, passages))
                    ranking = [hit["id"] for hit in hits]
                    if len(set(ranking)) != cutoff or len(ranking) != cutoff:
                        raise RuntimeError(f"Expected {cutoff} unique hits for {entry['id']} using {method}")
                    rankings[str(cutoff)] = [
                        {"id": chunk_id, "grade": grades.get(chunk_id, 0)} for chunk_id in ranking
                    ]
                    metrics.update(score_ranking(ranking, grades, cutoff))
                    if cutoff == 5:
                        for k in (1, 3):
                            metrics[f"Recall@{k}"] = score_ranking(ranking, grades, k)[f"Recall@{k}"]
                row["results"][method] = {"metrics": metrics, "rankings": rankings}
            rows.append(row)

    def timings(samples: list[float]) -> dict:
        p95_index = math.ceil(0.95 * len(samples)) - 1
        return {"p50_ms": median(samples), "p95_ms": sorted(samples)[p95_index]}

    latency = {"first_pass": {}, "repeat_pass": {}}
    for name, scorer in scorers.items():
        repeated = [checked_score(scorer, query, passages)[1] for query, passages in candidate_passages[name]]
        latency["first_pass"][name] = timings(first_pass_ms[name])
        latency["repeat_pass"][name] = timings(repeated)
    return counts, revisions, rows, latency


async def seed_public_corpus(snapshot: Path, documents: list[dict]) -> None:
    from src.adapters.file import memory

    with patch.object(memory, "_resolve_data_dir", return_value=snapshot):
        store = memory.DualFileMemory()
    for name, collection in (("user", store.user()), ("pipeline", store.pipeline())):
        items = [
            {"id": item["id"], "text": item["text"], "metadata": {"scope": "public-example"}}
            for item in documents
            if item["collection"] == name
        ]
        await collection.upsert(items)
        if collection.count() != len(items):
            raise RuntimeError(f"Could not build the {name} index. Check the BGE-M3 model cache.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compare-minilm", action="store_true")
    parser.add_argument("--public-example", action="store_true", help="Build an index from the bundled synthetic corpus")
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", ANONYMIZED_TELEMETRY="false")

    import chromadb

    fixture = PUBLIC_FIXTURE if args.public_example else QRELS
    if not fixture.is_file():
        parser.error("Local RouteAudit judgments are unavailable. Use --public-example.")
    qrels_bytes = fixture.read_bytes()
    qrels = json.loads(qrels_bytes)
    questions = qrels["queries"]
    if any(not q["direct"] or set(q["direct"]) & set(q["support"]) for q in questions):
        raise ValueError("Each query needs a direct judgment and disjoint relevance grades")
    source = ROOT / "projects" / qrels["project"] / "data" / "chromadb"
    with tempfile.TemporaryDirectory(prefix="rag-eval-", ignore_cleanup_errors=True) as directory:
        snapshot = Path(directory)
        if args.public_example:
            asyncio.run(seed_public_corpus(snapshot, qrels["documents"]))
            database = snapshot / "chroma.sqlite3"
        else:
            database = snapshot_chroma(source, snapshot)
        with closing(sqlite3.connect(database)) as connection:
            connection.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchall()
        database_hash = hashlib.sha256(database.read_bytes()).hexdigest()
        counts, revisions, rows, latency = asyncio.run(evaluate(snapshot, questions, args.compare_minilm))

    overall = summarize(rows)
    report = {
        "project": qrels["project"],
        "chroma_version": chromadb.__version__,
        "collections": counts,
        "model_revisions": revisions,
        "sqlite_sha256": database_hash,
        "qrels_sha256": hashlib.sha256(qrels_bytes).hexdigest(),
        "scope": "Both Chroma collections with BGE-M3 dense, BM25, BGE-M3 sparse, RRF and ColBERT. HyDE, LLM query expansion, and compression are disabled.",
        "top5_reranking_latency_ms": latency,
        "overall": overall,
        "by_set": {key: summarize([row for row in rows if row["set"] == key]) for key in sorted({row["set"] for row in rows})},
        "by_language": {key: summarize([row for row in rows if row["language"] == key]) for key in sorted({row["language"] for row in rows})},
        "queries": rows,
    }
    output = args.output or ROOT / "data" / "evaluations" / f"{qrels['project']}-rag-hybrid.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(overall, indent=2))
    print(json.dumps(latency, indent=2))
    print(output.resolve())


if __name__ == "__main__":
    main()
