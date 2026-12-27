"""CLI tool for importing data into the RAG knowledge base.

Usage:
    python ingest.py --seed                                # auto-seed from project.yaml
    python ingest.py --seed --top-k 15                     # more results per query
    python ingest.py --text "some knowledge to store"
    python ingest.py --file notes.txt
    python ingest.py --dir ./papers/
    python ingest.py --search "multi-agent LLM research"   # search & ingest
    python ingest.py --search "topic" --top-k 20           # more results
    python ingest.py --query "search terms" --top-k 5      # query knowledge base
    python ingest.py --stats
    python ingest.py --clear              # clear user collection
    python ingest.py --clear --collection pipeline  # clear pipeline collection
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.memory import ChromaMemory, get_memory
from src.cot import astream_to_ai_message
from src.document_chunks import EmbedDocuments, chunk_web_items, split_document
from src.document_fingerprints import (
    FingerprintIndex,
    document_fingerprint,
    unique_web_items,
    web_document_metadata,
)
from src.document_pdf import extract_pdf_document
from src.document_text import clean_document_text, format_table
from src.constants import (
    FOUNDATION_QUERY_MAX_COUNT,
    SEARCH_ADAPTER_TIMEOUT_SECONDS,
    SEED_SEARCH_MAX_CONCURRENT,
)
from src.utils import is_provider_fallback_error, stable_hash

SUPPORTED_EXTENSIONS = {".txt", ".md", ".csv", ".json", ".yaml", ".yml", ".pdf"}
FOUNDATION_QUERY_STAGE = "foundation_query_generation"


def _is_ingest_auth_fallback_error(exc: Exception) -> bool:
    """Treat invalid seed-query credentials as local fallback candidates."""
    status_code = getattr(exc, "status_code", None)
    if status_code == 401:
        return True
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(
        marker in text
        for marker in (
            "authenticationerror",
            "invalid api key",
            "invalid_api_key",
            "invalid_key",
            "401",
        )
    )


def _is_foundation_query_fallback_error(exc: Exception) -> bool:
    return _is_ingest_auth_fallback_error(exc) or is_provider_fallback_error(exc)


def _chunk_text(
    text: str, source: str = "", *, embed: EmbedDocuments | None = None, preserve_layout: bool = False,
) -> list[dict]:
    document_id = f"user-{stable_hash(text)}"
    return [
        _make_chunk(chunk, source, document_id, index)
        for index, chunk in enumerate(split_document(text, embed, preserve_layout=preserve_layout))
    ]


def _make_chunk(text: str, source: str, document_id: str, idx: int) -> dict:
    return {
        "id": f"{document_id}_chunk_{idx}",
        "text": text,
        "metadata": {
            "source": source or "manual",
            "document_id": document_id,
            "chunk_index": idx,
            "ingested_at": datetime.now(timezone.utc).isoformat(),
            "kind": "user_import",
        },
    }


def ingest_text(memory: ChromaMemory, text: str) -> int:
    """Ingest a single text string."""
    return _ingest_local_document(memory, clean_document_text(text), "cli-text")


def _stored_fingerprints(memory: ChromaMemory, group: str) -> list[str]:
    lookup = getattr(memory, "document_fingerprints", None)
    return lookup(group) if callable(lookup) else []


def _ingest_local_document(
    memory: ChromaMemory, text: str, source: str,
    fingerprints: FingerprintIndex | None = None, *, preserve_layout: bool = False,
) -> int:
    if not text.strip():
        return 0
    if fingerprints is None:
        fingerprints = FingerprintIndex(_stored_fingerprints(memory, "local"))
    fingerprint = document_fingerprint(text, preserve_layout=preserve_layout)
    if fingerprints.contains(fingerprint):
        print(f"  Skipped (duplicate document): {source}")
        return 0
    chunks = _chunk_text(
        text, source=source, embed=getattr(memory, "embed_document_units", None),
        preserve_layout=preserve_layout,
    )
    if not chunks:
        return 0
    chunks[0]["metadata"].update(document_group="local", document_fingerprint=fingerprint)
    memory.upsert(chunks)
    fingerprints.add(fingerprint)
    return len(chunks)


def ingest_file(
    memory: ChromaMemory, path: Path, *, fingerprints: FingerprintIndex | None = None,
) -> int:
    """Ingest a single file."""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        print(f"  Skipped (unsupported type): {path}")
        return 0
    try:
        if suffix == ".pdf":
            text = extract_pdf_document(path)
        elif suffix == ".csv":
            with path.open(encoding="utf-8-sig", errors="ignore", newline="") as handle:
                text = clean_document_text(format_table(csv.reader(handle)))
        else:
            text = path.read_text(encoding="utf-8-sig", errors="ignore")
            if suffix in {".txt", ".md"}:
                text = clean_document_text(text)
    except Exception as exc:
        print(f"  Skipped (read failed: {type(exc).__name__}): {path}")
        return 0
    if not text.strip():
        print(f"  Skipped (empty): {path}")
        return 0
    return _ingest_local_document(
        memory, text, path.name, fingerprints, preserve_layout=suffix in {".json", ".yaml", ".yml"},
    )


def ingest_dir(memory: ChromaMemory, dir_path: Path) -> int:
    """Ingest all supported files in a directory."""
    total = 0
    files = sorted(
        f for f in dir_path.rglob("*")
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not files:
        print(f"No supported files found in {dir_path}")
        return 0
    fingerprints = FingerprintIndex(_stored_fingerprints(memory, "local"))
    for f in files:
        count = ingest_file(memory, f, fingerprints=fingerprints)
        if count > 0:
            print(f"  {f.name}: {count} chunks")
        total += count
    return total


async def _search_raw(
    query: str,
    top_k: int,
    *,
    adapter_timeout_seconds: float = SEARCH_ADAPTER_TIMEOUT_SECONDS,
) -> list[dict[str, Any]]:
    """Search via adapters and return raw deduplicated results (no verify/ingest)."""
    from dotenv import load_dotenv
    env_path = Path(__file__).resolve().parent / ".env"
    load_dotenv(env_path)

    from src.search.adapters import build_search_adapters
    from src.search.rerank import _safe_adapter_search
    try:
        adapters = build_search_adapters()
    except RuntimeError as e:
        print(f"  Error: {e}")
        return []

    results: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    import httpx
    async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=30.0)) as client:
        for adapter in adapters:
            run = await _safe_adapter_search(
                adapter,
                query,
                top_k,
                client,
                timeout_seconds=adapter_timeout_seconds,
            )
            if run["error"]:
                print(f"  [{adapter.name}] Error: {run['error']}")
            for r in run["results"]:
                url = r.get("url", "")
                if url and url not in seen_urls:
                    seen_urls.add(url)
                    results.append(r)
    return results


async def _verify_and_build_items(
    results: list[dict[str, Any]],
    query: str,
) -> list[dict[str, Any]]:
    """Verify URLs, extract content, and build memory items (no summarize/upsert)."""
    from src.agents.url_verify import _check_url
    verified: list[dict[str, Any]] = []
    import httpx
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(60.0, connect=30.0),
        headers={"User-Agent": "ResearchPlanner/2.0 (+verify)"},
    ) as vc:
        for r in results:
            item = {
                "url": r.get("url", ""),
                "title": r.get("title", ""),
                "snippet": r.get("snippet", ""),
            }
            result = await _check_url(item, vc)
            verified.append(result)
            status = "[OK]" if result.get("url_verified") else "[FAIL]"
            tier = result.get("source_tier", "other")
            extracted_len = len(result.get("extracted_text", ""))
            print(f"    {status} [{tier}] {item['title'][:55]}", end="")
            if extracted_len:
                print(f"  ({extracted_len} chars extracted)")
            else:
                print()

    now = datetime.now(timezone.utc).isoformat()
    reachable = 0
    items: list[dict[str, Any]] = []
    for r in verified:
        title = r.get("title", "")
        url = r.get("url", "")
        extracted = r.get("extracted_text", "")
        snippet = r.get("snippet", "")
        body = extracted or clean_document_text(snippet)
        if r.get("url_verified"):
            reachable += 1
        if not body:
            continue
        items.append({
            "id": f"search-{stable_hash(url or body)}",
            "text": body,
            "metadata": {
                "source": f"search:{query[:50]}",
                "url": url,
                "title": title,
                "source_tier": r.get("source_tier", "other"),
                "url_verified": r.get("url_verified", False),
                "content_type": r.get("content_type", ""),
                "ingested_at": now,
                "kind": "search_import",
                **web_document_metadata(r, extracted),
            },
        })
    print(f"  Verified: {reachable}/{len(verified)} reachable")
    return unique_web_items(items)


async def search_and_ingest(
    memory: ChromaMemory,
    query: str,
    top_k: int,
    *,
    adapter_timeout_seconds: float = SEARCH_ADAPTER_TIMEOUT_SECONDS,
) -> int:
    """Search via adapters, then ingest results into knowledge base."""
    from dotenv import load_dotenv
    env_path = Path(__file__).resolve().parent / ".env"
    load_dotenv(env_path)

    from src.search.adapters import build_search_adapters
    try:
        adapters = build_search_adapters()
    except RuntimeError as e:
        print(f"  Error: {e}")
        print("  Check .env file for GROK_API_KEY, BING_API_KEY, or SEARCH_ENDPOINT.")
        return 0

    print(f"  Adapters: {', '.join(a.name for a in adapters)}")
    raw = await _search_raw(
        query,
        top_k,
        adapter_timeout_seconds=adapter_timeout_seconds,
    )
    if not raw:
        print("No search results found.")
        return 0

    print(f"\n  Verifying {len(raw)} URLs...")
    items = await _verify_and_build_items(raw, query)
    items = unique_web_items(items, _stored_fingerprints(memory, "web"))

    print(f"  Splitting {len(items)} documents for RAG...")
    chunks = await asyncio.to_thread(chunk_web_items, items, getattr(memory, "embed_document_units", None))
    memory.upsert(chunks)
    return len(chunks)


def _build_seed_queries() -> list[str]:
    """Extract seed search queries from project.yaml configuration."""
    from src.project import load_project_config, project_config_path

    cfg = load_project_config()
    topic = (cfg.get("topic") or "").strip()
    if not topic:
        config_path = project_config_path()
        print(f"Error: {config_path} has no topic configured.")
        print("Run `python workspace.py configure` for the active project, or `python configure.py` for root config.")
        sys.exit(1)

    queries: list[str] = []

    # 1. Topic itself (always first)
    queries.append(topic[:200])

    # 2. Query guidance keywords as a search
    guidance = cfg.get("query_guidance", "")
    if guidance:
        queries.append(guidance[:200])

    # 3. Enrichment queries from search config
    enrichment = cfg.get("search", {}).get("enrichment_queries", [])
    for tmpl in enrichment:
        q = tmpl.replace("{topic}", topic[:100]) if "{topic}" in tmpl else tmpl
        queries.append(q)

    # 4. All roles' query_perspective + topic → targeted seed (generic, not hardcoded)
    roles = cfg.get("roles", {})
    for role_key, role_cfg in roles.items():
        if not isinstance(role_cfg, dict):
            continue
        perspective = role_cfg.get("query_perspective", "")
        if perspective:
            queries.append(f"{perspective} {topic[:80]}")
        focus = role_cfg.get("brief_focus", "")
        if focus and len(focus) > 15:
            queries.append(focus[:200])

    # 6. Direction-specific terms
    directions = cfg.get("directions", {})
    default_dir = cfg.get("default_direction", "")
    dir_cfg = directions.get(default_dir, {})
    objective = dir_cfg.get("objective", "")
    if objective:
        queries.append(f"{objective[:150]}")

    # Deduplicate while preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for q in queries:
        q = q.strip()
        if q and q not in seen:
            seen.add(q)
            unique.append(q)
    return unique


async def _generate_foundation_queries(topic: str, constraints: str) -> list[str]:
    """Generate foundational knowledge queries using ranked provider fallbacks."""
    import traceback
    from collections.abc import Iterable

    from langchain_core.messages import HumanMessage
    from src.agents.providers import get_registry
    from src.config import get_research_direction_config, build_direction_context
    from src.project import get_prompt
    from src.security import sanitize_error

    direction_cfg = get_research_direction_config()
    direction = build_direction_context(direction_cfg)

    prompt_text = get_prompt("foundation_query_generation").format(
        topic=topic,
        constraints=constraints,
        direction=direction,
    )

    registry = get_registry()
    primary_provider = registry.get_stage_provider_name(FOUNDATION_QUERY_STAGE)
    providers: list[tuple[str, Any]] = [(primary_provider, registry.get(primary_provider))]
    fallbacks = registry.get_fallback_chain(
        FOUNDATION_QUERY_STAGE,
        exclude=primary_provider,
    )
    if isinstance(fallbacks, Iterable):
        providers.extend(fallbacks)

    def _parse_query_lines(content: str) -> list[str]:
        lines: list[str] = []
        seen: set[str] = set()
        for raw_line in content.splitlines():
            line = raw_line.strip().lstrip("0123456789.-) ")
            if len(line) < 8 or line in seen:
                continue
            seen.add(line)
            lines.append(line)
        if not lines:
            print(
                "  [WARN] LLM returned content but no valid lines extracted. "
                f"Raw length: {len(content)}"
            )
        if len(lines) > FOUNDATION_QUERY_MAX_COUNT:
            print(
                "  [WARN] Foundation query count capped at "
                f"{FOUNDATION_QUERY_MAX_COUNT} (generated {len(lines)})."
            )
        return lines[:FOUNDATION_QUERY_MAX_COUNT]

    last_error: Exception | None = None
    for provider_index, (provider_name, llm) in enumerate(providers):
        max_attempts = 2 if provider_index == 0 else 1
        for attempt in range(1, max_attempts + 1):
            try:
                resp = await astream_to_ai_message(
                    llm,
                    [HumanMessage(content=prompt_text)],
                )
                content = resp.content if isinstance(resp.content, str) else str(resp.content)
                return _parse_query_lines(content)
            except Exception as e:
                last_error = e
                if not _is_foundation_query_fallback_error(e):
                    print(
                        "  [ERROR] Foundation query generation failed: "
                        f"{type(e).__name__}: {sanitize_error(e)}"
                    )
                    traceback.print_exc()
                    return []
                print(
                    "  [WARN] Foundation query provider "
                    f"{provider_name} failed: {sanitize_error(e)}"
                )
                if (
                    not _is_ingest_auth_fallback_error(e)
                    and provider_index == 0
                    and attempt < max_attempts
                ):
                    await asyncio.sleep(2 ** (attempt - 1))
                    continue
                break

    if last_error is not None:
        print(
            "  [ERROR] Foundation query generation failed: "
            f"{type(last_error).__name__}: {sanitize_error(last_error)}"
        )
    else:
        print("  [ERROR] Foundation query generation failed: no provider available")
    return []


async def _run_seed_searches(
    queries: list[str],
    top_k: int,
    *,
    max_concurrent: int = SEED_SEARCH_MAX_CONCURRENT,
    adapter_timeout_seconds: float = SEARCH_ADAPTER_TIMEOUT_SECONDS,
) -> list[list[dict[str, Any]] | BaseException]:
    """Search seed queries with a bounded number of in-flight queries."""
    semaphore = asyncio.Semaphore(max(1, int(max_concurrent)))

    async def _limited_search(query: str) -> list[dict[str, Any]]:
        async with semaphore:
            return await _search_raw(
                query,
                top_k,
                adapter_timeout_seconds=max(0.01, float(adapter_timeout_seconds)),
            )

    return await asyncio.gather(
        *(_limited_search(query) for query in queries),
        return_exceptions=True,
    )


async def seed_knowledge_base(
    top_k: int,
    *,
    search_max_concurrent: int = SEED_SEARCH_MAX_CONCURRENT,
    adapter_timeout_seconds: float = SEARCH_ADAPTER_TIMEOUT_SECONDS,
) -> int:
    """Auto-seed knowledge base from project.yaml configuration.

    Uses GPT to generate comprehensive foundation queries, then:
    1. Searches with a bounded number of concurrent queries
    2. Deduplicates results globally by URL
    3. Verifies, summarizes, and ingests in one batch
    """
    from src.project import load_project_config, project_config_path
    cfg = load_project_config()
    topic = (cfg.get("topic") or "").strip()
    if not topic:
        config_path = project_config_path()
        print(f"Error: {config_path} has no topic configured.")
        print("Run `python workspace.py configure` for the active project, or `python configure.py` for root config.")
        sys.exit(1)
    constraints = cfg.get("constraints", "")

    print("Generating foundation knowledge queries...")
    queries = await _generate_foundation_queries(topic, constraints)
    if not queries:
        print("  [WARN] No foundation queries generated, falling back to config queries.")
        queries = _build_seed_queries()
    queries = list(dict.fromkeys(queries))[:FOUNDATION_QUERY_MAX_COUNT]

    print(f"\nFoundation queries ({len(queries)}):")
    for i, q in enumerate(queries, 1):
        print(f"  {i}. {q[:90]}{'...' if len(q) > 90 else ''}")
    print()

    # Phase 1: Search with bounded concurrency and per-adapter deadlines.
    search_max_concurrent = max(1, int(search_max_concurrent))
    adapter_timeout_seconds = max(0.01, float(adapter_timeout_seconds))
    print(
        f"Searching {len(queries)} queries "
        f"(max concurrency: {search_max_concurrent}, "
        f"adapter timeout: {adapter_timeout_seconds:g}s)..."
    )
    raw_batches = await _run_seed_searches(
        queries,
        top_k,
        max_concurrent=search_max_concurrent,
        adapter_timeout_seconds=adapter_timeout_seconds,
    )

    # Phase 2: Global URL dedup across all query results
    seen_urls: set[str] = set()
    all_raw: list[dict[str, Any]] = []
    for i, batch in enumerate(raw_batches):
        if isinstance(batch, Exception):
            print(f"  [WARN] Query {i+1} failed: {batch}")
            continue
        for r in batch:
            url = r.get("url", "")
            if url and url not in seen_urls:
                seen_urls.add(url)
                all_raw.append(r)

    print(f"Total unique results: {len(all_raw)} (from {len(queries)} queries)\n")

    if not all_raw:
        print("No results found.")
        return 0

    # Phase 3: Verify + build items
    print(f"Verifying {len(all_raw)} URLs...")
    # Use topic as the query label for metadata since results span all queries
    items = await _verify_and_build_items(all_raw, topic[:50])
    memory = get_memory("user")
    items = unique_web_items(items, _stored_fingerprints(memory, "web"))

    print(f"\nSplitting {len(items)} documents for RAG...")
    chunks = await asyncio.to_thread(chunk_web_items, items, getattr(memory, "embed_document_units", None))
    memory.upsert(chunks)
    return len(chunks)


def query_memory(query: str, top_k: int, collection: str) -> None:
    """Query the knowledge base and display results."""
    memory = get_memory(collection)
    hits = memory.query(query, top_k)
    if not hits:
        print("No results found.")
        return
    for i, hit in enumerate(hits, 1):
        meta = hit.get("metadata", {})
        source = meta.get("source", "?")
        score = hit.get("score", 0)
        text_preview = hit["text"][:200].replace("\n", " ")
        print(f"\n[{i}] score={score:.4f}  source={source}")
        print(f"    {text_preview}...")


def show_stats() -> None:
    """Show knowledge base statistics."""
    for name in ("pipeline", "user"):
        memory = get_memory(name)
        count = memory.count()
        print(f"  {name}: {count} items")


def clear_collection(collection: str) -> None:
    """Clear all items in a collection."""
    import chromadb
    from src.memory import _resolve_data_dir
    from src.rag_hybrid import HybridIndex
    data_dir = _resolve_data_dir()
    if not data_dir.exists():
        print("No data directory found.")
        return
    client = chromadb.PersistentClient(path=str(data_dir))
    try:
        client.delete_collection(collection)
    except ValueError:
        print(f"Collection '{collection}' does not exist.")
    else:
        HybridIndex(data_dir).clear_collection(collection)
        print(f"Cleared collection: {collection}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Import data into RAG knowledge base")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--seed", action="store_true",
                       help="Auto-seed knowledge base from project.yaml config")
    group.add_argument("--text", type=str, help="Import a text string")
    group.add_argument("--file", type=str, help="Import a text file")
    group.add_argument("--dir", type=str, help="Import all files in a directory")
    group.add_argument("--search", type=str, help="Search web & ingest results")
    group.add_argument("--query", type=str, help="Query the knowledge base")
    group.add_argument("--stats", action="store_true", help="Show knowledge base stats")
    group.add_argument("--index-hybrid", action="store_true", help="Prepare BM25 and sparse indexes for both Chroma collections")
    group.add_argument("--clear", action="store_true", help="Clear a collection")

    parser.add_argument("--top-k", type=int, default=10, help="Number of results (default: 10)")
    parser.add_argument(
        "--search-max-concurrency",
        type=int,
        default=SEED_SEARCH_MAX_CONCURRENT,
        help=(
            "Maximum concurrent seed-search queries "
            f"(default: {SEED_SEARCH_MAX_CONCURRENT})"
        ),
    )
    parser.add_argument(
        "--search-timeout",
        type=float,
        default=SEARCH_ADAPTER_TIMEOUT_SECONDS,
        help=(
            "Hard timeout in seconds for each search-adapter call "
            f"(default: {SEARCH_ADAPTER_TIMEOUT_SECONDS:g})"
        ),
    )
    parser.add_argument("--collection", type=str, default="user",
                        help="Target collection (default: user)")
    args = parser.parse_args()

    if args.index_hybrid:
        from src.adapters.file.memory import DualFileMemory

        count = DualFileMemory().prepare_hybrid_index()
        print(f"Prepared hybrid search for {count} chunks.")
        return

    if args.stats:
        print("Knowledge base statistics:")
        show_stats()
        return

    if args.clear:
        clear_collection(args.collection)
        return

    if args.query:
        query_memory(args.query, args.top_k, args.collection)
        return

    # Import operations
    start = time.time()

    if args.seed:
        print("=== Knowledge Base Seed (from project.yaml) ===\n")
        total = asyncio.run(
            seed_knowledge_base(
                args.top_k,
                search_max_concurrent=args.search_max_concurrency,
                adapter_timeout_seconds=args.search_timeout,
            )
        )
        print(f"\nSeed complete: {total} total items ingested.")
        elapsed = time.time() - start
        print(f"Done in {elapsed:.1f}s.")
        return

    memory = get_memory(args.collection)

    if args.search:
        print(f"Searching: {args.search}")
        count = asyncio.run(
            search_and_ingest(
                memory,
                args.search,
                args.top_k,
                adapter_timeout_seconds=args.search_timeout,
            )
        )
        print(f"Ingested {count} chunks into knowledge base.")

    elif args.text:
        count = ingest_text(memory, args.text)
        print(f"Imported {count} chunks from text input.")

    elif args.file:
        path = Path(args.file)
        if not path.exists():
            print(f"File not found: {path}")
            sys.exit(1)
        count = ingest_file(memory, path)
        print(f"Imported {count} chunks from {path.name}.")

    elif args.dir:
        dir_path = Path(args.dir)
        if not dir_path.is_dir():
            print(f"Directory not found: {dir_path}")
            sys.exit(1)
        count = ingest_dir(memory, dir_path)
        print(f"Imported {count} total chunks.")

    elapsed = time.time() - start
    print(f"Done in {elapsed:.1f}s.")


if __name__ == "__main__":
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    main()
