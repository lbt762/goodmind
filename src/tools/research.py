"""Task-scoped tools for researching and submitting evidence."""

from __future__ import annotations

import asyncio
import ipaddress
import re
import socket
from collections.abc import Awaitable, Callable
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import httpx
from langchain_core.runnables import RunnableConfig

from src.agents.url_verify import TIMEOUT_SECONDS, _check_url
from src.nodes.search import _evidence_identity, _query_local_primary_evidence, _scope_query
from src.search.adapters import SearchMode
from src.search.rerank import RETRYABLE_HTTP_STATUS, search_with_diagnostics
from src.security import is_safe_url
from src.tools.blackboard import BlackboardKind, relevant_excerpt, search_snapshot, source_text, submit_research_result
from src.tools.research_contracts import (
    TOOL_POLICY, BlackboardArgs, BlackboardResult, FinishArgs, FinishResult,
    InspectArgs, InspectionResult, ResearchDelivery, ResearchTool, SearchArgs, SearchResult, WebSearchArgs,
)
from src.utils import await_with_hard_timeout, evidence_is_admissible, sanitize_search_query, stable_hash
from src.workspace.blackboard import get_run_id, get_workspace_store

_RETRY_DELAY_SECONDS = 0.2


@dataclass
class _PendingRead:
    task: asyncio.Task[dict[str, Any]]
    waiters: int = 0


class ResearchReads:
    """Share read receipts within one research dispatch without sharing candidate ownership."""

    def __init__(self) -> None:
        self._pending: dict[tuple[str, ...], _PendingRead] = {}
        self._completed: dict[tuple[str, ...], dict[str, Any]] = {}

    async def run(
        self, key: tuple[str, ...], operation: Callable[[], Awaitable[dict[str, Any]]], *,
        cache_result: bool,
    ) -> dict[str, Any]:
        async def execute() -> dict[str, Any]:
            result = await operation()
            if cache_result and result.get("status", "ok") == "ok" and not result.get("incomplete"):
                if len(self._completed) >= 64:
                    self._completed.pop(next(iter(self._completed)))
                self._completed[key] = result
            return result

        if cache_result and key in self._completed:
            return self._completed[key]
        pending = self._pending.get(key)
        if pending is None:
            pending = _PendingRead(asyncio.create_task(execute()))
            self._pending[key] = pending
        pending.waiters += 1
        try:
            return await asyncio.shield(pending.task)
        finally:
            pending.waiters -= 1
            if not pending.waiters:
                self._pending.pop(key)
                if not pending.task.done():
                    pending.task.cancel()


def _normalize_ref(ref: str) -> str:
    ref = ref.strip().strip("[]")
    return ref.upper() if re.fullmatch(r"E\d+", ref, re.IGNORECASE) else ref


def inspect_known_source(candidate: dict, ref: str, focus: str) -> dict[str, Any]:
    text = source_text(candidate)
    excerpt = relevant_excerpt(text, focus)
    return {
        "ref": ref,
        "title": candidate.get("title"),
        "url": candidate.get("final_url") or candidate.get("url"),
        "source_tier": candidate.get("source_tier"),
        "url_verified": candidate.get("url_verified"),
        "citable": evidence_is_admissible(candidate),
        "excerpt": excerpt,
        "covers_available_text": bool(text) and excerpt == text,
    }


async def _require_public_request(request: httpx.Request) -> None:
    url = request.url
    if url.userinfo or not is_safe_url(str(url)):
        raise httpx.RequestError("Non-public source", request=request)
    try:
        addresses = await asyncio.get_running_loop().getaddrinfo(
            url.host, url.port or (443 if url.scheme == "https" else 80),
            type=socket.SOCK_STREAM,
        )
    except OSError as error:
        raise httpx.RequestError("Source host could not be resolved", request=request) from error
    if not addresses or any(not ipaddress.ip_address(record[4][0]).is_global for record in addresses):
        raise httpx.RequestError("Non-public source", request=request)


def build_research_tools(
    config: RunnableConfig, *, agent: str, task_id: str, max_parallel_io: int = 3,
    allow_public_network: bool = True, shared_io_slots: asyncio.Semaphore | None = None,
    candidate_records: dict[str, dict[str, Any]] | None = None,
    reserve_external: Callable[[str], Awaitable[bool]] | None = None,
    external_slots: asyncio.Semaphore | None = None,
    shared_reads: ResearchReads | None = None,
) -> list[ResearchTool]:
    """Bind tools to one workspace run and research task. Callers own the action budget."""
    store = get_workspace_store(config)
    run_id = get_run_id(config)
    if store is None or not run_id:
        raise ValueError("Research tools require a workspace store and run ID.")
    if not agent.strip() or not task_id.strip():
        raise ValueError("Research tools require an agent and task ID.")
    if max_parallel_io < 1:
        raise ValueError("max_parallel_io must be positive.")
    candidates = candidate_records if candidate_records is not None else {}
    io_slots = shared_io_slots if shared_io_slots is not None else asyncio.Semaphore(max_parallel_io)
    task_reads = ResearchReads()
    shared = shared_reads or task_reads

    async def run_read(
        key: tuple[str, ...], operation: Callable[[], Awaitable[dict[str, Any]]], *,
        cache_result: bool = True, share: bool = False,
    ) -> dict[str, Any]:
        async def execute() -> dict[str, Any]:
            for attempt in range(2):
                async with io_slots:
                    try:
                        result = await operation()
                    except (TimeoutError, ConnectionError, httpx.TimeoutException, httpx.NetworkError):
                        result = {
                            "status": "failed", "retryable": True,
                            "error": "Research retrieval timed out or lost its connection.",
                        }
                if not result.get("retryable"):
                    break
                if attempt == 0:
                    await asyncio.sleep(_RETRY_DELAY_SECONDS)
            return result

        reader = shared if share else task_reads
        return await reader.run(key, execute, cache_result=cache_result)

    def register_candidates(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        results = []
        for item in items:
            ref = f"candidate-{stable_hash(_evidence_identity(item))}"
            candidate = candidates.setdefault(ref, dict(item))
            results.append({
                "ref": ref,
                "title": candidate.get("title"),
                "url": candidate.get("url"),
                "excerpt": str(candidate.get("snippet") or "")[:500],
                "citable": candidate.get("citable") is True,
            })
        return results

    async def search_blackboard(query: str, kind: BlackboardKind = "any", limit: int = 5) -> dict[str, Any]:
        """Search active evidence, artifacts or open issues in this run's blackboard."""
        async def read_latest() -> dict[str, Any]:
            workspace = await store.get_snapshot(run_id)

            async def search_snapshot_once() -> dict[str, Any]:
                return {"workspace_version": workspace["version"], "results": search_snapshot(workspace, query, kind, limit)}

            return await shared.run(("blackboard-snapshot", str(workspace["version"]), query.strip(), kind, str(limit)),
                                    search_snapshot_once, cache_result=True)

        return await run_read(("blackboard", query.strip(), kind, str(limit)), read_latest, cache_result=False)

    async def search_local(query: str, limit: int = 5) -> dict[str, Any]:
        """Find relevant passages in the user's imported primary documents."""
        query = query.strip()
        if not query:
            return {"status": "rejected", "error": "Provide a search query."}
        async def retrieve() -> dict[str, Any]:
            items = await _query_local_primary_evidence(config, query, top_k=limit, raise_on_error=True)
            for item in items:
                if not sanitize_search_query(item.get("query_origin")):
                    item.pop("query_origin", None)
            return {"items": items}

        result = await run_read(("local", query, str(limit)), retrieve, share=True)
        return {"results": register_candidates(result["items"])} if "items" in result else result

    async def search_web(query: str, limit: int = 5, mode: SearchMode = "auto") -> dict[str, Any]:
        """Search public sources. Choose academic for papers or web for general pages. Inspect candidates before citing."""
        if not allow_public_network:
            return {"status": "rejected", "error": "Public web access is disabled for this research task."}
        workspace = await store.get_snapshot(run_id)
        scope = workspace.get("configuration", {}).get("active", {}).get("scope_policy", {})
        scoped_query, _ = _scope_query(query, scope)
        sanitized_query = sanitize_search_query(scoped_query)
        if not sanitized_query:
            return {"status": "rejected", "error": "Use one specific query within the project scope."}
        async def retrieve() -> dict[str, Any]:
            options = {"reserve_request": reserve_external} if reserve_external is not None else {}
            if external_slots is not None:
                options["adapter_slots"] = external_slots
            items, diagnostics = await search_with_diagnostics(
                sanitized_query, top_k=limit, mode=mode, probe_urls=False, **options,
            )
            adapters = diagnostics["adapters"]
            if not adapters:
                return {
                    "status": "rejected",
                    "error": "No general web search adapter is configured. Use academic mode for papers.",
                }
            if not items and all(adapter["error"] for adapter in adapters):
                return {
                    "status": "failed", "retryable": any(adapter.get("retryable") for adapter in adapters),
                    "budget_exhausted": all(adapter.get("budget_exhausted") for adapter in adapters),
                    "error": "External request budget exhausted." if all(adapter.get("budget_exhausted") for adapter in adapters)
                    else "No search adapter returned a response.",
                }
            return {"items": items, "incomplete": any(adapter["error"] for adapter in adapters)}

        key = ("web", mode, sanitized_query, str(limit))
        result = await run_read(key, retrieve, share=True)
        if result.get("budget_exhausted") and shared is not task_reads:
            # The shared read may have been led by an Agent with an exhausted individual budget.
            # Attempt it with this Agent's own budget before reporting the failure.
            result = await run_read(key, retrieve)
        if "items" in result:
            return {"query": sanitized_query, "results": register_candidates(result["items"])}
        return {key: value for key, value in result.items() if key != "budget_exhausted"}

    async def fetch_candidate(candidate: dict[str, Any]) -> dict[str, Any]:
        async with external_slots if external_slots is not None else nullcontext():
            if reserve_external is not None and not await reserve_external("inspect_source"):
                return {"status": "rejected", "budget_exhausted": True, "error": "External request budget exhausted."}
            async with httpx.AsyncClient(
                timeout=TIMEOUT_SECONDS, max_redirects=5,
                event_hooks={"request": [_require_public_request]},
                headers={"User-Agent": "ResearchPlanner/2.0 (+research)"},
            ) as client:
                checked = await await_with_hard_timeout(
                    _check_url(candidate, client, allow_browser_fallback=False),
                    TIMEOUT_SECONDS, operation="inspect research source", cancel_grace_seconds=0.05,
                )
        if not checked.get("url_verified"):
            retryable = bool(checked.get("retryable")) or checked.get("http_status") in RETRYABLE_HTTP_STATUS
            return {"status": "failed", "retryable": retryable, "error": "Source could not be verified.",
                    "candidate": checked}
        if not checked.get("extracted_text"):
            checked["citable"] = False
        return {"status": "ok", "candidate": checked}

    async def inspect_source(ref: str, focus: str = "") -> dict[str, Any]:
        """Read a passage from a known evidence ID or check a candidate returned by search."""
        ref = _normalize_ref(ref)
        candidate = candidates.get(ref)
        if candidate is None:
            workspace = await store.get_snapshot(run_id)
            candidate = next((item for item in workspace["evidence"]["table"] if item.get("eid") == ref), None)
            if candidate is None:
                return {"status": "rejected", "error": "Unknown evidence or candidate reference."}
        elif not candidate.get("local_source"):
            if not allow_public_network:
                return {"status": "rejected", "error": "Public web access is disabled for this research task."}
            if candidate.get("url_verified") is False:
                return {"status": "failed", "error": "Source could not be verified.", "ref": ref}
            if not candidate.get("url_verified"):
                key = ("inspect", ref, str(candidate.get("title") or ""), str(candidate.get("snippet") or ""))
                check = await run_read(key, lambda: fetch_candidate(candidate), share=True)
                if check.get("budget_exhausted") and shared is not task_reads:
                    check = await run_read(key, lambda: fetch_candidate(candidate))
                if "candidate" in check and not check.get("retryable"):
                    candidate = {**check["candidate"], "query_origin": candidate.get("query_origin")}
                    candidates[ref] = candidate
                if check["status"] != "ok":
                    return {**{k: v for k, v in check.items() if k not in {"candidate", "budget_exhausted"}}, "ref": ref}
        return inspect_known_source(candidate, ref, focus)

    async def finish(
        findings: str,
        evidence_refs: list[str],
        open_questions: list[str] | None = None,
        deliveries: list[ResearchDelivery] | None = None,
    ) -> dict[str, Any]:
        """Submit public findings, evidence references and unresolved questions to the blackboard."""
        findings = findings.strip()
        open_questions = list(dict.fromkeys(question.strip() for question in (open_questions or []) if question.strip()))
        if not findings:
            return {"status": "rejected", "error": "Provide findings or explain the evidence gap."}
        return await submit_research_result(
            store, run_id, agent=agent, task_id=task_id, findings=findings,
            evidence_refs=list(dict.fromkeys(_normalize_ref(ref) for ref in evidence_refs)),
            open_questions=open_questions, candidates=candidates,
            deliveries=[
                {**item.model_dump(), "evidence_ref": _normalize_ref(item.evidence_ref) if item.evidence_ref else None}
                for item in deliveries
            ] if deliveries is not None else None,
        )

    specifications = (
        (search_blackboard, BlackboardArgs, BlackboardResult),
        (search_local, SearchArgs, SearchResult),
        (search_web, WebSearchArgs, SearchResult),
        (inspect_source, InspectArgs, InspectionResult),
        (finish, FinishArgs, FinishResult),
    )
    return [
        ResearchTool.from_function(
            coroutine=function, args_schema=args_schema, result_schema=result_schema,
            description=f"{function.__doc__} {TOOL_POLICY}",
        )
        for function, args_schema, result_schema in specifications
    ]
