import asyncio
import contextlib
import io
import sys
import types
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import ingest


class FakeAuthError(Exception):
    status_code = 401


class FakeRegistry:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def get_stage_provider_name(self, stage: str) -> str:
        assert stage == ingest.FOUNDATION_QUERY_STAGE
        return "bad_openai"

    def get(self, provider: str) -> str:
        self.calls.append(f"get:{provider}")
        return provider

    def get_fallback_chain(self, stage: str, exclude: str | None = None) -> list[tuple[str, str]]:
        assert stage == ingest.FOUNDATION_QUERY_STAGE
        assert exclude == "bad_openai"
        return [("gemini", "gemini")]


class ProgrammingErrorRegistry(FakeRegistry):
    def get_fallback_chain(self, stage: str, exclude: str | None = None) -> list[tuple[str, str]]:
        return []


async def fake_astream_to_ai_message(llm, messages):
    if llm == "bad_openai":
        raise FakeAuthError("Invalid API Key")
    return SimpleNamespace(
        content=(
            "1. foundational query about multi-agent research\n"
            "2. evidence synthesis methods for research agents\n"
        )
    )


async def fake_astream_all_fail(llm, messages):
    raise FakeAuthError("Invalid API Key")


async def fake_astream_programming_error(llm, messages):
    raise TypeError("programming bug")


async def run_tests() -> None:
    original_provider_module = sys.modules.get("src.agents.providers")

    original_astream = ingest.astream_to_ai_message
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            sys.modules["src.agents.providers"] = types.SimpleNamespace(
                get_registry=lambda: FakeRegistry()
            )
            ingest.astream_to_ai_message = fake_astream_to_ai_message
            queries = await ingest._generate_foundation_queries("topic", "constraints")
            assert queries == [
                "foundational query about multi-agent research",
                "evidence synthesis methods for research agents",
            ]

            ingest.astream_to_ai_message = fake_astream_all_fail
            queries = await ingest._generate_foundation_queries("topic", "constraints")
            assert queries == []

            sys.modules["src.agents.providers"] = types.SimpleNamespace(
                get_registry=lambda: ProgrammingErrorRegistry()
            )
            ingest.astream_to_ai_message = fake_astream_programming_error
            queries = await ingest._generate_foundation_queries("topic", "constraints")
            assert queries == []
    finally:
        ingest.astream_to_ai_message = original_astream
        if original_provider_module is None:
            sys.modules.pop("src.agents.providers", None)
        else:
            sys.modules["src.agents.providers"] = original_provider_module

    print("[OK] ingest foundation query fallback")


asyncio.run(run_tests())
