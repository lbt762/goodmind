from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from langchain_core.messages import HumanMessage
from openai import APIStatusError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src.agents.providers as provider_module
from src.agents.providers import (
    ProviderRegistry,
    _is_available,
    _load_config,
    _resolve_extends,
    build_providers,
)
from src.roles import ROLE_MAP
from src.cot import astream_to_ai_message
from src.llm_rate_limit import GatewayRateLimitError
from src.utils import ainvoke_with_stage_fallbacks


def test_child_default_model_does_not_inherit_parent_model_env() -> None:
    models = {
        "gpt": {
            "backend": "openai",
            "api_key_env": "OPENAI_API_KEY",
            "model_env": "OPENAI_CHAT_MODEL_ID",
        },
        "gpt_fast": {
            "extends": "gpt",
            "default_model": "gpt-fast",
        },
    }

    _resolve_extends(models)

    assert models["gpt_fast"]["default_model"] == "gpt-fast"
    assert "model_env" not in models["gpt_fast"]


def test_child_model_env_override_is_preserved() -> None:
    models = {
        "gpt": {
            "backend": "openai",
            "api_key_env": "OPENAI_API_KEY",
            "model_env": "OPENAI_CHAT_MODEL_ID",
        },
        "gpt_fast": {
            "extends": "gpt",
            "model_env": "OPENAI_FAST_MODEL_ID",
            "default_model": "gpt-fast",
        },
    }

    _resolve_extends(models)

    assert models["gpt_fast"]["model_env"] == "OPENAI_FAST_MODEL_ID"


def test_endpoint_alias_without_model_declaration_keeps_parent_model_env() -> None:
    models = {
        "gpt": {
            "backend": "openai",
            "api_key_env": "OPENAI_API_KEY",
            "model_env": "OPENAI_CHAT_MODEL_ID",
        },
        "gpt_proxy": {
            "extends": "gpt",
            "api_key_env": "OPENAI_PROXY_API_KEY",
        },
    }

    _resolve_extends(models)

    assert models["gpt_proxy"]["model_env"] == "OPENAI_CHAT_MODEL_ID"


def test_explicitly_disabled_provider_is_unavailable() -> None:
    assert not _is_available(
        {
            "enabled": False,
            "api_key_env": "THIS_ENV_VALUE_IS_NOT_CONSULTED",
        }
    )


def test_shared_gateway_routes_distinct_models() -> None:
    from src.agents.react_research import _providers
    from src.model_selection import select_llm_for_stage
    from src.workspace.research import research_policy, research_targets
    from src.workspace.state import create_initial_workspace

    env = {"KEY": "test-gateway-key", "URL": "http://127.0.0.1:9000/v1"}
    models = _load_config()["models"]
    with patch.dict("os.environ", {"KEY": env["KEY"]}, clear=True):
        assert all(not _is_available(models[name]) for name in ("deepseek_flash", "glm_54", "kimi_pro"))
    with patch.dict("os.environ", env, clear=True):
        registry = ProviderRegistry()
    assert registry.available_names == ["deepseek_flash", "glm_54", "kimi_pro"]
    assert {name: registry.get(name).model_name for name in registry.available_names} == {
        "deepseek_flash": "cn:deepseek-v4.1-flash",
        "glm_54": "cn:glm-5.4",
        "kimi_pro": "cn:kimi-k3.1-pro",
    }
    assert all(registry.get(name).openai_api_base == env["URL"] for name in registry.available_names)

    state = create_initial_workspace(run_id="gateway", topic="Route multiple model types", constraints="",
                                     project_config={"research_react": {"max_parallel_tasks": 3}})
    state["plan"]["perspectives"] = [
        {"name": "Fast", "focus": "Find the timing record", "requirements": {"speed": 1}},
        {"name": "Structured", "focus": "Check the rejection record", "requirements": {"structured_output": 1}},
        {"name": "Deep", "focus": "Analyze the retention methodology", "requirements": {"reasoning": 1}},
    ]
    with patch("src.agents.providers.get_registry", return_value=registry), patch(
        "src.model_selection.get_registry", return_value=registry,
    ):
        assert select_llm_for_stage(state, "controller")["provider"] == "glm_54"
        assert select_llm_for_stage(state, "meta_planner")["provider"] == "kimi_pro"
        targets = research_targets(state, research_policy(state))
        for spec, expected in zip(targets, registry.available_names, strict=True):
            chain = _providers(state, {}, spec["provider_requirements"])
            assert chain[0][0] == expected
            assert {name for name, _, _ in chain} == set(registry.available_names)


def test_shared_gateway_stream_reports_usage_without_replaying_failures() -> None:
    requests = []
    model = "cn:deepseek-v4.1-flash"

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        if len(requests) > 1:
            return httpx.Response(503, json={"error": {"code": "no_healthy_account"}})
        events = [
            {"choices": [{"index": 0, "delta": {"role": "assistant", "content": "{"}}]},
            {"choices": [{"index": 0, "delta": {"content": "}"}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {
                "prompt_tokens": 1200, "completion_tokens": 2, "total_tokens": 1202,
                "prompt_tokens_details": {"cached_tokens": 1024},
            }},
        ]
        sse = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, text=sse)

    async def run() -> None:
        env = {"KEY": "test-gateway-key", "URL": "http://127.0.0.1:9000/v1", "SHARED_GATEWAY_MIN_INTERVAL_SECONDS": "0"}
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            with patch.dict("os.environ", env, clear=True), patch.object(provider_module, "_shared_async_client", client):
                llm = ProviderRegistry().get("deepseek_flash")
                messages = [HumanMessage(content="Return an empty JSON object.")]
                response = await astream_to_ai_message(llm, messages)
                assert response.content == "{}"
                assert response.usage_metadata["input_token_details"]["cache_read"] == 1024
                assert response.response_metadata["finish_reason"] == "stop"
                try:
                    await astream_to_ai_message(llm, messages)
                except APIStatusError as error:
                    assert error.status_code == 503
                else:
                    raise AssertionError("Expected the gateway failure to be surfaced")

    asyncio.run(run())
    assert len(requests) == 2
    assert all(body["model"] == model and body["stream"] is True for body in requests)
    assert all(body["stream_options"] == {"include_usage": True} for body in requests)


def test_gateway_shares_inflight_limit_and_retry_after_across_aliases() -> None:
    async def run() -> None:
        incoming = []
        stream_open = asyncio.Event()
        release_stream = asyncio.Event()
        queued = asyncio.Event()
        event = b'data: {"choices":[{"index":0,"delta":{"role":"assistant","content":"ok"}}]}\n\n'

        class HeldStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield event
                stream_open.set()
                await release_stream.wait()
                yield b"data: [DONE]\n\n"

        def respond(request: httpx.Request) -> httpx.Response:
            model = json.loads(request.content)["model"]
            incoming.append(model)
            if model == "cn:deepseek-v4.1-flash":
                return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=HeldStream())
            if model == "cn:glm-5.4" and incoming.count(model) < 3:
                return httpx.Response(429, headers={"Retry-After": "1"}, json={"error": {"code": "rate_limit_exceeded"}})
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=event)

        env = {
            "KEY": "test-gateway-key", "URL": "http://127.0.0.1:9001/v1",
            "PROVIDER_MAX_RETRIES": "3", "SHARED_GATEWAY_MIN_INTERVAL_SECONDS": "0",
        }
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            with patch.dict("os.environ", env, clear=True), patch.object(provider_module, "_shared_async_client", client):
                registry = ProviderRegistry()
                models = [registry.get(name) for name in ("deepseek_flash", "glm_54", "kimi_pro")]
                assert all(model.max_retries == 0 for model in models)
                messages = [HumanMessage(content="Return ok.")]

                async def limited(*, wait_for_recovery=False):
                    queued.set()
                    return await ainvoke_with_stage_fallbacks(
                        primary=lambda: astream_to_ai_message(models[1], messages),
                        fallback_factory=lambda model: astream_to_ai_message(model, messages),
                        registry=SimpleNamespace(get_fallback_chain=lambda *args, **kwargs: [("kimi_pro", models[2])]),
                        stage="test", provider="glm_54", attempts=3, retry_base_seconds=0,
                        retry_after_rate_limit=wait_for_recovery,
                    )

                first = asyncio.create_task(astream_to_ai_message(models[0], messages))
                await stream_open.wait()
                second = asyncio.create_task(limited())
                await queued.wait()
                await asyncio.sleep(0.04)
                assert incoming == ["cn:deepseek-v4.1-flash"]
                release_stream.set()
                assert (await first).content == "ok"
                try:
                    await second
                except GatewayRateLimitError as error:
                    assert error.retry_after == 1
                else:
                    raise AssertionError("Rate-limited aliases should have been skipped")
                try:
                    await astream_to_ai_message(models[2], messages)
                except GatewayRateLimitError as error:
                    assert 0 < error.retry_after <= 1
                else:
                    raise AssertionError("Expected the next alias to share the cooldown")
                assert incoming == ["cn:deepseek-v4.1-flash", "cn:glm-5.4"]
                await asyncio.sleep(1.02)
                assert (await astream_to_ai_message(models[2], messages)).content == "ok"
                assert incoming[-1] == "cn:kimi-k3.1-pro"
                assert (await limited(wait_for_recovery=True)).content == "ok"
                assert incoming[-2:] == ["cn:glm-5.4", "cn:glm-5.4"]

    asyncio.run(asyncio.wait_for(run(), timeout=6))


def test_repository_model_aliases_resolve_to_distinct_intended_models() -> None:
    config = _load_config()
    models = config["models"]

    assert models["gpt"]["model_env"] == "OPENAI_CHAT_MODEL_ID"
    assert models["gpt"]["reasoning_effort"] == "high"
    assert "model_env" not in models["gpt_fast"]
    assert models["gpt_fast"]["default_model"] == "gpt-5.4-mini"
    assert models["gpt_fast"]["reasoning_effort"] == "low"
    assert models["gpt_nano"]["enabled"] is False
    assert models["gemini_thinking"]["model_env"] == "GEMINI_MODEL_ID"
    assert models["gemini_search"]["default_model"] == "gemini-3.1-pro-preview"
    assert models["claude"]["default_model"] == "claude-opus-5"
    assert models["claude"]["tags_env"] == "CLAUDE_TAGS"
    assert models["claude"]["default_tags"] == [
        "reasoning", "structured", "strongest",
    ]
    assert models["claude"]["context_window_env"] == "CLAUDE_CONTEXT_WINDOW"
    assert models["claude"]["max_output_tokens"] == 64000
    assert models["claude_thinking"]["enabled"] is False

    rankings = {
        capability: {
            item["model"]: item["score"] for item in entries
        }
        for capability, entries in config["capability_rankings"].items()
    }
    assert rankings["reasoning"]["claude"] == 97
    assert rankings["structured_output"]["claude"] == 99
    assert rankings["speed"]["claude"] == 84
    assert rankings["long_context"]["claude"] == 97
    assert rankings["creativity"]["claude"] == 99
    assert rankings["cost_efficiency"]["claude"] == 30
    assert rankings["realtime"]["claude"] == 50
    assert rankings["grounding"]["claude"] == 70


def test_legacy_claude_roles_use_the_available_base_model() -> None:
    assert ROLE_MAP["engineering_report"] == "claude"
    assert ROLE_MAP["deep_analysis"] == "claude"
    assert ROLE_MAP["technical_reviewer"] == "claude"


def test_capability_rankings_do_not_repeat_provider_aliases() -> None:
    rankings = _load_config()["capability_rankings"]
    for capability, entries in rankings.items():
        aliases = [item["model"] for item in entries]
        assert len(aliases) == len(set(aliases)), capability


def test_claude_scores_route_report_writing_and_review() -> None:
    config = _load_config()
    scores = {
        capability: {
            item["model"]: item["score"] for item in entries
        }
        for capability, entries in config["capability_rankings"].items()
    }
    available = {
        "gpt", "gpt_fast", "gemini", "gemini_fast",
        "gemini_thinking", "gemini_search", "claude",
    }

    def select(stage: str) -> str:
        requirements = config["stage_requirements"][stage]
        totals = {
            alias: sum(
                scores.get(capability, {}).get(alias, 0) * weight
                for capability, weight in requirements.items()
            )
            for alias in available
        }
        return max(sorted(totals), key=totals.get)

    assert select("write_report") == "claude"
    assert select("review") == "claude"


def test_legacy_provider_fields_fall_back_to_base_claude() -> None:
    claude = object()

    class _Registry:
        available_names = ["claude"]

        @staticmethod
        def get(name: str):
            if name == "claude":
                return claude
            return object()

    original = provider_module.get_registry
    provider_module.get_registry = lambda: _Registry()
    try:
        providers = build_providers()
    finally:
        provider_module.get_registry = original

    assert providers.claude is claude
    assert providers.claude_thinking is claude
    assert providers.claude_websearch is claude


if __name__ == "__main__":
    test_child_default_model_does_not_inherit_parent_model_env()
    test_child_model_env_override_is_preserved()
    test_endpoint_alias_without_model_declaration_keeps_parent_model_env()
    test_explicitly_disabled_provider_is_unavailable()
    test_shared_gateway_routes_distinct_models()
    test_shared_gateway_stream_reports_usage_without_replaying_failures()
    test_gateway_shares_inflight_limit_and_retry_after_across_aliases()
    test_repository_model_aliases_resolve_to_distinct_intended_models()
    test_legacy_claude_roles_use_the_available_base_model()
    test_capability_rankings_do_not_repeat_provider_aliases()
    test_claude_scores_route_report_writing_and_review()
    test_legacy_provider_fields_fall_back_to_base_claude()
    print("provider config tests passed")
