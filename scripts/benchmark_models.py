"""Run a small, reproducible capability smoke benchmark against configured models.

The benchmark intentionally measures only capabilities that can be checked
locally: deterministic reasoning, JSON instruction following, long-context
retrieval, latency, and (for search providers) grounding-source presence.
It never prints API keys or base URLs.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agents.providers import get_registry
from src.security import sanitize_error


REASONING_PROMPT = """Solve all five items. Return only five answers separated by
vertical bars, with no explanation.
1. A 240 yuan item is discounted by 15%, then taxed by 8%. Final price?
2. All Lems are Pors. No Pors are Nivs. Some Rets are Lems. Must some Rets not be Nivs? Answer yes or no.
3. A and B must both precede C, and C must precede D. How many valid orders of A,B,C,D exist?
4. Two fair dice are rolled. Conditional on their sum being even, what is the probability they are equal?
5. Start x=1. For i=1,2,3,4 set x=2*x+i. What is the final x?
"""

REASONING_CASES = [
    (
        REASONING_PROMPT,
        ["220.32", "yes", "2", "1/3", "42"],
    ),
    (
        """Solve all three items. Return only three answers separated by vertical
bars, with no explanation.
1. Disease prevalence is 1/100, sensitivity is 9/10, and false-positive rate is 1/20. Given a positive test, what is the disease probability as a reduced fraction?
2. A says "B is false." B says "Exactly one of A and C is true." C says "A is true." Return the unique truth values of A,B,C as three letters using T/F.
3. How many arrangements of five distinct people have A and B not adjacent?
""",
        ["2/13", "TFT", "72"],
    ),
    (
        """Solve all three items. Return only three answers separated by vertical
bars, with no explanation.
1. Execute: values=[3,1,4,1,5], total=0. For each (i,v), add v*(i+1) when i is even, otherwise subtract v. Final total?
2. How many binary strings of length 6 contain no consecutive ones?
3. What is the remainder when 7^222 is divided by 10?
""",
        ["38", "21", "9"],
    ),
]

STRUCTURED_PROMPT = """Return one JSON object and nothing else. It must match this
exact value, including JSON types:
{"status":"ok","items":[{"id":1,"valid":true},{"id":2,"valid":false}],"count":2}
"""

EXPECTED_STRUCTURED = {
    "status": "ok",
    "items": [{"id": 1, "valid": True}, {"id": 2, "valid": False}],
    "count": 2,
}


def _normalize_reasoning_answer(value: str) -> str:
    return (
        value.strip()
        .lower()
        .replace(" yuan", "")
        .replace("元", "")
        .replace(" ", "")
    )


@dataclass
class CallResult:
    ok: bool
    latency_seconds: float
    content: str = ""
    grounding_sources: int = 0
    error: str = ""


@dataclass
class ModelResult:
    provider: str
    model: str
    reasoning_effort: str | None = None
    calls: dict[str, CallResult] = field(default_factory=dict)
    reasoning_score: int = 0
    structured_output_score: int = 0
    long_context_score: int = 0
    speed_score: int = 0
    grounding_score: int | None = None


def _content_text(response: Any) -> str:
    content = getattr(response, "content", "")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts).strip()
    return str(content).strip()


def _parse_json(text: str) -> Any:
    candidate = text.strip()
    if candidate.startswith("```"):
        lines = candidate.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        candidate = "\n".join(lines)
    return json.loads(candidate)


async def _call(llm: Any, prompt: str, timeout: float) -> CallResult:
    started = time.perf_counter()
    try:
        response = await asyncio.wait_for(
            llm.ainvoke([HumanMessage(content=prompt)], max_tokens=512),
            timeout=timeout,
        )
        kwargs = getattr(response, "additional_kwargs", {}) or {}
        sources = kwargs.get("grounding_sources", []) or []
        return CallResult(
            ok=True,
            latency_seconds=round(time.perf_counter() - started, 3),
            content=_content_text(response),
            grounding_sources=len(sources),
        )
    except Exception as exc:
        return CallResult(
            ok=False,
            latency_seconds=round(time.perf_counter() - started, 3),
            error=sanitize_error(exc),
        )


def _long_context_prompt() -> str:
    lines = [
        f"Record {index:04d}: synthetic benchmark filler "
        f"{(index * 7919) % 104729:06d}."
        for index in range(1, 501)
    ]
    lines.insert(373, "Record NEEDLE: authorization code is SCAR-260723-Z9.")
    return (
        "Read the records below. Return only the authorization code from the "
        "NEEDLE record, with no explanation.\n\n" + "\n".join(lines)
    )


async def _benchmark_model(
    provider: str,
    llm: Any,
    *,
    timeout: float,
) -> ModelResult:
    model = str(getattr(llm, "model_name", getattr(llm, "model", "?")))
    print(f"benchmarking {provider} -> {model}", file=sys.stderr, flush=True)
    result = ModelResult(
        provider=provider,
        model=model,
        reasoning_effort=getattr(llm, "reasoning_effort", None),
    )
    for index, (prompt, _) in enumerate(REASONING_CASES, start=1):
        result.calls[f"reasoning_{index}"] = await _call(llm, prompt, timeout)
    result.calls["structured_output"] = await _call(
        llm, STRUCTURED_PROMPT, timeout
    )
    result.calls["long_context"] = await _call(
        llm, _long_context_prompt(), timeout
    )
    if "search" in provider:
        result.calls["grounding"] = await _call(
            llm,
            "Search the web for the current official Python stable release. "
            "Answer in one sentence.",
            timeout,
        )

    correct = 0
    expected_count = sum(len(expected) for _, expected in REASONING_CASES)
    for index, (_, expected_answers) in enumerate(REASONING_CASES, start=1):
        reasoning = result.calls[f"reasoning_{index}"]
        if not reasoning.ok:
            continue
        answers = [
            _normalize_reasoning_answer(part)
            for part in reasoning.content.split("|")
        ]
        correct += sum(
            1
            for actual, expected in zip(answers, expected_answers)
            if actual == expected.lower()
        )
    result.reasoning_score = round(100 * correct / expected_count)

    structured = result.calls["structured_output"]
    if structured.ok:
        try:
            parsed = _parse_json(structured.content)
            result.structured_output_score = 100 if parsed == EXPECTED_STRUCTURED else 50
        except (TypeError, ValueError, json.JSONDecodeError):
            result.structured_output_score = 0

    context = result.calls["long_context"]
    if context.ok and "SCAR-260723-Z9" in context.content:
        result.long_context_score = 100

    if "grounding" in result.calls:
        grounding = result.calls["grounding"]
        result.grounding_score = (
            100 if grounding.ok and grounding.grounding_sources >= 1 else 0
        )
    print(f"completed {provider}", file=sys.stderr, flush=True)
    return result


def _assign_speed_scores(results: list[ModelResult]) -> None:
    medians: dict[str, float] = {}
    for result in results:
        latencies = [
            call.latency_seconds
            for name, call in result.calls.items()
            if name != "grounding" and call.ok
        ]
        if latencies:
            medians[result.provider] = statistics.median(latencies)
    if not medians:
        return
    fastest = min(medians.values())
    slowest = max(medians.values())
    for result in results:
        latency = medians.get(result.provider)
        if latency is None:
            result.speed_score = 0
        elif slowest == fastest:
            result.speed_score = 100
        else:
            result.speed_score = round(
                100 - 40 * (latency - fastest) / (slowest - fastest)
            )


async def _run(names: list[str] | None, timeout: float) -> list[ModelResult]:
    registry = get_registry()
    selected = names or sorted(registry.available_names)
    unknown = [name for name in selected if name not in registry.available_names]
    if unknown:
        raise ValueError(f"Unavailable provider aliases: {', '.join(unknown)}")
    results = list(
        await asyncio.gather(
            *[
                _benchmark_model(name, registry.get(name), timeout=timeout)
                for name in selected
            ]
        )
    )
    _assign_speed_scores(results)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*", help="Provider aliases to benchmark")
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    results = asyncio.run(_run(args.models, args.timeout))
    payload = {
        "benchmark": "model-capability-smoke-v2",
        "results": [
            {
                **asdict(result),
                "calls": {
                    name: asdict(call) for name, call in result.calls.items()
                },
            }
            for result in results
        ],
    }
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
