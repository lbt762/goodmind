"""Interactive prompt configurator for project.yaml.

Uses Claude to conduct a multi-turn dialogue, understand the user's research
direction, ask clarifying questions, and then generate or modify the
domain-specific sections of project.yaml.

Usage:
    python configure.py          # interactive mode
    python configure.py --reset  # start fresh (ignores existing project.yaml domain content)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import yaml
from anthropic import Anthropic

PROJECT_ROOT = Path(__file__).resolve().parent


def _resolve_config_path() -> Path:
    """Resolve project.yaml: env override → active workspace → root fallback."""
    env = os.getenv("PROJECT_YAML")
    if env:
        return Path(env)
    state_file = PROJECT_ROOT / "workspace.json"
    if state_file.exists():
        import json
        state = json.loads(state_file.read_text(encoding="utf-8"))
        active = state.get("active")
        if active:
            p = PROJECT_ROOT / "projects" / active / "project.yaml"
            if p.exists():
                return p
    return PROJECT_ROOT / "project.yaml"


CONFIG_PATH = _resolve_config_path()

# Sections the configurator may modify (domain-specific)
MUTABLE_SECTIONS = {
    "topic",
    "constraints",
    "query_guidance",
    "default_direction",
    "directions",
    "roles",
    "specs",
    "search",
}

# prompts now live in prompts.yaml (not in project.yaml)

SYSTEM_PROMPT = """\
You are a research pipeline configurator. Your job is to help the user define
a research direction, then produce the domain-specific YAML configuration for
a multi-agent research pipeline.

## Your workflow

1. **Understand the user's research direction.**
   - Ask at least 2-3 clarifying questions before generating anything.
   - Ask about: research topic, specific problems to solve, expected output
     format, constraints, what "success" looks like, key papers or benchmarks
     they already know about.
   - Summarize your understanding and ask the user to confirm before proceeding.

2. **Generate YAML configuration.**
   - Only after the user confirms your understanding, output the YAML block.
   - Wrap it in ```yaml ... ``` fences.
   - Include ALL of these top-level keys: topic, constraints, query_guidance,
     default_direction, directions, roles, specs, search.

## Rules for YAML generation

- `topic`: A concise (2-3 sentence) description of the research focus.
- `constraints`: Ground rules — what must be true about the output. Include
  pipeline stage names if the user mentions them.
- `query_guidance`: Keywords and phrases for web search diversification.
- `directions`: A DICT (not a list!) keyed by direction slug. All values
  must be strings (use >- for long text). Example:
  ```yaml
  directions:
    my_direction_name:
      title: "..."
      objective: >-
        ...
      factors: >-
        ...
      hypotheses: >-
        ...
      metrics: >-
        ...
  ```
  CRITICAL: `directions` must be a mapping (dict), NOT a YAML list (no leading `-`).
  CRITICAL: All values (factors, hypotheses, metrics) must be >- strings, NOT lists.
- `default_direction`: Must match one of the keys in `directions`.
- `constraints`: Must be a >- string, NOT a YAML list.
- `query_guidance`: Must be a >- string, NOT a nested dict.
- `roles`: Prompts for these roles: engineering_researcher,
  product_researcher, trend_researcher, risk_researcher, deep_analyst,
  planner, technical_reviewer, product_reviewer, verifier, finalizer,
  markdown_writer.
  The 4 researcher roles (engineering/product/trend/risk) MUST have ALL 3 fields:
    - `system`: role-specific system prompt
    - `query_perspective`: keywords for search query generation
    - `brief_focus`: what the report should focus on
  Other roles only need `system`.
- `specs`: Templates for engineering, product, trend, risk — each with
  role_intro, task, focus_areas (list), output_sections (list), safety_note.
- `search`: enrichment_queries (list of 4) and fallback_sources (list of
  at least 4, each with title, url, snippet).

## Important

- Use multi-line YAML scalars (>- or |) for long text.
- All role system prompts must instruct agents to find EXTERNAL research,
  not discuss pipeline internals or run history.
- Focus areas and queries must be specific to the user's research direction.
- Fallback sources must be REAL papers with REAL arxiv/ACL/etc URLs.
- Do NOT include the `prompts` section — that is infrastructure and must
  not be modified.

## Adjustment mode

If the user is adjusting existing configuration (not starting fresh), they
will provide the current YAML. In this case:
- Only modify sections the user asks about.
- Preserve content the user didn't mention.
- Output the COMPLETE set of mutable sections (not just the changed ones).
"""


def _build_client() -> Anthropic:
    """Build Anthropic client for Claude."""
    api_key = os.getenv("CLAUDE_API_KEY", "")
    base_url = os.getenv("CLAUDE_BASE_URL", "")
    if not api_key:
        print("Error: CLAUDE_API_KEY must be set in .env")
        sys.exit(1)
    kwargs: dict[str, Any] = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url.rstrip("/")
    # Proxy requires anthropic-beta header (NPE if missing)
    kwargs["default_headers"] = {"anthropic-beta": "context-1m-2025-08-07"}
    return Anthropic(**kwargs)


def _load_env() -> None:
    """Load .env file into os.environ."""
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return
    with open(env_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip())


def _load_current_config() -> dict[str, Any] | None:
    """Load existing project.yaml if it exists."""
    if not CONFIG_PATH.exists():
        return None
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _validate_config(cfg: dict[str, Any]) -> list[str]:
    """Validate domain config against code expectations. Returns error list."""
    errors: list[str] = []
    # Top-level types
    for key, expected in [
        ("topic", str), ("constraints", str), ("query_guidance", str),
        ("default_direction", str), ("directions", dict),
        ("roles", dict), ("specs", dict), ("search", dict),
    ]:
        val = cfg.get(key)
        if val is not None and not isinstance(val, expected):
            errors.append(f"{key}: expected {expected.__name__}, got {type(val).__name__}")

    # directions values must be str
    directions = cfg.get("directions")
    if isinstance(directions, dict):
        dd = cfg.get("default_direction", "")
        if dd and dd not in directions:
            errors.append(f'default_direction "{dd}" not in directions keys')
        for dk, dv in directions.items():
            if not isinstance(dv, dict):
                continue
            for f in ("title", "objective", "factors", "hypotheses", "metrics"):
                if f in dv and not isinstance(dv[f], str):
                    errors.append(f"directions.{dk}.{f}: expected str, got {type(dv[f]).__name__}")

    # researcher roles need 3 fields
    roles = cfg.get("roles", {})
    for r in ("engineering_researcher", "product_researcher", "trend_researcher", "risk_researcher"):
        if r in roles:
            for f in ("system", "query_perspective", "brief_focus"):
                if f not in roles[r]:
                    errors.append(f"roles.{r}: missing '{f}'")

    return errors


# Default analysis_aspects — infrastructure, not domain-specific
_DEFAULT_ANALYSIS_ASPECTS = [
    '**证据利用审计**: 列出证据表中所有证据ID。对每个ID，注明哪些报告引用了它。识别未使用的证据ID，建议分配到哪个输出章节以最大化覆盖率。',
    '**跨章节证据分配计划**: 生成结构化分配表(SECTION_ALLOCATION)，将每个证据ID分配到恰好一个主要输出章节。EID集合必须不相交。shared_foundation最多3项，EXCLUDED列出不可引用项。',
    '**自引用审计**: 标记任何引用约束文本、提及pipeline内部细节或自我描述的报告内容。标记[SELF-REF]并从证据强度中排除。',
    '**矛盾分析**: 不同报告之间意见不一致的声明——引用双方证据ID，给出你的判断',
    '**趋同发现**: 被3+份报告独立支持且有外部证据支撑的声明——高置信度',
    '**证据缺口**: 没有报告引用外部研究具体基准/指标的重要主题',
    '**排名洞察**: 按（证据强度 x 实际重要性）排名前5项发现；每项必须引用一个有真实URL的证据ID',
    '**低置信度声明**: 缺乏充分外部证据或被风险报告有力质疑的发现',
]


def _extract_mutable(config: dict[str, Any]) -> dict[str, Any]:
    """Extract only the mutable (domain-specific) sections."""
    return {k: v for k, v in config.items() if k in MUTABLE_SECTIONS}


def _parse_yaml_from_response(text: str) -> dict[str, Any] | None:
    """Extract YAML block from LLM response."""
    # Find ```yaml ... ``` block
    start = text.find("```yaml")
    if start == -1:
        start = text.find("```yml")
    if start == -1:
        return None
    start = text.index("\n", start) + 1
    end = text.find("```", start)
    if end == -1:
        return None
    yaml_text = text[start:end]
    try:
        return yaml.safe_load(yaml_text)
    except yaml.YAMLError as exc:
        print(f"\nYAML parse error: {exc}")
        return None


def _save_config(config: dict[str, Any]) -> None:
    """Write project.yaml with readable formatting."""
    # Add header comment
    header = (
        "# ============================================================\n"
        "# project.yaml — Multi-Agent Research Pipeline Configuration\n"
        "# ============================================================\n"
        "# Generated/modified by configure.py\n"
        "#\n"
        "# Other config files:\n"
        "#   .env          — API keys, model IDs, endpoints\n"
        "#   src/roles.py  — which model handles which role\n"
        "# ============================================================\n\n"
    )
    yaml_text = yaml.dump(
        config,
        default_flow_style=False,
        allow_unicode=True,
        sort_keys=False,
        width=100,
    )
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        f.write(header)
        f.write(yaml_text)


def _offer_seed() -> None:
    """After saving project.yaml, offer to seed the knowledge base."""
    print("\n--- Knowledge Base Seed ---")
    print("Seeding imports background knowledge for your research topic,")
    print("improving report quality on the first run.")
    print("  python ingest.py --seed           # auto-seed from project.yaml")
    print("  python ingest.py --seed --top-k 15  # more results per query\n")
    try:
        seed_input = input("Seed knowledge base now? (y/n): ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print("\nSkipped. Run `python ingest.py --seed` later.")
        return

    if seed_input not in ("y", "yes"):
        print("Skipped. Run `python ingest.py --seed` when ready.")
        print("Then run `python main.py` to execute the pipeline.\n")
        return

    import subprocess
    print()
    try:
        subprocess.run(
            [sys.executable, "ingest.py", "--seed"],
            cwd=str(PROJECT_ROOT),
        )
    except KeyboardInterrupt:
        print("\nSeed interrupted.")
    print("\nRun `python main.py` to execute the pipeline.\n")


def run_conversation(reset: bool = False) -> None:
    """Main conversation loop."""
    _load_env()
    client = _build_client()
    model = os.getenv("CLAUDE_MODEL", "claude-opus-4-6")

    current_config = _load_current_config()
    is_adjustment = current_config is not None and not reset

    # Anthropic uses system as a separate parameter, not in messages
    system_parts = [SYSTEM_PROMPT]
    if is_adjustment and current_config:
        mutable = _extract_mutable(current_config)
        context = yaml.dump(mutable, default_flow_style=False, allow_unicode=True, sort_keys=False)
        system_parts.append(
            "The user is adjusting an EXISTING configuration. "
            "Here is the current domain-specific content:\n\n"
            f"```yaml\n{context}```\n\n"
            "Ask what they want to change. Preserve anything they "
            "don't mention. Output the COMPLETE mutable sections."
        )
        print("=== Research Pipeline Configurator (adjustment mode) ===")
        print("Current research topic:", current_config.get("topic", "(not set)")[:80])
        print("Type your adjustment request, or 'quit' to exit.\n")
    else:
        print("=== Research Pipeline Configurator (new configuration) ===")
        print("Describe your research direction. I'll ask clarifying questions")
        print("before generating the configuration. Type 'quit' to exit.\n")

    system_prompt = "\n\n".join(system_parts)
    messages: list[dict[str, str]] = []

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Bye.")
            break

        messages.append({"role": "user", "content": user_input})

        MAX_RETRIES = 3
        reply = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                # Use streaming to prevent proxy timeout on long responses
                collected: list[str] = []
                with client.messages.stream(
                    model=model,
                    system=[{"type": "text", "text": system_prompt}],
                    messages=messages,
                    max_tokens=32768,
                    temperature=0.3,
                ) as stream:
                    for text in stream.text_stream:
                        collected.append(text)
                reply = "".join(collected)
                break
            except Exception as exc:
                exc_str = str(exc)
                is_transient = any(code in exc_str for code in ("502", "503", "529"))
                if is_transient and attempt < MAX_RETRIES:
                    wait = attempt * 5
                    print(f"\n  Upstream error, retrying in {wait}s... ({attempt}/{MAX_RETRIES})")
                    import time
                    time.sleep(wait)
                    continue
                print(f"\nAPI error: {exc}")
                messages.pop()
                break

        if reply is None:
            continue
        messages.append({"role": "assistant", "content": reply})

        # Check if the response contains a YAML block
        new_yaml = _parse_yaml_from_response(reply)

        if new_yaml is not None:
            # Show the non-YAML part of the response
            yaml_start = reply.find("```yaml")
            if yaml_start == -1:
                yaml_start = reply.find("```yml")
            preamble = reply[:yaml_start].strip() if yaml_start > 0 else ""
            yaml_end = reply.find("```", reply.index("\n", yaml_start) + 1)
            postamble = reply[yaml_end + 3:].strip() if yaml_end != -1 else ""

            if preamble:
                print(f"\nAssistant: {preamble}\n")
            if postamble:
                print(f"{postamble}\n")

            # Validate before saving
            validation_errors = _validate_config(new_yaml)
            if validation_errors:
                print("\n[YAML validation failed]")
                for err in validation_errors:
                    print(f"  - {err}")
                print("\nAsking the model to fix these issues...\n")
                fix_msg = (
                    "The YAML you generated has these validation errors:\n"
                    + "\n".join(f"- {e}" for e in validation_errors)
                    + "\n\nPlease regenerate the complete YAML block with these issues fixed."
                )
                messages.append({"role": "user", "content": fix_msg})
                continue

            # Confirm before saving
            print("[YAML configuration generated]")
            print(f"  Sections: {', '.join(new_yaml.keys())}")
            try:
                confirm = input("Save to project.yaml? (y/n): ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                print("\nCancelled.")
                break

            if confirm in ("y", "yes"):
                # Filter: only keep mutable sections from LLM output
                filtered = {k: v for k, v in new_yaml.items() if k in MUTABLE_SECTIONS}

                # Auto-fill analysis_aspects if LLM didn't generate it
                da = filtered.get("roles", {}).get("deep_analyst")
                if da and "analysis_aspects" not in da:
                    da["analysis_aspects"] = _DEFAULT_ANALYSIS_ASPECTS

                _save_config(filtered)
                print(f"Saved to {CONFIG_PATH}")

                # Offer to seed knowledge base
                _offer_seed()
            else:
                print("Not saved. You can continue adjusting.\n")
        else:
            # Regular conversation — just print
            print(f"\nAssistant: {reply}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive research pipeline configurator")
    parser.add_argument("--reset", action="store_true", help="Start fresh, ignore existing config")
    args = parser.parse_args()
    run_conversation(reset=args.reset)


if __name__ == "__main__":
    main()
