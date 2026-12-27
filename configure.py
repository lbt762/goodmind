"""Interactive prompt configurator for project.yaml.

Uses the configured provider registry to conduct a multi-turn dialogue,
understand the user's research direction, ask clarifying questions, and then
generate or modify the domain-specific sections of project.yaml.

Usage:
    python configure.py          # interactive mode
    python configure.py --reset  # start fresh (ignores existing project.yaml domain content)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import yaml

from src.security import sanitize_error
from src.utils import EmptyLLMResponseError, build_messages, extract_text_from_response
from src.workspace.paths import project_config_path, run_log_dir

PROJECT_ROOT = Path(__file__).resolve().parent


def read_user_input(prompt: str) -> str:
    """读取用户输入，支持多行文本，单独一行输入 // 结束。"""
    print(prompt)
    print("(多行输入，单独一行输入 // 结束)")

    lines = []
    while True:
        try:
            line = input()
        except (EOFError, KeyboardInterrupt):
            raise

        if line.strip() == "//":
            break
        lines.append(line)

    return "\n".join(lines).strip()


def _resolve_config_path() -> Path:
    """Resolve project.yaml: env override → active workspace → root fallback."""
    return project_config_path(PROJECT_ROOT)


CONFIG_PATH = _resolve_config_path()


def _resolve_run_log_dir() -> Path:
    """Resolve runs directory: env override -> active workspace -> root fallback."""
    return run_log_dir(PROJECT_ROOT)


def _find_successful_runs(limit: int = 3) -> list[Path]:
    """Find recent completed runs with a published candidate artifact."""
    runs_dir = _resolve_run_log_dir()
    if not runs_dir.exists():
        return []
    results = []
    for run_dir in sorted(runs_dir.glob("run-*"), reverse=True):
        if (run_dir / "final_plan.md").exists() and _run_is_completed(run_dir):
            results.append(run_dir)
            if len(results) >= limit:
                break
    return results


def _run_is_completed(run_dir: Path) -> bool:
    snapshots = sorted((run_dir / "snapshots").glob("*.json"), reverse=True)
    if not snapshots:
        # Backward compatibility for legacy runs created before status snapshots.
        return True
    try:
        payload = json.loads(snapshots[0].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return str((payload.get("run") or {}).get("status") or "") == "completed"


def _summarize_research_history() -> str | None:
    """Compress recent final_plan.md files into a comprehensive summary."""
    run_dirs = _find_successful_runs(limit=3)
    if not run_dirs:
        return None

    # Collect reports from recent runs (newest first)
    reports: list[tuple[str, str]] = []
    for run_dir in run_dirs:
        report_path = run_dir / "final_plan.md"
        report_text = report_path.read_text(encoding="utf-8")
        run_id = run_dir.name  # e.g. run-20260402T065747Z-abf61d7f
        reports.append((run_id, report_text))

    if len(reports) == 1:
        run_id, text = reports[0]
        prompt = (
            "请将以下研究报告压缩为完整的结构化摘要（4000字以内），要求：\n"
            "1. 保留研究主题、核心问题和研究目标的完整描述\n"
            "2. 保留每个章节/视角的标题和核心发现（每个视角2-3句话）\n"
            "3. 保留所有具体的数据、指标、对比结论、技术选型建议\n"
            "4. 保留关键建议、待解决问题、已知局限\n"
            "5. 保留章节间的逻辑关系和交叉引用\n"
            "去掉证据引用标记（[E001]等）和逐条论证过程，但保留结论。\n"
            "去掉格式装饰（分隔线等），用紧凑的markdown输出。\n\n"
            f"---\n\n{text}"
        )
    else:
        # Multiple runs: summarize each, note evolution
        parts = []
        for i, (run_id, text) in enumerate(reports):
            label = "最近一次" if i == 0 else f"第{len(reports) - i}次"
            parts.append(f"### {label}研究 ({run_id})\n\n{text}")
        combined = "\n\n---\n\n".join(parts)
        prompt = (
            f"以下是同一研究课题的{len(reports)}次研究报告（从最新到最旧）。\n"
            "请压缩为一份完整的结构化摘要（5000字以内），要求：\n"
            "1. 以最新一次的研究结果为主体\n"
            "2. 保留每个章节/视角的标题和核心发现\n"
            "3. 保留所有具体的数据、指标、对比结论、技术选型建议\n"
            "4. 如果多次研究之间有变化或改进，标注出来\n"
            "5. 保留关键建议、待解决问题、已知局限\n"
            "去掉证据引用标记（[E001]等）和逐条论证过程，但保留结论。\n"
            "去掉格式装饰（分隔线等），用紧凑的markdown输出。\n\n"
            f"---\n\n{combined}"
        )

    try:
        return _invoke_configurator_prompt(
            "Compress previous research reports into concise, complete Markdown context.",
            prompt,
        )
    except Exception:
        return None

# Sections the configurator may modify (domain-specific).
# roles and specs are v1 legacy — meta-planner now handles perspective design
# dynamically, so configure.py only needs to provide domain context.
MUTABLE_SECTIONS = {
    "topic",
    "constraints",
    "query_guidance",
    "controller_guidance",
    "success_criteria",
    "convergence_policy",
    "prompt_overrides",
    "model_policy",
    "default_direction",
    "directions",
    "roles",
    "search",
    "source_policy",
    "output_policy",
    "scope_policy",
}

# prompts now live in prompts.yaml (not in project.yaml)

SYSTEM_PROMPT = """\
You are a research pipeline configurator. Your job is to help the user define
a research direction, then produce the domain-specific YAML configuration for
a multi-agent research pipeline.

CURRENT ARCHITECTURE UPDATE:
GoodMind now runs as a WorkspaceState-based controller agent. project.yaml is
only the initial seed. During a run, WorkspaceState may patch query guidance,
prompt overrides, search enrichment, convergence policy, and model policy when
quality is weak. Generate configuration that initializes this runtime workspace,
not a fixed DAG.

You MUST include these additional top-level keys:
- controller_guidance: >- runtime strategy for the controller.
- success_criteria: dict with min_sources, coverage_threshold,
  citation_relevance, and required_dimensions.
- convergence_policy: dict with max_iterations, max_search_rounds,
  max_draft_rounds, allow_backtrack_to_search, allow_backtrack_to_reports.
- prompt_overrides: dict of short guidance snippets keyed by prompt names
  such as controller, meta_planner, query, report_v2, draft, review_v2,
  finalize. Do not generate full prompt templates.
- model_policy: dict with stage_requirements for LLM stages only. Use
  capability weights such as reasoning, structured_output, speed,
  long_context, grounding. Do not include provider API keys or secrets.
- source_policy: dict with require_local_primary. Set it to true whenever the
  task reviews, audits, summarizes, or critiques a specific user-supplied
  document; otherwise set it to false.

## How the pipeline works (you must understand this to generate good config)

The pipeline uses a META-PLANNER that DYNAMICALLY decides research perspectives
at runtime. You do NOT need to design fixed perspectives — the meta-planner
will do that based on the topic and research direction.

Pipeline flow:
1. meta-planner reads topic + constraints + query_guidance + direction context
   → decides N research perspectives (3-6) and M review angles. Each perspective
   gets a model assigned by tag matching.
2. For each perspective: generates queries → gathers information → writes a
   research report with evidence citations.
3. All reports are merged → deep cross-analysis → draft synthesis → self-refine
   → claim verification → multi-angle review → final structured report.

The pipeline's capabilities depend on the research direction configured by the
user. Ask the user about their information sources and research methods to
understand what the pipeline should do for their specific use case.

## Your workflow

1. **Understand the user's research direction.**
   - Ask at least 2-3 clarifying questions before generating anything.
   - Ask about: research topic, specific problems to solve, expected output
     format, constraints, what "success" looks like, key sources or benchmarks
     they already know about.
   - Summarize your understanding and ask the user to confirm before proceeding.

2. **Generate YAML configuration.**
   - Only after the user confirms your understanding, output the YAML block.
   - Wrap it in ```yaml ... ``` fences.
   - Include ALL of these top-level keys: topic, constraints, query_guidance,
     default_direction, directions, roles, search, source_policy, scope_policy.

## Rules for YAML generation

- `topic`: A concise (2-3 sentence) description of the research focus.

- `constraints`: Ground rules for the research output. Must be a >- string.
  These are passed to the meta-planner and every downstream node, so write
  constraints that guide WHAT to research, not HOW the pipeline works.

- `query_guidance`: Domain-specific search keywords, source names, system names,
  author names, benchmark names, technique acronyms. Must be a >- string.
  The meta-planner reads this to write perspective-level search guidance.
  Be SPECIFIC — the more concrete terms you provide, the better the search
  queries will be.
  BAD: "search for recent information"
  GOOD: "[具体来源标题], [系统/工具名称], [作者姓名], [基准测试名],
         [技术缩写], [出版物/期刊名], [关键算法名]"

- `scope_policy`: The hard research-domain boundary. Preserve the primary domain,
  provide a short query context and required context terms, and state which
  adjacent methods are background-only. Do not silently broaden this section
  when evidence is sparse.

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

- `roles`: System prompts for pipeline stages that use LLM. Only include
  roles that need domain-specific instructions. Each role only needs a
  `system` field (a system prompt string).
  Available roles: deep_analyst, planner, verifier, finalizer, markdown_writer.
  NOTE: Do NOT generate researcher roles (engineering/product/trend/risk) or
  reviewer roles — the meta-planner creates those dynamically at runtime.
  Role system prompts should instruct agents to find EXTERNAL research,
  not discuss pipeline internals.

- `search`: enrichment_queries (list of 4-6 domain-specific search queries)
  and fallback_sources (list of at least 4 real papers with real URLs).
  Fallback sources must be REAL papers with REAL arxiv/ACL/etc URLs.

- `source_policy`: set `require_local_primary: true` for document review or
  protocol audit tasks. This prevents the pipeline from inventing details when
  only external comparison literature was ingested.

## Important

- Use multi-line YAML scalars (>- or |) for long text.
- Do NOT include the `prompts` section — that is infrastructure.
- Do NOT include `specs` — that is v1 legacy, no longer used.
- Focus on providing rich domain context (query_guidance, directions,
  enrichment_queries) rather than detailed role prompts. The meta-planner
  uses your domain context to make better perspective design decisions.

## Adjustment mode

If the user is adjusting existing configuration (not starting fresh), they
will provide the current YAML. In this case:
- Only modify sections the user asks about.
- Preserve content the user didn't mention.
- Output the COMPLETE set of mutable sections (not just the changed ones).
"""


CONFIGURE_STAGE = "configure"


def _format_conversation(messages: list[dict[str, str]]) -> str:
    """Serialize interactive messages for provider-agnostic invocation."""
    role_labels = {"user": "User", "assistant": "Assistant"}
    parts = []
    for msg in messages:
        role = role_labels.get(msg.get("role", ""), msg.get("role", "message").title())
        content = msg.get("content", "").strip()
        parts.append(f"{role}:\n{content}")
    return "\n\n".join(parts)


def _build_configurator_prompt(messages: list[dict[str, str]]) -> str:
    transcript = _format_conversation(messages)
    return (
        "Continue the following interactive configuration conversation. "
        "Respond only as the assistant. Ask clarifying questions if needed; "
        "when the configuration is ready, include the complete YAML block as "
        "specified in the system instructions.\n\n"
        f"Conversation so far:\n\n{transcript}"
    )


def _response_text(response: Any) -> str:
    return extract_text_from_response(getattr(response, "content", response))


def _is_transient_provider_error(exc: Exception) -> bool:
    if isinstance(exc, EmptyLLMResponseError):
        return True
    text = str(exc).lower()
    return any(
        marker in text
        for marker in (
            "502",
            "503",
            "504",
            "529",
            "rate limit",
            "rate_limit",
            "timeout",
            "timed out",
            "temporarily unavailable",
            "empty llm response",
        )
    )


def _select_configure_provider() -> tuple[str, Any, Any]:
    """Select the configured provider for the standalone configurator stage."""
    from src.agents.providers import get_registry

    registry = get_registry()
    provider_name = registry.get_stage_provider_name(CONFIGURE_STAGE)
    return provider_name, registry.get(provider_name), registry


def _invoke_configurator_prompt(system_prompt: str, prompt: str) -> str:
    """Invoke a configure-stage prompt with capability-ranked fallbacks."""
    import time

    primary_name, primary_llm, registry = _select_configure_provider()
    providers = [(primary_name, primary_llm)]
    providers.extend(registry.get_fallback_chain(CONFIGURE_STAGE, exclude=primary_name))
    last_error: Exception | None = None

    for provider_index, (provider_name, llm) in enumerate(providers):
        max_retries = 3 if provider_index == 0 else 1
        for attempt in range(1, max_retries + 1):
            try:
                print(
                    f"\n  Calling configure provider {provider_name} "
                    f"({attempt}/{max_retries})...",
                    flush=True,
                )
                resp = llm.invoke(build_messages(system_prompt, prompt))
                text = _response_text(resp)
                if not text.strip():
                    raise EmptyLLMResponseError(CONFIGURE_STAGE, provider_name)
                return text
            except Exception as exc:
                last_error = exc
                if _is_transient_provider_error(exc) and attempt < max_retries:
                    wait = attempt * 5
                    print(
                        f"\n  Provider {provider_name} transient error, retrying in {wait}s... "
                        f"({attempt}/{max_retries})"
                    )
                    time.sleep(wait)
                    continue
                break

        if provider_index < len(providers) - 1:
            print(
                f"\n  Provider {provider_name} failed, trying fallback... "
                f"({sanitize_error(last_error) if last_error else 'unknown error'})"
            )

    if last_error is not None:
        raise RuntimeError(
            f"All configure providers failed. Last error: {sanitize_error(last_error)}"
        ) from last_error
    raise RuntimeError("No configure provider is available")


def _invoke_configurator(system_prompt: str, messages: list[dict[str, str]]) -> str:
    """Invoke the configure-stage model for the interactive conversation."""
    return _invoke_configurator_prompt(system_prompt, _build_configurator_prompt(messages))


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
    topic = cfg.get("topic")
    if not isinstance(topic, str) or not topic.strip():
        errors.append("topic: required non-empty string")

    # Top-level types
    for key, expected in [
        ("topic", str), ("constraints", str), ("query_guidance", str),
        ("controller_guidance", str), ("success_criteria", dict),
        ("convergence_policy", dict), ("prompt_overrides", dict),
        ("model_policy", dict),
        ("default_direction", str), ("directions", dict),
        ("roles", dict), ("search", dict), ("source_policy", dict),
        ("output_policy", dict), ("scope_policy", dict),
    ]:
        val = cfg.get(key)
        if val is not None and not isinstance(val, expected):
            errors.append(f"{key}: expected {expected.__name__}, got {type(val).__name__}")

    # directions values must be dicts with string fields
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

    # roles only need `system` field
    roles = cfg.get("roles", {})
    for role_name, role_cfg in roles.items():
        if isinstance(role_cfg, dict) and "system" not in role_cfg:
            errors.append(f"roles.{role_name}: missing 'system' field")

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
    print("Seeding imports external background knowledge for your research topic,")
    print("but it does not import the target document being reviewed.")
    print("For a document review, also run:")
    print("  python ingest.py --file path\\to\\target.md  # txt/md/pdf supported")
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


def run_conversation(reset: bool = False, no_history: bool = False) -> None:
    """Main conversation loop."""
    _load_env()

    current_config = _load_current_config()
    is_adjustment = current_config is not None and not reset

    system_parts = [SYSTEM_PROMPT]

    # Load research history summary from latest successful run
    if not no_history:
        print("Loading research history...")
        history_summary = _summarize_research_history()
        if history_summary:
            system_parts.append(
                "## Previous Research Results\n\n"
                "The user has previously run the research pipeline. "
                "Below is a detailed summary of the research findings:\n\n"
                f"{history_summary}\n\n"
                "Use this context to:\n"
                "- Deeply understand what has already been researched, including specific findings and conclusions\n"
                "- When the user asks to adjust configuration, precisely identify which aspects of the existing research "
                "need different query_guidance, constraints, or direction focus\n"
                "- If the user says results were poor in some area, cross-reference with the summary to understand "
                "what was actually produced and suggest concrete improvements to the configuration\n"
                "- Suggest more specific query_guidance terms based on what the previous research covered or missed\n"
                "- Avoid regenerating configurations that would produce the same results"
            )
            print("[OK] Research history loaded and summarized.\n")
        else:
            print("No previous research history found.\n")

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
            user_input = read_user_input("You:")
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Bye.")
            break

        messages.append({"role": "user", "content": user_input})

        reply = None
        try:
            reply = _invoke_configurator(system_prompt, messages)
        except Exception as exc:
            print(f"\nAPI error: {sanitize_error(exc)}")
            messages.pop()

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
            confirm = input("Save to project.yaml? (y/n): ").strip().lower()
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
    parser.add_argument("--no-history", action="store_true", help="Skip loading previous research results")
    args = parser.parse_args()
    run_conversation(reset=args.reset, no_history=args.no_history)


if __name__ == "__main__":
    main()
