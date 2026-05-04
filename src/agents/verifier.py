"""Verifier node — ReAct agent for claim-level verification.

Uses evidence lookup and search tools to verify suspicious claims.
Evidence table is injected in the prompt for quick reference, but the agent
can use tools to search for additional evidence or verify specific claims.
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.prebuilt import create_react_agent
from tenacity import retry, stop_after_attempt, wait_exponential

from src.project import get_prompt
from src.tools.evidence import build_evidence_tools
from src.tools.rag import query_rag
from src.tools.search import search_web
from src.utils import extract_agent_text, format_evidence_table


def _build_verify_agent(llm: Any, evidence_table: list[dict[str, Any]]) -> Any:
    """Build a ReAct agent for verification with evidence and search tools."""
    evidence_tools = build_evidence_tools(evidence_table)
    tools = [*evidence_tools, query_rag, search_web]

    return create_react_agent(
        llm,
        tools=tools,
        prompt=(
            "You are a research claim verifier. Cross-check every factual "
            "claim in the draft against the evidence table provided in the prompt.\n\n"
            "WORKFLOW:\n"
            "1. Read the complete evidence table in the prompt\n"
            "2. For each claim with [E###] citation, verify the evidence supports it\n"
            "3. For suspicious claims, use tools to search for additional evidence:\n"
            "   - lookup_evidence(eid): get full details of a specific evidence item\n"
            "   - search_web(query): search for additional evidence online\n"
            "   - query_rag(query): search the knowledge base\n"
            "4. Output your verification report in the required format\n\n"
            "VERDICTS: SUPPORTED | PARTIAL | UNSUPPORTED | FABRICATED | "
            "ENGINEERING_OK | PROPOSAL_OK\n"
        ),
    )


async def verify_node(
    state: dict[str, Any], config: RunnableConfig,
) -> dict[str, Any]:
    """Verify draft claims against evidence using a ReAct agent."""
    from src.agents.providers import get_registry
    from src.reasoning_chain import ReasoningChain

    registry = get_registry()
    workspace = config["configurable"].get("workspace")
    if workspace:
        from src.model_selection import append_selection_to_config, select_llm_for_stage
        selection = select_llm_for_stage(workspace, "verify", config)
        llm = selection["llm"]
        append_selection_to_config(config, selection)
    else:
        llm = registry.get_for_stage("verify")

    # Log model selection
    from src.node_logger import log_stage_model
    provider = selection["provider"] if workspace else registry.get_stage_provider_name("verify")
    log_stage_model("verify", provider)

    evidence_table = state.get("evidence_table", [])
    evidence_text = format_evidence_table(evidence_table)
    variables = {
        "topic": state["topic"],
        "draft": state.get("draft", ""),
        "evidence_table": evidence_text,
    }
    if workspace:
        from src.workspace_prompts import build_workspace_prompt
        prompt_text = build_workspace_prompt(workspace, "verify", variables)
    else:
        prompt_text = get_prompt("verify").format_map(variables)

    @retry(
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=2, min=4, max=60),
        reraise=True
    )
    async def _invoke_with_retry():
        try:
            agent = _build_verify_agent(llm, evidence_table)
            return await agent.ainvoke(
                {"messages": [HumanMessage(content=prompt_text)]},
                config=config,
            )
        except Exception as e:
            if "Connection error" not in str(e) and "APIConnectionError" not in type(e).__name__:
                raise
            for fb_name, fb_llm in registry.get_fallback_chain("verify", exclude=provider):
                try:
                    agent = _build_verify_agent(fb_llm, evidence_table)
                    return await agent.ainvoke(
                        {"messages": [HumanMessage(content=prompt_text)]},
                        config=config,
                    )
                except Exception:
                    continue
            raise

    result = await _invoke_with_retry()

    # Record reasoning steps from agent execution
    chain_data = state.get("reasoning_chain") or []
    chain = ReasoningChain.from_list(chain_data)
    messages = result.get("messages", [])
    for i, msg in enumerate(messages):
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tc in msg.tool_calls:
                chain.add_step(
                    node="verify",
                    action="tool_call",
                    input_summary=f"Called {tc.get('name', 'unknown')}",
                    output_summary="",
                    status="ok",
                )
        elif msg.type == "ai" and msg.content:
            chain.add_step(
                node="verify",
                action="synthesize",
                input_summary="",
                output_summary=msg.content[:200],
                status="ok",
            )

    text = extract_agent_text(messages)
    return {"verification_report": text, "reasoning_chain": chain.to_list()}
