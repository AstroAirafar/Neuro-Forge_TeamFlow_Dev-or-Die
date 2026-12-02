"""The single-agent baseline: one agent, all five tools, no verifier.

It gets exactly the same case input, tools, model and output schema (Decision ->
Recommendation) as the multi-agent modes, so the comparison is fair: only the
architecture differs.
"""
from __future__ import annotations

import prompts
from agents import ALL_TOOLS, RunContext, build_input, fallback_recommendation, run_agent, to_recommendation
from schemas import Decision


def run_single(ctx: RunContext) -> dict:
    with ctx.recorder.span("agent", "single_agent", "single_agent"):
        content = build_input(ctx.case, "Resolve this order-exception case end to end.")
        decision, error = run_agent(ctx, "single_agent", prompts.SINGLE_AGENT, ALL_TOOLS, Decision, content)
    rec = to_recommendation(decision, ctx.case, "single_agent", 1) if decision else \
        fallback_recommendation(ctx.case, error, "single_agent", 1)
    # Same shape as the graph state, so run.py treats every mode the same way.
    return {"recommendation": rec, "findings": [], "conflicts": [], "history": [], "retries": 0}


def build_single_agent_graph(model):
    """The compiled create_agent graph, used only to draw its diagram (model <-> tools loop)."""
    from langchain.agents import create_agent
    from langchain.agents.structured_output import ToolStrategy

    from tools import ToolEnv, get_case, make_tools

    env = ToolEnv(get_case("C01"), time_scale=0)
    return create_agent(model, make_tools(env, "single_agent", ALL_TOOLS), system_prompt=prompts.SINGLE_AGENT,
                        response_format=ToolStrategy(Decision), name="single_agent")
