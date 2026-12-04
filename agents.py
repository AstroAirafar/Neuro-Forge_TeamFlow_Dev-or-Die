"""Specialist, reviewer and verifier nodes for the LangGraph graphs.

Every node does four things:
  1. builds the agent's input from the shared state (the case plus the findings it needs),
  2. runs a LangChain agent (create_agent) that may call only the tools its job needs,
  3. wraps the agent's typed report in a Finding. Code adds order_id and the raw tool
     outputs, so identifiers and evidence are never retyped by the model,
  4. returns only the state keys it changes.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_core.messages import HumanMessage
from langchain_core.runnables.config import merge_configs

import config as cfg
import prompts
import rules
from metrics import AgentCallbacks, RunRecorder, exception_label
from schemas import Decision, Finding, OrderReport, PolicyReport, Recommendation, ShippingReport, VerifierReport
from tools import TOOL_NAMES, ToolEnv, make_tools

ORDER_TOOLS = ["get_order", "get_payment_record", "check_inventory"]
SHIPPING_TOOLS = ["get_shipment_status"]
POLICY_TOOLS = ["get_return_policy"]
ALL_TOOLS = list(TOOL_NAMES)


@dataclass
class RunContext:
    """Everything one run needs that is not state: the case, the model, the tools and the recorder."""

    case: dict
    model: Any
    env: ToolEnv
    recorder: RunRecorder


def get_ctx(config) -> RunContext:
    return config["configurable"]["ctx"]


# ---------------------------------------------------------------------------
# Building an agent's input
# ---------------------------------------------------------------------------
def handoff_view(f: Finding) -> dict:
    """What travels to the next agent: the conclusions, not the raw tool outputs."""
    return f.model_dump(include={"agent", "order_id", "status", "summary", "facts", "unresolved", "tools_ok", "tools_failed"})


def build_input(case: dict, task: str, *, findings=None, conflicts=None, feedback=None, previous=None, recommendation=None) -> str:
    case_view = {k: case[k] for k in ("case_id", "order_id", "as_of", "issue")}
    parts = [task, "", "<case>", json.dumps(case_view), "</case>"]
    if findings is not None:
        parts += ["<findings>", json.dumps([handoff_view(f) for f in findings], indent=1), "</findings>"]
    if conflicts:
        parts += ["<conflicts>", json.dumps(conflicts), "</conflicts>"]
    if previous is not None:
        parts += ["<previous_draft>", json.dumps(previous), "</previous_draft>"]
    if feedback:
        parts += ["<verifier_feedback>", json.dumps(feedback), "</verifier_feedback>"]
    if recommendation is not None:
        parts += ["<recommendation>", json.dumps(recommendation), "</recommendation>"]
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Running one agent, with one retry and a fallback
# ---------------------------------------------------------------------------
def run_agent[Report](ctx: RunContext, agent_name: str, system_prompt: str, tool_names: list[str],
                      schema: type[Report], content: str, parent_config=None) -> tuple[Report | None, str | None]:
    """Run a create_agent agent until it returns `schema`. Returns (report, None) or (None, error)."""
    last_error = None
    for attempt in range(1, cfg.AGENT_MAX_ATTEMPTS + 1):
        try:
            agent = create_agent(ctx.model, make_tools(ctx.env, agent_name, tool_names), system_prompt=system_prompt,
                                 response_format=ToolStrategy(schema), name=agent_name)
            run_config = merge_configs(parent_config or {}, {
                "callbacks": [AgentCallbacks(ctx.recorder, agent_name)],
                "recursion_limit": cfg.AGENT_RECURSION_LIMIT,
                "run_name": agent_name,
                "tags": [agent_name],
                "metadata": {"agent": agent_name, "agent_attempt": attempt},
            })
            result = agent.invoke({"messages": [HumanMessage(content=content)]}, config=run_config)
            report = result.get("structured_response")
            if isinstance(report, schema):
                return report, None
            last_error = f"The agent finished without a valid {schema.__name__} report"
        except Exception as exc:  # LLM/API error, invalid JSON after re-asks, recursion limit...
            last_error = exception_label(exc)
        now = ctx.recorder.now()
        ctx.recorder.add_event(kind="error", agent=agent_name, name="agent_error", t0=now, t1=now, attempt=attempt, error=last_error)
    return None, last_error


def make_finding(agent: str, ctx: RunContext, report, error: str | None) -> Finding:
    """Wrap an agent's report in a Finding. Code, not the model, adds order_id and the evidence."""
    calls = [c for c in ctx.env.calls if c["agent"] == agent]
    evidence = {c["tool"]: c["output"] for c in calls}
    tools_ok = sorted({c["tool"] for c in calls if c["ok"]})
    tools_failed = sorted({c["tool"] for c in calls if not c["ok"]} - set(tools_ok))
    order_id = ctx.case["order_id"]
    if report is None:
        return Finding(agent=agent, order_id=order_id, summary=f"{agent} could not finish: {error}", status="tool_error",
                       unresolved=[f"{agent} failed: {error}"], evidence=evidence, tools_ok=tools_ok, tools_failed=tools_failed)
    data = report.model_dump()
    summary, status, unresolved = data.pop("summary"), data.pop("status"), list(data.pop("unresolved", []))
    for c in calls:  # code never lets a failed tool look like a success
        if c["ok"]:
            continue
        err = str(c["output"].get("error", "failed"))
        if not any(err[:40] in u for u in unresolved):
            unresolved.append(f"{c['tool']} failed: {err}")
        if c["output"].get("retryable", True):
            status = "tool_error"
        elif status == "ok":
            status = "missing_input"
    return Finding(agent=agent, order_id=order_id, summary=summary, facts=data, evidence=evidence, status=status,
                   unresolved=unresolved, tools_ok=tools_ok, tools_failed=tools_failed)


def to_recommendation(decision: Decision, case: dict, produced_by: str, attempt: int) -> Recommendation:
    return Recommendation(order_id=case["order_id"], **decision.model_dump(), produced_by=produced_by, attempt=attempt)


def fallback_recommendation(case: dict, error: str | None, produced_by: str, attempt: int) -> Recommendation:
    """Rule: an agent that cannot answer never blocks the case. Escalate instead."""
    return Recommendation(order_id=case["order_id"], decision="escalate_to_human", issue_type=rules.classify_issue(case["issue"]),
                          reasons=[f"{produced_by} could not produce a valid recommendation ({error})."],
                          unresolved_conditions=["automated resolution failed; a person must review the case"],
                          produced_by=f"{produced_by}_fallback", attempt=attempt)


def merged_conflicts(findings: list[Finding]) -> list[str]:
    """Where branches merge, compare the findings field by field and keep what agents reported."""
    facts = {f.agent: f.facts for f in findings}
    detected = rules.detect_conflicts(facts.get("order_analyst"), facts.get("shipping_analyst"))
    reported = [c for f in findings for c in f.facts.get("conflicts", [])]
    return list(dict.fromkeys(detected + reported))


# ---------------------------------------------------------------------------
# The five graph nodes
# ---------------------------------------------------------------------------
def order_analyst(state, config):
    ctx = get_ctx(config)
    with ctx.recorder.span("agent", "order_analyst", "order_analyst"):
        content = build_input(ctx.case, "Analyse the order, its payment and its stock for this case.")
        report, error = run_agent(ctx, "order_analyst", prompts.ORDER_ANALYST, ORDER_TOOLS, OrderReport, content, config)
        finding = make_finding("order_analyst", ctx, report, error)
    return {"findings": [finding]}


def shipping_analyst(state, config):
    ctx = get_ctx(config)
    with ctx.recorder.span("agent", "shipping_analyst", "shipping_analyst"):
        # In sequential mode the order finding already exists, so the analyst can flag status conflicts itself.
        upstream = [f for f in state.get("findings", []) if f.agent == "order_analyst"]
        content = build_input(ctx.case, "Find out where the parcel is.", findings=upstream or None)
        if upstream:
            ctx.recorder.add_handoff("shipping_analyst", json.dumps([handoff_view(f) for f in upstream]))
        report, error = run_agent(ctx, "shipping_analyst", prompts.SHIPPING_ANALYST, SHIPPING_TOOLS, ShippingReport, content, config)
        finding = make_finding("shipping_analyst", ctx, report, error)
    return {"findings": [finding]}


def policy_checker(state, config):
    ctx = get_ctx(config)
    with ctx.recorder.span("agent", "policy_checker", "policy_checker"):
        # Whatever has arrived so far. In parallel mode this is empty: the checker started too early.
        upstream = [f for f in state.get("findings", []) if f.agent in ("order_analyst", "shipping_analyst")]
        content = build_input(ctx.case, "Decide which return rule applies to these facts.", findings=upstream)
        ctx.recorder.add_handoff("policy_checker", json.dumps([handoff_view(f) for f in upstream]))
        report, error = run_agent(ctx, "policy_checker", prompts.POLICY_CHECKER, POLICY_TOOLS, PolicyReport, content, config)
        finding = make_finding("policy_checker", ctx, report, error)
    return {"findings": [finding]}


def resolution_reviewer(state, config):
    ctx = get_ctx(config)
    findings = state.get("findings", [])
    conflicts = merged_conflicts(findings)
    attempt = state.get("retries", 0) + 1
    with ctx.recorder.span("agent", "resolution_reviewer", "resolution_reviewer", attempt=attempt):
        previous = state.get("recommendation") if attempt > 1 else None
        content = build_input(
            ctx.case, "Decide the outcome of this case from the findings.", findings=findings, conflicts=conflicts,
            previous=previous.model_dump(include={"decision", "reasons", "evidence", "unresolved_conditions", "conflicts_noted", "refund_amount"}) if previous else None,
            feedback=state.get("verifier_feedback") if attempt > 1 else None)
        ctx.recorder.add_handoff("resolution_reviewer", json.dumps([handoff_view(f) for f in findings]))
        decision, error = run_agent(ctx, "resolution_reviewer", prompts.RESOLUTION_REVIEWER, [], Decision, content, config)
    rec = to_recommendation(decision, ctx.case, "resolution_reviewer", attempt) if decision else \
        fallback_recommendation(ctx.case, error, "resolution_reviewer", attempt)
    return {"recommendation": rec, "conflicts": conflicts}


def verifier(state, config):
    """Two layers: code guardrails first (no tokens), then the LLM critic for policy interpretation."""
    ctx = get_ctx(config)
    rec: Recommendation = state["recommendation"]
    findings, conflicts, retries = state.get("findings", []), state.get("conflicts", []), state.get("retries", 0)
    with ctx.recorder.span("agent", "verifier", "verifier", attempt=rec.attempt):
        issues = rules.guardrail_issues(rec, findings, conflicts, ctx.env.calls, ctx.case["order_id"])
        layer = "guardrails"
        if not issues:
            layer = "critic"
            content = build_input(ctx.case, "Check this recommendation against the findings and the rules.", findings=findings,
                                  conflicts=conflicts, recommendation=rec.model_dump(exclude={"executed", "produced_by", "attempt"}))
            ctx.recorder.add_handoff("verifier", json.dumps([handoff_view(f) for f in findings]))
            report, error = run_agent(ctx, "verifier", prompts.VERIFIER, [], VerifierReport, content, config)
            if report is None:
                layer = "critic_unavailable"  # guardrails passed; do not block the case on a broken critic
            elif not report.approved:
                issues = list(report.issues) or ["The critic rejected the recommendation without giving a reason."]
    entry = {"attempt": rec.attempt, "decision": rec.decision, "approved": not issues, "layer": layer, "issues": issues}
    update = {"verifier_ok": not issues, "verifier_feedback": issues}
    if not issues:
        entry["outcome"] = "approved"
    elif retries < cfg.VERIFIER_MAX_RETRIES:
        entry["outcome"] = "sent_back"
        update["retries"] = retries + 1
    else:  # rule: after the last allowed retry, a person decides
        entry["outcome"] = "escalated"
        update["recommendation"] = Recommendation(
            order_id=rec.order_id, decision="escalate_to_human", issue_type=rec.issue_type,
            reasons=[f"The verifier rejected {rec.attempt} drafts, so a person must decide."] + issues,
            evidence=rec.evidence, conflicts_noted=rec.conflicts_noted,
            unresolved_conditions=list(rec.unresolved_conditions) + [f"verifier could not approve: {i}" for i in issues],
            produced_by="verifier_fallback", attempt=rec.attempt)
    update["history"] = [entry]
    return update


def route_after_verifier(state) -> str:
    """Conditional edge: back to the reviewer only when the verifier sent the draft back."""
    return "retry" if state["history"][-1]["outcome"] == "sent_back" else "done"
