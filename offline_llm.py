"""A scripted stand-in for the LLM, so every mode runs without an API key.

It is NOT an AI. It plugs into LangChain exactly like ChatGoogleGenerativeAI, so
the same agents, graphs, tools and metrics run unchanged. For each agent it
does what the prompt in prompts.py asks, using the rules in rules.py:
  1. look at which tools the agent has and which tool results it already has,
  2. call the next tools it needs (several at once when they are independent),
  3. when it has everything, return the agent's structured answer.

Why it exists:
  * develop and test without spending free-tier quota (HTTP 429),
  * run the full benchmark and the tests in CI or on any laptop,
  * a demo that still works when the API is down.

It also waits about as long as a real Flash-class model and reports token
counts (about 4 characters per token), so latency and cost compare fairly
between modes. Offline numbers say nothing about real LLM accuracy.

Simulated model mistakes ("slips") show what the verifier catches:
  * slip_rate=0.3: each final decision draft is wrong with probability 0.3,
  * slip_mode="first": only the first draft is wrong (used by --inject-mistake).
A slip swaps the decision for a plausible wrong one, e.g. refund instead of replacement.
"""
from __future__ import annotations

import json
import random
import re
import threading
import time
import uuid
import zlib
from copy import deepcopy
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import PrivateAttr

import config as cfg
import rules
from metrics import estimate_tokens
from schemas import Finding

ROLE_BY_SCHEMA = {
    "OrderReport": "order_analyst",
    "ShippingReport": "shipping_analyst",
    "PolicyReport": "policy_checker",
    "VerifierReport": "verifier",
}
# The plausible wrong decision a slipping model would make instead of the right one.
SLIP_TO = {"replacement": "refund", "refund": "replacement", "reship": "refund", "deny": "refund", "escalate_to_human": "refund"}


def _role(tool_names: list[str]) -> str:
    for schema, role in ROLE_BY_SCHEMA.items():
        if schema in tool_names:
            return role
    if "Decision" in tool_names:
        return "single_agent" if "get_order" in tool_names else "resolution_reviewer"
    raise ValueError(f"offline model cannot tell which agent uses tools {tool_names}")


def _text(m: BaseMessage) -> str:
    content = m.content if isinstance(m.content, str) else json.dumps(m.content)
    calls = getattr(m, "tool_calls", None)
    return content + (json.dumps(calls) if calls else "")


def _block(text: str, tag: str):
    match = re.search(rf"<{tag}>\s*(.*?)\s*</{tag}>", text, re.S)
    return json.loads(match.group(1)) if match else None


def read_conversation(messages: list[BaseMessage]) -> dict:
    """Pull the case, the findings and every tool result out of the conversation so far."""
    human = next(m for m in messages if isinstance(m, HumanMessage))
    text = human.content if isinstance(human.content, str) else json.dumps(human.content)
    view = {
        "case": _block(text, "case"),
        "findings": _block(text, "findings") or [],
        "conflicts": _block(text, "conflicts") or [],
        "recommendation": _block(text, "recommendation"),
        "results": {},
    }
    for m in messages:
        if isinstance(m, ToolMessage):
            try:
                view["results"][m.name] = json.loads(m.content)
            except (TypeError, json.JSONDecodeError):
                pass  # the "Returning structured response" message is not JSON
    return view


def _facts(view: dict, agent: str) -> dict | None:
    for f in view["findings"]:
        if f["agent"] == agent:
            return {**f["facts"], "status": f["status"], "unresolved": f["unresolved"]}
    return None


def _findings(view: dict) -> list[Finding]:
    return [Finding.model_validate(f) for f in view["findings"]]


# ---------------------------------------------------------------------------
# One "brain" per agent: returns a list of (tool name, arguments)
# ---------------------------------------------------------------------------
def order_brain(model: "OfflineChatModel", v: dict) -> list:
    case, r = v["case"], v["results"]
    if "get_order" not in r:  # both lookups need only the order ID, so call them together
        return [("get_order", {"order_id": case["order_id"]}), ("get_payment_record", {"order_id": case["order_id"]})]
    order = r["get_order"]
    if rules.classify_issue(case["issue"]) in rules.STOCK_ISSUES and "check_inventory" not in r and order.get("ok"):
        return [("check_inventory", {"sku": order["item"]["sku"]})]  # needs the SKU, so it comes second
    return [("OrderReport", rules.order_report(order, r.get("get_payment_record"), r.get("check_inventory")))]


def shipping_brain(model: "OfflineChatModel", v: dict) -> list:
    case, r = v["case"], v["results"]
    if "get_shipment_status" not in r:
        return [("get_shipment_status", {"order_id": case["order_id"]})]
    return [("ShippingReport", rules.shipping_report(r["get_shipment_status"], _facts(v, "order_analyst")))]


def policy_brain(model: "OfflineChatModel", v: dict) -> list:
    case, r = v["case"], v["results"]
    issue = rules.classify_issue(case["issue"])
    if issue not in rules.POLICY_ISSUES:
        return [("PolicyReport", rules.policy_not_needed(issue))]
    order, ship = _facts(v, "order_analyst"), _facts(v, "shipping_analyst")
    missing = []
    if not order or order.get("category", "unknown") == "unknown":
        missing.append("order category and item price unknown: the order finding is not available")
    if not ship:
        missing.append("carrier data unknown: the shipping finding is not available")
    elif ship.get("shipment_status", "unknown") == "unknown":
        missing.append("carrier data unknown: the shipping finding has no usable carrier status")
    if missing:  # never guess: report the gap instead of calling tools
        return [("PolicyReport", rules.policy_missing(issue, missing))]
    if "get_return_policy" not in r:
        return [("get_return_policy", {"category": order["category"]})]
    return [("PolicyReport", rules.policy_report(issue, order, ship, r["get_return_policy"]))]


def reviewer_brain(model: "OfflineChatModel", v: dict) -> list:
    bundle = rules.bundle_from_findings(v["case"], _findings(v), v["conflicts"])
    return [("Decision", model.maybe_slip(rules.decide(bundle), bundle))]


def verifier_brain(model: "OfflineChatModel", v: dict) -> list:
    bundle = rules.bundle_from_findings(v["case"], _findings(v), v["conflicts"])
    approved, issues = rules.critic_review(bundle, v["recommendation"] or {})
    return [("VerifierReport", {"approved": approved, "issues": issues})]


def single_brain(model: "OfflineChatModel", v: dict) -> list:
    case, r = v["case"], v["results"]
    oid = case["order_id"]
    if "get_order" not in r:  # all three need only the order ID
        return [("get_order", {"order_id": oid}), ("get_payment_record", {"order_id": oid}), ("get_shipment_status", {"order_id": oid})]
    issue, order, calls = rules.classify_issue(case["issue"]), r["get_order"], []
    if order.get("ok"):
        if issue in rules.STOCK_ISSUES and "check_inventory" not in r:
            calls.append(("check_inventory", {"sku": order["item"]["sku"]}))
        if issue in rules.POLICY_ISSUES and "get_return_policy" not in r:
            calls.append(("get_return_policy", {"category": order["item"]["category"]}))
    if calls:
        return calls
    bundle = rules.bundle_from_raw(case, r)
    return [("Decision", model.maybe_slip(rules.decide(bundle), bundle))]


BRAINS = {
    "order_analyst": order_brain,
    "shipping_analyst": shipping_brain,
    "policy_checker": policy_brain,
    "resolution_reviewer": reviewer_brain,
    "verifier": verifier_brain,
    "single_agent": single_brain,
}


class OfflineChatModel(BaseChatModel):
    """Scripted chat model with tool calling. See the module docstring."""

    slip_rate: float = 0.0
    slip_mode: str = "random"  # "random" or "first"
    seed: int = 0
    time_scale: float = 1.0
    _lock: Any = PrivateAttr(default_factory=threading.Lock)
    _drafts: int = PrivateAttr(default=0)
    _slips: list = PrivateAttr(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "teamflow-offline"

    @property
    def _identifying_params(self) -> dict:
        return {"model": "teamflow-offline", "slip_rate": self.slip_rate, "slip_mode": self.slip_mode}

    @property
    def slips(self) -> list[dict]:
        return list(self._slips)

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self.bind(tools=[convert_to_openai_tool(t) for t in tools], tool_choice=tool_choice, **kwargs)

    def maybe_slip(self, decision: dict, bundle: dict) -> dict:
        """Return the decision, or (when a slip is due) a plausible wrong version of it."""
        with self._lock:
            self._drafts += 1
            draft = self._drafts
        if self.slip_mode == "first":
            slip = draft == 1
        else:
            slip = self.slip_rate > 0 and random.Random(zlib.crc32(f"{self.seed}|{draft}".encode())).random() < self.slip_rate
        if not slip:
            return decision
        wrong = deepcopy(decision)
        wrong["decision"] = SLIP_TO[decision["decision"]]
        price = float((bundle.get("order") or {}).get("item_price") or 0)
        wrong["refund_amount"] = (decision.get("refund_amount") or round(price, 2)) if wrong["decision"] == "refund" else None
        if decision["decision"] == "escalate_to_human":
            wrong["unresolved_conditions"] = []  # a slipping model also forgets what was missing
        with self._lock:
            self._slips.append({"draft": draft, "right": decision["decision"], "wrong": wrong["decision"]})
        return wrong

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        tools = kwargs.get("tools") or []
        names = [t["function"]["name"] for t in tools]
        view = read_conversation(messages)
        planned = BRAINS[_role(names)](self, view)
        tool_calls = [{"name": n, "args": a, "id": f"call_{uuid.uuid4().hex[:12]}", "type": "tool_call"} for n, a in planned]
        input_tokens = estimate_tokens("".join(_text(m) for m in messages) + json.dumps(tools))
        output_tokens = estimate_tokens(json.dumps([{"name": n, "args": a} for n, a in planned]))
        if self.time_scale > 0:  # wait about as long as a Flash-class model would
            time.sleep((cfg.OFFLINE_BASE_S + input_tokens * cfg.OFFLINE_PER_INPUT_TOKEN_S
                        + output_tokens * cfg.OFFLINE_PER_OUTPUT_TOKEN_S) * self.time_scale)
        message = AIMessage(content="", tool_calls=tool_calls, usage_metadata={
            "input_tokens": input_tokens, "output_tokens": output_tokens, "total_tokens": input_tokens + output_tokens})
        return ChatResult(generations=[ChatGeneration(message=message)])
