"""The 5 simulated tools, with fault injection, retries, timeouts and a call log.

Tools only READ the JSON files in data/. Nothing is ever refunded or changed:
the system only recommends.

How a call works (ToolEnv.call):
  1. wait the tool's simulated latency (config.TOOL_LATENCY_S),
  2. if the test case switched on a fault for this tool, fail, time out,
     return a conflicting field or report the record as missing,
  3. retry failed attempts up to config.TOOL_MAX_ATTEMPTS, with backoff,
  4. if it still fails, return {"ok": false, "error": ...} instead of crashing,
     so the agent can report a tool_error and the decision can be escalated.
Every call is logged with its attempts, so evidence can be checked later.
"""
from __future__ import annotations

import json
import threading
import time
from collections import defaultdict
from copy import deepcopy
from datetime import date
from functools import lru_cache

from langchain_core.tools import tool

import config as cfg

TOOL_NAMES = ("get_order", "get_payment_record", "check_inventory", "get_shipment_status", "get_return_policy")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def _load(name: str):
    with open(cfg.DATA_DIR / name, encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def db() -> dict:
    raw = _load("orders.json")
    return {
        "orders": {o["order_id"]: o for o in raw["orders"]},
        "shipments": {s["order_id"]: s for s in raw["shipments"]},
        "payments": {p["order_id"]: p for p in raw["payments"]},
        "inventory": raw["inventory"],
        "policies": _load("policies.json"),
    }


def load_cases() -> list[dict]:
    return _load("test_cases.json")


def get_case(case_id: str) -> dict:
    for case in load_cases():
        if case["case_id"].upper() == case_id.upper():
            return case
    raise KeyError(f"unknown case {case_id}; known: {[c['case_id'] for c in load_cases()]}")


def _days_between(earlier: str | None, as_of: date) -> int | None:
    return (as_of - date.fromisoformat(earlier)).days if earlier else None


def _not_found(what: str) -> dict:
    return {"ok": False, "error": f"not_found: {what}", "retryable": False}


# ---------------------------------------------------------------------------
# The raw lookups: plain reads of the JSON data, no faults and no retries
# ---------------------------------------------------------------------------
def lookup_order(order_id: str, as_of: date) -> dict:
    order = db()["orders"].get(order_id)
    if not order:
        return _not_found(f"no order {order_id}")
    return {"ok": True, **deepcopy(order)}


def lookup_payment(order_id: str, as_of: date) -> dict:
    pay = db()["payments"].get(order_id)
    if not pay:
        return _not_found(f"no payment record for order {order_id}")
    pay = deepcopy(pay)
    charged = round(sum(c["amount"] for c in pay["charges"] if c["status"] == "captured"), 2)
    refunded = round(sum(r["amount"] for r in pay["refunds"]), 2)
    return {"ok": True, **pay, "total_charged": charged, "total_refunded": refunded, "net_paid": round(charged - refunded, 2)}


def lookup_inventory(sku: str, as_of: date) -> dict:
    item = db()["inventory"].get(sku)
    if item is None:
        return _not_found(f"no SKU {sku}")
    return {"ok": True, "sku": sku, **item}


def lookup_shipment(order_id: str, as_of: date) -> dict:
    ship = db()["shipments"].get(order_id)
    if not ship:
        return _not_found(f"no shipment for order {order_id}")
    ship = deepcopy(ship)
    last = ship["events"][-1] if ship["events"] else None
    ship["last_scan_date"] = last["date"] if last else None
    ship["last_scan_location"] = last["location"] if last else None
    # Day counts are computed here, relative to the case's "today", so no model does date arithmetic.
    ship["days_since_last_scan"] = _days_between(ship["last_scan_date"], as_of)
    ship["days_since_delivery"] = _days_between(ship["delivery_date"], as_of)
    ship["as_of"] = as_of.isoformat()
    return {"ok": True, **ship}


def lookup_policy(category: str, as_of: date) -> dict:
    policies = db()["policies"]
    cat = policies["categories"].get(category.strip().lower())
    if cat is None:
        return _not_found(f"no return policy for category '{category}'; known: {sorted(policies['categories'])}")
    return {"ok": True, "category": category.strip().lower(), **deepcopy(cat), "global_rules": deepcopy(policies["global_rules"])}


LOOKUPS = {
    "get_order": lookup_order,
    "get_payment_record": lookup_payment,
    "check_inventory": lookup_inventory,
    "get_shipment_status": lookup_shipment,
    "get_return_policy": lookup_policy,
}


class _Timeout(Exception):
    pass


class _ServiceError(Exception):
    pass


# ---------------------------------------------------------------------------
# One run's tool environment: the case, its faults and the call log
# ---------------------------------------------------------------------------
class ToolEnv:
    def __init__(self, case: dict, recorder=None, time_scale: float = 1.0):
        self.case = case
        self.order_id = case["order_id"]
        self.as_of = date.fromisoformat(case["as_of"])
        self.faults = case.get("faults", [])
        self.recorder = recorder
        self.time_scale = time_scale
        self.calls: list[dict] = []  # one entry per tool call, all its attempts folded in
        self._attempts = defaultdict(int)  # attempts per tool across the whole run
        self._lock = threading.Lock()

    def _sleep(self, seconds: float) -> None:
        if self.time_scale > 0:
            time.sleep(seconds * self.time_scale)

    def _now(self) -> float:
        return self.recorder.now() if self.recorder else time.perf_counter()

    def _fault(self, tool_name: str) -> dict | None:
        return next((f for f in self.faults if f["tool"] == tool_name), None)

    def call(self, tool_name: str, args: dict, agent: str) -> dict:
        t0 = self._now()
        fault = self._fault(tool_name)
        errors: list[str] = []
        output: dict | None = None
        attempt = 0

        # Guard: tools may only look at the order in this case, so IDs cannot be mixed up.
        if "order_id" in args and args["order_id"] != self.order_id:
            output = {"ok": False, "error": f"order_id {args['order_id']} is not the order in this case ({self.order_id})", "retryable": False}

        while output is None and attempt < cfg.TOOL_MAX_ATTEMPTS:
            attempt += 1
            with self._lock:
                self._attempts[tool_name] += 1
                nth = self._attempts[tool_name]
            try:
                if fault and fault["type"] in ("timeout", "error") and (fault.get("times", "all") == "all" or nth <= int(fault["times"])):
                    if fault["type"] == "timeout":
                        self._sleep(cfg.TOOL_TIMEOUT_S)  # we waited the whole timeout budget for nothing
                        raise _Timeout(f"timeout: no answer within {cfg.TOOL_TIMEOUT_S:.1f}s")
                    self._sleep(cfg.TOOL_LATENCY_S[tool_name])
                    raise _ServiceError("error: simulated 503 Service Unavailable")
                self._sleep(cfg.TOOL_LATENCY_S[tool_name])
                output = LOOKUPS[tool_name](**args, as_of=self.as_of)
                if fault and fault["type"] == "conflict" and output.get("ok"):
                    output[fault["field"]] = fault["value"]  # inconsistent data, as in a real stale system
                if fault and fault["type"] == "missing":
                    output = _not_found(f"no {tool_name.replace('get_', '').replace('_', ' ')} for order {self.order_id}")
            except (_Timeout, _ServiceError) as exc:
                errors.append(f"attempt {attempt}: {exc}")
                if attempt < cfg.TOOL_MAX_ATTEMPTS:
                    self._sleep(cfg.TOOL_BACKOFF_S * attempt)  # back off: 0.2 s, then 0.4 s

        if output is None:
            output = {"ok": False, "error": f"{errors[-1].split(': ', 1)[1]} (gave up after {attempt} attempts)", "retryable": True}
        output["attempts"] = max(attempt, 1)

        record = {"tool": tool_name, "agent": agent, "args": args, "ok": bool(output.get("ok")),
                  "attempts": max(attempt, 1), "errors": errors, "output": output, "t0": t0, "t1": self._now()}
        with self._lock:
            self.calls.append(record)
        if self.recorder:
            self.recorder.add_event(kind="tool", agent=agent, name=tool_name, t0=t0, t1=record["t1"],
                                    ok=record["ok"], attempts=record["attempts"], errors=errors)
        return output

    def succeeded_tools(self) -> set[str]:
        return {c["tool"] for c in self.calls if c["ok"]}


# ---------------------------------------------------------------------------
# LangChain tools, bound to one run (env) and one agent
# ---------------------------------------------------------------------------
def make_tools(env: ToolEnv, agent: str, names: list[str] | tuple[str, ...]) -> list:
    """Create the LangChain tools an agent may use. Each call is logged under the agent's name."""

    @tool
    def get_order(order_id: str) -> str:
        """Look up an order by its ID. Returns the order date, order status, total and the item (SKU, name, category, price)."""
        return json.dumps(env.call("get_order", {"order_id": order_id}, agent))

    @tool
    def get_payment_record(order_id: str) -> str:
        """Look up the payment record of an order: captured charges, refunds, total_charged, total_refunded and net_paid."""
        return json.dumps(env.call("get_payment_record", {"order_id": order_id}, agent))

    @tool
    def check_inventory(sku: str) -> str:
        """Check how many units of a SKU are in stock. Needed before recommending a replacement or a reship."""
        return json.dumps(env.call("check_inventory", {"sku": sku}, agent))

    @tool
    def get_shipment_status(order_id: str) -> str:
        """Carrier tracking for an order: carrier, shipment_status, scan events, last scan date, delivery date, proof of delivery, days_since_last_scan and days_since_delivery."""
        return json.dumps(env.call("get_shipment_status", {"order_id": order_id}, agent))

    @tool
    def get_return_policy(category: str) -> str:
        """Return policy for a product category: return window in days, change-of-mind returns, remedy for damaged or wrong items, high-value limit, and the global rules."""
        return json.dumps(env.call("get_return_policy", {"category": category}, agent))

    available = {t.name: t for t in (get_order, get_payment_record, check_inventory, get_shipment_status, get_return_policy)}
    return [available[n] for n in names]
