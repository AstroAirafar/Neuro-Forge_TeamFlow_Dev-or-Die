"""The written business rules and fallback rules, as plain Python.

The same rules are written in English in prompts.py for the real LLM. This file
is used in two places:
  * offline_llm.py - the scripted stand-in model reasons with these functions,
  * agents.py      - the verifier's code guardrails (`guardrail_issues`).

Keeping the rules in one file means the prompts, the offline model and the
verifier cannot drift apart without someone noticing.
"""
from __future__ import annotations

import re

DECISIONS = ("refund", "replacement", "reship", "deny", "escalate_to_human")
STOCK_ISSUES = {"damaged", "wrong_item", "not_received"}  # may need a replacement or a reship
POLICY_ISSUES = {"damaged", "wrong_item", "return_request", "not_received"}  # need the return policy
PAYMENT_ISSUES = {"duplicate_charge", "cancelled", "refund_status"}  # settled by the payment record

# Checked in this order; the first match wins.
ISSUE_KEYWORDS = [
    ("duplicate_charge", ["charged twice", "double charged", "double-charged", "duplicate charge", "billed twice"]),
    ("cancelled", ["cancelled", "canceled", "cancel my order"]),
    ("refund_status", ["received my refund", "receive my refund", "where is my refund", "no refund yet", "still no refund", "refund hasn't"]),
    ("wrong_item", ["wrong item", "instead", "not what i ordered", "different item"]),
    ("damaged", ["cracked", "broken", "damaged", "dead pixel", "defective", "shattered", "scratched", "doesn't work", "does not work"]),
    ("not_received", ["never received", "never arrived", "not received", "didn't receive", "did not receive", "hasn't arrived",
                      "has not arrived", "nothing ever arrived", "nothing arrived", "in transit", "hasn't moved", "where is it", "not arrived"]),
    ("return_request", ["return", "send it back", "send back"]),
]


def classify_issue(text: str) -> str:
    t = text.lower().replace("’", "'")
    for issue_type, keywords in ISSUE_KEYWORDS:
        if any(k in t for k in keywords):
            return issue_type
    return "other"


def _err(output: dict | None) -> str:
    return (output or {}).get("error", "no result")


def _failure_status(output: dict | None) -> str:
    """A retryable failure (timeout, 503) is a tool_error; a record that does not exist is missing_input."""
    return "tool_error" if (output or {}).get("retryable", True) else "missing_input"


# ---------------------------------------------------------------------------
# Specialist reports built from raw tool outputs (what a careful analyst writes)
# ---------------------------------------------------------------------------
def payment_numbers(payment: dict) -> dict:
    captured = [round(c["amount"], 2) for c in payment.get("charges", []) if c.get("status") == "captured"]
    duplicate = round(sum(a * (captured.count(a) - 1) for a in set(captured)), 2)
    return {"charged_total": payment["total_charged"], "refunded_total": payment["total_refunded"],
            "net_paid": payment["net_paid"], "duplicate_charge_amount": duplicate}


def order_report(order: dict | None, payment: dict | None, inventory: dict | None) -> dict:
    o_ok, p_ok, i_ok = bool(order and order.get("ok")), bool(payment and payment.get("ok")), bool(inventory and inventory.get("ok"))
    status, unresolved, conflicts = "ok", [], []
    if not o_ok:
        status = _failure_status(order)
        unresolved.append(f"order record unavailable: {_err(order)}")
    if payment is not None and not p_ok:
        status = "tool_error" if status == "tool_error" else _failure_status(payment)
        unresolved.append(f"payment record unavailable: {_err(payment)}")
    if inventory is not None and not i_ok:
        status = "tool_error" if status == "tool_error" else _failure_status(inventory)
        unresolved.append(f"stock level unknown: check_inventory failed ({_err(inventory)})")
    item = order["item"] if o_ok else {}
    money = payment_numbers(payment) if p_ok else {}
    if o_ok and p_ok and abs(money["charged_total"] - order["total"]) > 0.01 and not money["duplicate_charge_amount"]:
        conflicts.append(f"order total ${order['total']:.2f} but the payment record shows ${money['charged_total']:.2f} captured; "
                         "rule: the payment record beats the order record for money")
    parts = []
    if o_ok:
        parts.append(f"Order {order['order_id']}: {item['name']} ({item['sku']}, {item['category']}) at ${item['price']:.2f}, status '{order['order_status']}'.")
    if p_ok:
        parts.append(f"Captured ${money['charged_total']:.2f}, refunded ${money['refunded_total']:.2f}"
                     + (f", including a duplicate charge of ${money['duplicate_charge_amount']:.2f}." if money["duplicate_charge_amount"] else "."))
    if i_ok:
        parts.append(f"{inventory['units_in_stock']} units in stock.")
    return {
        "summary": " ".join(parts) or "No order data could be read.",
        "status": status,
        "order_status": order["order_status"] if o_ok else "unknown",
        "category": item.get("category", "unknown"),
        "sku": item.get("sku", "unknown"),
        "item_name": item.get("name", "unknown"),
        "item_price": float(item.get("price", 0.0)),
        "order_total": float(order["total"]) if o_ok else 0.0,
        "payment_found": p_ok,
        "charged_total": money.get("charged_total", 0.0),
        "refunded_total": money.get("refunded_total", 0.0),
        "net_paid": money.get("net_paid", 0.0),
        "duplicate_charge_amount": money.get("duplicate_charge_amount", 0.0),
        "units_in_stock": inventory["units_in_stock"] if i_ok else None,
        "conflicts": conflicts,
        "unresolved": unresolved,
    }


def detect_conflicts(order: dict | None, shipping: dict | None) -> list[str]:
    """Compare the order finding with the shipping finding field by field.

    Rule: carrier data beats order status for delivery.
    """
    if not order or not shipping:
        return []
    order_status = str(order.get("order_status", "unknown")).lower()
    carrier_status = str(shipping.get("shipment_status", "unknown")).lower()
    if "unknown" in (order_status, carrier_status):
        return []
    clash = (
        (order_status == "delivered" and carrier_status in ("in_transit", "lost", "not_shipped"))
        or (order_status == "cancelled" and carrier_status in ("in_transit", "delivered"))
        or (order_status in ("processing", "not_shipped") and carrier_status == "delivered")
    )
    if not clash:
        return []
    scan = f", last scan {shipping['last_scan_date']}" if shipping.get("last_scan_date") else ""
    return [f"Order record says '{order_status}' but the carrier says '{carrier_status}'{scan}. "
            "Rule: carrier data beats order status for delivery, so the carrier status is used."]


def shipping_report(shipment: dict | None, order_facts: dict | None = None) -> dict:
    if not shipment or not shipment.get("ok"):
        return {
            "summary": f"Carrier status unknown: get_shipment_status failed ({_err(shipment)}).",
            "status": _failure_status(shipment), "shipment_status": "unknown", "carrier": "unknown",
            "last_scan_date": None, "delivery_date": None, "days_since_last_scan": None,
            "days_since_delivery": None, "proof_of_delivery": None, "conflicts": [],
            "unresolved": [f"shipment status unknown: get_shipment_status failed ({_err(shipment)})"],
        }
    facts = {
        "shipment_status": shipment["shipment_status"],
        "carrier": shipment.get("carrier") or "none",
        "last_scan_date": shipment.get("last_scan_date"),
        "delivery_date": shipment.get("delivery_date"),
        "days_since_last_scan": shipment.get("days_since_last_scan"),
        "days_since_delivery": shipment.get("days_since_delivery"),
        "proof_of_delivery": shipment.get("proof_of_delivery"),
    }
    conflicts = detect_conflicts(order_facts, facts) if order_facts else []
    if facts["shipment_status"] == "delivered":
        summary = f"{facts['carrier']} delivered the parcel on {facts['delivery_date']} ({facts['days_since_delivery']} days ago, proof: {facts['proof_of_delivery']})."
    elif facts["shipment_status"] == "in_transit":
        summary = f"{facts['carrier']} shows the parcel in transit; last scan {facts['last_scan_date']} ({facts['days_since_last_scan']} days ago)."
    else:
        summary = f"Carrier status '{facts['shipment_status']}'."
    return {"summary": summary, "status": "conflict" if conflicts else "ok", **facts, "conflicts": conflicts, "unresolved": []}


def _policy_base(issue_type: str) -> dict:
    return {"issue_type": issue_type, "return_window_days": None, "within_window": None, "high_value_limit": None,
            "exceeds_high_value_limit": None, "change_of_mind_returns": None, "stuck_in_transit_days": None,
            "allowed_decisions": [], "unresolved": []}


def policy_not_needed(issue_type: str) -> dict:
    return {**_policy_base(issue_type), "status": "ok", "rule_applied": "not_needed",
            "summary": f"'{issue_type}' is settled by the payment record; no return rule applies."}


def policy_missing(issue_type: str, missing: list[str]) -> dict:
    return {**_policy_base(issue_type), "status": "missing_input", "rule_applied": "not_evaluated",
            "summary": "The policy could not be applied because facts it needs are missing.", "unresolved": missing}


def policy_report(issue_type: str, order: dict | None, shipping: dict | None, policy: dict | None) -> dict:
    """Apply the return policy to the order and shipping facts."""
    if issue_type not in POLICY_ISSUES:
        return policy_not_needed(issue_type)
    if not order or order.get("category", "unknown") == "unknown":
        return policy_missing(issue_type, ["order category and item price unknown: the order finding is not available"])
    if not policy or not policy.get("ok"):
        out = policy_missing(issue_type, [f"return policy unavailable: get_return_policy failed ({_err(policy)})"])
        out["status"] = _failure_status(policy)
        return out
    window, limit = policy["return_window_days"], policy["high_value_limit"]
    stuck, com = policy["global_rules"]["stuck_in_transit_days"], policy["change_of_mind_returns"]
    price = float(order.get("item_price") or 0)
    base = {**_policy_base(issue_type), "return_window_days": window, "high_value_limit": limit,
            "exceeds_high_value_limit": price > limit, "change_of_mind_returns": com, "stuck_in_transit_days": stuck}
    ship_ok = bool(shipping) and shipping.get("shipment_status") not in (None, "unknown")
    category = order["category"]

    if issue_type in ("damaged", "wrong_item", "return_request"):
        days = shipping.get("days_since_delivery") if ship_ok else None
        if days is None:
            return {**base, "status": "missing_input", "rule_applied": "not_evaluated",
                    "summary": "The return window cannot be checked without a delivery date.",
                    "unresolved": [f"delivery date unknown: cannot check the {window}-day return window"]}
        within = days <= window
        base["within_window"] = within
        if issue_type == "return_request" and not com:
            rule, allowed, why = "no_change_of_mind_returns", ["deny"], f"{category} does not accept change-of-mind returns"
        elif not within:
            rule, allowed, why = "outside_return_window", ["deny"], f"reported {days} days after delivery; the {category} window is {window} days"
        elif base["exceeds_high_value_limit"]:
            rule, allowed, why = "high_value_review", ["escalate_to_human"], f"item price ${price:.2f} is above the ${limit:.2f} high-value limit"
        elif issue_type == "return_request":
            rule, allowed, why = "change_of_mind_return", ["refund"], f"within the {window}-day window ({days} days since delivery)"
        else:
            rule, allowed, why = "damaged_or_wrong_item", ["replacement", "refund"], f"within the {window}-day window ({days} days); replacement if in stock, else refund"
        return {**base, "status": "ok", "rule_applied": rule, "allowed_decisions": allowed, "summary": f"Rule {rule}: {why}."}

    # not_received
    if not ship_ok:
        return {**base, "status": "missing_input", "rule_applied": "not_evaluated",
                "summary": "The carrier status is unknown, so no delivery rule can be applied.",
                "unresolved": ["carrier status unknown: the shipping finding has no usable carrier data"]}
    status = shipping["shipment_status"]
    idle = shipping.get("days_since_last_scan") or 0
    if status == "delivered":
        rule, allowed, why = "delivered_but_not_received", ["escalate_to_human"], "the carrier shows a delivery the customer disputes"
    elif status == "lost" or (status == "in_transit" and idle >= stuck):
        if base["exceeds_high_value_limit"]:
            rule, allowed, why = "high_value_review", ["escalate_to_human"], f"item price ${price:.2f} is above the ${limit:.2f} high-value limit"
        else:
            rule, allowed, why = "stuck_in_transit", ["reship", "refund"], f"no carrier scan for {idle} days (threshold {stuck}); reship if in stock, else refund"
    elif status == "in_transit":
        rule, allowed, why = "in_transit_not_late", ["deny"], f"last scan {idle} days ago, below the {stuck}-day threshold"
    else:
        return {**base, "status": "missing_input", "rule_applied": "not_evaluated", "allowed_decisions": ["escalate_to_human"],
                "summary": f"Carrier status '{status}' does not match a delivery rule.",
                "unresolved": [f"carrier status '{status}' does not match the complaint"]}
    return {**base, "status": "ok", "rule_applied": rule, "allowed_decisions": allowed, "summary": f"Rule {rule}: {why}."}


# ---------------------------------------------------------------------------
# The decision: one function used by the single agent, the reviewer and the critic
# ---------------------------------------------------------------------------
def bundle_from_raw(case: dict, results: dict) -> dict:
    """Facts for one decision, built from raw tool outputs (single agent)."""
    issue = classify_issue(case["issue"])
    order = order_report(results.get("get_order"), results.get("get_payment_record"), results.get("check_inventory"))
    shipping = shipping_report(results.get("get_shipment_status"), order) if "get_shipment_status" in results else None
    policy = policy_report(issue, order, shipping, results.get("get_return_policy"))
    conflicts = order["conflicts"] + (shipping["conflicts"] if shipping else [])
    return {"order_id": case["order_id"], "issue_type": issue, "order": order, "shipping": shipping, "policy": policy,
            "conflicts": conflicts}


def bundle_from_findings(case: dict, findings: list, conflicts: list[str]) -> dict:
    """Facts for one decision, built from the specialists' findings (multi-agent)."""
    by_agent = {f.agent: f for f in findings}

    def facts(agent):
        f = by_agent.get(agent)
        if not f:
            return None
        return {**f.facts, "status": f.status, "unresolved": list(f.unresolved), "tools_ok": list(f.tools_ok)}

    order, shipping, policy = facts("order_analyst"), facts("shipping_analyst"), facts("policy_checker")
    issue = (policy or {}).get("issue_type") or classify_issue(case["issue"])
    return {"order_id": case["order_id"], "issue_type": issue, "order": order, "shipping": shipping, "policy": policy,
            "conflicts": list(conflicts)}


def evidence_lines(b: dict, tools: list[str]) -> list[str]:
    o, s, p, oid = b.get("order") or {}, b.get("shipping") or {}, b.get("policy") or {}, b["order_id"]
    lines = []
    for t in dict.fromkeys(tools):  # keep order, drop repeats
        if t == "get_order":
            lines.append(f"get_order: {oid} '{o.get('item_name')}' ({o.get('sku')}, {o.get('category')}) ${float(o.get('item_price') or 0):.2f}, order status '{o.get('order_status')}'")
        elif t == "get_payment_record":
            dup = o.get("duplicate_charge_amount") or 0
            lines.append(f"get_payment_record: captured ${float(o.get('charged_total') or 0):.2f}, refunded ${float(o.get('refunded_total') or 0):.2f}, "
                         f"net paid ${float(o.get('net_paid') or 0):.2f}" + (f", duplicate charge ${dup:.2f}" if dup else ""))
        elif t == "check_inventory":
            lines.append(f"check_inventory: {o.get('units_in_stock')} units of {o.get('sku')} in stock")
        elif t == "get_shipment_status":
            line = f"get_shipment_status: {s.get('carrier')} '{s.get('shipment_status')}', last scan {s.get('last_scan_date')}"
            if s.get("delivery_date"):
                line += f", delivered {s.get('delivery_date')} (proof: {s.get('proof_of_delivery')})"
            lines.append(line)
        elif t == "get_return_policy":
            limit = p.get("high_value_limit")
            lines.append(f"get_return_policy: {o.get('category')} window {p.get('return_window_days')} days, "
                         f"high-value limit ${float(limit or 0):.2f}, rule '{p.get('rule_applied')}'")
    return lines


def decide(b: dict) -> dict:
    """Apply the decision rules (prompts.DECISION_RULES) to a bundle of facts. Returns Decision fields."""
    issue = b["issue_type"]
    o, s, p = b.get("order") or {}, b.get("shipping") or {}, b.get("policy") or {}
    reasons: list[str] = []
    unresolved: list[str] = []
    cite: list[str] = []
    conflicts = list(dict.fromkeys(b.get("conflicts") or []))

    def out(decision: str, refund_amount: float | None = None) -> dict:
        return {"issue_type": issue, "decision": decision, "reasons": reasons, "evidence": evidence_lines(b, cite),
                "unresolved_conditions": list(dict.fromkeys(unresolved)), "conflicts_noted": conflicts,
                "refund_amount": refund_amount}

    def every_unresolved() -> list[str]:
        return [u for part in (o, s, p) for u in part.get("unresolved", [])]

    def escalate(why: str, missing: list[str] | None = None) -> dict:
        reasons.append(why)
        unresolved.extend(missing or every_unresolved() or [why])
        return out("escalate_to_human")

    # Rule A: never decide without the order itself.
    if o.get("order_status", "unknown") == "unknown":
        return escalate("The order record could not be read, so no rule can be applied.")
    cite.append("get_order")
    if conflicts:
        reasons.append("Sources disagree: carrier data is used for delivery and the payment record for money (see conflicts_noted).")

    # Rules F-H: payment-only issues.
    if issue in PAYMENT_ISSUES:
        if not o.get("payment_found"):
            return escalate("The payment record is missing, so what was charged or refunded cannot be confirmed.",
                            [u for u in every_unresolved() if "payment" in u.lower()] or ["payment record not found: charges and refunds cannot be confirmed"])
        cite.append("get_payment_record")
        net, price = float(o.get("net_paid") or 0), float(o.get("item_price") or 0)
        if issue == "duplicate_charge":
            dup = float(o.get("duplicate_charge_amount") or 0)
            if dup > 0:
                reasons.append(f"The payment record shows a duplicate captured charge of ${dup:.2f} (captured ${float(o['charged_total']):.2f} for a ${float(o['order_total']):.2f} order).")
                return out("refund", round(dup, 2))
            reasons.append("The payment record shows no duplicate charge.")
            return out("deny")
        if issue == "cancelled":
            if o["order_status"] == "cancelled":
                if net > 0:
                    if s.get("shipment_status") == "not_shipped":
                        cite.append("get_shipment_status")
                    reasons.append(f"The order was cancelled before shipping, but ${net:.2f} was captured and not refunded.")
                    return out("refund", round(net, 2))
                reasons.append("The order is cancelled and nothing was captured, so there is nothing to refund.")
                return out("deny")
            return escalate(f"The customer says the order was cancelled, but the order record says '{o['order_status']}'.")
        # refund_status
        if float(o.get("refunded_total") or 0) >= price - 0.01:
            reasons.append(f"The payment record already shows a refund of ${float(o['refunded_total']):.2f}.")
            return out("deny")
        if o["order_status"] == "returned":
            reasons.append("The order is marked returned and the payment record shows no refund yet.")
            return out("refund", round(min(price, net), 2))
        return escalate("No return is recorded for this order, so the refund request cannot be confirmed.")

    if issue not in POLICY_ISSUES:
        return escalate("The complaint does not match any written rule, so a person must review it.")

    # Rules B-E: goods issues need the policy evaluation.
    if p.get("status") != "ok" or p.get("rule_applied") in (None, "not_evaluated", "not_needed"):
        reason = "The return policy could not be applied to complete facts, so any decision would be a guess."
        if "tools_ok" not in o and "tools_ok" not in s:
            return escalate(reason)
        if "get_shipment_status" in s.get("tools_ok", []) and s.get("shipment_status") not in (None, "unknown"):
            cite.append("get_shipment_status")
        stock_needed = issue in ("damaged", "wrong_item") or (
            issue == "not_received" and s.get("shipment_status") in ("in_transit", "lost")
        )
        if stock_needed and "check_inventory" in o.get("tools_ok", []) and o.get("units_in_stock") is not None:
            cite.append("check_inventory")
        if p.get("status") == "missing_input" and p.get("rule_applied") == "not_evaluated":
            missing = []
            if "get_order" not in o.get("tools_ok", []) or o.get("category") in (None, "unknown"):
                missing.extend(o.get("unresolved", []) or ["order category and item price unknown: the order finding is not available"])
            if "get_shipment_status" not in s.get("tools_ok", []) or s.get("shipment_status") in (None, "unknown"):
                missing.extend(s.get("unresolved", []) or ["carrier data unknown: the shipping finding is not available"])
            missing.extend(u for u in p.get("unresolved", []) if "return policy" in u.lower())
            if not missing:
                missing.append("return policy was not evaluated because the policy checker lacked its required findings")
            return escalate(reason, missing)
        return escalate(reason)
    cite.append("get_return_policy")
    if s.get("shipment_status") not in (None, "unknown"):
        cite.append("get_shipment_status")
    rule, price = p["rule_applied"], float(o.get("item_price") or 0)

    if rule == "high_value_review":
        limit = float(p.get("high_value_limit") or 0)
        return escalate(f"The item price ${price:.2f} is above the ${limit:.2f} high-value limit for {o.get('category')}, so a person must approve any remedy.",
                        [f"human approval needed: item price ${price:.2f} exceeds the ${limit:.2f} high-value limit"])
    if rule == "outside_return_window":
        reasons.append(f"Reported {s.get('days_since_delivery')} days after delivery; the {o.get('category')} return window is {p.get('return_window_days')} days.")
        return out("deny")
    if rule == "no_change_of_mind_returns":
        reasons.append(f"The {o.get('category')} policy does not accept change-of-mind returns.")
        return out("deny")
    if rule == "delivered_but_not_received":
        reasons.append(f"The carrier reports delivery on {s.get('delivery_date')} with proof ({s.get('proof_of_delivery')}), but the customer says it never arrived.")
        return escalate("Delivery is disputed against carrier proof, so a person must investigate (carrier claim, address check).",
                        [f"delivery disputed: carrier shows delivered on {s.get('delivery_date')} with {s.get('proof_of_delivery')}; needs investigation"])
    if rule == "in_transit_not_late":
        wait = int(p.get("stuck_in_transit_days") or 0) - int(s.get("days_since_last_scan") or 0)
        reasons.append(f"The parcel was scanned {s.get('days_since_last_scan')} days ago, below the {p.get('stuck_in_transit_days')}-day threshold.")
        unresolved.append(f"re-check the carrier in {max(wait, 1)} days if nothing arrives")
        return out("deny")
    if rule == "change_of_mind_return":
        if not o.get("payment_found"):
            return escalate("The refund amount cannot be confirmed without the payment record.")
        cite.append("get_payment_record")
        reasons.append(f"Change-of-mind return within the {p.get('return_window_days')}-day window.")
        unresolved.append("issue the refund once the returned item is received")
        return out("refund", round(min(price, float(o.get("net_paid") or 0)), 2))
    if rule in ("damaged_or_wrong_item", "stuck_in_transit"):
        stock = o.get("units_in_stock")
        if stock is None:
            return escalate("Stock could not be checked, so replacement versus refund cannot be decided.",
                            [u for u in every_unresolved() if "stock" in u.lower()] or ["stock level unknown"])
        cite.append("check_inventory")
        if rule == "stuck_in_transit":
            reasons.append(f"The carrier's last scan was {s.get('days_since_last_scan')} days ago (threshold {p.get('stuck_in_transit_days')} days), so the parcel is treated as lost.")
        else:
            reasons.append(f"'{issue}' reported {s.get('days_since_delivery')} days after delivery, inside the {p.get('return_window_days')}-day window.")
        if stock > 0:
            remedy = "replacement" if rule == "damaged_or_wrong_item" else "reship"
            reasons.append(f"{stock} units of {o.get('sku')} are in stock, so the remedy is a {remedy}.")
            return out(remedy)
        if not o.get("payment_found"):
            return escalate("The item is out of stock and the refund amount cannot be confirmed without the payment record.")
        cite.append("get_payment_record")
        amount = round(min(price, float(o.get("net_paid") or 0)), 2)
        reasons.append(f"{o.get('sku')} is out of stock, so the customer is refunded the item price ${amount:.2f}.")
        return out("refund", amount)
    return escalate(f"No written rule covers policy rule '{rule}'.")


# ---------------------------------------------------------------------------
# The verifier
# ---------------------------------------------------------------------------
def cited_tools(evidence: list[str]) -> set[str]:
    text = " ".join(evidence)
    return {t for t in ("get_order", "get_payment_record", "check_inventory", "get_shipment_status", "get_return_policy") if t in text}


def guardrail_issues(rec, findings: list, conflicts: list[str], tool_calls: list[dict], order_id: str) -> list[str]:
    """Cheap code checks that run before the LLM critic. Each returns a plain-English problem."""
    issues = []
    succeeded = {c["tool"] for c in tool_calls if c["ok"]}
    if not rec.evidence:
        issues.append("No evidence is cited.")
    for t in sorted(cited_tools(rec.evidence) - succeeded):
        issues.append(f"Evidence cites {t}, but no successful {t} call exists in this run.")
    text = " ".join(rec.reasons + rec.evidence + rec.unresolved_conditions + rec.conflicts_noted)
    others = sorted(set(re.findall(r"\bO\d{4}\b", text)) - {order_id})
    if others:
        issues.append(f"Other order IDs appear in the recommendation: {', '.join(others)}.")
    weak = [f.agent for f in findings if f.status in ("tool_error", "missing_input")]
    if weak and not rec.unresolved_conditions:
        issues.append(f"{', '.join(weak)} reported missing or failed data, but no unresolved conditions are listed.")
    if conflicts and not rec.conflicts_noted:
        issues.append("Conflicting data was detected, but conflicts_noted is empty.")
    order = next((f.facts for f in findings if f.agent == "order_analyst"), {})
    if rec.decision in ("replacement", "reship"):
        stock = order.get("units_in_stock")
        if not stock or stock <= 0:
            issues.append(f"A {rec.decision} needs stock above zero, but units_in_stock is {stock}.")
    if rec.decision == "refund":
        if rec.refund_amount is None:
            issues.append("A refund needs a refund_amount.")
        elif order.get("payment_found") and rec.refund_amount > float(order.get("net_paid") or 0) + 0.01:
            issues.append(f"The refund ${rec.refund_amount:.2f} is more than the ${float(order.get('net_paid') or 0):.2f} paid.")
    return issues


def critic_review(b: dict, rec: dict) -> tuple[bool, list[str]]:
    """Scripted critic used offline: re-apply the rules to the findings and compare."""
    expected = decide(b)
    issues = []
    if rec.get("decision") != expected["decision"]:
        why = expected["reasons"][-1] if expected["reasons"] else ""
        issues.append(f"Policy check failed: the findings imply '{expected['decision']}', not '{rec.get('decision')}'. {why}")
    elif expected["decision"] == "refund" and abs(float(rec.get("refund_amount") or 0) - float(expected["refund_amount"] or 0)) > 0.01:
        issues.append(f"The refund amount should be ${float(expected['refund_amount']):.2f}.")
    if expected["unresolved_conditions"] and not rec.get("unresolved_conditions"):
        issues.append("Unresolved conditions are missing: " + "; ".join(expected["unresolved_conditions"]))
    return (not issues), issues


def select_workflow_mode(case: dict) -> str:
    """Automatically choose a workflow mode based on the customer issue and case faults."""
    issue_text = case.get("issue", "")
    issue_type = classify_issue(issue_text)
    faults = case.get("faults") or []

    # Faults or conflicts need dependency-aware multi-agent checks and verification
    if faults:
        return "hybrid"

    # Simple payment/order-status complaints can run efficiently with a single agent
    if issue_type in PAYMENT_ISSUES:
        return "single"

    # Multi-fact or policy-dependent cases benefit from parallel lookups + dependency wait
    return "hybrid"
