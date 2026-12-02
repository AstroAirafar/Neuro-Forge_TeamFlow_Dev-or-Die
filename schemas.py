"""Hand-off schemas: the contracts between agents.

Two kinds of models live here.

1. Report schemas the LLM fills in: OrderReport, ShippingReport, PolicyReport,
   Decision and VerifierReport. They use only strings, numbers, booleans, lists
   and enums, so every provider's structured output accepts them. They contain
   NO identifiers: the model never retypes an order ID.

2. Hand-off and output schemas filled by code: Finding and Recommendation.
   Code copies `order_id` from the case and the raw tool outputs from the tool
   log into them, so an identifier or a piece of evidence can never be lost or
   altered by the model.

Run `python schemas.py` to export every schema as JSON Schema into docs/schemas/.
"""
from __future__ import annotations

import json
from typing import Literal, Optional

from pydantic import BaseModel, Field

DecisionType = Literal["refund", "replacement", "reship", "deny", "escalate_to_human"]
Status = Literal["ok", "conflict", "tool_error", "missing_input"]
IssueType = Literal[
    "damaged", "wrong_item", "return_request", "not_received",
    "duplicate_charge", "cancelled", "refund_status", "other",
]
RuleApplied = Literal[
    "damaged_or_wrong_item", "outside_return_window", "high_value_review",
    "change_of_mind_return", "no_change_of_mind_returns", "delivered_but_not_received",
    "stuck_in_transit", "in_transit_not_late", "not_needed", "not_evaluated",
]


# ---------------------------------------------------------------------------
# 1. What the LLM fills in
# ---------------------------------------------------------------------------
class OrderReport(BaseModel):
    """Final answer of the order analyst: facts about the order, its payment and its stock."""

    summary: str = Field(description="One or two sentences on what the order, payment and stock show.")
    status: Status = Field(description="ok; conflict; tool_error if a tool failed; missing_input if a record or input is missing.")
    order_status: str = Field(description="Order status exactly as get_order returns it, or 'unknown'.")
    category: str = Field(description="Item category from get_order, or 'unknown'.")
    sku: str = Field(description="Item SKU from get_order, or 'unknown'.")
    item_name: str = Field(description="Item name from get_order, or 'unknown'.")
    item_price: float = Field(description="Item price in USD from get_order (0 if unknown).")
    order_total: float = Field(description="Order total in USD from get_order (0 if unknown).")
    payment_found: bool = Field(description="True only if get_payment_record returned a record.")
    charged_total: float = Field(0.0, description="total_charged from get_payment_record.")
    refunded_total: float = Field(0.0, description="total_refunded from get_payment_record.")
    net_paid: float = Field(0.0, description="net_paid from get_payment_record.")
    duplicate_charge_amount: float = Field(0.0, description="Sum of extra identical captured charges; 0 if there is no duplicate.")
    units_in_stock: Optional[int] = Field(None, description="From check_inventory; null if not checked or the tool failed.")
    conflicts: list[str] = Field(default_factory=list, description="Disagreements between sources, with both values.")
    unresolved: list[str] = Field(default_factory=list, description="Anything missing or failed, one item per line.")


class ShippingReport(BaseModel):
    """Final answer of the shipping analyst: where the parcel is, according to the carrier."""

    summary: str = Field(description="One or two sentences on where the parcel is.")
    status: Status = Field(description="ok; conflict; tool_error if the carrier lookup failed; missing_input if no record exists.")
    shipment_status: str = Field(description="Carrier status exactly as returned (delivered, in_transit, not_shipped, lost), or 'unknown' if the lookup failed.")
    carrier: str = Field("unknown", description="Carrier name, or 'unknown'.")
    last_scan_date: Optional[str] = Field(None, description="Date of the last carrier scan (YYYY-MM-DD).")
    delivery_date: Optional[str] = Field(None, description="Delivery date (YYYY-MM-DD), if delivered.")
    days_since_last_scan: Optional[int] = Field(None, description="Copied from the tool output.")
    days_since_delivery: Optional[int] = Field(None, description="Copied from the tool output.")
    proof_of_delivery: Optional[str] = Field(None, description="Signature or photo, if any.")
    conflicts: list[str] = Field(default_factory=list, description="Disagreements with the order finding, if one was given.")
    unresolved: list[str] = Field(default_factory=list, description="Anything missing or failed, one item per line.")


class PolicyReport(BaseModel):
    """Final answer of the policy checker: which return rule applies to these facts."""

    summary: str = Field(description="One or two sentences naming the rule and why it applies.")
    status: Status = Field(description="ok; tool_error if the policy lookup failed; missing_input if facts you need are missing.")
    issue_type: IssueType = Field(description="Type of the customer's complaint.")
    rule_applied: RuleApplied = Field(description="The policy rule that applies, not_needed for payment-only issues, not_evaluated if facts are missing.")
    return_window_days: Optional[int] = Field(None, description="From get_return_policy.")
    within_window: Optional[bool] = Field(None, description="days_since_delivery <= return_window_days; null if unknown.")
    high_value_limit: Optional[float] = Field(None, description="From get_return_policy.")
    exceeds_high_value_limit: Optional[bool] = Field(None, description="item_price > high_value_limit; null if unknown.")
    change_of_mind_returns: Optional[bool] = Field(None, description="From get_return_policy.")
    stuck_in_transit_days: Optional[int] = Field(None, description="From the policy's global rules.")
    allowed_decisions: list[DecisionType] = Field(default_factory=list, description="Decisions the rule allows.")
    unresolved: list[str] = Field(default_factory=list, description="Anything missing, one item per line.")


class Decision(BaseModel):
    """The final recommendation. Nothing is executed: a person or a downstream system acts on it."""

    issue_type: IssueType = Field(description="Type of the customer's complaint.")
    decision: DecisionType = Field(description="refund, replacement, reship, deny or escalate_to_human.")
    reasons: list[str] = Field(description="Short reasons; each names the fact and the rule it relies on.")
    evidence: list[str] = Field(description="One line per tool output relied on, starting with the tool name, e.g. 'get_shipment_status: in_transit, last scan 2026-11-11'.")
    unresolved_conditions: list[str] = Field(default_factory=list, description="Anything missing, failed or needing a human, one item per line.")
    conflicts_noted: list[str] = Field(default_factory=list, description="Each disagreement between sources: both values and the rule that settled it.")
    refund_amount: Optional[float] = Field(None, description="Required when decision is refund; never more than the net amount paid.")


class VerifierReport(BaseModel):
    """The verifier's verdict on a recommendation."""

    approved: bool = Field(description="True only if the decision follows the rules and the evidence.")
    issues: list[str] = Field(default_factory=list, description="One short sentence per problem; empty when approved.")


# ---------------------------------------------------------------------------
# 2. What code fills in
# ---------------------------------------------------------------------------
class Finding(BaseModel):
    """What every specialist hands off. Code fills order_id and evidence; the model fills facts."""

    agent: str
    order_id: str  # copied from the case by code, never by the model
    summary: str
    facts: dict = Field(default_factory=dict)  # the agent's typed report (OrderReport, ShippingReport, ...)
    evidence: dict = Field(default_factory=dict)  # tool name -> raw output, captured by code from the tool log
    status: Status = "ok"
    unresolved: list[str] = Field(default_factory=list)
    tools_ok: list[str] = Field(default_factory=list)
    tools_failed: list[str] = Field(default_factory=list)


class Recommendation(BaseModel):
    """The final output of every mode."""

    order_id: str  # copied from the case by code
    decision: DecisionType
    issue_type: IssueType = "other"
    reasons: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
    unresolved_conditions: list[str] = Field(default_factory=list)
    conflicts_noted: list[str] = Field(default_factory=list)
    refund_amount: Optional[float] = None
    produced_by: str = ""  # which agent wrote it
    attempt: int = 1  # 1 = first draft, 2-3 = after verifier feedback
    executed: Literal[False] = False  # always False: TeamFlow only recommends


def export_json_schemas() -> None:
    """Write every schema to docs/schemas/<Name>.json (for the submission docs)."""
    import config

    out = config.DOCS_DIR / "schemas"
    out.mkdir(parents=True, exist_ok=True)
    for model in (OrderReport, ShippingReport, PolicyReport, Decision, VerifierReport, Finding, Recommendation):
        path = out / f"{model.__name__}.json"
        path.write_text(json.dumps(model.model_json_schema(), indent=2), encoding="utf-8")
        print(f"wrote {path.relative_to(config.ROOT)}")


if __name__ == "__main__":
    export_json_schemas()
