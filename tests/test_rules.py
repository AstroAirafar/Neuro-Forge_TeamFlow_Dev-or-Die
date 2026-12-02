"""The written rules, applied directly to raw tool data, must give every case's expected answer.

If this fails after you edit data/*.json or rules.py, the data and the expected answers disagree.
"""
import pytest

import rules
from tools import ToolEnv, load_cases

CASES = load_cases()
EXPECTED_TYPES = {"C01": "damaged", "C02": "not_received", "C03": "return_request", "C04": "wrong_item", "C05": "wrong_item",
                  "C06": "duplicate_charge", "C07": "not_received", "C08": "not_received", "C09": "not_received",
                  "C10": "refund_status", "C11": "cancelled", "C12": "damaged"}


@pytest.mark.parametrize("case", CASES, ids=[c["case_id"] for c in CASES])
def test_issue_classification(case):
    assert rules.classify_issue(case["issue"]) == EXPECTED_TYPES[case["case_id"]]


@pytest.mark.parametrize("case", CASES, ids=[c["case_id"] for c in CASES])
def test_rules_give_the_expected_decision(case):
    env = ToolEnv(case, time_scale=0)
    oid = case["order_id"]
    results = {name: env.call(name, {"order_id": oid}, "test") for name in ("get_order", "get_payment_record", "get_shipment_status")}
    if results["get_order"]["ok"]:
        item = results["get_order"]["item"]
        results["check_inventory"] = env.call("check_inventory", {"sku": item["sku"]}, "test")
        results["get_return_policy"] = env.call("get_return_policy", {"category": item["category"]}, "test")
    decision = rules.decide(rules.bundle_from_raw(case, results))
    expected = case["expected"]
    assert decision["decision"] == expected["decision"]
    assert set(expected["must_cite"]) <= rules.cited_tools(decision["evidence"])
    if expected["refund_amount"] is not None:
        assert decision["refund_amount"] == pytest.approx(expected["refund_amount"])
    if expected["must_note_conflict"]:
        assert decision["conflicts_noted"]


def test_detect_conflicts_uses_carrier_as_source_of_truth():
    found = rules.detect_conflicts({"order_status": "delivered"}, {"shipment_status": "in_transit", "last_scan_date": "2026-11-11"})
    assert found and "carrier data beats order status" in found[0]
    assert rules.detect_conflicts({"order_status": "shipped"}, {"shipment_status": "in_transit"}) == []
