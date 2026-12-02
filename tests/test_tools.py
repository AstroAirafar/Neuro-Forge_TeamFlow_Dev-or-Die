"""Simulated tools: data, day counts, fault injection, retries, and the order-ID guard."""
import json
from copy import deepcopy

from tools import ToolEnv, db, get_case


def env_for(case_id):
    return ToolEnv(get_case(case_id), time_scale=0)


def test_get_order_returns_item_facts():
    out = env_for("C01").call("get_order", {"order_id": "O1001"}, "test")
    assert out["ok"] and out["item"]["sku"] == "SKU-HP-200" and out["item"]["category"] == "electronics"


def test_shipment_day_counts_are_computed_by_the_tool():
    out = env_for("C02").call("get_shipment_status", {"order_id": "O1002"}, "test")
    assert out["shipment_status"] == "in_transit" and out["days_since_last_scan"] == 10


def test_transient_timeout_recovers_on_retry():
    env = env_for("C02")  # shipment times out once
    out = env.call("get_shipment_status", {"order_id": "O1002"}, "test")
    assert out["ok"] and env.calls[0]["attempts"] == 2 and "timeout" in env.calls[0]["errors"][0]


def test_persistent_timeout_returns_tool_error_instead_of_crashing():
    env = env_for("C09")  # shipment times out on every attempt
    out = env.call("get_shipment_status", {"order_id": "O1009"}, "test")
    assert out["ok"] is False and out["retryable"] is True and out["attempts"] == 3


def test_transient_service_error_recovers():
    env = env_for("C04")  # inventory fails once
    out = env.call("check_inventory", {"sku": "SKU-MUG-12"}, "test")
    assert out["ok"] and out["units_in_stock"] == 8 and env.calls[0]["attempts"] == 2


def test_conflicting_field_is_injected():
    out = env_for("C08").call("get_order", {"order_id": "O1008"}, "test")
    assert out["order_status"] == "delivered"  # the data file says "shipped"; the case injects a stale value


def test_missing_record_is_not_retried():
    env = env_for("C10")
    out = env.call("get_payment_record", {"order_id": "O1010"}, "test")
    assert out["ok"] is False and out["retryable"] is False and env.calls[0]["attempts"] == 1


def test_tools_refuse_another_order_id():
    out = env_for("C01").call("get_order", {"order_id": "O1002"}, "test")
    assert out["ok"] is False and "not the order in this case" in out["error"]


def test_payment_totals_and_duplicate_charge():
    out = env_for("C06").call("get_payment_record", {"order_id": "O1006"}, "test")
    assert out["total_charged"] == 49.98 and out["net_paid"] == 49.98


def test_tools_never_change_the_data():
    before = deepcopy(db())
    env = env_for("C08")
    for name, args in [("get_order", {"order_id": "O1008"}), ("get_payment_record", {"order_id": "O1008"}),
                       ("check_inventory", {"sku": "SKU-BLND-5"}), ("get_shipment_status", {"order_id": "O1008"}),
                       ("get_return_policy", {"category": "home_kitchen"})]:
        json.dumps(env.call(name, args, "test"))
    assert db() == before
