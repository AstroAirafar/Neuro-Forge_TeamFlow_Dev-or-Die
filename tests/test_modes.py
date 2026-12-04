"""End to end, offline: every mode on every case, dependency handling, the verifier loop and hand-off integrity.

This is Gate 2 of the plan ("all 4 modes run on all 12 cases without crashing") as an automated test.
"""
import pytest

import config as cfg
from rules import cited_tools
from run import run_case
from tools import get_case, load_cases

CASES = load_cases()
PARALLEL_EXPECTED_SUCCESS = {"C06", "C07", "C09", "C10", "C11"}


def run(case_id, mode, **kw):
    return run_case(get_case(case_id), mode, "offline", time_scale=0, save_trace=False, **kw)


@pytest.mark.parametrize("mode", cfg.MODES)
@pytest.mark.parametrize("case", CASES, ids=[c["case_id"] for c in CASES])
def test_every_mode_runs_every_case(case, mode):
    out = run(case["case_id"], mode)
    assert out["crash"] is None and out["metrics"]["agent_errors"] == 0
    rec = out["recommendation"]
    assert rec["order_id"] == case["order_id"] and rec["executed"] is False
    assert all(f["order_id"] == case["order_id"] for f in out["findings"])  # IDs survive every hand-off
    if mode in ("single", "sequential", "hybrid"):
        assert out["grade"]["success"], out["grade"]["failure_reasons"]
    else:  # parallel: the policy checker starts before the facts it needs exist
        assert out["grade"]["success"] == (case["case_id"] in PARALLEL_EXPECTED_SUCCESS)


def test_parallel_policy_checker_reports_missing_input_instead_of_guessing():
    out = run("C01", "parallel")
    policy = next(f for f in out["findings"] if f["agent"] == "policy_checker")
    assert policy["status"] == "missing_input" and "get_return_policy" not in out["tools_succeeded"]
    assert out["recommendation"]["decision"] == "escalate_to_human"


def test_parallel_c08_preserves_available_evidence_without_claiming_it_is_missing():
    out = run("C08", "parallel")

    assert {"get_order", "get_shipment_status", "check_inventory"} <= cited_tools(out["recommendation"]["evidence"])
    assert "get_return_policy" not in cited_tools(out["recommendation"]["evidence"])
    assert not any("order category and item price unknown" in item or "carrier data unknown" in item
                   for item in out["recommendation"]["unresolved_conditions"])
    assert any("return policy was not evaluated" in item
               for item in out["recommendation"]["unresolved_conditions"])
    assert out["recommendation"]["decision"] == "escalate_to_human"
    assert not out["grade"]["success"]
    assert out["grade"]["failure_reasons"] == [
        "decision escalate_to_human != expected reship",
        "missing evidence: get_return_policy",
    ]


def test_hybrid_runs_order_and_shipping_at_the_same_time():
    out = run_case(get_case("C01"), "hybrid", "offline", time_scale=0.05, save_trace=True)
    import json

    events = json.loads((cfg.ROOT / out["trace_file"]).read_text(encoding="utf-8"))["events"]
    spans = {e["agent"]: e for e in events if e["kind"] == "agent"}
    order, ship, policy = spans["order_analyst"], spans["shipping_analyst"], spans["policy_checker"]
    assert order["t0"] < ship["t1"] and ship["t0"] < order["t1"]  # overlap = parallel
    assert policy["t0"] >= max(order["t1"], ship["t1"]) - 0.01  # fan-in: waits for both
    (cfg.ROOT / out["trace_file"]).unlink()


def test_sequential_shipping_analyst_flags_the_conflict_itself():
    out = run("C08", "sequential")
    shipping = next(f for f in out["findings"] if f["agent"] == "shipping_analyst")
    assert shipping["status"] == "conflict" and out["recommendation"]["conflicts_noted"]


def test_verifier_catches_an_injected_mistake_and_single_agent_does_not():
    hybrid = run("C08", "hybrid", slip_mode="first")
    assert hybrid["grade"]["success"] and hybrid["metrics"]["verifier_rejections"] == 1 and hybrid["metrics"]["verifier_catch"]
    single = run("C08", "single", slip_mode="first")
    assert not single["grade"]["success"]


def test_injected_mistake_demo_matches_each_architecture():
    single = run("C08", "single", slip_mode="first")
    sequential = run("C08", "sequential", slip_mode="first")
    parallel = run("C08", "parallel", slip_mode="first")
    hybrid = run("C08", "hybrid", slip_mode="first")

    assert not single["grade"]["success"] and not single["verifier_history"]
    assert sequential["grade"]["success"] and sequential["metrics"]["verifier_catch"]
    assert hybrid["grade"]["success"] and hybrid["metrics"]["verifier_catch"]
    assert parallel["metrics"]["verifier_rejections"] == 1
    assert parallel["recommendation"]["decision"] == "escalate_to_human"
    assert not parallel["grade"]["success"]


def test_verifier_escalates_after_two_retries():
    out = run("C01", "hybrid", slip_rate=1.0)
    outcomes = [h["outcome"] for h in out["verifier_history"]]
    assert outcomes == ["sent_back", "sent_back", "escalated"]
    assert out["recommendation"]["decision"] == "escalate_to_human"


def test_failed_tool_is_listed_as_unresolved():
    out = run("C09", "hybrid")
    assert any("shipment" in u for u in out["recommendation"]["unresolved_conditions"])
    shipping = next(f for f in out["findings"] if f["agent"] == "shipping_analyst")
    assert shipping["status"] == "tool_error" and shipping["tools_failed"] == ["get_shipment_status"]


def test_no_verifier_ablation_skips_the_verifier():
    out = run("C01", "hybrid", with_verifier=False)
    assert out["verifier_history"] == [] and out["grade"]["success"]


def test_custom_case_without_expected_answer():
    case = {"case_id": "CUSTOM", "order_id": "O1013", "as_of": "2026-11-20", "issue": "My wool scarf arrived damaged.", "faults": []}
    out = run_case(case, "hybrid", "offline", time_scale=0, save_trace=False)
    assert out["grade"] is None and out["recommendation"]["decision"] == "replacement"


@pytest.mark.parametrize(("case_id", "mode"), [
    ("C06", "single"), ("C11", "single"), ("C01", "hybrid"), ("C08", "hybrid"), ("C09", "hybrid"),
])
def test_auto_routes_dataset_cases(case_id, mode):
    out = run(case_id, "auto")
    assert out["requested_mode"] == "auto" and out["mode"] == mode
    assert out["grade"]["success"] and out["verifier"] == (mode == "hybrid")


@pytest.mark.parametrize(("issue", "faults", "mode"), [
    ("I was charged twice.", [], "single"),
    ("I was charged twice.", [{"tool": "get_payment_record", "type": "timeout"}], "hybrid"),
    ("My order arrived damaged.", [], "hybrid"),
    ("Can you help?", [], "hybrid"),
    (None, [], "hybrid"),
])
def test_auto_routes_custom_issues(issue, faults, mode):
    from rules import select_workflow_mode

    assert select_workflow_mode({"issue": issue, "faults": faults}) == mode
