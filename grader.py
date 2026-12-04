"""Mark a run correct or incorrect against the expected answer in data/test_cases.json.

A run is a SUCCESS only if every check passes:
  decision_ok    - the decision matches the expected one
  evidence_ok    - every required tool is cited AND was really called successfully in this run
  unresolved_ok  - required unresolved conditions are listed (e.g. "shipment status unknown")
  conflict_ok    - the conflict is noted when the case has inconsistent data
  amount_ok      - the refund amount matches, when one is expected
  order_id_ok    - the recommendation is about the right order
  not_executed   - nothing was executed (always true by schema)
So the right decision for the wrong reason (missing evidence) still counts as a failure.
"""
from __future__ import annotations

import rules


def grade(case: dict, output: dict) -> dict | None:
    expected = case.get("expected")
    if not expected:  # a custom case typed by hand has no expected answer
        return None
    rec = output["recommendation"]
    cited = rules.cited_tools(rec["evidence"])
    succeeded = set(output["tools_succeeded"])
    missing_cites = [t for t in expected["must_cite"] if t not in cited or t not in succeeded]
    unresolved_text = " ".join(rec["unresolved_conditions"]).lower()
    missing_unresolved = [group for group in expected["must_list_unresolved"] if not any(k in unresolved_text for k in group)]
    want_amount = expected.get("refund_amount")
    checks = {
        "decision_ok": rec["decision"] == expected["decision"],
        "evidence_ok": not missing_cites,
        "unresolved_ok": not missing_unresolved,
        "conflict_ok": (not expected["must_note_conflict"]) or bool(rec["conflicts_noted"]),
        "amount_ok": want_amount is None or (rec.get("refund_amount") is not None and abs(rec["refund_amount"] - want_amount) <= 0.01),
        "order_id_ok": rec["order_id"] == case["order_id"],
        "not_executed": rec.get("executed") is False,
    }
    reasons = []
    if not checks["decision_ok"]:
        reasons.append(f"decision {rec['decision']} != expected {expected['decision']}")
    if missing_cites:
        reasons.append(f"missing evidence: {', '.join(missing_cites)}")
    if missing_unresolved:
        reasons.append(f"unresolved conditions do not mention: {' / '.join(g[0] for g in missing_unresolved)}")
    if not checks["conflict_ok"]:
        reasons.append("conflict not noted")
    if not checks["amount_ok"]:
        reasons.append(f"refund amount {rec.get('refund_amount')} != expected {want_amount}")
    if not checks["order_id_ok"]:
        reasons.append("wrong order_id")
    if not checks["not_executed"]:
        reasons.append("recommendation was marked executed")
    if output.get("crash"):
        reasons.append("workflow crashed")
    return {"success": all(checks.values()) and not output.get("crash"), **checks, "expected_decision": expected["decision"],
            "fault_case": bool(case.get("faults")), "failure_reasons": reasons}
