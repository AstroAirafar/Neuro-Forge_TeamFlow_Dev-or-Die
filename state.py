"""Shared LangGraph state for the multi-agent modes.

Every node reads this state and returns only the keys it changes.
`findings` and `history` use `operator.add` as a reducer, so agents running in
parallel can append to them in the same step without overwriting each other.
"""
import operator
from typing import Annotated, TypedDict

from schemas import Finding, Recommendation


class CaseState(TypedDict, total=False):
    case_id: str
    order_id: str  # set once from the case; agents never retype it
    issue: str
    as_of: str
    findings: Annotated[list[Finding], operator.add]  # parallel agents append safely
    conflicts: list[str]  # found by code where the branches merge
    recommendation: Recommendation
    verifier_ok: bool
    verifier_feedback: list[str]
    retries: int  # how many times the verifier sent the decision back
    history: Annotated[list[dict], operator.add]  # one entry per verifier verdict


def initial_state(case: dict) -> CaseState:
    return CaseState(
        case_id=case["case_id"],
        order_id=case["order_id"],
        issue=case["issue"],
        as_of=case["as_of"],
        findings=[],
        conflicts=[],
        verifier_ok=False,
        verifier_feedback=[],
        retries=0,
        history=[],
    )
