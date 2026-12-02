"""Schemas: provider compatibility and the 'nothing is executed' guarantee."""
import pytest
from pydantic import ValidationError

from schemas import Decision, OrderReport, PolicyReport, Recommendation, ShippingReport, VerifierReport
from tools import TOOL_NAMES, ToolEnv, get_case, make_tools


def test_gemini_accepts_every_tool_and_schema():
    """Converts the tools and output schemas to Gemini function declarations offline (no API call)."""
    from langchain_google_genai._function_utils import convert_to_genai_function_declarations

    tools = make_tools(ToolEnv(get_case("C01"), time_scale=0), "test", TOOL_NAMES)
    declared = convert_to_genai_function_declarations(tools + [OrderReport, ShippingReport, PolicyReport, Decision, VerifierReport])
    names = [f.name for f in declared[0].function_declarations]
    assert names == list(TOOL_NAMES) + ["OrderReport", "ShippingReport", "PolicyReport", "Decision", "VerifierReport"]


def test_recommendation_can_never_be_marked_executed():
    with pytest.raises(ValidationError):
        Recommendation(order_id="O1001", decision="refund", executed=True)


def test_decision_rejects_unknown_decisions():
    with pytest.raises(ValidationError):
        Decision(issue_type="damaged", decision="give_store_credit", reasons=[], evidence=[])
