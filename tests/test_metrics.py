"""Check run accounting and exports across provider usage formats."""
import csv
import json
from types import SimpleNamespace

import pandas as pd
import pytest

import benchmark
import report
from grader import grade
from metrics import AgentCallbacks, RunRecorder
from run import run_case
from tools import get_case


@pytest.mark.parametrize(("normalized", "metadata", "result_usage", "expected"), [
    ({"input_tokens": 10, "output_tokens": 8}, {}, {"token_usage": {"prompt_tokens": 500}}, (10, 8)),
    (None, {"usage": {"prompt_tokens": 11, "completion_tokens": 7}}, {}, (11, 7)),
    ({"input_tokens": 12}, {"usage": {"prompt_tokens": 200}}, {"token_usage": {"completion_tokens": 6}}, (12, 6)),
    ({"input_tokens": 0}, {"token_usage": {"prompt_tokens": 100, "completion_tokens": 5}}, {}, (0, 5)),
    (None, {}, {"usage": {"prompt_tokens": 13, "completion_tokens": 4}}, (13, 4)),
    (None, {"usage": {"prompt_tokens": "unknown"}}, {}, (None, None)),
])
def test_token_fallback_precedence_preserves_zero_and_avoids_double_counting(normalized, metadata, result_usage, expected):
    rec = RunRecorder("test", "C01", "single", "offline", "teamflow-offline")
    callbacks = AgentCallbacks(rec, "test")
    message = SimpleNamespace(usage_metadata=normalized, response_metadata=metadata)
    generation = SimpleNamespace(message=message)
    response = SimpleNamespace(generations=[[generation, generation]], llm_output=result_usage)
    callbacks.on_chat_model_start(None, [], run_id="first")
    callbacks.on_llm_end(response, run_id="first")

    call, = rec.llm_calls
    assert (call["input_tokens"], call["output_tokens"]) == expected
    assert call["t0"] <= call["t1"]
    assert rec.totals([])["llm_calls_without_usage"] == int(None in expected)


@pytest.mark.parametrize(("provider", "model", "location", "expected"), [
    ("gemini", "vertexai/gemini-3.5-flash", "us-central1", 21.3015),
    ("gemini", "vertexai/gemini-3.5-flash", "global", 19.365),
    ("gemini", "vertexai/custom", "global", None),
    ("gemini", "gemini-3.5-flash", "us-central1", None),
    ("groq", "openai/gpt-oss-120b", "us-central1", 3),
    ("groq", "other-model", "us-central1", None),
    ("mistral", "mistral-small-latest", "global", 8),
    ("mistral", "other-model", "global", None),
    ("offline", "teamflow-offline", "us-central1", 0),
])
def test_cost_uses_only_matching_provider_model_location_and_cache(monkeypatch, provider, model, location, expected):
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", location)
    monkeypatch.delenv("PRICE_INPUT_PER_1M_USD", raising=False)
    monkeypatch.delenv("PRICE_OUTPUT_PER_1M_USD", raising=False)
    monkeypatch.setenv("TEAMFLOW_TOKEN_PRICES", '{"groq/openai/gpt-oss-120b":[1,1],"mistral/mistral-small-latest":[2,3]}')
    rec = RunRecorder("test", "C01", "single", provider, model)
    rec.add_llm_call("test", 1_000_000, 2_000_000, 0, 1, cached_input_tokens=100_000)
    assert rec.totals([])["est_cost_usd"] == expected


def test_live_cost_is_unknown_after_missing_usage_even_with_configured_price(monkeypatch):
    monkeypatch.setenv("TEAMFLOW_TOKEN_PRICES", '{"mistral/test":[1,2]}')
    rec = RunRecorder("test", "C01", "single", "mistral", "test")
    rec.add_llm_call("test", 10, 5, 0, 1)
    rec.add_llm_call("test", None, None, 1, 2, error="TimeoutError")
    totals = rec.totals([{"attempts": 3, "ok": False}, {"attempts": 1, "ok": True}])
    assert (totals["tool_calls"], totals["tool_attempts"], totals["tool_retries"], totals["tool_errors"]) == (2, 4, 2, 1)
    assert totals["total_tokens"] == 15 and totals["est_cost_usd"] is None


def test_csv_and_json_report_unknown_cost_and_preserve_offline_history(tmp_path):
    case = get_case("C11")
    out = run_case(case, "single", "offline", time_scale=0, save_trace=False, tag="test")
    path = tmp_path / "runs.csv"
    offline = benchmark.to_row(out)
    offline["est_cost_usd"] = 1.25  # simulate a previously exported offline row with the old Gemini estimate
    benchmark.append_row(path, offline)
    out.update(llm="mistral", model="custom")
    out["metrics"]["est_cost_usd"] = None
    benchmark.append_row(path, benchmark.to_row(out))

    with path.open(newline="", encoding="utf-8") as file:
        csv_rows = list(csv.DictReader(file))
    assert json.loads(json.dumps(out))["metrics"]["est_cost_usd"] is None
    assert csv_rows[1]["est_cost_usd"] == ""
    assert benchmark.done_keys(path, "test", True, "mistral", "another-model") == set()
    df = report.load(path, "test")
    assert df.loc[df["llm"] == "offline", "est_cost_usd"].item() == 0.0
    assert pd.isna(report.summarize(df).loc["single", "avg_cost_usd"])
    assert "| unknown |" in report.results_table(report.summarize(df))


def test_crash_is_not_graded_successful_even_if_fallback_matches_expected():
    case = get_case("C10")
    out = run_case(case, "single", "offline", time_scale=0, save_trace=False)
    assert out["grade"]["success"]
    out["crash"] = "RuntimeError"
    grade_result = grade(case, out)
    assert not grade_result["success"] and "workflow crashed" in grade_result["failure_reasons"]
