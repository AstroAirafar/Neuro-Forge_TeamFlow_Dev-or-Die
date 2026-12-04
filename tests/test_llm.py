"""Provider selection, construction and tool round-trips with mocked remote responses."""
import json
from types import SimpleNamespace

import httpx
import pytest
from pydantic import BaseModel

import config as cfg
import llm
from agents import RunContext, run_agent
from metrics import RunRecorder
from tools import ToolEnv, get_case


def _remove_google_credentials(monkeypatch):
    for name in (
        "GOOGLE_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_GENAI_USE_VERTEXAI",
        "GOOGLE_CLOUD_PROJECT",
        "GOOGLE_CLOUD_LOCATION",
    ):
        monkeypatch.delenv(name, raising=False)


def test_auto_uses_vertex_when_a_project_is_configured(monkeypatch):
    _remove_google_credentials(monkeypatch)
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "teamflow-test-project")

    assert llm.resolve_llm("auto") == "gemini"
    assert llm.model_label("gemini").startswith("vertexai/")


def test_auto_prefers_offline_without_google_credentials(monkeypatch):
    _remove_google_credentials(monkeypatch)

    assert llm.resolve_llm("auto") == "offline"
    assert not llm.gemini_configured()


def test_gemini_configuration_requires_project_for_vertex(monkeypatch):
    _remove_google_credentials(monkeypatch)
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    assert not llm.gemini_configured()

    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "teamflow-test-project")
    assert llm.gemini_configured()


def test_gemini_configuration_accepts_developer_api_key(monkeypatch):
    _remove_google_credentials(monkeypatch)
    monkeypatch.setenv("GOOGLE_API_KEY", "local-test-placeholder")

    assert llm.gemini_configured()


def test_vertex_model_uses_project_location_and_adc(monkeypatch):
    _remove_google_credentials(monkeypatch)
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "teamflow-test-project")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
    captured = {}

    def fake_model(**kwargs):
        captured.update(kwargs)
        return object()

    import langchain_google_genai

    monkeypatch.setattr(langchain_google_genai, "ChatGoogleGenerativeAI", fake_model)

    assert llm.get_model("gemini") is not None
    assert captured["vertexai"] is True
    assert captured["project"] == "teamflow-test-project"
    assert captured["location"] == "us-central1"
    assert captured["max_retries"] == 4
    assert "api_key" not in captured


def test_vertex_requires_a_project_without_needing_an_api_key(monkeypatch):
    _remove_google_credentials(monkeypatch)
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    assert llm.resolve_llm("auto") == "offline"

    with pytest.raises(RuntimeError, match="GOOGLE_CLOUD_PROJECT is not set"):
        llm.get_model("gemini")


def test_developer_api_key_remains_supported(monkeypatch):
    _remove_google_credentials(monkeypatch)
    monkeypatch.setenv("GOOGLE_API_KEY", "local-test-placeholder")
    captured = {}

    def fake_model(**kwargs):
        captured.update(kwargs)
        return object()

    import langchain_google_genai

    monkeypatch.setattr(langchain_google_genai, "ChatGoogleGenerativeAI", fake_model)

    assert llm.get_model("gemini") is not None
    assert captured["api_key"] == "local-test-placeholder"
    assert captured["max_retries"] == 4
    assert "vertexai" not in captured


@pytest.mark.parametrize("provider", ["groq", "mistral"])
def test_api_providers_require_a_nonblank_key(monkeypatch, provider):
    env_var = f"{provider.upper()}_API_KEY"
    monkeypatch.setenv(env_var, "  ")
    assert not getattr(llm, f"{provider}_configured")()
    with pytest.raises(RuntimeError, match=env_var):
        llm.get_model(provider)


class CheckReport(BaseModel):
    verified: bool


@pytest.mark.parametrize("provider", ["gemini", "groq", "mistral"])
def test_real_adapters_handle_tools_and_typed_output_with_mocked_responses(monkeypatch, provider):
    case = get_case("C01")
    calls = []
    steps = iter([("get_order", {"order_id": case["order_id"]}), ("CheckReport", {"verified": True})])

    # Mock the transport only. LangChain still builds the tool payloads and parses both responses.
    if provider == "gemini":
        import google.auth
        from google.auth.credentials import AnonymousCredentials
        from google.genai.types import GenerateContentResponse

        monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
        monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "teamflow-test-project")
        monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
        monkeypatch.setattr(google.auth, "default", lambda *a, **kw: (AnonymousCredentials(), "teamflow-test-project"))
        model = llm.get_model(provider)

        def generate_content(self, *, model, contents, config):
            calls.append((model, contents, config))
            tool, args = next(steps)
            return GenerateContentResponse.model_validate({
                "candidates": [{"content": {"role": "model", "parts": [{"function_call": {"name": tool, "args": args}}]},
                                "finish_reason": "STOP"}],
                "usage_metadata": {"prompt_token_count": 10, "candidates_token_count": 3,
                                   "thoughts_token_count": 2, "total_token_count": 15},
            })

        monkeypatch.setattr(type(model.client.models), "generate_content", generate_content)
    else:
        monkeypatch.setenv(f"{provider.upper()}_API_KEY", "local-test-placeholder")
        model = llm.get_model(provider)

        def create(**request):
            calls.append((request["model"], request["messages"], request["tools"]))
            tool, args = next(steps)
            return {"choices": [{"message": {"role": "assistant", "content": None,
                                            "tool_calls": [{"id": "Abc123Def", "type": "function",
                                                            "function": {"name": tool, "arguments": json.dumps(args)}}]},
                                 "finish_reason": "tool_calls"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}

        if provider == "groq":
            monkeypatch.setattr(model.client, "create", create)
        else:
            def post(*, url, json):
                return httpx.Response(200, json=create(**json), request=httpx.Request("POST", f"https://example.test{url}"))

            monkeypatch.setattr(model.client, "post", post)

    monkeypatch.delenv("TEAMFLOW_TOKEN_PRICES", raising=False)
    recorder = RunRecorder("test", case["case_id"], "single", provider, llm.model_label(provider))
    env = ToolEnv(case, recorder, time_scale=0)
    report, error = run_agent(RunContext(case, model, env, recorder), "test", "Check the order.",
                              ["get_order"], CheckReport, f"Look up {case['order_id']} and report that it was verified.")

    assert report == CheckReport(verified=True) and error is None
    expected_model = getattr(cfg, f"{provider.upper()}_MODEL")
    assert len(calls) == 2 and all(name.rsplit("/", 1)[-1] == expected_model.rsplit("/", 1)[-1] for name, _, _ in calls)
    assert all(bound_tools for _, _, bound_tools in calls)
    assert any(call["ok"] and call["tool"] == "get_order" for call in env.calls)
    totals = recorder.totals(env.calls)
    assert (totals["llm_calls"], totals["input_tokens"], totals["output_tokens"], totals["tool_calls"]) == (2, 20, 10, 1)
    assert totals["llm_calls_without_usage"] == 0


def test_agent_exhausts_model_timeouts_and_keeps_error_payload_out_of_trace(monkeypatch):
    case = get_case("C01")
    model = llm.get_model("offline", time_scale=0)
    recorder = RunRecorder("test", case["case_id"], "single", "offline", "teamflow-offline")
    env = ToolEnv(case, recorder, time_scale=0)

    def fail(*args, **kwargs):
        raise TimeoutError("sensitive upstream payload")

    monkeypatch.setattr(type(model), "_generate", fail)
    report, error = run_agent(RunContext(case, model, env, recorder), "test", "Check the order.", [], CheckReport, "Check.")

    assert (report, error) == (None, "TimeoutError")
    assert [e["attempt"] for e in recorder.events if e["kind"] == "error"] == list(range(1, cfg.AGENT_MAX_ATTEMPTS + 1))
    assert recorder.totals(env.calls)["llm_calls_without_usage"] == cfg.AGENT_MAX_ATTEMPTS
    assert "sensitive upstream payload" not in str(recorder.trace_events())


def test_mistral_auth_failure_records_status_and_removes_response_body(monkeypatch):
    monkeypatch.setenv("MISTRAL_API_KEY", "local-test-placeholder")
    model = llm.get_model("mistral")
    case = get_case("C01")
    recorder = RunRecorder("test", case["case_id"], "single", "mistral", llm.model_label("mistral"))
    env = ToolEnv(case, recorder, time_scale=0)

    def post(*, url, json):
        return httpx.Response(401, text="sensitive upstream payload", request=httpx.Request("POST", f"https://example.test{url}"))

    monkeypatch.setattr(model.client, "post", post)
    report, error = run_agent(RunContext(case, model, env, recorder), "test", "Check the order.", [], CheckReport, "Check.")

    assert (report, error) == (None, "MistralAIAuthenticationError (HTTP 401)")
    assert recorder.totals(env.calls)["llm_calls"] == cfg.AGENT_MAX_ATTEMPTS
    assert recorder.totals(env.calls)["est_cost_usd"] is None
    assert "sensitive upstream payload" not in str(recorder.trace_events())


def test_agent_retries_invalid_report_and_returns_expected_type(monkeypatch):
    case = get_case("C01")
    recorder = RunRecorder("test", case["case_id"], "single", "offline", "teamflow-offline")
    env = ToolEnv(case, recorder, time_scale=0)
    responses = iter([{"verified": True}, CheckReport(verified=True)])
    monkeypatch.setattr("agents.create_agent", lambda *a, **kw: SimpleNamespace(
        invoke=lambda *a, **kw: {"structured_response": next(responses)}))

    report, error = run_agent(RunContext(case, object(), env, recorder), "test", "Check.", [], CheckReport, "Check.")
    assert (report, error) == (CheckReport(verified=True), None)
    assert [event["attempt"] for event in recorder.events] == [1]
