"""Gemini provider selection and construction, without making network calls."""
import pytest

import llm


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
