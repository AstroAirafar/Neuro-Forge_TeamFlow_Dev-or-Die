"""Streamlit end-to-end checks for the demo workflow and exports."""
import json
from pathlib import Path

from streamlit.testing.v1 import AppTest


def _app():
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    return AppTest.from_file(app_path, default_timeout=60).run()


def _case_option(app, case_id):
    return next(option for option in app.selectbox[2].options if option.startswith(case_id))


def _full_run_json(app):
    return next(json.loads(item.value) for item in app.get("json")
                if isinstance(item.value, str) and '"case_id"' in item.value)


def test_all_four_modes_show_comparison_metrics_and_json_exports():
    app = _app()
    app.selectbox[1].set_value("offline").run()
    app.radio[0].set_value("all four")
    app.selectbox[2].set_value(_case_option(app, "C11"))
    app.slider[1].set_value(0.1)
    app.button[0].click().run()

    assert not app.exception
    comparison = app.dataframe[0].value
    assert set(comparison["mode"]) == {"single", "sequential", "parallel", "hybrid"}
    assert comparison["decision"].tolist() == ["refund"] * 4
    assert comparison["correct"].all()
    assert {"coordination_tokens", "est_cost_usd"} <= set(comparison.columns)
    assert len([item for item in app.get("download_button")
                if item.label == "Download the full JSON output"]) == 4


def test_conflict_run_shows_specialist_handoffs_and_parallel_timeline():
    app = _app()
    app.selectbox[1].set_value("offline").run()
    app.radio[0].set_value("hybrid")
    app.selectbox[2].set_value(_case_option(app, "C08"))
    app.slider[1].set_value(0.1)
    app.button[0].click().run()

    assert not app.exception
    output = _full_run_json(app)
    assert output["recommendation"]["decision"] == "reship"
    assert output["recommendation"]["conflicts_noted"]
    assert output["metrics"]["handoff_tokens"] > 0
    assert any("Timeline" in item.value for item in app.get("markdown")
               if isinstance(item.value, str))
    labels = [item.label for item in app.get("expander")]
    assert any(label.startswith("order_analyst") for label in labels)
    assert any(label.startswith("shipping_analyst") for label in labels)
    assert any(label.startswith("policy_checker") for label in labels)


def test_custom_case_and_persistent_tool_failure_render_without_crashing():
    app = _app()
    app.selectbox[1].set_value("offline").run()
    app.selectbox[2].set_value(_case_option(app, "C09"))
    app.slider[1].set_value(0.1)
    app.button[0].click().run()
    assert not app.exception
    output = _full_run_json(app)
    assert output["recommendation"]["decision"] == "escalate_to_human"
    assert any("shipment status unknown" in condition.lower()
               for condition in output["unresolved_conditions"])

    app.toggle[0].set_value(True).run()
    assert not app.exception
    message = next(item for item in app.get("text_area") if item.label == "Customer message")
    message.set_value("My wool scarf arrived damaged.")
    app.button[0].click().run()

    assert not app.exception
    custom_output = _full_run_json(app)
    assert custom_output["case_id"] == "CUSTOM"
    assert custom_output["grade"] is None


def test_benchmark_tab_offers_filtered_csv_download():
    app = _app()

    assert any(item.label == "Download benchmark runs (CSV)"
               for item in app.get("download_button"))


def test_offline_rerun_enables_time_scale_and_preserves_hybrid_default(monkeypatch):
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "teamflow-test-project")
    app = _app()

    assert app.radio[0].value == "hybrid"
    assert app.slider[1].proto.disabled
    app.selectbox[1].set_value("offline").run()
    assert not app.slider[1].proto.disabled


def test_auto_runs_custom_payment_case_and_keeps_selection_in_result():
    app = _app()
    app.selectbox[1].set_value("offline").run()
    app.radio[0].set_value("auto")
    app.slider[1].set_value(0.1)
    app.toggle[0].set_value(True).run()
    app.text_area[0].set_value("I was charged twice for this order.")
    app.button[0].click().run()

    assert not app.exception
    output = _full_run_json(app)
    assert output["case_id"] == "CUSTOM" and output["mode"] == "single"
    app.radio[0].set_value("hybrid").run()
    assert any("auto-selected" in item.value for item in app.info)
