"""Streamlit demo: pick a case and a mode, run it, and see the recommendation, the evidence,
the verifier loop, a timeline of the agents and the metrics.

    streamlit run app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import config as cfg
from llm import gemini_configured, groq_configured, mistral_configured, resolve_llm
from metrics import exception_label
from run import run_case
from tools import db, load_cases

st.set_page_config(page_title="TeamFlow", page_icon=":package:", layout="wide")

MODE_COLORS = {"single": "#2a78d6", "sequential": "#eb6834", "parallel": "#1baf7a", "hybrid": "#eda100"}
KIND_COLORS = {"agent": "#c9c8c1", "llm": "#2a78d6", "tool": "#eb6834"}
MODE_HELP = {
    "single": "One agent with all 5 tools and no verifier (baseline).",
    "sequential": "order -> shipping -> policy -> reviewer -> verifier, one at a time.",
    "parallel": "order, shipping and policy all start at once (the policy checker starts too early).",
    "hybrid": "order and shipping in parallel, then policy, reviewer, verifier.",
}


@st.cache_data
def all_cases() -> list[dict]:
    return load_cases()


def timeline(trace: dict) -> alt.Chart | None:
    scale = trace.get("time_scale") or 1.0
    factor = 1 / scale if 0 < scale < 1 else 1.0
    rows = []
    for e in trace.get("events", []):
        if e.get("kind") not in KIND_COLORS:
            continue
        label = e["name"]
        if e["kind"] == "llm":
            tokens_in, tokens_out = e.get("input_tokens"), e.get("output_tokens")
            label = "LLM call (usage unavailable)" if None in (tokens_in, tokens_out) else f"LLM call ({tokens_in:,} in / {tokens_out:,} out)"
        if e["kind"] == "tool":
            label += f" - {'ok' if e.get('ok') else 'FAILED'} after {e.get('attempts')} attempt(s)"
        rows.append({"agent": e["agent"], "kind": e["kind"], "start": e["t0"] * factor, "end": max(e["t1"], e["t0"] + 0.005) * factor, "what": label})
    if not rows:
        return None
    df = pd.DataFrame(rows)
    order = list(dict.fromkeys(df.sort_values("start")["agent"]))
    return alt.Chart(df).mark_bar(cornerRadius=3).encode(
        x=alt.X("start:Q", title="seconds since the run started"), x2="end:Q",
        y=alt.Y("agent:N", sort=order, title=None), yOffset=alt.YOffset("kind:N", sort=["agent", "llm", "tool"]),
        color=alt.Color("kind:N", scale=alt.Scale(domain=list(KIND_COLORS), range=list(KIND_COLORS.values())), title="span"),
        tooltip=["agent", "kind", "what", alt.Tooltip("start:Q", format=".2f"), alt.Tooltip("end:Q", format=".2f")],
    ).properties(height=max(160, 46 * len(order)))


def show_run(out: dict) -> None:
    rec, m, g = out["recommendation"], out["metrics"], out["grade"]
    auto_selected = " *(auto-selected)*" if out.get("requested_mode") == "auto" else ""
    st.info(f"Mode used: **{out['mode']}**{auto_selected}")

    cols = st.columns(7)
    cols[0].metric("Decision", rec["decision"].replace("_", " "))
    cols[1].metric("Expected", g["expected_decision"].replace("_", " ") if g else "n/a")
    cols[2].metric("Latency", f"{m['latency_s']:.2f} s", help=f"Elapsed wall time: {m['wall_s']:.2f} s. Offline latency is scaled to full speed.")
    cols[3].metric("Tokens", f"{m['total_tokens']:,}" + (" (partial)" if m.get("llm_calls_without_usage") else ""))
    cols[4].metric("Est. cost", "Unknown" if m["est_cost_usd"] is None else f"${m['est_cost_usd']:.8f}")
    cols[5].metric("LLM calls", m["llm_calls"])
    cols[6].metric("Tool calls", f"{m['tool_calls']} ({m['tool_attempts']} attempts)")
    if g:
        if g["success"]:
            st.success("Graded CORRECT: decision, evidence, unresolved conditions and conflicts all match.")
        else:
            st.error("Graded WRONG: " + "; ".join(g["failure_reasons"]))
    if out.get("crash"):
        st.warning(f"The run crashed and was recorded as an escalation: {out['crash']}")
    if rec.get("refund_amount"):
        st.write(f"**Refund amount:** ${rec['refund_amount']:.2f}  ·  nothing is executed (`executed: false`)")

    left, right = st.columns(2)
    with left:
        st.markdown("**Reasons**\n" + "\n".join(f"- {r}" for r in rec["reasons"]))
        st.markdown("**Evidence (supporting tool outputs)**\n" + ("\n".join(f"- `{e}`" for e in rec["evidence"]) or "- none"))
    with right:
        st.markdown("**Unresolved conditions**\n" + ("\n".join(f"- {u}" for u in rec["unresolved_conditions"]) or "- none"))
        st.markdown("**Conflicts noted**\n" + ("\n".join(f"- {c}" for c in rec["conflicts_noted"]) or "- none"))

    if out["verifier_history"]:
        st.markdown("**Verifier loop**")
        st.dataframe(pd.DataFrame(out["verifier_history"]), hide_index=True, width="stretch")

    trace = json.loads((cfg.ROOT / out["trace_file"]).read_text(encoding="utf-8")) if out.get("trace_file") else {}
    chart = timeline(trace)
    if chart is not None:
        st.markdown("**Timeline**: bars in the same time range ran in parallel")
        st.altair_chart(chart, width="stretch")

    if out["findings"]:
        st.markdown("**Hand-offs (findings)**: code stamps `order_id` and the raw tool outputs; the model writes `facts`")
        for f in out["findings"]:
            with st.expander(f"{f['agent']}  ·  status: {f['status']}  ·  {f['summary'][:110]}"):
                st.json({"order_id": f["order_id"], "status": f["status"], "facts": f["facts"], "unresolved": f["unresolved"],
                         "tools_ok": f["tools_ok"], "tools_failed": f["tools_failed"]})
                st.caption("Raw evidence captured by code")
                st.json(f["evidence"], expanded=False)
    with st.expander("Supporting tool outputs (every call, with attempts)"):
        st.dataframe(pd.DataFrame([{k: c[k] for k in ("tool", "agent", "ok", "attempts")} | {"output": json.dumps(c["output"])[:160]}
                                   for c in out["supporting_tool_outputs"]]), hide_index=True, width="stretch")
    with st.expander("Final JSON output"):
        st.json({k: out[k] for k in ("case_id", "mode", "llm", "recommendation", "unresolved_conditions", "metrics", "grade")})
    st.download_button("Download the full JSON output", json.dumps(trace | out, indent=2, default=str), file_name=f"{out['run_id']}.json",
                       key=f"dl-{out['run_id']}")


def graph_dot(mode: str) -> str:
    """DOT drawing of the real LangGraph graph (or of the single agent's model/tools loop)."""
    if mode == "single":
        from offline_llm import OfflineChatModel
        from single_agent import build_single_agent_graph

        gr = build_single_agent_graph(OfflineChatModel(time_scale=0)).get_graph()
    else:
        from graphs import build_graph

        gr = build_graph(mode).get_graph()
    lines = ["digraph G {", "rankdir=LR;", 'node [shape=box, style="rounded,filled", fillcolor="#f3f2ee", fontname="Helvetica", fontsize=11];']
    for node_id in gr.nodes:
        if node_id in ("__start__", "__end__"):
            lines.append(f'"{node_id}" [label="{node_id.strip("_")}", shape=oval, fillcolor="#ffffff"];')
    for e in gr.edges:
        style = "dashed" if e.conditional else "solid"
        label = f' label="{e.data}"' if e.data else ""
        lines.append(f'"{e.source}" -> "{e.target}" [style={style}{label}];')
    lines.append("}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("TeamFlow")
st.sidebar.caption("When one agent is not enough · PS4")
llm_choice = st.sidebar.selectbox("LLM", ["auto", "offline", "gemini", "groq", "mistral"],
                                  help="auto = Gemini when Vertex AI or a Google API key is configured, offline otherwise")
llm_name = resolve_llm(llm_choice)
provider_warning = None
if llm_name == "offline":
    st.sidebar.info("Offline scripted model: not a real LLM. It follows the written rules, so it shows the wiring and costs.")
    st.sidebar.caption("To use live Gemini, configure GOOGLE_API_KEY or Vertex AI project settings and local Application Default Credentials.")
elif llm_name == "gemini" and not gemini_configured():
    provider_warning = "Configure GOOGLE_API_KEY or Vertex AI with GOOGLE_CLOUD_PROJECT and Application Default Credentials."
elif llm_name == "groq" and not groq_configured():
    provider_warning = "Set GROQ_API_KEY to enable Groq runs."
elif llm_name == "mistral" and not mistral_configured():
    provider_warning = "Set MISTRAL_API_KEY to enable Mistral runs."
if provider_warning:
    st.sidebar.warning(provider_warning)
mode_choice = st.sidebar.radio(
    "Mode",
    ["hybrid", "sequential", "parallel", "single", "all four", "auto"], key="mode_choice",
    help="auto: pick workflow automatically from the case.\n\n" + "\n\n".join(f"{k}: {v}" for k, v in MODE_HELP.items()),
)
cases = all_cases()
labels = {f"{c['case_id']} · {c['scenario']}": c for c in cases}
case_label = st.sidebar.selectbox("Case", list(labels))
custom = st.sidebar.toggle("Type my own case instead")
case = labels[case_label]
if custom:
    order_ids = sorted(db()["orders"])
    order_id = st.sidebar.selectbox("Order", order_ids, index=order_ids.index("O1013"))
    issue = st.sidebar.text_area("Customer message", "My wool scarf arrived with a hole in it.")
    case = {"case_id": "CUSTOM", "order_id": order_id, "as_of": "2026-11-20", "issue": issue, "faults": [], "scenario": "custom"}
with st.sidebar.expander("Options"):
    verifier_on = st.toggle("Verifier on (multi-agent modes)", value=True)
    inject = st.toggle("Inject a model mistake in the first draft (offline)", value=False, disabled=llm_name != "offline")
    slip = st.slider("Model slip rate (offline)", 0.0, 1.0, 0.0, 0.05, disabled=llm_name != "offline" or inject)
    scale = st.slider("Time scale (offline; 1 = real time)", 0.1, 1.0, 1.0, 0.05, disabled=llm_name != "offline")
run_clicked = st.sidebar.button("Run", type="primary", width="stretch", disabled=bool(provider_warning))

tab_run, tab_arch, tab_bench = st.tabs(["Run a case", "Architecture", "Benchmark"])

with tab_run:
    st.subheader(f"{case['case_id']}: {case['issue']}")
    if not custom:
        st.caption(f"Order {case['order_id']} · as of {case['as_of']} · what makes it hard: {case['what_makes_it_hard']}"
                   + (f" · injected fault: {', '.join(f['tool'] + ' ' + f['type'] for f in case['faults'])}" if case["faults"] else ""))
    if run_clicked:
        modes = list(cfg.MODES) if mode_choice == "all four" else [mode_choice]
        outs = []
        with st.spinner(f"Running {', '.join(modes)} with {llm_name}..."):
            try:
                for mode in modes:
                    outs.append(run_case(case, mode, llm_name, slip_rate=slip, slip_mode="first" if inject else "random",
                                         time_scale=scale, with_verifier=verifier_on))
            except Exception as exc:
                st.error(f"Could not complete the run with {llm_name} ({exception_label(exc)}). Check the provider and local configuration.")
        st.session_state["outs"] = outs
    outs = st.session_state.get("outs")
    if not outs:
        st.info("Pick a case and a mode in the sidebar, then press Run. Try C11 in all four modes (a single agent wins), "
                "then C08 (conflicting data) and C09 (a tool that keeps timing out).")
    elif len(outs) == 1:
        show_run(outs[0])
    else:
        table = pd.DataFrame([{
            "mode": o["mode"], "decision": o["recommendation"]["decision"],
            "correct": None if o["grade"] is None else o["grade"]["success"], "latency_s": o["metrics"]["latency_s"],
            "tokens": o["metrics"]["total_tokens"], "llm_calls": o["metrics"]["llm_calls"], "tool_calls": o["metrics"]["tool_calls"],
            "coordination_tokens": o["metrics"]["handoff_tokens"], "est_cost_usd": o["metrics"]["est_cost_usd"],
            "verifier_rejections": o["metrics"]["verifier_rejections"]} for o in outs])
        st.dataframe(table, hide_index=True, width="stretch")
        base = alt.Chart(table).encode(x=alt.X("mode:N", sort=list(cfg.MODES), title=None), y=alt.Y("latency_s:Q", title="latency (s)"))
        bars = base.mark_bar(cornerRadiusEnd=4, size=26).encode(
            color=alt.Color("mode:N", scale=alt.Scale(domain=list(MODE_COLORS), range=list(MODE_COLORS.values())), legend=None),
            tooltip=["mode", "decision", "correct", "latency_s", "tokens", "llm_calls"])
        labels = base.mark_text(dy=-8).encode(text=alt.Text("latency_s:Q", format=".2f"))  # text stays in the theme's ink
        st.altair_chart((bars + labels).properties(height=220), width="stretch")
        for o in outs:
            with st.expander(f"{o['mode']}: {o['recommendation']['decision']}"):
                show_run(o)

with tab_arch:
    st.markdown("Same five agents, same tools and schemas in every multi-agent mode. **Only the edges change.** "
                "Dashed edges are conditional (the verifier loop).")
    for mode in ("single", "sequential", "parallel", "hybrid"):
        st.markdown(f"**{mode}**: {MODE_HELP[mode]}")
        st.graphviz_chart(graph_dot(mode), width="stretch")
    st.markdown("""
| Step | Needs | Runs in parallel with | Why |
| --- | --- | --- | --- |
| Order analyst | `order_id` | Shipping analyst | both look up by order ID only |
| Shipping analyst | `order_id` | Order analyst | the carrier is queried by order ID |
| `check_inventory` (inside the order analyst) | SKU from `get_order` | nothing | the SKU is known only after the order lookup |
| Policy checker | category + price (order), delivery date (shipping) | nothing | the window and the high-value limit need both branches |
| Resolution reviewer | all findings (+ verifier feedback) | nothing | a decision on partial evidence is a guess |
| Verifier | recommendation + findings | nothing | it checks the final answer |
""")

with tab_bench:
    if not cfg.RUNS_CSV.exists():
        st.info("No benchmark yet. Run `python benchmark.py --llm offline --tag offline-clean` (or `--llm gemini --tag live`).")
    else:
        import report

        tags = sorted(pd.read_csv(cfg.RUNS_CSV)["tag"].dropna().unique())
        tag = st.selectbox("Experiment tag", tags, index=tags.index("live") if "live" in tags else 0)
        df = report.load(cfg.RUNS_CSV, tag)
        if df["llm"].iloc[0] == "offline":
            st.warning("Offline scripted model: these numbers check the wiring and costs, not real LLM accuracy.")
        s = report.summarize(df)
        st.dataframe(s.round(2), width="stretch")
        st.download_button(
            "Download benchmark runs (CSV)",
            df.to_csv(index=False).encode("utf-8"),
            file_name=f"{tag}_runs.csv",
            mime="text/csv",
            key=f"download-benchmark-{tag}",
        )
        overview = cfg.CHARTS_DIR / f"{tag}_overview.png"
        if overview.exists():
            st.image(str(overview))
        else:
            st.caption(f"Run `python report.py --tag {tag}` to draw the charts.")
        st.markdown("**Success by case** (share of repeats graded correct)")
        st.dataframe(df.pivot_table(index="case_id", columns="mode", values="success", aggfunc="mean").reindex(columns=list(s.index)).round(2),
                     width="stretch")
