"""Turn results/runs.csv into a summary table, charts and the benchmark report.

    python report.py --tag offline-clean --also offline-slips
    python report.py --tag live --also offline-slips

Writes:
    results/summary_<tag>.csv           one row per mode
    results/charts/<tag>_*.png          success, latency, tokens, tool calls, per-case success
    docs/benchmark_report.md            the 4-6 page report (use --out to change)

Every number in the report comes from the CSV, so rerunning the benchmark and
this script updates the whole report.
"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

import config as cfg  # noqa: E402
from tools import load_cases  # noqa: E402

# Categorical slots 1-4 of the validated default palette, one fixed colour per mode in every chart.
MODE_COLORS = {"single": "#2a78d6", "sequential": "#eb6834", "parallel": "#1baf7a", "hybrid": "#eda100"}
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3de", "#fcfcfb"
BOOL_COLS = ["success", "decision_ok", "evidence_ok", "unresolved_ok", "conflict_ok", "amount_ok", "fault_case",
             "escalated", "verifier", "verifier_catch"]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load(csv_path: Path, tag: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df[df["tag"] == tag].copy()
    if df.empty:
        tags = sorted(pd.read_csv(csv_path)["tag"].dropna().unique())
        sys.exit(f"No runs with tag '{tag}' in {csv_path}. Tags found: {tags}")
    for col in BOOL_COLS:
        df[col] = df[col].astype(str).str.lower().eq("true")
    df["est_cost_usd"] = pd.to_numeric(df["est_cost_usd"], errors="coerce")
    df.loc[df["llm"] == "offline", "est_cost_usd"] = 0.0  # older exports used Gemini rates for offline runs
    # A --resume rerun replaces an earlier failed run of the same key: keep the last one.
    return df.drop_duplicates(subset=["llm", "model", "case_id", "mode", "repeat", "verifier"], keep="last")


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("mode")
    s = pd.DataFrame({
        "runs": g.size(),
        "success_pct": g["success"].mean() * 100,
        "decision_accuracy_pct": g["decision_ok"].mean() * 100,
        "median_latency_s": g["latency_s"].median(),
        "p90_latency_s": g["latency_s"].quantile(0.9),
        "avg_tokens": g["total_tokens"].mean(),
        "avg_input_tokens": g["input_tokens"].mean(),
        "avg_output_tokens": g["output_tokens"].mean(),
        "avg_handoff_tokens": g["handoff_tokens"].mean(),
        "avg_llm_calls": g["llm_calls"].mean(),
        "avg_tool_calls": g["tool_calls"].mean(),
        "avg_tool_retries": g["tool_retries"].mean(),
        "recovery_pct": df[df["fault_case"]].groupby("mode")["success"].mean() * 100,
        "verifier_rejections": g["verifier_rejections"].sum(),
        "verifier_catches": g["verifier_catch"].sum(),
        "escalation_pct": g["escalated"].mean() * 100,
        # wrong AND not escalated: the answers a customer would actually receive wrongly
        "silent_wrong_answers": (~df["decision_ok"] & ~df["escalated"]).groupby(df["mode"]).sum(),
        "agent_errors": g["agent_errors"].sum(),
        "avg_cost_usd": g["est_cost_usd"].mean().where(g["est_cost_usd"].count() == g.size()),
    })
    if "single" in set(df["mode"]):  # coordination overhead vs the single agent on the same case and repeat
        keys = ["llm", "model", "case_id", "repeat"]
        base = df[df["mode"] == "single"][keys + ["total_tokens", "llm_calls"]]
        for mode in s.index:
            j = df[df["mode"] == mode].merge(base, on=keys, suffixes=("", "_single"))
            for metric, column in (("total_tokens", "token_overhead_pct"), ("llm_calls", "llm_call_overhead_pct")):
                baseline = j[f"{metric}_single"].replace(0, float("nan"))
                s.loc[mode, column] = ((j[metric] / baseline) - 1).mean() * 100
    return s.reindex([m for m in cfg.MODES if m in s.index])


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def _style(ax, title: str, subtitle: str) -> None:
    ax.set_title(f"{title}\n", loc="left", fontsize=12, fontweight="bold", color=INK)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color=INK_2)
    ax.yaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_2, length=0, labelsize=10)
    ax.set_facecolor(SURFACE)


def bar(ax, s: pd.DataFrame, col: str, title: str, subtitle: str, fmt: str) -> None:
    modes = list(s.index)
    values = [float(v) for v in s[col]]
    ax.bar(range(len(modes)), values, width=0.42, color=[MODE_COLORS[m] for m in modes], zorder=2)
    top = max(values) if max(values) > 0 else 1
    for i, v in enumerate(values):  # every bar carries its value (contrast relief for light hues)
        ax.text(i, v + top * 0.02, fmt.format(v), ha="center", va="bottom", fontsize=10, color=INK)
    ax.set_xticks(range(len(modes)), modes)
    if col == "success_pct":  # a percentage axis stops at 100
        ax.set_ylim(0, 112)
        ax.set_yticks(range(0, 101, 20))
    else:
        ax.set_ylim(0, top * 1.2)
    if top >= 10_000:  # compact ticks once the axis reaches 10,000
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:.0f}K" if v else "0"))
    _style(ax, title, subtitle)


def make_charts(df: pd.DataFrame, s: pd.DataFrame, tag: str) -> dict:
    cfg.CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    specs = [
        ("success", "success_pct", "Task success", "% of runs graded correct", "{:.0f}%"),
        ("latency", "median_latency_s", "Median latency", "seconds per case", "{:.1f}s"),
        ("tokens", "avg_tokens", "Tokens per case", "input + output, mean", "{:,.0f}"),
        ("tools", "avg_tool_calls", "Tool calls per case", "mean, retries not counted", "{:.1f}"),
    ]
    paths = {}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), facecolor=SURFACE)
    for ax, (key, col, title, sub, fmt) in zip(axes.flat, specs):
        bar(ax, s, col, title, sub, fmt)
        one, a1 = plt.subplots(figsize=(5.6, 3.8), facecolor=SURFACE)
        bar(a1, s, col, title, sub, fmt)
        one.tight_layout()
        p = cfg.CHARTS_DIR / f"{tag}_{key}.png"
        one.savefig(p, dpi=150, facecolor=SURFACE)
        plt.close(one)
        paths[key] = p
    fig.tight_layout(h_pad=2.5)
    paths["overview"] = cfg.CHARTS_DIR / f"{tag}_overview.png"
    fig.savefig(paths["overview"], dpi=150, facecolor=SURFACE)
    plt.close(fig)

    # Per-case success: one sequential blue ramp, 0% = surface-light, 100% = dark blue.
    matrix = df.pivot_table(index="case_id", columns="mode", values="success", aggfunc="mean").reindex(columns=list(s.index)) * 100
    fig, ax = plt.subplots(figsize=(7.2, 6.2), facecolor=SURFACE)
    ax.imshow(matrix.values, cmap=LinearSegmentedColormap.from_list("blue", ["#f3f2ee", "#86b6ef", "#1c5cab"]),
              vmin=0, vmax=100, aspect="auto")
    for (i, j), v in pd.DataFrame(matrix.values).stack().items():
        ax.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=9, color="white" if v >= 60 else INK)
    ax.set_xticks(range(len(matrix.columns)), matrix.columns)
    ax.set_yticks(range(len(matrix.index)), matrix.index)
    ax.tick_params(colors=INK_2, length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title("Success by case and mode\n", loc="left", fontsize=12, fontweight="bold", color=INK)
    ax.text(0, 1.02, "% of repeats graded correct", transform=ax.transAxes, fontsize=9, color=INK_2)
    fig.tight_layout()
    paths["per_case"] = cfg.CHARTS_DIR / f"{tag}_per_case.png"
    fig.savefig(paths["per_case"], dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return paths


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def _pct(v) -> str:
    return "-" if pd.isna(v) else f"{v:.0f}%"


def _signed_pct(v) -> str:
    return "-" if pd.isna(v) else f"{v:+.0f}%"


def results_table(s: pd.DataFrame) -> str:
    head = ("| Mode | Success | Silent wrong answers | Median latency (s) | Avg tokens | Avg LLM calls | Avg tool calls "
            "| Recovery (fault cases) | Verifier rejections / catches | Token overhead vs single | Est. cost per 1,000 cases |\n"
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    rows = [f"| {m} | {_pct(r.success_pct)} | {int(r.silent_wrong_answers)} of {int(r.runs)} | {r.median_latency_s:.2f} "
            f"| {r.avg_tokens:,.0f} | {r.avg_llm_calls:.1f} | {r.avg_tool_calls:.1f} | {_pct(r.recovery_pct)} "
            f"| {int(r.verifier_rejections)} / {int(r.verifier_catches)} | {_signed_pct(r.get('token_overhead_pct'))} "
            f"| {'unknown' if pd.isna(r.avg_cost_usd) else f'${r.avg_cost_usd * 1000:.2f}'} |" for m, r in s.iterrows()]
    return "\n".join([head, *rows])


def per_case_table(df: pd.DataFrame, modes: list[str], cases: dict) -> str:
    head = "| Case | Scenario | Expected | " + " | ".join(modes) + " |\n| --- | --- | --- | " + " | ".join("---" for _ in modes) + " |"
    rows = []
    for cid, grp in df.groupby("case_id"):
        cells = []
        for m in modes:
            g = grp[grp["mode"] == m]
            cells.append("-" if g.empty else f"{int(g['success'].sum())}/{len(g)}")
        rows.append(f"| {cid} | {cases[cid]['scenario']} | {cases[cid]['expected']['decision']} | " + " | ".join(cells) + " |")
    return "\n".join([head, *rows])


def case_compare(df: pd.DataFrame, case_id: str, cases: dict, modes=("single", "sequential", "parallel", "hybrid")) -> str:
    head = "| Mode | Success | Median latency (s) | Avg tokens | Avg LLM calls | Avg tool calls | Conflict noted |\n| --- | --- | --- | --- | --- | --- | --- |"
    wants_conflict = cases[case_id]["expected"]["must_note_conflict"]
    rows = []
    for m in modes:
        g = df[(df["case_id"] == case_id) & (df["mode"] == m)]
        if g.empty:
            continue
        noted = ("yes" if g["conflict_ok"].all() else "no") if wants_conflict else "n/a"
        rows.append(f"| {m} | {int(g['success'].sum())}/{len(g)} | {g['latency_s'].median():.2f} | {g['total_tokens'].mean():,.0f} "
                    f"| {g['llm_calls'].mean():.1f} | {g['tool_calls'].mean():.1f} | {noted} |")
    return "\n".join([head, *rows])


def fault_table(df: pd.DataFrame, modes: list[str], cases: dict) -> str:
    head = "| Case | Injected fault | Expected | " + " | ".join(modes) + " |\n| --- | --- | --- | " + " | ".join("---" for _ in modes) + " |"
    rows = []
    for cid in sorted(df[df["fault_case"]]["case_id"].unique()):
        fault = "; ".join(f"{f['tool']} {f['type']}" + (" on every attempt" if f.get("times") == "all" else
                                                         f" x{f['times']}" if "times" in f else "") for f in cases[cid]["faults"])
        cells = []
        for m in modes:
            g = df[(df["case_id"] == cid) & (df["mode"] == m)]
            retries = round(g["tool_retries"].mean()) if not g.empty else 0
            cells.append("-" if g.empty else f"{int(g['success'].sum())}/{len(g)}, {retries} {'retry' if retries == 1 else 'retries'}")
        rows.append(f"| {cid} | {fault} | {cases[cid]['expected']['decision']} | " + " | ".join(cells) + " |")
    return "\n".join([head, *rows])


def verdict(s: pd.DataFrame) -> list[str]:
    out = []
    if {"single", "hybrid"} <= set(s.index):
        single, hybrid = s.loc["single"], s.loc["hybrid"]
        gain = hybrid.success_pct - single.success_pct
        tok = hybrid.avg_tokens / single.avg_tokens
        lat = hybrid.median_latency_s / single.median_latency_s
        if gain > 5:
            out.append(f"Hybrid raised task success by {gain:.0f} points ({single.success_pct:.0f}% to {hybrid.success_pct:.0f}%) "
                       f"for {tok:.1f}x the tokens and {lat:.1f}x the median latency of the single agent.")
        elif gain >= -5:
            out.append(f"Hybrid matched the single agent's task success ({hybrid.success_pct:.0f}% vs {single.success_pct:.0f}%) "
                       f"but used {tok:.1f}x the tokens and {lat:.1f}x the median latency, so on this run the single agent is good enough.")
        else:
            out.append(f"Hybrid scored {-gain:.0f} points below the single agent ({hybrid.success_pct:.0f}% vs {single.success_pct:.0f}%) "
                       f"while using {tok:.1f}x the tokens: inspect its failures before trusting the team.")
    if {"sequential", "hybrid"} <= set(s.index):
        seq, hyb = s.loc["sequential"], s.loc["hybrid"]
        saved = 100 * (1 - hyb.median_latency_s / seq.median_latency_s)
        if saved > 0:
            out.append(f"Hybrid was {saved:.0f}% faster than sequential ({hyb.median_latency_s:.1f}s vs {seq.median_latency_s:.1f}s "
                       f"median) with the same agents, because the order and shipping lookups overlap.")
        else:
            out.append(f"Hybrid was not faster than sequential ({hyb.median_latency_s:.1f}s vs {seq.median_latency_s:.1f}s median): "
                       f"check the traces for agents that waited on rate limits.")
    if {"parallel", "hybrid"} <= set(s.index):
        par, hyb = s.loc["parallel"], s.loc["hybrid"]
        multi = s.drop(index="single", errors="ignore")
        fastest = multi["median_latency_s"].idxmin() == "parallel"
        out.append(f"Parallel {'was the fastest multi-agent mode' if fastest else 'took'} ({par.median_latency_s:.1f}s median) "
                   f"but reached {par.success_pct:.0f}% success against hybrid's {hyb.success_pct:.0f}%: its policy checker "
                   f"starts before the order and shipping facts exist, so cases that need the policy lack it.")
    return out


def write_report(tag: str, df: pd.DataFrame, s: pd.DataFrame, charts: dict, also: list[tuple[str, pd.DataFrame, pd.DataFrame]], out_path: Path) -> None:
    cases = {c["case_id"]: c for c in load_cases()}
    modes = list(s.index)
    providers = ", ".join(f"{llm} ({model})" for llm, model in df[["llm", "model"]].drop_duplicates().itertuples(index=False, name=None))
    repeats = int(df["repeat"].max())
    rel = lambda p: Path("..") / p.relative_to(cfg.ROOT)  # noqa: E731  (paths relative to docs/)
    offline = df["llm"].eq("offline").all()
    slip = float(df["slip_rate"].max())
    md = [f"# TeamFlow benchmark report: `{tag}`", ""]
    if offline:
        md += ["> **Backend: offline scripted model (`teamflow-offline`), not a real LLM.** These numbers check the wiring, "
               "the dependency handling, the fallback rules and the cost structure of each mode. They say nothing about how "
               "accurate a real LLM is. Configure Gemini credentials and obtain explicit approval before starting the full "
               "144-run live benchmark; see `PROJECT_STATUS.md` for the current gate." +
               (f" This run injects model slips at a rate of {slip:.0%}." if slip else ""), ""]
    md += [f"Generated {date.today().isoformat()} from {len(df)} runs across {len(modes)} modes and "
           f"{df['case_id'].nunique()} cases (up to {repeats} repeats). Providers and models: {providers}. "
           "Cost estimates come from the exported run rows. A mode's average cost is unknown if any of its runs lack an estimate.", ""]

    md += ["## 1. Problem and approach", "",
           "An online retailer receives order-exception cases (damaged or wrong items, late parcels, double charges, refunds). "
           "Each case needs up to five checks: order, payment, stock, shipment and return policy. We resolve the same 12 cases "
           "four ways, with the same model, tools, data and output schema, and grade every run against an expected decision "
           "and the evidence it must cite. Tools are simulated: nothing is ever refunded or changed.", ""]

    md += ["## 2. Architectures", "",
           "Full diagrams, roles and schemas: [architecture.md](architecture.md), [agents.md](agents.md), "
           "[tools_and_schemas.md](tools_and_schemas.md).", "",
           "| Mode | Wiring | Why |", "| --- | --- | --- |",
           "| single | one agent, all 5 tools, no verifier | baseline |",
           "| sequential | order -> shipping -> policy -> reviewer -> verifier | safe, slowest |",
           "| parallel | order, shipping and policy start together -> reviewer -> verifier | fastest; breaks the policy dependency |",
           "| hybrid | (order and shipping in parallel) -> policy -> reviewer -> verifier | parallel only where it is safe |", "",
           "Order and shipping lookups need only the order ID, so they can safely overlap. The policy checker needs the category "
           "and price (order) and the delivery date (shipping), so it must wait for both. The reviewer and the verifier need "
           "everything before them.", ""]

    md += ["## 3. Results", "", results_table(s), "",
           f"![Overview]({rel(charts['overview']).as_posix()})", "",
           "Silent wrong answers = wrong decisions that were not escalated, so a customer would receive them. Recovery = share "
           "of runs on the five fault-injection cases (C02, C04, C08, C09, C10) that still ended correct and honest. A verifier "
           "catch = a rejected draft that was then fixed and graded correct. Token overhead = extra tokens compared with the "
           "single agent on the same case and repeat.", "",
           f"![Per-case success]({rel(charts['per_case']).as_posix()})", "",
           per_case_table(df, modes, cases), ""]

    md += ["## 4. When is one agent enough, and when does the team pay off?", "",
           "**C11, a cancelled order that was charged, is where a single agent should win.** Two lookups settle it, so every "
           "extra agent is pure coordination overhead:", "", case_compare(df, "C11", cases), "",
           "**C08 has conflicting data:** the order record says delivered, but the carrier says in transit with no scan for 9 "
           "days. The defensible resolution is to apply the written source-of-truth rule (carrier data beats order status), "
           "treat the parcel as stuck, reship, and record the conflict:", "", case_compare(df, "C08", cases), ""]
    for other_tag, odf, os_ in also:
        if {"single", "hybrid"} <= set(os_.index):
            md += [f"**Experiment `{other_tag}`** ({len(odf)} runs, model slip rate {float(odf['slip_rate'].max()):.0%}):", "",
                   results_table(os_), "",
                   f"When the model makes mistakes, the single agent's success is {os_.loc['single', 'success_pct']:.0f}% with "
                   f"{int(os_.loc['single', 'silent_wrong_answers'])} silent wrong answers, while hybrid's is "
                   f"{os_.loc['hybrid', 'success_pct']:.0f}% with {int(os_.loc['hybrid', 'silent_wrong_answers'])}, thanks to "
                   f"{int(os_.loc['hybrid', 'verifier_catches'])} verifier catches. Every slip is the same paired draft in both "
                   f"modes (same seed per case and repeat). This is the measurable value of a separate verifier: it turns silent "
                   f"wrong answers into fixed ones or, after three bad drafts, honest escalations. C08 in this experiment:", "",
                   case_compare(odf, "C08", cases), ""]

    md += ["## 5. Reliability", "", "Fault-injection cases (successes / runs, mean tool retries per run):", "",
           fault_table(df, modes, cases), "",
           "| Situation | Rule in code |", "| --- | --- |",
           "| Tool error or timeout (> 1.0 s) | retry up to 3 attempts with 0.2 s / 0.4 s backoff (`tools.py`) |",
           "| Tool still failing | finding status `tool_error`, listed as unresolved; escalate if the decision depends on it |",
           "| Two tools disagree | carrier beats order status for delivery; payment record beats order record for money; conflict noted |",
           "| Two agents disagree | reviewer states both views and the rule; verifier checks the conflict is noted |",
           "| Verifier rejects | back to the reviewer with reasons, at most 2 times, then escalate (`graphs.py`) |",
           "| Missing evidence | never guess: escalate and list what is missing |",
           "| Agent crash or invalid JSON | retry the agent once, then a fallback escalation |", "",
           f"Verifier: {int(s['verifier_rejections'].sum())} rejections and {int(s['verifier_catches'].sum())} catches in this run. "
           f"Agent/API errors recorded: {int(s['agent_errors'].sum())}. Every run has a JSON trace in `results/traces/` "
           "(agents, tool attempts, LLM calls with tokens, verifier verdicts).", ""]

    md += ["## 6. Conclusion", "", *[f"- {line}" for line in verdict(s)], ""]
    if offline:
        md += ["- These are offline numbers: the scripted model never makes a mistake unless one is injected, so they show "
               "the cost structure of each mode, not its accuracy. The live Gemini run decides the recommendation.", ""]
    md += ["**Recommendation for the retailer:** route simple, single-source cases (cancellations, duplicate charges) to the "
           "single agent, and use the hybrid team with its verifier where the evidence is spread over several systems or "
           "can conflict. Check this against the live numbers above before submitting.", ""]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(md), encoding="utf-8")


def main(argv=None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Summarise a benchmark tag into tables, charts and a report.")
    p.add_argument("--tag", required=True)
    p.add_argument("--also", default="", help="comma list of other tags to summarise in the report (e.g. offline-slips)")
    p.add_argument("--csv", default=str(cfg.RUNS_CSV))
    p.add_argument("--out", default=str(cfg.DOCS_DIR / "benchmark_report.md"))
    args = p.parse_args(argv)

    csv_path = Path(args.csv)
    df = load(csv_path, args.tag)
    s = summarize(df)
    cfg.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    s.round(3).to_csv(cfg.RESULTS_DIR / f"summary_{args.tag}.csv")
    charts = make_charts(df, s, args.tag)
    also = []
    for other in [t.strip() for t in args.also.split(",") if t.strip()]:
        odf = load(csv_path, other)
        os_ = summarize(odf)
        os_.round(3).to_csv(cfg.RESULTS_DIR / f"summary_{other}.csv")
        also.append((other, odf, os_))
    write_report(args.tag, df, s, charts, also, Path(args.out))
    print(s[["runs", "success_pct", "median_latency_s", "avg_tokens", "avg_llm_calls", "avg_tool_calls", "recovery_pct",
             "verifier_catches"]].round(2).to_string())
    print(f"\nwrote {Path(args.out).relative_to(cfg.ROOT) if Path(args.out).is_relative_to(cfg.ROOT) else args.out}, "
          f"results/summary_{args.tag}.csv and {len(charts)} charts in results/charts/")


if __name__ == "__main__":
    main()
