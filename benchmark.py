"""Run modes x cases x repeats and append one row per run to results/runs.csv.

Examples:
    python benchmark.py --llm offline --tag offline-clean                 # 144 runs, about 3 minutes
    python benchmark.py --llm offline --tag offline-slips --slip-rate 0.3   # model makes mistakes 30% of the time
    python benchmark.py --llm gemini --tag live --sleep 4                   # the real benchmark
    python benchmark.py --llm gemini --tag live --resume                    # continue after a quota stop
    python benchmark.py --llm gemini --tag live --modes hybrid --cases C01,C08 --repeats 1   # one member's share

Modes are interleaved per case, so drift (rate limits, time of day) affects every mode equally.
Then run:  python report.py --tag <tag>
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from statistics import median

import config as cfg
from llm import model_label, resolve_llm
from run import run_case
from tools import get_case, load_cases

FIELDS = [
    "run_id", "started_at", "tag", "llm", "model", "mode", "verifier", "case_id", "repeat", "slip_rate", "time_scale",
    "success", "decision", "expected_decision", "decision_ok", "evidence_ok", "unresolved_ok", "conflict_ok", "amount_ok",
    "fault_case", "escalated", "latency_s", "wall_s", "llm_calls", "input_tokens", "output_tokens", "total_tokens",
    "handoff_tokens", "tool_calls", "tool_attempts", "tool_retries", "tool_errors", "verifier_rejections", "verifier_catch",
    "injected_slips", "agent_errors", "est_cost_usd", "failure_reasons", "crash", "trace_file",
]


def to_row(out: dict) -> dict:
    m, g, rec = out["metrics"], out["grade"] or {}, out["recommendation"]
    row = {
        "run_id": out["run_id"], "started_at": out["started_at"], "tag": out["tag"], "llm": out["llm"], "model": out["model"],
        "mode": out["mode"], "verifier": out["verifier"], "case_id": out["case_id"], "repeat": out["repeat"],
        "slip_rate": out["slip_rate"], "time_scale": out["time_scale"], "decision": rec["decision"],
        "escalated": rec["decision"] == "escalate_to_human", "failure_reasons": " | ".join(g.get("failure_reasons", [])),
        "crash": out.get("crash") or "", "trace_file": out.get("trace_file", ""),
    }
    for key in ("success", "expected_decision", "decision_ok", "evidence_ok", "unresolved_ok", "conflict_ok", "amount_ok", "fault_case"):
        row[key] = g.get(key)
    for key in ("latency_s", "wall_s", "llm_calls", "input_tokens", "output_tokens", "total_tokens", "handoff_tokens", "tool_calls",
                "tool_attempts", "tool_retries", "tool_errors", "verifier_rejections", "verifier_catch", "injected_slips",
                "agent_errors", "est_cost_usd"):
        row[key] = m[key]
    return row


def append_row(path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        writer.writerow(row)


def done_keys(path, tag: str, verifier_on: bool, provider: str, model: str) -> set:
    """Runs of this tag that already finished cleanly (for --resume)."""
    if not path.exists():
        return set()
    with open(path, encoding="utf-8") as f:
        return {(r["case_id"], r["mode"], int(r["repeat"])) for r in csv.DictReader(f)
                if r["tag"] == tag and r["llm"] == provider and r["model"] == model
                and r["agent_errors"] in ("0", "") and not r["crash"]
                and (r["mode"] == "single" or (r["verifier"] == "True") == verifier_on)}


def print_summary(rows: list[dict]) -> None:
    if not rows:
        return
    print("\n" + "=" * 92)
    print(f"{'mode':<12}{'runs':>6}{'success%':>10}{'median_lat_s':>14}{'avg_tokens':>12}{'avg_llm':>9}{'avg_tools':>11}{'rejections':>12}")
    for mode in cfg.MODES:
        rs = [r for r in rows if r["mode"] == mode]
        if not rs:
            continue
        lat = median(r["latency_s"] for r in rs)
        print(f"{mode:<12}{len(rs):>6}{100 * sum(bool(r['success']) for r in rs) / len(rs):>10.1f}{lat:>14.2f}"
              f"{sum(r['total_tokens'] for r in rs) / len(rs):>12,.0f}{sum(r['llm_calls'] for r in rs) / len(rs):>9.1f}"
              f"{sum(r['tool_calls'] for r in rs) / len(rs):>11.1f}{sum(r['verifier_rejections'] for r in rs):>12}")


def main(argv=None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Benchmark the four TeamFlow modes.")
    p.add_argument("--llm", default=None, help="auto (default), gemini, groq, mistral or offline")
    p.add_argument("--modes", default=",".join(cfg.MODES))
    p.add_argument("--cases", default="all", help="'all' or a comma list such as C01,C08")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--tag", default=None, help="experiment name stored in every row (default: the LLM name)")
    p.add_argument("--slip-rate", type=float, default=0.0, help="offline only: chance that a final decision draft is wrong")
    p.add_argument("--time-scale", type=float, default=None, help="offline only; default 0.25 offline, 1.0 live")
    p.add_argument("--sleep", type=float, default=0.0, help="seconds to wait between live runs (rate limits)")
    p.add_argument("--no-verifier", action="store_true", help="ablation: multi-agent modes without the verifier")
    p.add_argument("--resume", action="store_true", help="skip runs of this tag that already finished cleanly")
    p.add_argument("--max-agent-errors", type=int, default=5, help="stop after this many runs in a row with agent/API errors")
    p.add_argument("--csv", default=str(cfg.RUNS_CSV))
    p.add_argument("--no-traces", action="store_true")
    args = p.parse_args(argv)

    from pathlib import Path

    csv_path = Path(args.csv)
    llm = resolve_llm(args.llm)
    scale = args.time_scale if args.time_scale is not None else (0.25 if llm == "offline" else 1.0)
    cases = load_cases() if args.cases == "all" else [get_case(c.strip()) for c in args.cases.split(",")]
    modes = [m.strip() for m in args.modes.split(",")]
    if any(mode not in cfg.MODES for mode in modes):
        p.error(f"--modes accepts {', '.join(cfg.MODES)}")
    tag = args.tag or (llm + (f"-slips{int(args.slip_rate * 100)}" if args.slip_rate else ""))
    skip = done_keys(csv_path, tag, not args.no_verifier, llm, model_label(llm)) if args.resume else set()
    plan = [(r, c, m) for r in range(1, args.repeats + 1) for c in cases for m in modes if (c["case_id"], m, r) not in skip]

    print(f"[TeamFlow] tag={tag} llm={llm} runs={len(plan)} (skipping {len(skip)} done) time_scale={scale} -> {csv_path}")
    if llm == "offline":
        print("[TeamFlow] Offline scripted model: these numbers check the wiring, they are NOT real LLM results.")
    rows, error_streak = [], 0
    for n, (repeat, case, mode) in enumerate(plan, 1):
        out = run_case(case, mode, llm, slip_rate=args.slip_rate, time_scale=scale, with_verifier=not args.no_verifier,
                       repeat=repeat, tag=tag, save_trace=not args.no_traces)
        row = to_row(out)
        append_row(csv_path, row)
        rows.append(row)
        flag = "ok   " if row["success"] else "WRONG"
        extra = f"  [{row['failure_reasons']}]" if not row["success"] else ""
        print(f"[{n:>3}/{len(plan)}] r{repeat} {case['case_id']} {mode:<11}{row['decision']:<18}{flag} "
              f"{row['latency_s']:>6.2f}s {row['total_tokens']:>7,} tok{extra}")
        error_streak = error_streak + 1 if (row["agent_errors"] or row["crash"]) else 0
        if error_streak >= args.max_agent_errors:
            print(f"\n[TeamFlow] {error_streak} runs in a row had agent/API errors (quota or a wrong model ID?). "
                  f"Stopping. Fix it, then rerun with --resume.")
            break
        if args.sleep and llm != "offline" and n < len(plan):
            time.sleep(args.sleep)
    print_summary(rows)
    print(f"\nNext: python report.py --tag {tag}")


if __name__ == "__main__":
    main()
