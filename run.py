"""Run one case in one mode (or all modes) and print the recommendation and its metrics.

Examples:
    python run.py --mode hybrid --case C07
    python run.py --mode all --case C11                 # all four modes side by side
    python run.py --mode hybrid --case C08 --inject-mistake   # offline: first draft is wrong, watch the verifier
    python run.py --mode single --order O1013 --issue "My scarf arrived with a hole in it."
    python run.py --mode hybrid --case C09 --json       # full JSON output

--llm auto (default) uses Gemini when Vertex AI or a Google API key is configured and the offline model otherwise.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
import zlib
from datetime import datetime

import config as cfg
from agents import RunContext
from grader import grade
from graphs import build_graph
from llm import get_model, model_label, resolve_llm
from metrics import RunRecorder, exception_label
from rules import select_workflow_mode
from single_agent import run_single
from state import initial_state
from tools import ToolEnv, get_case, load_cases


def run_case(case: dict, mode: str = "hybrid", llm: str | None = None, *, slip_rate: float = 0.0, slip_mode: str = "random",
             time_scale: float | None = None, with_verifier: bool = True, repeat: int = 1, tag: str = "",
             save_trace: bool = True) -> dict:
    """Run one case in one mode and return the final JSON output (recommendation + evidence + metrics + grade)."""
    requested_mode = mode
    if mode == "auto":
        mode = select_workflow_mode(case)
    elif mode not in cfg.MODES:
        raise ValueError(f"Unknown workflow mode {mode!r}")
    llm_name = resolve_llm(llm)
    scale = cfg.TIME_SCALE if time_scale is None else time_scale
    if llm_name != "offline":
        scale = 1.0  # a real model's latency cannot be scaled, so tools run in real time too
    seed = zlib.crc32(f"{case['case_id']}|{repeat}".encode())  # same seed for every mode: paired comparison
    model = get_model(llm_name, slip_rate=slip_rate, slip_mode=slip_mode, seed=seed, time_scale=scale)
    run_id = f"{case['case_id']}-{mode}-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}"
    recorder = RunRecorder(run_id, case["case_id"], mode, llm_name, model_label(llm_name))
    env = ToolEnv(case, recorder, scale)
    ctx = RunContext(case=case, model=model, env=env, recorder=recorder)

    started = datetime.now().isoformat(timespec="seconds")
    t0 = time.perf_counter()
    crash = None
    try:
        if mode == "single":
            final = run_single(ctx)
        else:
            graph = build_graph(mode, with_verifier)
            final = graph.invoke(initial_state(case), config={
                "configurable": {"ctx": ctx}, "recursion_limit": cfg.GRAPH_RECURSION_LIMIT,
                "run_name": f"{case['case_id']}-{mode}", "tags": [mode, case["case_id"], llm_name]})
    except Exception as exc:  # a crash must not stop a benchmark: record it as an escalation
        from agents import fallback_recommendation

        crash = exception_label(exc)
        final = {"recommendation": fallback_recommendation(case, crash, mode, 1), "findings": [], "conflicts": [], "history": []}
    wall = time.perf_counter() - t0

    rec = final["recommendation"]
    history = final.get("history", [])
    calls = env.calls
    latency = wall / scale if 0 < scale < 1 else wall
    output = {
        "run_id": run_id, "started_at": started, "tag": tag, "case_id": case["case_id"], "order_id": case["order_id"],
        "issue": case["issue"], "mode": mode, "llm": llm_name, "model": model_label(llm_name),
        "verifier": mode != "single" and with_verifier, "repeat": repeat, "slip_rate": slip_rate, "slip_mode": slip_mode,
        "time_scale": scale,
        "recommendation": rec.model_dump(),
        "supporting_tool_outputs": [{k: c[k] for k in ("tool", "agent", "args", "ok", "attempts", "output")} for c in calls],
        "unresolved_conditions": list(rec.unresolved_conditions),
        "findings": [f.model_dump() for f in final.get("findings", [])],
        "conflicts": final.get("conflicts", []),
        "verifier_history": history,
        "tools_succeeded": sorted(env.succeeded_tools()),
        "metrics": {
            "wall_s": round(wall, 3), "latency_s": round(latency, 3), **recorder.totals(calls),
            "verifier_rejections": sum(1 for h in history if not h["approved"]),
            "agent_errors": sum(1 for e in recorder.events if e.get("kind") == "error"),
            "injected_slips": len(getattr(model, "slips", [])),
        },
        "crash": crash,
    }
    output["grade"] = grade(case, output)
    if requested_mode == "auto":
        output["requested_mode"] = requested_mode
    output["metrics"]["verifier_catch"] = bool(output["metrics"]["verifier_rejections"] and output["grade"] and output["grade"]["success"])
    if save_trace:
        cfg.TRACES_DIR.mkdir(parents=True, exist_ok=True)
        path = cfg.TRACES_DIR / f"{run_id}.json"
        trace = {**output, "events": recorder.trace_events(), "llm_calls": recorder.llm_calls,
                 "tool_calls": calls, "slips": getattr(model, "slips", [])}
        path.write_text(json.dumps(trace, indent=1, default=str), encoding="utf-8")
        output["trace_file"] = str(path.relative_to(cfg.ROOT))
    return output


# ---------------------------------------------------------------------------
# Printing
# ---------------------------------------------------------------------------
def _lines(title: str, items: list[str]) -> str:
    return f"{title}:\n" + ("\n".join(f"  - {i}" for i in items) if items else "  (none)")


def print_run(out: dict) -> None:
    rec, m, g = out["recommendation"], out["metrics"], out["grade"]
    verdict = ""
    if g:
        verdict = f"   expected: {g['expected_decision']}  ->  {'CORRECT' if g['success'] else 'WRONG: ' + '; '.join(g['failure_reasons'])}"
    print("=" * 100)
    print(f"{out['case_id']} | mode={out['mode']} | llm={out['llm']} ({out['model']})" + (" | verifier off" if out["mode"] != "single" and not out["verifier"] else ""))
    print(f"Issue: {out['issue']}")
    print("-" * 100)
    print(f"DECISION: {rec['decision']}" + (f"  (refund ${rec['refund_amount']:.2f})" if rec.get("refund_amount") else "") + verdict)
    print(_lines("Reasons", rec["reasons"]))
    print(_lines("Evidence", rec["evidence"]))
    print(_lines("Unresolved conditions", rec["unresolved_conditions"]))
    print(_lines("Conflicts noted", rec["conflicts_noted"]))
    if out["verifier_history"]:
        print("Verifier:")
        for h in out["verifier_history"]:
            print(f"  draft {h['attempt']}: {h['decision']} -> {h['outcome']} ({h['layer']})" + (f": {'; '.join(h['issues'])}" if h["issues"] else ""))
    retried = [c for c in out["supporting_tool_outputs"] if c["attempts"] > 1 or not c["ok"]]
    for c in retried:
        print(f"Tool {c['tool']} ({c['agent']}): {'ok' if c['ok'] else 'FAILED'} after {c['attempts']} attempt(s)")
    if out.get("crash"):
        print(f"CRASH (recorded as escalation): {out['crash']}")
    cost = "unknown" if m["est_cost_usd"] is None else f"${m['est_cost_usd']:.8f}"
    print(f"Metrics: latency {m['latency_s']:.2f}s | LLM calls {m['llm_calls']} | recorded tokens {m['total_tokens']:,} "
          f"(in {m['input_tokens']:,} / out {m['output_tokens']:,}, hand-off {m['handoff_tokens']:,}) | tool calls {m['tool_calls']} "
          f"(attempts {m['tool_attempts']}) | est. cost {cost}")
    if out.get("trace_file"):
        print(f"Trace: {out['trace_file']}")


def print_comparison(outs: list[dict]) -> None:
    print("=" * 100)
    print(f"{'mode':<11}{'decision':<19}{'ok':<5}{'latency_s':>10}{'llm_calls':>11}{'tokens':>9}{'tool_calls':>12}{'rejections':>12}")
    for o in outs:
        m, g = o["metrics"], o["grade"]
        ok = "-" if g is None else ("yes" if g["success"] else "NO")
        print(f"{o['mode']:<11}{o['recommendation']['decision']:<19}{ok:<5}{m['latency_s']:>10.2f}{m['llm_calls']:>11}"
              f"{m['total_tokens']:>9,}{m['tool_calls']:>12}{m['verifier_rejections']:>12}")


def main(argv=None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Run TeamFlow on one order-exception case.")
    p.add_argument("--mode", default="hybrid", choices=list(cfg.MODES) + ["auto", "all"])
    p.add_argument("--case", default="C01", help="case ID from data/test_cases.json, or 'all'")
    p.add_argument("--llm", default=None, help="auto (default), gemini, groq, mistral or offline")
    p.add_argument("--order", help="custom case: an order ID from data/orders.json")
    p.add_argument("--issue", help="custom case: the customer's message")
    p.add_argument("--as-of", default="2026-11-20", help="custom case: 'today' for day counts")
    p.add_argument("--slip-rate", type=float, default=0.0, help="offline only: chance that a final decision draft is wrong")
    p.add_argument("--inject-mistake", action="store_true", help="offline only: make the first decision draft wrong")
    p.add_argument("--no-verifier", action="store_true", help="ablation: multi-agent modes without the verifier")
    p.add_argument("--time-scale", type=float, default=None, help="offline only: speed up simulated waits (e.g. 0.25)")
    p.add_argument("--json", action="store_true", help="print the full JSON output")
    p.add_argument("--no-trace", action="store_true", help="do not save a trace file")
    args = p.parse_args(argv)

    if args.order:
        if not args.issue:
            p.error("--order needs --issue")
        cases = [{"case_id": "CUSTOM", "order_id": args.order, "as_of": args.as_of, "issue": args.issue, "faults": []}]
    elif args.case.lower() == "all":
        cases = load_cases()
    else:
        cases = [get_case(args.case)]
    modes = list(cfg.MODES) if args.mode == "all" else [args.mode]
    llm_name = resolve_llm(args.llm)
    if llm_name == "offline" and resolve_llm("auto") == "offline" and not args.llm:
        print("[TeamFlow] No Gemini credentials found: using the offline scripted model (not a real LLM).")

    for case in cases:
        outs = []
        for mode in modes:
            out = run_case(case, mode, llm_name, slip_rate=args.slip_rate, slip_mode="first" if args.inject_mistake else "random",
                           time_scale=args.time_scale, with_verifier=not args.no_verifier, save_trace=not args.no_trace)
            outs.append(out)
            if args.json:
                print(json.dumps(out, indent=2, default=str))
            else:
                print_run(out)
        if len(outs) > 1 and not args.json:
            print_comparison(outs)


if __name__ == "__main__":
    main()
