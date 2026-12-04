"""Per-run metrics and the execution trace.

A RunRecorder is created for every run. It records:
  * agent spans (when each agent started and finished),
  * every tool call with its attempts (recorded by tools.ToolEnv),
  * every LLM call with its tokens (recorded by AgentCallbacks),
  * hand-off tokens (the size of findings passed from one agent to another).

At the end of the run, `totals()` gives the numbers for results/runs.csv and
`trace()` gives an auditable JSON trace, saved under results/traces/.
"""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

import config as cfg


def estimate_tokens(text: str) -> int:
    """Rough token count (about 4 characters per token) for offline runs and hand-offs."""
    return max(1, len(text) // 4) if text else 0


class RunRecorder:
    def __init__(self, run_id: str, case_id: str, mode: str, llm: str, model: str):
        self.run_id, self.case_id, self.mode, self.llm, self.model = run_id, case_id, mode, llm, model
        self._t0 = time.perf_counter()
        self._lock = threading.Lock()
        self.events: list[dict] = []
        self.llm_calls: list[dict] = []
        self.handoff_tokens = 0

    def now(self) -> float:
        """Seconds since the run started."""
        return round(time.perf_counter() - self._t0, 4)

    def add_event(self, **event: Any) -> None:
        with self._lock:
            self.events.append(event)

    @contextmanager
    def span(self, kind: str, agent: str, name: str, **extra: Any):
        """Record how long a block (for example one agent) took."""
        t0 = self.now()
        try:
            yield
        finally:
            self.add_event(kind=kind, agent=agent, name=name, t0=t0, t1=self.now(), **extra)

    def add_llm_call(self, agent: str, input_tokens: int, output_tokens: int, t0: float, t1: float, error: str | None = None) -> None:
        call = {"agent": agent, "input_tokens": input_tokens, "output_tokens": output_tokens, "t0": t0, "t1": t1}
        if error:
            call["error"] = error
        with self._lock:
            self.llm_calls.append(call)
            self.events.append({"kind": "llm", "agent": agent, "name": "llm_call", **call})

    def add_handoff(self, agent: str, text: str) -> None:
        tokens = estimate_tokens(text)
        with self._lock:
            self.handoff_tokens += tokens
        self.add_event(kind="handoff", agent=agent, name="handoff", t0=self.now(), t1=self.now(), tokens=tokens)

    def totals(self, tool_calls: list[dict]) -> dict:
        input_tokens = sum(c["input_tokens"] for c in self.llm_calls)
        output_tokens = sum(c["output_tokens"] for c in self.llm_calls)
        cost = (input_tokens * cfg.PRICE_INPUT_PER_1M_USD + output_tokens * cfg.PRICE_OUTPUT_PER_1M_USD) / 1_000_000
        return {
            "llm_calls": len(self.llm_calls),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "handoff_tokens": self.handoff_tokens,
            "tool_calls": len(tool_calls),
            "tool_attempts": sum(c["attempts"] for c in tool_calls),
            "tool_retries": sum(c["attempts"] - 1 for c in tool_calls),
            "tool_errors": sum(1 for c in tool_calls if not c["ok"]),
            "est_cost_usd": round(cost, 6),
        }

    def trace_events(self) -> list[dict]:
        with self._lock:
            return sorted(self.events, key=lambda e: (e.get("t0", 0), e.get("t1", 0)))


class AgentCallbacks(BaseCallbackHandler):
    """LangChain callback that records each LLM call of ONE agent: timing and tokens."""

    def __init__(self, recorder: RunRecorder, agent: str):
        self.recorder, self.agent = recorder, agent
        self._starts: dict = {}

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        self._starts[run_id] = self.recorder.now()

    def on_llm_start(self, serialized, prompts, *, run_id, **kwargs):
        self._starts[run_id] = self.recorder.now()

    def on_llm_end(self, response, *, run_id, **kwargs):
        t0 = self._starts.pop(run_id, self.recorder.now())
        input_tokens = output_tokens = 0
        for generations in response.generations:
            for gen in generations:
                msg = getattr(gen, "message", None)
                usage = getattr(msg, "usage_metadata", None) or {}
                in_tok = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
                out_tok = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)

                if not (in_tok or out_tok):
                    meta = getattr(msg, "response_metadata", None) or {}
                    meta_usage = meta.get("token_usage") or meta.get("usage") or {}
                    in_tok = int(meta_usage.get("input_tokens") or meta_usage.get("prompt_tokens") or 0)
                    out_tok = int(meta_usage.get("output_tokens") or meta_usage.get("completion_tokens") or 0)

                input_tokens += in_tok
                output_tokens += out_tok
        if not (input_tokens or output_tokens) and getattr(response, "llm_output", None):
            llm_usage = response.llm_output.get("token_usage") or response.llm_output.get("usage") or {}
            input_tokens = int(llm_usage.get("input_tokens") or llm_usage.get("prompt_tokens") or 0)
            output_tokens = int(llm_usage.get("output_tokens") or llm_usage.get("completion_tokens") or 0)
        self.recorder.add_llm_call(self.agent, input_tokens, output_tokens, t0, self.recorder.now())

    def on_llm_error(self, error, *, run_id, **kwargs):
        t0 = self._starts.pop(run_id, self.recorder.now())
        self.recorder.add_llm_call(self.agent, 0, 0, t0, self.recorder.now(), error=f"{type(error).__name__}: {error}")
