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

import json
import math
import os
import threading
import time
from collections.abc import Mapping
from contextlib import contextmanager
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

import config as cfg
from llm import vertex_location


def estimate_tokens(text: str) -> int:
    """Rough token count (about 4 characters per token) for offline runs and hand-offs."""
    return max(1, len(text) // 4) if text else 0


def exception_label(error: BaseException) -> str:
    """Keep provider payloads, request URLs and auth headers out of run artifacts."""
    status = getattr(error, "status_code", None)
    if status is None:
        status = getattr(getattr(error, "response", None), "status_code", None)
    name = type(error).__name__
    return f"{name} (HTTP {status})" if type(status) is int and 400 <= status < 600 else name


def _rates(provider: str, model: str) -> tuple | None:
    is_vertex = provider == "gemini" and model.startswith("vertexai/")
    location = vertex_location() if is_vertex else None
    key = f"{model}@{location}" if is_vertex else f"{provider}/{model}"
    overrides = os.getenv("TEAMFLOW_TOKEN_PRICES", "").strip()
    if overrides:
        try:
            prices = json.loads(overrides)
            if not isinstance(prices, dict):
                raise ValueError
            if key in prices:
                rates = prices[key]
                if (not isinstance(rates, list) or len(rates) not in (2, 3)
                        or any(type(rate) not in (int, float) or not math.isfinite(rate) or rate < 0 for rate in rates)):
                    raise ValueError
                return tuple(rates) if len(rates) == 3 else (*rates, rates[0])
        except (ValueError, OverflowError):
            raise ValueError("TEAMFLOW_TOKEN_PRICES needs a JSON object with two or three nonnegative rates per model") from None

    if is_vertex and model == "vertexai/gemini-3.5-flash":
        input_rate, output_rate, cache_rate = cfg.VERTEX_FLASH_RATES["global" if location == "global" else "regional"]
        # The existing Cloud Run tariff overrides apply to this model only.
        try:
            input_rate = float(os.getenv("PRICE_INPUT_PER_1M_USD", input_rate))
            output_rate = float(os.getenv("PRICE_OUTPUT_PER_1M_USD", output_rate))
            if not all(math.isfinite(rate) and rate >= 0 for rate in (input_rate, output_rate)):
                raise ValueError
        except ValueError:
            raise ValueError("Vertex token prices must be finite and nonnegative") from None
        return input_rate, output_rate, cache_rate
    return None


def _count(usage, *keys: str) -> int | None:
    if isinstance(usage, Mapping):
        for key in keys:
            value = usage.get(key)
            if type(value) is int and value >= 0:
                return value
    return None


def _token_usage(*sources) -> tuple[int | None, int | None, int | None]:
    counts = [None, None, None]
    for usage in sources:
        if not isinstance(usage, Mapping):
            continue
        cached = _count(usage.get("input_token_details"), "cache_read")
        if cached is None:
            cached = _count(usage.get("prompt_tokens_details"), "cached_tokens")
        for index, value in enumerate((_count(usage, "input_tokens", "prompt_tokens"),
                                       _count(usage, "output_tokens", "completion_tokens"), cached)):
            if counts[index] is None:
                counts[index] = value
    return tuple(counts)


class RunRecorder:
    def __init__(self, run_id: str, case_id: str, mode: str, llm: str, model: str):
        self.run_id, self.case_id, self.mode, self.llm, self.model = run_id, case_id, mode, llm, model
        self._t0 = time.perf_counter()
        self._lock = threading.Lock()
        self.events: list[dict] = []
        self.llm_calls: list[dict] = []
        self.handoff_tokens = 0
        self.rates = _rates(llm, model) if llm != "offline" else None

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

    def add_llm_call(self, agent: str, input_tokens: int | None, output_tokens: int | None, t0: float, t1: float,
                     error: str | None = None, *, cached_input_tokens: int | None = None) -> None:
        call = {"agent": agent, "input_tokens": input_tokens, "output_tokens": output_tokens, "t0": t0, "t1": t1}
        if cached_input_tokens is not None:
            call["cached_input_tokens"] = cached_input_tokens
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
        input_tokens = sum(c["input_tokens"] or 0 for c in self.llm_calls)
        output_tokens = sum(c["output_tokens"] or 0 for c in self.llm_calls)
        missing_usage = sum(c["input_tokens"] is None or c["output_tokens"] is None for c in self.llm_calls)
        cost = 0.0 if self.llm == "offline" else None
        if self.rates is not None and self.llm_calls and not missing_usage:
            input_rate, output_rate, cached_rate = self.rates
            cached = sum(min(c.get("cached_input_tokens", 0), c["input_tokens"]) for c in self.llm_calls)
            cost = ((input_tokens - cached) * input_rate + cached * cached_rate + output_tokens * output_rate) / 1_000_000
        return {
            "llm_calls": len(self.llm_calls),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "llm_calls_without_usage": missing_usage,
            "handoff_tokens": self.handoff_tokens,
            "tool_calls": len(tool_calls),
            "tool_attempts": sum(c["attempts"] for c in tool_calls),
            "tool_retries": sum(c["attempts"] - 1 for c in tool_calls),
            "tool_errors": sum(1 for c in tool_calls if not c["ok"]),
            "est_cost_usd": round(cost, 9) if cost is not None else None,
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
        # Each choice can repeat request-level usage. Use one report per prompt, then the result totals for missing fields.
        prompt_usage = []
        for generations in response.generations:
            sources = []
            for gen in generations:
                msg = getattr(gen, "message", None)
                meta = getattr(msg, "response_metadata", None) or {}
                sources.extend((getattr(msg, "usage_metadata", None), meta.get("token_usage"), meta.get("usage"), meta))
            prompt_usage.append(_token_usage(*sources))
        raw = response.llm_output or {}
        aggregate = _token_usage(raw.get("token_usage"), raw.get("usage"), raw)
        totals = []
        for index, fallback in enumerate(aggregate):
            counts = [usage[index] for usage in prompt_usage]
            totals.append(sum(counts) if counts and None not in counts else fallback)
        self.recorder.add_llm_call(self.agent, totals[0], totals[1], t0, self.recorder.now(), cached_input_tokens=totals[2])

    def on_llm_error(self, error, *, run_id, **kwargs):
        t0 = self._starts.pop(run_id, self.recorder.now())
        self.recorder.add_llm_call(self.agent, None, None, t0, self.recorder.now(), error=exception_label(error))
