# TeamFlow: when one agent is not enough (PS4)

An order-exception decision-support system that resolves the same case four ways: a **single agent**, and a five-agent team run **sequentially**, in **parallel** and as a **hybrid** graph with a **verifier**. A benchmark then measures task success, latency, tokens, tool calls, coordination overhead and recovery from failures, to show when the team is worth its cost.

Tools are simulated: **nothing is ever refunded or changed**. Every output is a recommendation (`"executed": false`).

Stack: Python 3.12 · LangGraph · LangChain `create_agent` · Pydantic · Gemini (Groq as backup) · LangSmith · Streamlit · pandas and matplotlib.

## Setup in five commands (Windows)

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env          &:: configure Vertex AI or a Gemini API key in .env
pytest                          &:: every mode on every case, offline: should end "N passed"
```

macOS/Linux: `source .venv/bin/activate` and `cp .env.example .env`.

For Vertex AI, set `GOOGLE_GENAI_USE_VERTEXAI=true`, `GOOGLE_CLOUD_PROJECT` and (optionally) `GOOGLE_CLOUD_LOCATION` in `.env`, then configure Google Application Default Credentials on your machine. Alternatively, set `GOOGLE_API_KEY` for the Gemini Developer API. TeamFlow does not configure credentials or change billing settings.

Set `GROQ_API_KEY` or `MISTRAL_API_KEY` for those providers. Use `--llm groq` or `--llm mistral` to select one. `GROQ_MODEL` and `MISTRAL_MODEL` override their default model IDs. See the [Cloud Run candidate runbook](docs/cloud_run_candidate.md) for Secret Manager and rollout steps.

**No Gemini credentials?** Everything still runs. `--llm auto` (the default) uses Gemini when Vertex AI or a Google API key is configured and otherwise falls back to the **offline scripted model**. That model is a stand-in that follows the written rules, not a real LLM, so use it for development, tests and as a demo fallback, never for the submitted numbers.

## Run one case

```bat
python run.py --mode hybrid --case C07
python run.py --mode all --case C11                  &:: all four modes side by side
python run.py --mode hybrid --case C08 --json        &:: full JSON: recommendation + tool outputs + unresolved conditions
python run.py --mode all --case C08 --inject-mistake &:: offline: the first draft is wrong; watch the verifier catch it
python run.py --mode single --order O1013 --issue "My scarf arrived with a hole in it."
python run.py --mode hybrid --case C01 --llm groq    &:: backup provider
```

Hybrid is the default. The CLI and Streamlit also offer Auto, which routes payment cases without injected faults to Single and sends other cases to Hybrid. Use `--mode all` to compare the four architectures. Add `--no-verifier` to remove the verifier (ablation).

## Benchmark and report

```bat
python benchmark.py --llm gemini --tag live-pilot --modes hybrid --cases C08 --repeats 1
python benchmark.py --llm gemini --tag live --sleep 4      &:: full 144-run benchmark; only after explicit approval
python benchmark.py --llm gemini --tag live --resume       &:: continue an approved run after a quota stop (HTTP 429)
python report.py --tag live --also offline-slips           &:: tables, charts, docs/benchmark_report.md
```

The full benchmark is 4 modes x 12 cases x 3 repeats. Configure Vertex AI or the Gemini API key first, review the current model/region cost estimate, and obtain explicit approval before starting it. See [PROJECT_STATUS.md](PROJECT_STATUS.md) for the current estimate and authorization status.

Offline experiments, which run in about 3 minutes each with no key:

```bat
python benchmark.py --llm offline --tag offline-clean
python benchmark.py --llm offline --tag offline-slips --slip-rate 0.3
python report.py --tag offline-clean --also offline-slips
```

Each run appends one row to `results/runs.csv` and writes a JSON trace to `results/traces/`. To share the live run across four free keys, each member can run a slice with the same tag, for example `--modes hybrid`, then merge the CSV rows.
Vertex AI Gemini 3.5 Flash uses the [Google Cloud online rates](https://cloud.google.com/model-garden/pricing) for its global or regional endpoint. `PRICE_INPUT_PER_1M_USD` and `PRICE_OUTPUT_PER_1M_USD` override that model's input and output rates. For any live model, `TEAMFLOW_TOKEN_PRICES` accepts a JSON object keyed by provider and exact model, such as `mistral/mistral-small-latest` or `groq/openai/gpt-oss-120b`. Vertex keys include the endpoint, such as `vertexai/gemini-3.5-flash@global`. Give each key an array of input and output USD rates per million tokens, with an optional third rate for cached input. Otherwise cached input uses the standard input rate.

Missing live pricing or incomplete token usage gives an unknown cost (`null` in JSON and a blank CSV field). Offline cost is $0. Offline token counts are estimates. `wall_s` is measured elapsed time and `latency_s` normalizes it by the configured time scale for accelerated offline runs.

## Demo UI

```bat
streamlit run app.py
```

Pick a case and a mode, press **Run**, and you see the decision, the expected answer, the evidence, unresolved conditions, conflicts, the verifier loop, a timeline of the agents (parallel bars overlap) and the metrics. Download the run's full JSON, including its trace. The **Architecture** tab draws each graph from the code; the **Benchmark** tab reads `results/runs.csv`, summarizes the selected tag and offers the filtered run rows as a CSV download.

## How it works

| Mode | Wiring |
| --- | --- |
| single | one agent with all 5 tools, no verifier (baseline) |
| sequential | order -> shipping -> policy -> reviewer -> verifier |
| parallel | order, shipping and policy start together -> reviewer -> verifier |
| hybrid | (order and shipping in parallel) -> policy -> reviewer -> verifier |

- **Why hybrid:** order and shipping lookups need only the order ID, so they overlap. The policy checker needs facts from both, so it waits. Parallel mode shows what happens when it does not wait: it is the fastest mode and escalates every case that needs the policy.
- **Hand-offs:** each specialist returns a Pydantic `Finding`. Code, not the model, stamps `order_id` and attaches the raw tool outputs, so IDs and evidence cannot be lost or invented.
- **Reliability:** tools retry 3 times with backoff and treat over 1.0 s as a timeout, then return `{"ok": false}` instead of crashing. Conflicts are settled by written source-of-truth rules. The verifier (code guardrails, then an LLM critic) can send a draft back twice before escalating. Missing evidence always means escalation, never a guess.

Details: [docs/architecture.md](docs/architecture.md) · [docs/agents.md](docs/agents.md) · [docs/tools_and_schemas.md](docs/tools_and_schemas.md) · [Archived benchmark report](../resources/benchmarks/benchmark_report.md) · [Demo script](../resources/submission/demo_script.md)

## The 12 test cases

| ID | Scenario | Injected fault | Expected |
| --- | --- | --- | --- |
| C01 | Headphones arrive cracked, 8 days after delivery | none | replacement |
| C02 | Keyboard with no carrier scan for 10 days | shipment timeout once | reship |
| C03 | Speaker return, 55 days after delivery (window 30) | none | deny |
| C04 | Wrong item, in stock | inventory error once | replacement |
| C05 | Wrong item, out of stock | none | refund $45.00 |
| C06 | Charged twice | none | refund $24.99 |
| C07 | Marked delivered with photo proof, customer says not received | none | escalate |
| C08 | Order says delivered, carrier says in transit | conflicting field | reship, conflict noted |
| C09 | Shipment tool times out every time | persistent timeout | escalate, "shipment status unknown" |
| C10 | Refund not received, payment record missing | missing record | escalate |
| C11 | Cancelled before shipping but charged | none | refund $19.99 |
| C12 | $1,899 laptop above the $1,000 limit | none | escalate |

A run counts as a success only if the decision matches **and** the required evidence is cited from tools that really succeeded **and** the required unresolved conditions and conflicts are listed (`grader.py`).

## Project layout

```text
config.py         model IDs, limits, simulated latencies, prices (change the model here)
data/             orders.json, policies.json, test_cases.json
tools.py          5 simulated tools, fault injection, retries, call log
schemas.py        Finding, Recommendation and the agents' report schemas
state.py          LangGraph shared state
rules.py          the business and fallback rules as code (offline model + verifier guardrails)
prompts.py        system prompts (the same rules in English)
llm.py            gemini / groq / offline model factory
offline_llm.py    scripted stand-in LLM for keyless runs and tests
agents.py         specialist, reviewer and verifier nodes
single_agent.py   the baseline
graphs.py         build_sequential(), build_parallel(), build_hybrid(); python graphs.py exports diagrams
run.py            one case, one or all modes
grader.py         correct / incorrect against the expected answer
metrics.py        latency, tokens, LLM and tool calls, traces
benchmark.py      modes x cases x repeats -> results/runs.csv
report.py         summary CSV, charts, docs/benchmark_report.md
app.py            Streamlit demo
tests/            pytest suite (runs offline)
```

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `model not found` | Set a model ID available to your configured Gemini backend with `GEMINI_MODEL=...` in `.env` (default `gemini-3.5-flash`) |
| HTTP 429 during the benchmark | Add `--sleep 6`, let `--max-agent-errors` stop the run, then rerun with `--resume`; or switch to `--llm groq` |
| Every run is "offline" | Configure `GOOGLE_API_KEY`, or set `GOOGLE_GENAI_USE_VERTEXAI=true` and `GOOGLE_CLOUD_PROJECT` in `.env` |
| Slow `pip install` or locked files | The folder is inside OneDrive: pause syncing while installing, or move the repo out of OneDrive |
| LangSmith shows nothing | Set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` in `.env` |
