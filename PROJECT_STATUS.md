# TeamFlow project status

Last audited: 2026-11-30

## Completed and verified

- The four existing architectures, specialist agents, structured findings, shared LangGraph state, simulated read-only tools, failure handling and Streamlit demo are implemented.
- The initial offline suite had 94 tests. The final offline `pytest -q` run passed all 107 tests, including Streamlit end-to-end checks. The README setup was previously verified from a clean virtual environment using the exact `requirements.txt`.
- Existing benchmark data was preserved: `results/runs.csv` contains 288 offline runs across `offline-clean` and `offline-slips` (144 runs per tag, 4 modes x 12 cases x 3 repeats). No live Gemini rows are present.
- The benchmark runner was additionally validated with temporary offline runs: 144 clean runs (36 per mode) and 144 runs with 30% simulated slips; neither batch had crashes or agent errors. Temporary CSVs were removed and the saved benchmark data was not modified.
- After the accepted evidence-reporting fix, both temporary offline benchmark sets were rerun: Parallel aggregate success was 41.7% in each; C08 remained 0/3 for Parallel. These temporary results were removed rather than mixed into the preserved 288-row dataset. The archived report still shows its original pre-fix Parallel rate of 33.3%.
- The accepted fix only corrected which successful tool findings are cited and which missing facts are reported. It did not change architecture wiring, benchmark cases, grading rules or the intended C08 Parallel escalation.
- Streamlit AppTest exercised all four modes on C11, specialist hand-offs/conflict/timeline on C08, timeout escalation and custom input, and the benchmark CSV download control.
- Report generation was validated against both preserved offline tags without overwriting the checked-in-style report or charts.
- Existing charts, reports, architecture diagrams, sample traces and the demo script are present.
- Streamlit starts successfully after a fresh restart and returned HTTP 200; the final restart smoke test also returned `ok` from `/_stcore/health`. Browser automation ran all four C11 modes, rendered the latency comparison, and rendered all four architecture graphs plus the offline benchmark tab. AppTest covered C08, C09, custom input and download controls. Captured and parsed the exact CSV and JSON payloads passed to Streamlit's download buttons: CSV contains 144 rows across all four modes; JSON references its matching trace with 22 events.
- Run details and architecture comparisons surface estimated cost and handoff-token coordination overhead.
- When Gemini is selected without a configured key/project, the Streamlit app explains the requirement and disables live execution (verified with Streamlit AppTest); the offline mode explicitly identifies itself as scripted.
- Gemini supports Vertex AI configuration via Application Default Credentials while retaining the Gemini Developer API key option. Provider selection and constructor options pass focused tests; a model request was not made. No credentials or billing settings were added or changed.
- The original one-page problem statement was reviewed in full. Basic, advanced, brownie-point, submission and evaluation criteria are mapped in the audit table below.

## Problem-statement requirements audit

| Requirement area | Status | Verification / evidence |
| --- | --- | --- |
| Core challenge: single-agent baseline vs. multi-agent designs; only simulated, read-only tools | Complete offline | `single`, `sequential`, `parallel`, and `hybrid` graphs share the same data/tools; recommendation schema forces `executed: false`; tool tests confirm source data is not changed. |
| Basic: single agent handles the end-to-end order-exception workflow | Complete offline | `tests/test_modes.py`, `tests/test_rules.py`; C11 all-mode Streamlit check. |
| Basic: specialist roles and sequential/parallel execution | Complete offline | `docs/agents.md`, generated `docs/graphs/*.mmd`, graph wiring tests. |
| Basic: structured shared-state handoffs preserve order IDs and evidence | Complete offline | `Finding`, `CaseState`, handoff tests, C08 Streamlit output. |
| Basic: final recommendations include tool evidence and unresolved conditions | Complete offline | Grader, tool-failure tests, C09 Streamlit check. |
| Advanced: hybrid waits for dependent specialist outputs | Complete offline | Hybrid overlap/fan-in test and generated graph diagram. |
| Advanced: verifier/critic, conflict resolution, retries, timeouts and fallbacks | Complete offline | Injected faults/slips and verifier retry tests; C08 and C09 traces; all 144 clean and 144 slip benchmark runs had no crashes/agent errors. |
| Advanced: compare success, latency, tokens, cost, tool calls and coordination | Complete offline infrastructure | `benchmark.py`, `metrics.py`, `report.py`; preserved CSV/report/charts; Streamlit comparison includes handoff-token and cost columns. |
| Brownie: simple case favors single; complex case demonstrates collaboration and defensible source-of-truth | Complete with offline evidence | C11 comparison; C08 conflict-resolution trace; slip demo distinguishes sequential/hybrid recovery from parallel escalation. |
| Brownie: explain dependencies and visualize execution | Complete offline | Architecture tab, generated Mermaid graphs, overlapping agent timeline in the run tab. |
| Submission: source, agent/schema/tool documentation, architecture diagrams, demo script, benchmark report and traces | Complete offline package | README, `docs/`, Mermaid graph exports, existing offline reports/traces, run JSON and benchmark CSV download. |
| Evaluation: task quality and real Gemini accuracy | Incomplete / user-gated | Offline scripted results validate wiring only; no Gemini request or live benchmark has been run. |
| Evaluation: live cost, latency and auditable Gemini traces | Incomplete / user-gated | Vertex integration is prepared, but credentials/project are absent and live calls are explicitly unauthorized. |

## Incomplete

- No Gemini API calls were made. The one-run Gemini pilot (`hybrid`, C08) was previously blocked before any API request because no credentials/project were configured; it produced no CSV row or trace. Do not retry until the user authorizes live Gemini requests and configures local credentials.
- The full 144-run live Gemini benchmark is not authorized at this stage; keep it pending until the user explicitly authorizes it later.
- Refresh the final benchmark report and add live Gemini traces/screenshots only after the user authorizes live calls and those real runs complete. Existing offline reports remain labeled as offline results.

## Manual actions before submission

- Record the three-minute demo using the offline scripted model, and label all benchmark figures as offline.
- Package or upload the source, README, documentation, diagrams, saved offline report, charts and sample traces to the hackathon submission portal.
- Live Gemini accuracy, latency and cost remain incomplete. Only if live results are required: configure local Google credentials/project access, review the estimate, and explicitly authorize the pilot and full benchmark before making any request.
- LangSmith screenshots are optional supporting material; add them only if tracing is configured and real runs are authorized.

## Blocked: live Gemini execution

No project `.env`, Google API key, Vertex project/location environment configuration, or Application Default Credentials file was present during this audit. The repository itself contains no Google Cloud project ID. The pilot and full Gemini benchmark therefore cannot be run without the project owner configuring an authorized backend locally. Do not paste credentials into source control or chat; no credentials or billing settings were changed.

## Full-benchmark planning estimate (not a Gemini result or quote)

The preserved `offline-clean` 144-run dataset recorded 975 model-call turns, approximately 1,461,177 input tokens and 71,823 output tokens. At the current Vertex AI Gemini 3.5 Flash non-global rates for the default `us-central1` location ($1.65 per million input tokens and $9.90 per million output tokens), that is a planning proxy of about **$3.12**. The official global-endpoint rates ($1.50/$9.00 per million) would yield about **$2.84**. Source: [Google Cloud Model Garden pricing](https://cloud.google.com/model-garden/pricing), checked 2026-11-30.

These are offline-estimated token counts, not real Gemini usage; Gemini's actual tokenization/responses, retries, model/region selection and applicable project pricing can change the total. The saved offline reports are historical and retain their original $0.30/$2.50 estimates.

**Approval gate:** the user explicitly withheld authorization for live Gemini requests and the full benchmark on 2026-11-30. Do not make any live API request or start the full run until the user explicitly authorizes it later. Live execution also requires local credentials/project access.
