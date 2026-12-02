# Architecture: workflow, dependencies and reliability

TeamFlow resolves one order-exception case in four ways. The agents, tools, model, data and output schema are identical across modes; **only the wiring changes**. That is what makes the comparison fair.

## Workflow (hybrid mode)

```mermaid
flowchart TD
    IN["Case input<br/>order_id + customer issue"] --> OA & SA
    subgraph P["Parallel: independent checks"]
        OA["Order analyst<br/>get_order, get_payment_record,<br/>check_inventory"]
        SA["Shipping analyst<br/>get_shipment_status"]
    end
    OA --> PC
    SA --> PC
    subgraph S["Sequential: each step needs the one before"]
        PC["Policy checker<br/>get_return_policy<br/>(waits for both findings)"]
        RR["Resolution reviewer<br/>decision, reasons, evidence,<br/>unresolved conditions"]
        PC --> RR
    end
    RR --> V{"Verifier<br/>1. code guardrails<br/>2. LLM critic"}
    V -- "rejected: back with reasons<br/>(max 2 times)" --> RR
    V -- "approved" --> OUT["Final recommendation (JSON)<br/>nothing is executed"]
    V -- "3rd rejection" --> ESC["escalate_to_human<br/>with the verifier's issues"]
```

## The four modes

| Mode | Wiring | What it shows |
| --- | --- | --- |
| `single` | one `create_agent` with all 5 tools, no verifier | the baseline: least coordination, one growing context |
| `sequential` | order → shipping → policy → reviewer → verifier | correct but slow: no step overlaps |
| `parallel` | order, shipping and policy start at once → reviewer → verifier | fastest, but breaks a dependency: the policy checker starts before the facts it needs exist |
| `hybrid` | (order ∥ shipping) → policy → reviewer → verifier | parallel only where it is safe |

Every multi-agent mode includes the verifier loop. `--no-verifier` removes it for an ablation.

LangGraph draws each graph from the code itself (`python graphs.py` writes them to `docs/graphs/`). The hybrid graph:

```mermaid
graph TD;
	__start__([<p>__start__</p>]):::first
	order_analyst(order_analyst)
	shipping_analyst(shipping_analyst)
	policy_checker(policy_checker)
	resolution_reviewer(resolution_reviewer)
	verifier(verifier)
	__end__([<p>__end__</p>]):::last
	__start__ --> order_analyst;
	__start__ --> shipping_analyst;
	order_analyst --> policy_checker;
	policy_checker --> resolution_reviewer;
	resolution_reviewer --> verifier;
	shipping_analyst --> policy_checker;
	verifier -. &nbsp;done&nbsp; .-> __end__;
	verifier -. &nbsp;retry&nbsp; .-> resolution_reviewer;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

The single agent is LangChain's standard model ↔ tools loop (`docs/graphs/single.mmd`).

## Why each step is sequential or parallel

| Step | Needs | Runs in parallel with | Why |
| --- | --- | --- | --- |
| Order analyst | `order_id` | Shipping analyst | Both look up by order ID only, so neither waits for the other |
| Shipping analyst | `order_id` | Order analyst | The carrier is queried by order ID |
| `check_inventory`, inside the order analyst | SKU from `get_order` | nothing | The SKU is known only after the order lookup |
| Policy checker | category and price (order), delivery date or carrier status (shipping) | nothing | The return window and the high-value limit need facts from both branches |
| Resolution reviewer | all findings, plus verifier feedback on a retry | nothing | A decision on partial evidence would be a guess |
| Verifier | the recommendation and the findings | nothing | It checks the final answer, so it has to come last |

Inside one agent, independent tool calls also run together: the order analyst calls `get_order` and `get_payment_record` in one turn, then `check_inventory` once it knows the SKU. The single agent calls `get_order`, `get_payment_record` and `get_shipment_status` in its first turn.

## How information is passed

The shared LangGraph state (`state.py`) holds the case and a list of `Finding` hand-offs. `findings` uses `operator.add` as its reducer, so two agents that finish in the same step append without overwriting each other.

| Field | Written by | Why |
| --- | --- | --- |
| `order_id` | code, from the case | an ID that is never retyped cannot be lost or swapped; the tools also refuse any other order ID |
| `evidence` (raw tool outputs) | code, from the tool log | the model cannot invent or alter evidence |
| `facts`, `summary`, decision, reasons, unresolved conditions | the model, through a typed schema | judgement is the model's job |
| `conflicts` | code, where the branches merge (`agents.merged_conflicts`) | two findings are compared field by field, not by eye |

Downstream agents receive each finding's `facts`, `status` and `unresolved` list, not the raw tool outputs. That keeps hand-offs small; the raw evidence stays in the state for the final output and the audit trace.

## Reliability rules

| Situation | Rule | Where |
| --- | --- | --- |
| Tool error | retry up to 3 attempts, waiting 0.2 s then 0.4 s | `tools.ToolEnv.call` |
| Tool slower than 1.0 s | counts as a failed attempt (timeout) and is retried | `tools.ToolEnv.call` |
| Tool still failing | `{"ok": false}` goes to the agent instead of a crash; the finding becomes `tool_error`, the failure is listed as unresolved, and the decision escalates if it depends on it | `tools.py`, `agents.make_finding`, `rules.decide` |
| Record does not exist | not retried; the finding becomes `missing_input` | `tools.py` |
| Two tools disagree | carrier data beats order status for delivery; the payment record beats the order record for money; the conflict is recorded | `rules.detect_conflicts`, prompts |
| Two agents disagree | the reviewer states both views and the rule that decided; the verifier checks the conflict is noted | prompts, `rules.guardrail_issues` |
| Verifier rejects | back to the reviewer with the reasons, at most 2 times, then escalate to a person | `agents.verifier`, `graphs.py` |
| Missing evidence or input | never guess: escalate and list what is missing | prompts, `rules.decide` |
| Agent crashes or returns invalid JSON | `ToolStrategy` re-asks on schema errors; the agent is retried once; then a fallback escalation | `agents.run_agent` |
| Whole run crashes | recorded as an escalation so a benchmark never stops | `run.run_case` |

### The verifier's two layers

1. **Guardrails (code, no tokens):** every cited tool was called and succeeded; no other order ID appears; every failed or missing finding is listed as unresolved; every detected conflict is noted; a replacement or reship needs stock above zero; a refund cannot exceed the amount paid.
2. **Critic (LLM):** runs only if the guardrails pass. It checks the policy interpretation: the right rule for the complaint, the return window, the high-value limit, escalation on missing evidence.

## Traceability

Every run writes `results/traces/<run_id>.json`: agent spans, every tool call with its attempts and errors, every LLM call with its tokens, hand-off sizes, the verifier's verdicts and the final output. With `LANGSMITH_TRACING=true` in `.env`, the same runs also appear in LangSmith, nested by agent. Sample traces: [submission traces](../../resources/submission/traces/).
