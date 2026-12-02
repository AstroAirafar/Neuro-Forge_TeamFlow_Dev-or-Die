# Agent roles

Five agents plus the single-agent baseline. Each specialist can call only the tools its job needs. The prompts are in `prompts.py`; the same rules are implemented in code in `rules.py`.

| Agent | Job | Tools | Waits for | Returns | Must not |
| --- | --- | --- | --- | --- | --- |
| Order analyst | Facts about the order, its payment and its stock | `get_order`, `get_payment_record`, `check_inventory` | case input only | `OrderReport` | decide the outcome |
| Shipping analyst | Where the parcel is, according to the carrier; flags order-vs-carrier conflicts when the order finding is available (sequential mode) | `get_shipment_status` | case input only | `ShippingReport` | decide the outcome |
| Policy checker | Which return rule applies: issue type, return window, high-value limit, allowed decisions | `get_return_policy` | order and shipping findings | `PolicyReport` | guess missing facts: it reports `missing_input` instead |
| Resolution reviewer | Final decision, reasons, evidence, unresolved conditions, conflicts noted | none: reads the findings | all findings, plus verifier feedback on a retry | `Decision` | cite a tool that did not succeed |
| Verifier (critic) | Checks the decision against the policy and the evidence; can send it back | none: reads the findings | the recommendation | `VerifierReport` | invent new facts |
| Single agent (baseline) | The whole workflow alone | all five | case input only | `Decision` | (no verifier checks it) |

## What each agent decides

**Order analyst.** Calls `get_order` and `get_payment_record` together, then `check_inventory` with the SKU when the complaint might need a replacement or reship. It copies payment totals exactly and computes the duplicate-charge amount.

**Shipping analyst.** Calls `get_shipment_status` once and copies status, dates and day counts. The tool computes the day counts against the case's "today", so no model does date arithmetic.

**Policy checker.** Classifies the complaint, then:

- payment-only issues (`duplicate_charge`, `cancelled`, `refund_status`) → `not_needed`, no tool call;
- `damaged`, `wrong_item`, `return_request` → checks the window, then the high-value limit;
- `not_received` → `delivered_but_not_received`, `stuck_in_transit` (no scan for ≥ 7 days), or `in_transit_not_late`.

**Resolution reviewer.** Applies the decision rules (first match wins):

| Rule | Decision |
| --- | --- |
| A. a fact the decision needs is missing | `escalate_to_human`, list what is missing |
| B. item price above the category's high-value limit | `escalate_to_human` |
| C. damaged or wrong item | outside window → `deny`; in stock → `replacement`; else `refund` |
| D. change-of-mind return | outside window or not allowed → `deny`; else `refund` once the item is back |
| E. not received | carrier says delivered → `escalate_to_human`; stuck or lost → `reship` if in stock, else `refund`; still moving → `deny` for now |
| F. duplicate charge | `refund` the duplicate amount |
| G. cancelled before shipping | `refund` the net amount paid |
| H. refund not received | refund already there → `deny`; returned with no refund → `refund`; payment record missing → `escalate_to_human` |

**Verifier.** Code guardrails first, then the LLM critic (see `architecture.md`). A rejection sends the draft back to the reviewer with one sentence per problem, at most twice. A third rejection escalates the case to a person.

## Why these roles

- **Order and shipping are separate** because they read different systems and need nothing from each other, so they can run in parallel.
- **The policy checker is separate** because it is the only step that needs facts from both branches. Isolating it makes the dependency explicit in the graph, and the parallel mode shows what happens when it is ignored.
- **The reviewer has no tools**, so every fact it uses comes from a finding with code-captured evidence.
- **The verifier is separate** so the decision is checked by something that did not write it: the evaluator-optimizer pattern.
