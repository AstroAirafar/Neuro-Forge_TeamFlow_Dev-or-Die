# Tools and hand-off schemas

## The five simulated tools (`tools.py`)

Tools only read `data/*.json`. No tool changes data: the system only recommends. Every call is logged with its agent, arguments, attempts, errors and output.

| Tool | Input | Returns | Simulated latency | Used by |
| --- | --- | --- | --- | --- |
| `get_order` | `order_id` | order date, `order_status`, total, item (SKU, name, category, price) | 120 ms | order analyst, single agent |
| `get_payment_record` | `order_id` | charges, refunds, `total_charged`, `total_refunded`, `net_paid` | 180 ms | order analyst, single agent |
| `check_inventory` | `sku` | `units_in_stock`, warehouse | 100 ms | order analyst, single agent |
| `get_shipment_status` | `order_id` | carrier, `shipment_status`, scan events, last scan, delivery date, proof of delivery, `days_since_last_scan`, `days_since_delivery` | 350 ms | shipping analyst, single agent |
| `get_return_policy` | `category` | `return_window_days`, `change_of_mind_returns`, damaged/wrong-item remedy, `high_value_limit`, global rules | 50 ms | policy checker, single agent |

Every output has `"ok": true` or `"ok": false`. A failure looks like this, and the agent receives it instead of an exception:

```json
{"ok": false, "error": "timeout: no answer within 1.0s (gave up after 3 attempts)", "retryable": true, "attempts": 3}
```

Two guards keep identifiers safe: tools refuse any `order_id` other than the case's, and day counts are computed by the tool against the case's "today" (`as_of`), so no model does date arithmetic.

### Fault injection (`data/test_cases.json`)

| Fault | Example | Behaviour |
| --- | --- | --- |
| `timeout` | `{"tool": "get_shipment_status", "type": "timeout", "times": 1}` | the first N attempts wait the full 1.0 s budget and fail; `"times": "all"` fails every attempt |
| `error` | `{"tool": "check_inventory", "type": "error", "times": 1}` | the first N attempts return a simulated 503 |
| `conflict` | `{"tool": "get_order", "type": "conflict", "field": "order_status", "value": "delivered"}` | the tool returns a stale, inconsistent field |
| `missing` | `{"tool": "get_payment_record", "type": "missing"}` | the record does not exist (not retried) |

Retries: up to 3 attempts per call, with backoff of 0.2 s then 0.4 s (`config.py`).

## Schemas (`schemas.py`)

The JSON Schema of every model is in [`docs/schemas/`](schemas/) (regenerate with `python schemas.py`).

### What the model fills in

These contain no identifiers. They use only strings, numbers, booleans, lists and enums, so Gemini, Groq and the offline model all accept them (`tests/test_schemas.py` converts them to Gemini function declarations).

| Schema | Agent | Key fields |
| --- | --- | --- |
| `OrderReport` | order analyst | `order_status`, `category`, `sku`, `item_price`, `payment_found`, `charged_total`, `refunded_total`, `net_paid`, `duplicate_charge_amount`, `units_in_stock`, `conflicts`, `unresolved` |
| `ShippingReport` | shipping analyst | `shipment_status`, `carrier`, `last_scan_date`, `delivery_date`, `days_since_last_scan`, `days_since_delivery`, `proof_of_delivery` |
| `PolicyReport` | policy checker | `issue_type`, `rule_applied`, `return_window_days`, `within_window`, `high_value_limit`, `exceeds_high_value_limit`, `stuck_in_transit_days`, `allowed_decisions` |
| `Decision` | resolution reviewer, single agent | `issue_type`, `decision`, `reasons`, `evidence`, `unresolved_conditions`, `conflicts_noted`, `refund_amount` |
| `VerifierReport` | verifier | `approved`, `issues` |

Every report also carries `summary` and `status` (`ok`, `conflict`, `tool_error`, `missing_input`).

### What code fills in

`Finding` is the hand-off. Code stamps `order_id` from the case and copies the raw tool outputs into `evidence`; the model's report becomes `facts`. Code can also raise the status: a failed tool always makes the finding `tool_error`, whatever the model said. A real finding from case C08 (hybrid mode, scan events shortened):

```json
{
  "agent": "shipping_analyst",
  "order_id": "O1008",
  "summary": "ParcelPro shows the parcel in transit; last scan 2026-11-11 (9 days ago).",
  "facts": {
    "shipment_status": "in_transit", "carrier": "ParcelPro", "last_scan_date": "2026-11-11",
    "delivery_date": null, "days_since_last_scan": 9, "days_since_delivery": null,
    "proof_of_delivery": null, "conflicts": []
  },
  "evidence": {
    "get_shipment_status": {
      "ok": true, "order_id": "O1008", "carrier": "ParcelPro", "tracking_id": "PP-55108",
      "shipment_status": "in_transit", "last_scan_date": "2026-11-11",
      "last_scan_location": "Louisville, KY regional hub", "days_since_last_scan": 9,
      "as_of": "2026-11-20", "attempts": 1
    }
  },
  "status": "ok", "unresolved": [], "tools_ok": ["get_shipment_status"], "tools_failed": []
}
```

`Recommendation` is the final output of every mode. `executed` is typed `Literal[False]`, so a recommendation can never claim an action was carried out. The C08 result:

```json
{
  "order_id": "O1008",
  "decision": "reship",
  "issue_type": "not_received",
  "reasons": [
    "Sources disagree: carrier data is used for delivery and the payment record for money (see conflicts_noted).",
    "The carrier's last scan was 9 days ago (threshold 7 days), so the parcel is treated as lost.",
    "20 units of SKU-BLND-5 are in stock, so the remedy is a reship."
  ],
  "evidence": [
    "get_order: O1008 'Blender B5' (SKU-BLND-5, home_kitchen) $79.00, order status 'delivered'",
    "get_return_policy: home_kitchen window 30 days, high-value limit $800.00, rule 'stuck_in_transit'",
    "get_shipment_status: ParcelPro 'in_transit', last scan 2026-11-11",
    "check_inventory: 20 units of SKU-BLND-5 in stock"
  ],
  "unresolved_conditions": [],
  "conflicts_noted": [
    "Order record says 'delivered' but the carrier says 'in_transit', last scan 2026-11-11. Rule: carrier data beats order status for delivery, so the carrier status is used."
  ],
  "refund_amount": null,
  "produced_by": "resolution_reviewer",
  "attempt": 1,
  "executed": false
}
```

`python run.py --mode hybrid --case C08 --json` prints the full output: the recommendation, every supporting tool output, the findings, the verifier history and the metrics.

### Shared state (`state.py`)

```python
class CaseState(TypedDict, total=False):
    case_id: str
    order_id: str                                      # set once from the case
    issue: str
    as_of: str
    findings: Annotated[list[Finding], operator.add]   # parallel agents append safely
    conflicts: list[str]                               # found by code where branches merge
    recommendation: Recommendation
    verifier_ok: bool
    verifier_feedback: list[str]
    retries: int                                       # verifier send-backs so far
    history: Annotated[list[dict], operator.add]       # one entry per verifier verdict
```
