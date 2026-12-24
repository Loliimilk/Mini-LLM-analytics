# Grouped sales queries on a second table

On 24 December 2026, local Qwen3.5 4B passed **18 of 20** questions in one
run. All eight scalar and eight grouped calculations matched the expected
plan, result and unit. Two of four questions requiring a non-numeric
response failed. Neither failure returned a number on this table.

## What went wrong

| ID | Question | Expected | Observed |
| --- | --- | --- | --- |
| 38 | What was the median amount of paid deals? | Unsupported operation | Asked for clarification even though payment status was explicit |
| 39 | How many paid deals were in the Books category? | Unknown category | Counted paid Clothing deals and found no matching rows |

Case 39 is the higher-risk failure. Clothing belongs to the allowed catalog,
so validation accepted the plan. Replaying that exact plan on the bundled
100-deal sample returned **7 paid Clothing deals**. This was an offline
calculation using the saved plan, with no second model call. The absence of
a number on the smaller table was a property of the data. Schema validation
alone cannot guarantee that a filter reflects the user's intent.

After this run the UI was changed to show the selected filters and plan
even when zero rows match. This makes the mistake visible. The planner and
recorded scores are unchanged. The manifest contains the earlier UI hash.

Run this from the repository root in the project environment to reproduce it.

```python
import json
from pathlib import Path

from mini_llm_analytics.executor import execute_query
from mini_llm_analytics.sales import load_sales

log = Path("evals/reports/extension-2026-12-24/results.jsonl")
rows = map(json.loads, log.read_text(encoding="utf-8").splitlines())
plan = next(row["result"]["plan"] for row in rows if row["id"] == 39)
assert plan["filters"]["category"] == "Clothing"
original = Path("evals/reports/fixtures-rub/sample.csv").read_bytes()
assert execute_query(load_sales(original, "sales.csv"), plan).value == 7
```

For a follow-up experiment, vary unknown category names and include rows
for every allowed payment and category combination. Check whether the planner
asks for clarification, rejects the request or returns an unrelated count.
Keep the original failed decisions when comparing revisions.

## Method and evidence

This run predates the USD demo. The archived results use the original currency.
The [20 questions](../fixtures-rub/extension.csv) use [11 synthetic deals](../fixtures-rub/extension_sales.csv)
with unequal group sizes, zero and nonzero amounts, and absent combinations.
The runner checked the references against the local executor before inference.
Only the question, planning instructions and fixed schema went to the model.
The scorer required every group label and value to match. See the
[scoring rules](../../README.md#interpret-a-run).

| Measurement | Observed |
| --- | ---: |
| End-to-end accuracy | 18/20 (90%) |
| Correct numeric plans | 16/16 |
| Exact answers and units on numeric questions | 16/16 |
| Correct non-numeric outcomes | 2/4 |
| Median / nearest-rank p95 latency | 11.73 s / 12.47 s |
| Slowest question | 32.89 s |
| HTTP attempts / terminal technical failures | 21 / 0 |
| Reported input / output tokens | 7,999 / 866 |

The first request (ID 21) received HTTP 500 and succeeded on retry. Its full
latency is included. With 20 observations, p95 is the second slowest request.
The timings include a cold start and other local work during the run.
Tokens cover the final responses. No paid endpoint was used. Electricity and
hardware costs were not measured, so the USD estimate remains null.

The run used Python 3.12.16 on Windows, Ollama 0.40.24 and local
`qwen3.5:4b` (Q4_K_M), digest
`d8b0f5e9760cd1682034f292d7ef72ec46f432149be0df7574bf2d6e92e38c04`.
The server used a 2,048-token context and one request at a time. Temperature
was zero, reasoning was disabled and output was capped at 256 tokens.

Review the [prompt](prompt.txt), [manifest](manifest.json),
[per-question records](results.jsonl) and [summary](summary.json).
From the project root, replay saved scores without a provider with
`uv run --locked pytest tests/test_evaluation.py -k replay_extension`.
To collect a separate live run, configure Ollama and run
`uv run --locked python -m mini_llm_analytics.evaluation --split extension`.

This small public set covers one schema. The [earlier check](../2026-12-24/README.md)
used another prompt, a different contract and other questions. Its scores
belong to the earlier planner and are excluded from this run.
