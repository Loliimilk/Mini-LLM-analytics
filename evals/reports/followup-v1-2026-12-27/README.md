# Does one clarification resolve the question?

**One local model, two prompts.** We sent eight scripted follow-ups to
Qwen3.5 4B with the [app prompt](../general-2026-12-25/prompt.txt), then
repeated them with a [shorter instruction](../../followup-v1/clarified.txt)
that explains how to preserve the original question after a field choice.
The provider saw the same user messages in the same order. No rows, reference
answers or local review decisions were included.

| Measure | App prompt | Revised prompt |
| --- | ---: | ---: |
| Resolved after one choice | 4/8 | 7/8 |
| Earlier cases | 1/4 | 3/4 |
| Rental cases | 3/4 | 4/4 |
| Wrong proposals reaching review | 0 | 0 |
| Refusals on calculable questions | 3 | 0 |
| Invalid responses | 1 | 1 |
| Median latency | 47.33 s | 33.96 s |
| p95 latency | 74.97 s | 39.44 s |
| Input / output tokens | 4,986 / 699 | 4,378 / 403 |
| HTTP attempts | 8 | 8 |

Three cases improved. No case regressed. Neither run required a transport
retry, a local block or a manual repair. No token prices were supplied,
so cost is unknown. A case counts only if the plan, answer, unit and
source rows all match and local review permits the calculation.

The revised prompt stays in the evaluation CLI. We only tested one model
on answerable questions. Before changing the app, check whether it still
asks for clarification or declines when the user's first choice leaves
part of a request unresolved.

## Which answers changed?

**How much is past due per client for invoices with status Unpaid?**
The app first asks for the cutoff. The user chooses `due_date` and
**before April 1, 2026**. With the original instruction the model declined
for missing data. With the revised instruction it proposed the following
calculation on the [synthetic invoices](../../business-v1/receivables.csv).

| Step | What the reviewer should see |
| --- | --- |
| Measure | Sum `amount_usd` |
| Filter | `status = Unpaid` and `due_date < 2026-04-01` |
| Group | One total per client |
| Evidence | Invoice rows 2, 4, 5 and 7. The $9,000 invoice due exactly on April 1 is excluded. |

Python produces **Forma $4,800**, **Alto $1,800** and **North $1,400**.
The row description specifies USD. The fixture uses inferred types, so
the executor returns the numbers without a confirmed unit.

**What is the total per store?** Selecting `net_usd` also changed a
refusal into the correct grouped sum, East 185 and West 110. The prompt's
worked example has a similar structure, including the same column positions.
This case provides limited evidence of transfer to another task.

**How many distinct vehicles in 2024?** Both prompts handled accident
date correctly. Both failed validation after the user chose sale year.
The expected result is 2 in either case. Different source rows distinguish
the answers. The logs keep the failure code and exclude raw invalid replies,
so they cannot identify the precise validation error.

**What is the maximum for each branch?** With `used_days` selected on
the [rental log](../../followup-v1/rentals.csv), the revised instruction
produced a maximum of 4 for North and 2 for South. The baseline declined.
Both prompts used the requested date for row counts in 2025 and correctly
excluded the rental due on January 6 from the open, overdue count.

## Scope and reproducibility

These are eight scripted choices on six original questions. Each prompt
ran once. The first four inputs match the [earlier experiment](../intent-review-2026-12-27/README.md#four-new-requests-after-one-clarification).
Both runs here were collected again. The last four use a new rental table.
All belong to development. The business check split remains reserved.

The model, CPU server settings and command match the [local configuration](../business-v1-2026-12-27/README.md#verify-the-experiment).
One server handled both runs, baseline first, with no explicit cache reset.
The shared Windows machine also ran development tasks during collection.
Latency includes transport retries and excludes model startup. With eight
observations the p95 is simply the slowest request. Run order, cache reuse
and background load prevent a reliable speed comparison.

- [Baseline manifest](baseline/manifest.json) and [decisions](baseline/predictions.jsonl)
- [Clarified manifest](clarified/manifest.json) and [decisions](clarified/predictions.jsonl)
- [Paired scores and checksums](comparison.json) and [evaluation protocol](../../followup-v1/README.md)

From the repository root, recompute both reports offline. The test checks
the paired report against the saved JSON, including both file checksums.

```sh
uv run --locked python -m mini_llm_analytics.followup_score evals/reports/followup-v1-2026-12-27/baseline evals/reports/followup-v1-2026-12-27/clarified
uv run --locked pytest -q tests/test_followup_eval.py tests/test_followup_reports.py
```
