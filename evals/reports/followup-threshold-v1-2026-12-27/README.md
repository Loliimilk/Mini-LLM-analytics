# A correct limit can still produce a wrong plan

**Neither prompt solved a complete question.** The current prompt declined
all four questions. The experimental one proposed four calculations that
would each select zero rows. The local review stopped all four before
the user could run them. The application prompt remains unchanged.

## What went wrong

We ran [two pairs of questions](../../followup-threshold-v1/README.md)
with the existing prompts and one local Qwen3.5 4B model. A scripted
user chose the date or measure and a numeric definition in each case.
Every question was answerable from the approved columns.

| Approved definition | Expected result | Experimental proposal | Review |
| --- | --- | --- | --- |
| More than 1 day | 2 rentals | Preserved the bound and added `status = "long"` | Filter mismatch |
| At least 1 day | 4 rentals | Preserved the bound and added `status = "long"` | Filter mismatch |
| Gross below 140 | East 45 | Preserved the bound and added `store = "small"` | Filter mismatch |
| Gross at most 140 | East 45, West 110 | Required gross to be both below and equal to 140 | Threshold mismatch |

The experimental prompt kept the numeric comparison in three cases,
yet failed the full selection in all four. Checking only the operator
would have missed three errors. The model treated the descriptive word
as a second condition after the user had already defined it.

| Observed on four questions | Current | Experimental |
| --- | ---: | ---: |
| Correct decisions | 0/4 | 0/4 |
| Refusals citing missing data | 4 | 0 |
| Incorrect calculations proposed | 0 | 4 |
| Incorrect calculations withheld | 0 | 4 |
| Incorrect calculations available to run | 0 | 0 |
| HTTP attempts | 5 | 4 |
| Median latency | 32.74 s | 38.53 s |
| p95 latency | 114.06 s | 80.89 s |
| Reported input / output tokens | 2,536 / 120 | 2,232 / 290 |
| Estimated cost in USD | Unknown | Unknown |

We used the [same local CPU configuration](../business-v1-2026-12-27/README.md#verify-the-experiment)
for two separate server launches with temperature zero. The current prompt
ran first. We ran the experimental prompt after observing the refusals.
One baseline attempt had no recorded HTTP status. Its retry succeeded.
The token totals reflect reported usage only. No prices were configured.
The machine was shared with other development tasks. At this sample size
p95 is the slowest request. These timings do not establish a speed advantage.

## What the tests establish

The [boundary tests](../../../tests/test_threshold_review.py) independently
select rows from CSV for eight hand-written plans on orders, rentals and
exhibitions. They check four strict and inclusive pairs and 16 controlled
changes to the comparison or decimal. The [HTTP tests](../../../tests/test_table_planner.py)
exercise approval, hidden fields and calculation against a simulated
provider. The browser test uses a scripted model response. Only the
archived decisions below came from the live model.

The two question families are public development examples. We had seen
the extra “long” filter in earlier work and designed a check for it.
This is a regression test. A future experiment could compare the full
question with a user-approved rewrite that replaces the adjective with
the confirmed predicate. Evaluate other domains before changing defaults.

## Verify offline

- [Current prompt manifest](baseline/manifest.json) and [decisions](baseline/predictions.jsonl)
- [Experimental prompt manifest](clarified/manifest.json) and [decisions](clarified/predictions.jsonl)
- [Frozen scores](comparison.json) and [replay assertions](../../../tests/test_followup_reports.py)

```sh
uv run --locked python -m mini_llm_analytics.followup_score evals/reports/followup-threshold-v1-2026-12-27/baseline evals/reports/followup-threshold-v1-2026-12-27/clarified
uv run --locked pytest -q tests/test_threshold_review.py tests/test_table_planner.py tests/test_followup_eval.py tests/test_followup_reports.py
```
