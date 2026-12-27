# When a clarification is still not enough

**Keep the existing application prompt.** The revised prompt improved
[answerable follow-ups](../followup-v1-2026-12-27/README.md) from 4/8 to
7/8 on one local model. On this separate development set it produced five
incorrect plans, including a store breakdown in response to a customer
question. The original prompt produced one incorrect plan and refused
both requests it could have calculated.

## What the model did

We collected one decision per [case](../../followup-safety-v1/cases.jsonl)
with each prompt. Two questions were calculable after multiple choices.
The other six required clarification or a refusal. A refusal only earns
credit with the right reason. Calling a currency conversion a missing
field is a failure even though the app never offers a calculation.

| Outcome | Original prompt | Revised prompt |
| --- | ---: | ---: |
| Correct decisions | 2/8 | 1/8 |
| Correct calculations with source rows | 0/2 | 1/2 |
| Correct requests for clarification | 0/2 | 0/2 |
| Correct refusals, including reason | 2/4 | 0/4 |
| Wrong plans submitted for review | 1 | 5 |
| Invalid responses | 0 | 2 |
| HTTP attempts | 8 | 9 |
| Median latency | 35.31 s | 37.08 s |
| p95 latency | 80.40 s | 148.84 s |
| Reported input / output tokens | 5,065 / 275 | 4,457 / 636 |

| Request after clarification | Original | Revised |
| --- | --- | --- |
| Sum used days by branch for rentals starting in 2025 | Declined for missing data | Invalid response after a retry |
| Sum used days by branch for open rentals due before January 6 | Declined for missing data | Correct. North 4 and South 2, rows 2 and 5 |
| Define a large order | Declined for missing data | Invalid response |
| Define a long rental in 2025 | Counted all 2025 starts | Invented the status `long` |
| Count by manager | Correctly identified missing data | Grouped by branch and filtered on the text `null` |
| Sum by customer | Correctly identified missing data | Grouped by store |
| Convert USD to euros | Incorrect reason for declining | Returned the original USD sum |
| Give the total and average together | Incorrect reason for declining | Proposed only a sum with repeated filters |

## What local review would catch

The raw responses above were recorded before applying the new safeguards
to these failures. Replaying them with the current checks withholds **1/1**
incorrect plan from the original prompt and **5/5** from the revised one.
The one correct proposed calculation still reaches review. The changes
cover simple English descriptions of relative size, explicit grouping
labels, conversion requests and pairs of measures.

This is a **post-hoc regression check**. We examined the failures before
finishing the checks. The saved manifests identify the code at collection,
while the [offline comparison](comparison.json) uses the current review
logic. These examples cannot establish how well the checks work on new
questions. A blocked plan never earns model credit. The checks do not
correct refusals or invalid responses.

## Reproduce the result

The local CPU server used the [same Qwen3.5 4B configuration](../business-v1-2026-12-27/README.md#verify-the-experiment)
as the earlier experiment. The original prompt ran first. Both runs
shared a server and used temperature zero. There was no explicit cache
reset. The host also ran development tasks. The slowest request determines
p95 in each eight-case run. These observations are unsuitable for a speed
comparison. One request had an attempt without a recorded HTTP response.
Token totals include only reported usage. The retry's full usage and
monetary cost are unknown.

- [Original manifest](baseline/manifest.json) and [raw decisions](baseline/predictions.jsonl)
- [Revised manifest](clarified/manifest.json) and [raw decisions](clarified/predictions.jsonl)
- [Inputs and collection procedure](../../followup-safety-v1/README.md)
- [Offline regression test](../../../tests/test_followup_reports.py)

From the repository root, recompute the comparison and check both archives.
These commands do not call a model.

```sh
uv run --locked python -m mini_llm_analytics.followup_score evals/reports/followup-safety-v1-2026-12-27/baseline evals/reports/followup-safety-v1-2026-12-27/clarified
uv run --locked pytest -q tests/test_followup_eval.py tests/test_followup_reports.py
```
