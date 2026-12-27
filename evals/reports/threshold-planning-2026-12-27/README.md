# Better calculations, two missed reasons to decline

**Keep the current application instruction.** On six new questions the
[revision](../../followup-threshold-v1/bounded.txt) solved all four
calculations. It also offered a wrong calculation for *both* questions
that required a refusal. The [baseline](baseline/manifest.json) solved
two calculations and offered one wrong calculation. Neither met the
quality target. The revision is available only in the evaluation tools.

## Same model, same questions, different instructions

We compared two system messages on a local Qwen3.5 4B model. A separate
author wrote the [six questions](../../followup-threshold-check-v1/README.md)
without seeing the earlier examples or the instructions. The user had
already chosen a measure or date and supplied a numeric definition.
A correct calculation required the intended plan, answer, unit, source
rows and exclusions. A refusal had to give the correct reason.

| Task | Baseline | Revision |
| --- | --- | --- |
| Shipments delivered in 2024 over 10 kg | 4, correct | 4, correct |
| Total boxes by carrier, weight at most 20 kg | Declined despite sufficient data | Swift 10, Falcon 9, Beacon 8 |
| Minimum weight per region **and** carrier, at most 20 boxes | Declined for missing data, wrong reason | Returned a single minimum of 6 kg |
| Mean attendance at workshops under 20 minutes | 17, correct | 17, correct |
| Longest session by topic with at least 20 attendees | Declined despite sufficient data | Design 15, Writing 30, Coding 90 minutes |
| Workshops in 2024 with over 10 attendees that offered childcare | Ignored childcare, counted 5 | Ignored childcare, counted 5 |

The third request requires two grouping keys. The executor supports one.
The last request needs data the table does not contain. Counting every
session that meets the other two conditions gives a plausible number
for a different population.

| Frozen comparison | Baseline | Revision |
| --- | ---: | ---: |
| Correct decisions | 2/6 | 4/6 |
| Correct calculations | 2/4 | 4/4 |
| Required refusals with correct reason | 0/2 | 0/2 |
| Unnecessary refusals | 2 | 0 |
| Incorrect calculations proposed | 1 | 2 |
| Incorrect calculations available at collection time | 1 | 2 |
| HTTP attempts | 6 | 6 |
| Median latency | 20.86 s | 18.32 s |
| p95 latency | 60.64 s | 46.67 s |
| Reported input / output tokens | 3,990 / 469 | 3,852 / 306 |
| Estimated cost in USD | Unknown | Unknown |

The [frozen comparison](comparison.json) records two gains and no lost
correct answers. The [decision rule](../../followup-threshold-check-v1/protocol.md#decision-rule)
also requires two correct refusals, no increase in wrong proposals and
no wrong plan available to run. The revision failed all three checks.
These six examples measure a narrow class of follow-ups on one model.
They cannot establish overall accuracy.

## What changed after collection

We kept the original predictions and comparison intact. We then changed
[local review](../../../src/mini_llm_analytics/intent_checks.py) to catch
two specific omissions. The review now recognizes two named grouping
fields in phrases such as “per region and carrier”. It also asks for
clarification when a short phrase such as “offered parking” has no
corresponding filter on a shared label or matching text value.

| Offline replay of the same model responses | Baseline | Revision |
| --- | ---: | ---: |
| Incorrect plans withheld | 1/1 | 2/2 |
| Correct plans withheld | 0/2 | 0/4 |
| Incorrect plans still available | 0 | 0 |
| Correct decisions | 2/6 | 4/6 |

Withholding an answer earns no credit. These are regression fixes based
on observed errors. The English checks can miss paraphrases or ask for
clarification when an alias has a different meaning. We did not test
the updated checks on a second unseen set. The offline scorer reports
`replay_only` because `intent_checks.py` changed. The [replay tests](../../../tests/test_followup_reports.py)
verify both the original decision and the later review. The [API tests](../../../tests/test_table_planner.py)
use a simulated provider to check that no blocked plan reaches the client.

## Development history

On the [four familiar questions](../../followup-threshold-v1/README.md)
the existing instruction had refused all four in the [previous experiment](../followup-threshold-v1-2026-12-27/README.md).
The two new runs used the same approved input hashes, tables, schema,
model and settings. The collector and scoring files changed both after
the earlier experiment and between the two development runs. These are
separate observations.

| Development run | Correct | Wrong plans stopped | HTTP attempts | Median | p95 | Input / output tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Definition with examples](development.json) | 2/4 | 2 | 5 | 27.18 s | 139.87 s | 2,796 / 262 |
| [Explicit filter counts](revised.json) | 4/4 | 0 | 4 | 20.11 s | 40.92 s | 2,444 / 236 |

The [first version](../../followup-threshold-v1/defined.txt) fixed both
order totals. For rentals it added `status = "long"` even though the
user had defined “long” in days. Both plans would have returned no rows.
The local check withheld them. One request had an attempt without an
HTTP status before its retry succeeded.

The [revision](../../followup-threshold-v1/bounded.txt) gives the model
a filter count for a simple numeric definition and a date range. It
also changes the worked examples and wording. We cannot isolate which
edit mattered. The model now counted **2** rentals over one day and
**4** lasting at least one day. It kept the net amount separate from
the gross limit for both store totals. None of these four answers
qualifies as evidence on a new question.

The [protocol amendment](../../followup-threshold-check-v1/protocol.md#development-amendment-before-the-first-check-run)
records the revision before the comparison on new tables. The CSVs
and references had been inspected to verify the answers. No model
decisions on those tables were used to choose the revision.

## Verify the measurements

We used one local Qwen3.5 4B model with the [recorded CPU settings](../business-v1-2026-12-27/README.md#verify-the-experiment).
Each development run started a separate server. The comparison used
one server, baseline first, once per question in file order. The model
received the approved question, shared column descriptors and row
definition. Only the system instruction changed between the two runs.
The JSON schema, transport settings, Python version and source hashes
matched. The [reference tests](../../../tests/test_threshold_references.py)
check the answers directly against the CSV files.

The latency includes retries. At these sample sizes p95 is the slowest
request. The CPU was shared, and doing the baseline first may influence
caching. These timings do not establish which instruction is faster.
Token counts include only usage reported by the provider. No prices
were configured. Unknown dollar costs are stored as `null`.

| Run | Settings and hashes | Recorded decisions |
| --- | --- | --- |
| First development run | [Manifest](development/manifest.json) | [JSONL](development/predictions.jsonl) |
| Revised development run | [Manifest](revised/manifest.json) | [JSONL](revised/predictions.jsonl) |
| Baseline on new tables | [Manifest](baseline/manifest.json) | [JSONL](baseline/predictions.jsonl) |
| Revision on new tables | [Manifest](bounded/manifest.json) | [JSONL](bounded/predictions.jsonl) |

Replay the saved decisions without a model from the repository root.
See the [collection instructions](../../followup-threshold-check-v1/README.md#reproduce)
for a new live run.

```sh
uv run --locked python -m mini_llm_analytics.followup_score evals/reports/threshold-planning-2026-12-27/development
uv run --locked python -m mini_llm_analytics.followup_score evals/reports/threshold-planning-2026-12-27/revised
uv run --locked python -m mini_llm_analytics.followup_score evals/reports/threshold-planning-2026-12-27/baseline evals/reports/threshold-planning-2026-12-27/bounded
uv run --locked pytest -q tests/test_threshold_references.py tests/test_followup_eval.py tests/test_followup_reports.py
```
