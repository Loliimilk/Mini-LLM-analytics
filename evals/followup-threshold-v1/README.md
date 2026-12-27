# Does the planner preserve a numeric definition?

A customer calls a rental “long”. A colleague might include a one-day
rental while the customer excludes it. The table cannot settle that
choice. This development set tests whether the planner preserves the
user's comparison once they have supplied it.

Each [script](cases.jsonl) makes two choices in order. The first selects
a date or measure. The next defines a row filter. The collector verifies
the local clarification sequence before the first network call.
The model sees the question, both approved sentences, the shared column
descriptors and a row definition. No reference answer, cell sample or
structured focus object is attached.

| Input | Approved comparison | Expected result | Source rows |
| --- | --- | --- | --- |
| [Long rentals](../followup-v1/rentals.csv) starting in 2025 | `used_days > 1` | 2 | 2, 4 |
| Same | `used_days >= 1` | 4 | 2, 3, 4, 6 |
| [Small orders](../reports/intent-review-2026-12-27/orders.csv) by store | `gross_usd < 140` | Net total of 45 in East | 3 |
| Same | `gross_usd <= 140` | Net totals of 45 in East and 110 in West | 2, 3 |

The order filter and the measure use different columns. The file names
the currency in the headers. Its general upload has no assigned unit.
The scorer checks the plan, computed result, unit, contributing rows
and exclusions. An intercepted mistake still counts as a model failure.

These examples reuse public fixtures and known failure patterns. The
two pairs measure boundary handling on development data. They cannot
establish general performance on business questions.

## Reproduce

The [recorded run](../reports/followup-threshold-v1-2026-12-27/README.md)
can be replayed offline. To collect new decisions, use the
[local provider setup](../followup-v1/README.md#run-locally) and run
both commands with the same model from the repository root.

```sh
uv run --locked python -m mini_llm_analytics.followup_eval --suite followup-threshold-v1 --prompt baseline
uv run --locked python -m mini_llm_analytics.followup_eval --suite followup-threshold-v1 --prompt clarified
```

Pass the printed paths to `mini_llm_analytics.followup_score` in that order.
The older [incomplete clarification](../followup-safety-v1/README.md)
and [follow-up check](../followup-check-v1/README.md) scripts intentionally
preserve unanswered size questions to reproduce the original model inputs.
The live API and this suite require the definition first.

## Testing alternative instructions

The [next experiment](../followup-threshold-check-v1/README.md) keeps the
same reviewed questions. The [first revision](defined.txt) treats a
descriptive word as a numeric definition. The [second](bounded.txt) also
specifies how many filters a single bound and a calendar year require.
Use `--prompt defined` or `--prompt bounded` with this development suite.
The [report](../reports/threshold-planning-2026-12-27/README.md) preserves
both development runs separately from the comparison on new tables.
