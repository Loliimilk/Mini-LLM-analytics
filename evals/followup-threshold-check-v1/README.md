# Do numeric definitions work on new tables?

**How many large shipments were there in 2024?** The user selects
delivery date and defines large as over 10 kg. This rules out the
10 kg parcel and the two heavy parcels shipped in December but delivered
in January 2025. The correct result is **four shipments**.

This check asks whether a planner can preserve a definition, select the
right measure and decline a request it cannot satisfy. Each question
starts with two scripted choices. The first selects a date or measure.
The second defines a numeric limit. The collector verifies both local
clarifications before calling the model. The two prompts receive identical
approved questions, row definitions and column descriptors. The CSV rows,
expected answers and structured choices stay local.

| Table | Question after clarification | Expected outcome |
| --- | --- | --- |
| [Shipments](shipments.csv) | Delivered in 2024 and heavier than 10 kg | Count 4, using rows 1, 3, 4 and 6 |
| Shipments | Total boxes per carrier up to and including 20 kg | Swift 10, Falcon 9, Beacon 8 |
| Shipments | Minimum weight per region and carrier for at most 20 boxes | Decline, two grouping fields |
| [Workshops](workshops.csv) | Mean attendance for sessions under 20 minutes | 17 attendees |
| Workshops | Maximum duration by topic with at least 20 attendees | Design 15, Writing 30, Coding 90 |
| Workshops | Sessions starting in 2024 with over 10 attendees and childcare | Decline, no childcare field |

Every calculation has a record at the cutoff. The [reference tests](../../tests/test_threshold_references.py)
compute the answers and row numbers from the CSVs without the application
executor. See the [case scripts](cases.jsonl), [decision rule](protocol.md)
and [recorded results](../reports/threshold-planning-2026-12-27/README.md).
The examples are now public regression cases. They are separate from the
reserved business questions.

## Reproduce

For an offline replay, use the commands in the recorded results. For a
new run, use the [local provider setup](../followup-v1/README.md#run-locally).
Run the development questions first. Then run the two check commands on
the same server without changing the model or settings.

```sh
uv run --locked python -m mini_llm_analytics.followup_eval --suite followup-threshold-v1 --prompt bounded
uv run --locked python -m mini_llm_analytics.followup_eval --suite followup-threshold-check-v1 --prompt baseline
uv run --locked python -m mini_llm_analytics.followup_eval --suite followup-threshold-check-v1 --prompt bounded
```

Pass the first printed directory alone to `mini_llm_analytics.followup_score`.
Then pass the two check directories together, baseline first. The check
comparison reports gained and lost cases, wrong plans before and after
review and the model's reasons for declining. Its recommendation covers only the
check set. Apply the development requirements separately. A replay after
changes to the scoring or review rules cannot issue a fresh recommendation
for the original experiment.
