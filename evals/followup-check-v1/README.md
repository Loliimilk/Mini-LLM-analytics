# Follow-up check on two new tables

Can a planner keep a condition the user already gave, use a later
clarification and stop when a business rule is still undefined?

The [collection protocol](protocol.md) was written before inference.
A separate authoring agent created the [eight inputs](cases.jsonl) without
reading the app, its prompts or earlier examples. The author knew the
supported operations and the two types of first clarification. This is
a targeted synthetic check, with no external user study. The questions
are public after the initial run.

## What counts as evidence?

| Table | Two calculations | Two requests that need another response |
| --- | --- | --- |
| [Trays](germination_trays.csv) | Totals by crop under full light, mean seeds per tray for rye | Define good germination, identify a greenhouse location that is absent |
| [Exhibitions](museum_exhibitions.csv) | Counts by gallery for 2025 openings, counts over 200 visitors for 2025 closings | Define a major exhibition, request two grouping dimensions |

An exhibition that closed with exactly 200 visitors is excluded. One that
closed with 201 is included. Another attracted 312 visitors and closed in
2026, so using its opening date would change the selection. The
[reference test](../../tests/test_followup_check.py) checks the source
rows and recomputes all four answers directly from CSV before comparing
them with the executor's results.

Read [the recorded experiment](../reports/followup-check-v1-2026-12-27/README.md)
for raw model decisions, local review outcomes and later regression probes.
The [controlled review tests](../../tests/test_followup_review.py) also
exercise valid plans the model might never produce. They intentionally
change one part of a plan at a time. They do not measure model accuracy.

## Reproduce the checks

From the repository root, run the tests offline with Python 3.12.

```sh
uv run --locked pytest -q tests/test_followup_check.py tests/test_followup_review.py tests/test_followup_reports.py
```

For a new run, configure a [loopback chat provider](../followup-v1/README.md#run-locally).
Both commands send only approved synthetic inputs. They write new folders
under the ignored `evals/runs/` directory. They leave the archive unchanged.

```sh
uv run --locked python -m mini_llm_analytics.followup_eval --suite followup-check-v1 --prompt baseline
uv run --locked python -m mini_llm_analytics.followup_eval --suite followup-check-v1 --prompt clarified
```

Pass the printed paths to `mini_llm_analytics.followup_score`, baseline
first. Keep the model and runtime settings fixed. A new measurement on
these public cases is a regression check. The separate business question
check split remains reserved.

## Read the comparison

- `before_review` includes the validated model decisions, errors, retries
  and observed latency. It counts refusals with an incorrect reason as failures.
- `review_audit` separates correctly intercepted mistakes, correct plans
  incorrectly blocked, wrong proposals with nonempty results that remain
  available, and refusals on answerable questions.
- `resolved` counts correct decisions that survive review. This includes
  a justified refusal or clarification. The proposed calculation must match
  the reference plan, value, unit, contributing rows and exclusions.
- `prompt_check` tests the [decision rule](protocol.md#decision-rule) only
  for a baseline-to-clarified comparison on the same model. Changed checks
  or scoring code turn the result into an offline projection. An apparent
  improvement on the projection cannot authorize a prompt change.
