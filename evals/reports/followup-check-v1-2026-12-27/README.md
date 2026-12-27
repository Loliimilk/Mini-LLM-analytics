# Can a follow-up keep the user's conditions?

**Keep the current prompt.** Each prompt resolved one of eight questions.
The revised prompt produced a correct breakdown of exhibition openings
by gallery, but lost a correct refusal on a missing greenhouse location.
Five incorrect plans could still reach the user's review screen with the
revised prompt, compared with one for the original.

## First measurement

A separate authoring agent prepared [eight synthetic questions](../../followup-check-v1/README.md)
across two new tables. It knew the task constraints and had no access to
the app, prompts or earlier cases. Each run started with the same questions
and one scripted user choice per question. A [written protocol](../../followup-check-v1/protocol.md)
fixed the release criteria before inference. The application checks were
those in [9bbb072](https://github.com/Loliimilk/Mini-LLM-analytics/commit/9bbb0723667aa393a3b9b951093e51edddb22a81).
The separate business check split was not used.

| Outcome | Original | Revised |
| --- | ---: | ---: |
| Correct decisions before review | 1/8 | 1/8 |
| Correct calculations with matching evidence | 0/4 | 1/4 |
| Correct requests for clarification | 0/2 | 0/2 |
| Correct refusals, including the reason | 1/2 | 0/2 |
| Refusals on answerable questions | 4/4 | 0/4 |
| Wrong plans proposed | 1 | 7 |
| Wrong plans withheld by local checks | 0 | 2 |
| Wrong plans available to review | 1 | 5 |
| Of those, plans yielding a nonempty result | 1 | 2 |
| Correct decisions after review | 1/8 | 1/8 |

The original prompt refused seven questions. The revised one proposed
calculations for all eight. One of the revised counts correctly used the
opening year and returned three exhibitions in East and two in West.
Both prompts counted **all** openings when asked about major exhibitions.
The user had selected a date field but had never defined “major”.
The revised prompt also dropped the theme from a gallery-and-theme count.

A proposal requires user confirmation before execution. The scorer ran
plans offline to check the selected rows, exclusions, values and units.
A withheld mistake earns no credit. The [frozen comparison](comparison.json)
records every decision and all four failed criteria.

## Runtime observations

| Measurement | Original | Revised |
| --- | ---: | ---: |
| Median latency | 23.92 s | 28.50 s |
| p95 latency | 63.31 s | 65.61 s |
| HTTP attempts / technical failures | 8 / 0 | 8 / 0 |
| Input / output tokens | 5,084 / 330 | 4,476 / 463 |
| Estimated cost in USD | Unknown | Unknown |

The original prompt ran first on the same local [Qwen3.5 4B CPU setup](../business-v1-2026-12-27/README.md#verify-the-experiment).
The shared machine also ran development tasks. There was no deliberate
cache reset. With eight requests per prompt, p95 is the slowest request.
This single ordered run cannot establish a speed advantage or predict
performance on other models. No token prices were configured.

- [Original manifest](baseline/manifest.json) and [decisions](baseline/predictions.jsonl)
- [Revised manifest](clarified/manifest.json) and [decisions](clarified/predictions.jsonl)

## Changes after inspecting the failures

The following results reuse the archived decisions with updated local
checks. There were no additional model calls. The inputs are now public
regression examples. A fresh set would be needed to assess generalization.

| Offline replay | Original | Revised |
| --- | ---: | ---: |
| Wrong plans withheld | 1/1 | 4/7 |
| Wrong plans still available | 0 | 3 |
| Of those, plans yielding a nonempty result | 0 | 0 |
| Correct decisions after review | 1/8 | 1/8 |

The updated checks ask for a definition of “major”, reject a partial
breakdown on two named dimensions and catch invented numeric bounds on
seeds sown. The existing date check still catches the mixed opening and
closing dates. There is also a trade-off. The app now allows an average
per tray when the owner defines one tray per row. This fixes a false
grouping warning but also lets a plan with the wrong spelling reach review.

All three remaining wrong plans select zero rows. The model received
approved labels and types without sample values. It wrote `rye` where
the CSV contains `Rye` and `full light` where the CSV contains `Full`.
These fields were inferred as text, so category spelling suggestions
did not apply. Exact spelling was unavailable to the model. The latter
plan also invented a crop filter. A separate proposal treated a greenhouse
location as a light level despite the absence of a location column.
The next experiment should test explicit local value confirmation while
keeping raw cells out of the model request.

## Controlled checks without a model

We also passed all four reference plans and ten deliberately altered
plans through the [review tests](../../../tests/test_followup_review.py).
Each edit changed one aspect of a reference. These tests isolate local
logic even when a model refuses the question.

| Local checks | At first inspection | After changes |
| --- | ---: | ---: |
| Correct plans withheld | 1/4 | 0/4 |
| Deliberate errors caught | 4/10 | 9/10 |

The [initial observations](review-probes.json) predate the rule changes.
The remaining missed edit drops the “under full light” condition. A
matching group and correct total column cannot establish whether a
category restriction was preserved.

## Verify offline

Run from the repository root. The [archive test](../../../tests/test_followup_reports.py)
checks both prediction files and manifests against the frozen comparison,
then verifies the later review results separately. The scorer returns
`replay_only` when the review or scoring code has changed.

```sh
uv run --locked python -m mini_llm_analytics.followup_score evals/reports/followup-check-v1-2026-12-27/baseline evals/reports/followup-check-v1-2026-12-27/clarified
uv run --locked pytest -q tests/test_followup_check.py tests/test_followup_review.py tests/test_followup_reports.py
```
