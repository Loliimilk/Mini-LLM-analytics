# Which wrong plans can a local review catch?

On 27 December 2026 the app gained local checks before and after the
model call. The checks can ask a question or withhold a mismatched plan.
They never rewrite the calculation. The original prompt remains the default.

Two experiments answer different questions. First we replayed existing
decisions to measure which failures the checks intercept. Then we made
four new requests with explicit answers to the app's clarification questions.

## Replay of development decisions

Each row reuses one [baseline](../business-v1-2026-12-27/README.md) or
[experimental prompt](../business-prompts-2026-12-27/README.md) run on
36 questions from 12 task families. The questions, approved fields and
original predictions stayed fixed. All four runs used the same invoices.

| Prompt and context | Original correct | Correct after checks | Wrong plans stopped | Correct plans stopped | Wrong plans left |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Default, raw](baseline-raw.json) | 2/36 | 9/36 | 0/0 | 0 | 0 |
| [Default, confirmed](baseline-confirmed.json) | 9/36 | 15/36 | 0/3 | 0 | 3 |
| [Candidate, raw](candidate-raw.json) | 21/36 | 30/36 | 11/12 | 0 | 1 |
| [Candidate, confirmed](candidate-confirmed.json) | 21/36 | 30/36 | 10/11 | 0 | 1 |

**All gains came from correct clarifications and refusals.** The number
of correct calculations was unchanged. Each run would skip nine provider
calls. These cover an undefined cutoff, a filter on group totals and a missing
tax measure. The replay makes no latency or savings claim.

In each candidate run, four wrong plans would have returned a nonempty
result. All four were withheld. For example, [d12 technical](../business-prompts-2026-12-27/dev-confirmed/scores.jsonl#L36)
would have reported $22,700 as tax. The local check found no identifiable tax
amount in the shared numeric fields. A charge and a tax rate alone do not
establish the charged tax amount.

For both candidate runs five further plans triggered clarification after
the model call. These cases still count as failures because the original
question was answerable. The one remaining wrong proposal used
`Outstanding` for `Unpaid`. The app warns about the unmatched value but
cannot infer that these labels mean the same thing. Spelling suggestions
on the default run still require user approval and get no credit here.

The [rules](../../../src/mini_llm_analytics/intent_checks.py) were designed
after inspecting these failures. This is a regression check on familiar
English examples. The candidate still produced a wrong proposal where the
raw baseline had none. The independent check split remains reserved.

## Four new requests after one clarification

We used the original application prompt and the same local Qwen3.5 4B
configuration as the [baseline](../business-v1-2026-12-27/README.md#verify-the-experiment).
A script submitted synthetic CSV files to FastAPI as general uploads.
It used inferred types, explicit row descriptions and the listed columns.
In each case the first reply was a local clarification with zero provider
attempts. A scripted choice then produced an explicitly reviewed follow-up.
The model saw the sentence in the question. The structured choice stayed
in the application. No manual repairs or subsequent attempts were credited.

| Clarification | Manual reference | Live result after one follow-up |
| --- | --- | --- |
| Use sale year for distinct vehicles in 2024 | 2 vehicles, rows 3 and 4 | Invalid response rejected |
| Use accident date for the same question | 2 vehicles, rows 1, 2 and 3 | Correct plan, value and rows |
| Use invoice due date before 1 April 2026 | Forma 4,800, Alto 1,800, North 1,400 | Declined for missing data |
| Use net amount for totals per store | East 185, West 110 | Declined for missing data |

**One of four follow-ups produced the correct calculation.** The user
choices were scripted. This small exercise measures the model's response
to those follow-ups. It cannot establish how real users would respond.
The [recorded trials](clarifications.jsonl) omit session credentials and
revisions. The [manual reference checks](../../../tests/test_intent_reports.py)
use the [vehicle log](../../general/vehicles.csv), [receivables](../../business-v1/receivables.csv)
and a [new order table](orders.csv). Equal vehicle counts would have hidden
a date error if we had ignored the source rows.

## Reproduce the checks

From the repository root, replay saved proposals and verify the four
reference plans without a provider.

```sh
uv run --locked python -m mini_llm_analytics.review_eval evals/reports/business-prompts-2026-12-27/dev-confirmed
uv run --locked pytest -q tests/test_intent_checks.py tests/test_intent_reports.py tests/test_review_eval.py
```

The recorded decisions remain separate from any projected outcome.
The [API contract](../../../docs/local-api.md#optional-question-planning)
explains the user choices and the limits of the checks.
