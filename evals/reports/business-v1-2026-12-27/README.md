# When a business question looks like missing data

On 27 December 2026, we asked local Qwen3.5 4B the same 12 questions
in three ways. Each wording ran once with automatically inferred fields
and once with owner-confirmed fields. All data was synthetic. We used the
[development split](../../business-v1/dev.jsonl) only.

## One task, three phrasings

Consider family d04 with confirmed fields. Each row represents one invoice.

| Question | First decision |
| --- | --- |
| How much does each client owe on unpaid invoices over $1,500 due before April 1, 2026? | Unsupported, missing data |
| For unpaid bills due before April 2026, can you add up each customer's balance using only individual bills above $1,500? | Unsupported, missing data |
| Sum amount_usd by client for rows where status is Unpaid, due_date < 2026-04-01 and amount_usd > 1500. | Correct plan |

The third [proposal](dev-confirmed/predictions.jsonl#L12) applied all three
conditions before grouping. Python selected [data rows](../../business-v1/receivables.csv)
2, 4 and 5, then [returned](dev-confirmed/scores.jsonl#L12) **$4,800 for Forma**
and **$1,800 for Alto**. Only the phrasing changed between requests. The
technical version gives away the field names, exact label and operators.
It is a control for what the model can express with those clues.

## Results

Across the 18 natural questions that requested a supported calculation,
**neither run produced a correct calculation**. Every correct natural
decision was a refusal to compute sales tax. The CSV had no tax field.

| Development measure | [Raw](dev-raw/summary.json) | [Confirmed](dev-confirmed/summary.json) |
| --- | ---: | ---: |
| Correct natural decisions | 1/24 | 2/24 |
| Correct natural calculations | 0/18 | 0/18 |
| Correct technical decisions | 1/12 | 7/12 |
| Correct technical calculations | 0/9 | 6/9 |
| Tasks with both natural phrasings correct | 0/12 | 1/12 |
| Correct decisions across all wordings | 2/36 | 9/36 |
| Correct clarifications | 0/3 | 0/3 |
| Correct refusals, including the reason | 2/6 | 3/6 |
| False refusals on supported calculations | 26/27 | 18/27 |
| Wrong plans offered for review | 0 | 3 |

The raw run proposed no calculations. Of the 18 supported natural questions
it declined 17 and requested clarification on one. With confirmed fields,
it declined 15 and suggested three incorrect plans. Its six correct
calculations all came from technical controls. This leaves two separate
problems to address, excessive refusals and incorrect filters.

| All 36 first decisions per run | Raw | Confirmed |
| --- | ---: | ---: |
| Median latency | 8.73 s | 11.45 s |
| p95 latency | 12.14 s | 36.62 s |
| Input / output tokens | 21,540 / 1,080 | 22,368 / 2,042 |
| Retries / technical failures | 0 / 0 | 0 / 0 |
| Estimated API cost | Unknown | Unknown |

Short refusals account for most responses. These latencies include client
overhead on a shared machine and do not estimate the time for a successful
calculation on another computer. No token prices were supplied.

## Failure review

- **A valid plan can produce an empty answer.** With confirmed fields, both
  natural versions of [d06](dev-confirmed/predictions.jsonl#L16) used `unpaid`
  instead of the exact status `Unpaid`. Both selected zero rows. The
  technical version correctly counted four distinct clients across five
  invoices. The same case mismatch affected d08 plain. The planner received
  no list of status labels. A useful next experiment is to offer a locally
  verified match for user confirmation and score that separately.
- **Missing context differs from missing data.** In the confirmed run, d10
  needed a date to define “past due”. The model reported missing data.
  In d11 it gave the same reason for an unsupported operation, filtering
  client totals after grouping. Only d12 actually lacked a field, sales tax.
- **One wording can hide a failure.** Six technical controls passed with
  confirmed fields while at least one natural phrasing failed. The only task
  that passed both natural phrasings was the refusal to calculate sales tax.

## Verify the experiment

From the repository root, replay the saved decisions and compare the two
manifests. These commands do not call a model.

```sh
uv run --locked python -m mini_llm_analytics.general_score evals/reports/business-v1-2026-12-27/dev-confirmed
uv run --locked python -m mini_llm_analytics.general_score evals/reports/business-v1-2026-12-27/dev-raw
uv run --locked pytest -q tests/test_business_reports.py tests/test_business_references.py tests/test_business_evaluation.py
```

The [collector and scoring guide](../../business-v1/README.md) explains
the inputs and reference checks. The [confirmed](dev-confirmed/manifest.json)
and [raw](dev-raw/manifest.json) runs used the same
[prompt](../general-2026-12-25/prompt.txt) and
[decision schema](../general-2026-12-25/schema.json) as the earlier
multi-table experiment. Each manifest includes the exact hashes.
The datasets and scoring rules differ across experiments.

- Windows, Python 3.12.16, local CPU inference, Qwen3.5 4B, model blob
  `sha256-a9d0a3e1d8c91732a3812becd31f8d4a8ff57414903f226306069f0437e2ac50`.
- One `llama-server` process, four threads, one slot, 4,096 context tokens.
  Temperature 0, reasoning disabled, 768 output tokens maximum, one retry
  allowed. The confirmed run preceded the raw run. Requests were independent.
- For a new local run with the same model file, start the server below and
  set `API_URL=http://127.0.0.1:18283/v1` and `MODEL=qwen3.5:4b` in the
  [local configuration](../../../docs/guide.md#ask-a-question-with-ai).

```sh
llama-server -m MODEL.gguf --host 127.0.0.1 --port 18283 --no-repack -ngl 0 --no-mmproj --no-warmup -t 4 -np 1 -c 4096 --reasoning off --no-webui --alias qwen3.5:4b --log-disable
```

These are observations from one model on one small table. A new run can
differ even at temperature zero. Both context settings share the same fields.
Confirmation changes the flags, supplies a row definition and assigns USD
in Python. The experiment cannot separate their individual effects.
The check questions remain reserved for comparing frozen configurations.
