# Sales planner evaluation

For the general planner, see the [business questions](business-v1/README.md),
[follow-up comparisons](followup-v1/README.md),
[incomplete clarifications](followup-safety-v1/README.md),
[follow-ups on two new tables](followup-check-v1/README.md),
[simulated text filter corrections](reports/text-review-2026-12-27/README.md),
[user-defined numeric limits](followup-threshold-v1/README.md),
[numeric limits on new tables](followup-threshold-check-v1/README.md),
[multi-table evaluation](general/README.md) and
[local Qwen results](reports/general-2026-12-25/README.md).
This page covers the separate fixed-schema sales planner.

See the [original experiment](reports/2026-12-24/README.md) and the
[extended planner run](reports/extension-2026-12-24/README.md) from 24 December 2026.

Current runs use synthetic USD amounts. The six previous runs use the
[frozen tables and reference answers](reports/fixtures-rub). Their original
amounts, units, prompts and scores remain available for offline replay.
API cost estimates are separate from sales amounts.

The [question set](datasets/sales.csv) has 12 development cases and 8 check cases.
Both splits are public. Use development failures to improve the planner, freeze
the configuration, then run the check split once. Report all attempts separately.
These cases cover one sales schema and a small set of English questions.

The [extension](datasets/extension.csv) adds 20 questions on a separate
[11-deal synthetic file](datasets/extension_sales.csv). It includes eight scalar
calculations, eight grouped calculations and four non-numeric outcomes. The
amounts include zero and group sizes differ. All 40 public cases use the
same sales vocabulary. A second table tests recalculation with new rows.
The planner never sees the rows, so this does not test schema discovery.

## Verify the archived results offline

From the repository root, run `uv run --locked pytest -m replay` to check
the published sales, general table and follow-up archives together.
The older `-k replay` shortcut also selects the marker and includes tests
whose names contain “replay”.

The [inventory test](../tests/test_replay_inventory.py) compares the logs
declared by the selected tests with the original JSONL files under
[`reports/`](reports/). It excludes derived `scores.jsonl` files.
When publishing a run, list its original logs in `@pytest.mark.replay(...)`
on the test that reads them. Use paths relative to the repository root.
Keep local experiments under `evals/runs/`.

The tests distinguish historical results from the effect of applying
later review rules to saved proposals. Blocking an earlier mistake during
replay does not improve the recorded model score.

For just the sales runs, use `uv run --locked pytest tests/test_evaluation.py -k replay`.
The tests check the saved prompt, question set and sales file against each
manifest. For each executable plan they compare a fresh local calculation with
the recorded result, including row counts and empty selections. They also
recompute the scores and summaries for all six runs.

Replaying the wrong filter can reproduce the wrong answer exactly. The reference
questions still determine whether the answer earns credit. Replay does not call
a model or measure new latency. Several runs reuse the same questions.

## Reproduce a live run

From the repository root, install the locked environment and configure the
[provider](../docs/guide.md#ask-a-question-with-ai). Start your model server first.
The evaluation calls the sales planner and executor directly. It bypasses
the browser, offline presets and the general table planner.

```sh
uv sync --locked
uv run --locked python -m mini_llm_analytics.evaluation --split dev
```

Inspect the results before continuing. Record any changes, repeat development
cases if needed, then freeze the model, prompt, source and data for the comparison.

```sh
uv run --locked python -m mini_llm_analytics.evaluation --split check
```

Run the extension independently with
`uv run --locked python -m mini_llm_analytics.evaluation --split extension`.
The runner validates the expected answers against the corresponding table
before inference. A grouped reference stores a JSON object in the CSV
`expected_value` field. The average is a decimal string with two places.

Remote requests require the additional flag `--allow-remote`. Check pricing before
enabling it. Each question starts a new conversation and may generate up to two
HTTP attempts. Only the question, planning instructions and schema go to the
model. Reference filters, values, units and status labels stay with the scorer.

## Interpret a run

Each invocation creates a distinct timestamped folder under `evals/runs/` (ignored
by Git). Keep the folder even if a run fails. Review contents before sharing.

- `manifest.json` records UTC start time, requested model, split, pricing inputs
  and SHA-256 fingerprints of the dataset, sample, prompt and source files.
  File hashes reflect the bytes on disk, including line endings.
- `results.jsonl` contains one flushed record per completed question. Match it
  to the dataset by ID. The HTTP status list includes retries. A null element
  indicates an attempt without a recorded HTTP response.
- `summary.json` is written only after the split completes. Missing summaries
  indicate incomplete runs. Review failed IDs and compare their plans to the
  reference before changing the prompt.

| Metric | Rule |
| --- | --- |
| Plan accuracy | Exact operation, both filters and grouping dimension across numeric questions |
| Numeric accuracy | Exact value and unit. For groups, every label and value must match, in any order. Missing or extra groups fail the question. |
| End-to-end accuracy | Correct plan, value, unit and success status, or exact expected non-numeric outcome with no plan or number |
| Technical errors | Timeouts, provider failures, invalid responses and invalid questions count as failures in the denominator |
| Latency | Wall time from entering the service through validation and calculation, including retries. Excludes dataset loading and UI rendering. Median and nearest-rank p95 include failures. |
| Tokens | Input and output counts reported for the final model response. Missing usage stays unknown. |

Use `--usd-per-million INPUT OUTPUT` only with verified, flat USD rates per
million input and output tokens. The estimate is the sum of input tokens times
the input rate and output tokens times the output rate, divided by one million.
It excludes discounts, caching and infrastructure. Missing rates or usage and
multiple HTTP attempts leave the estimate unknown. Totals with missing values
stay null. Local inference does not measure electricity or hardware costs.

Each set of 20 includes four non-numeric cases covering a request for clarification, two unsupported
questions and an unknown category. A technical failure never earns credit for
refusing to calculate. A valid plan can still choose the wrong filters.
