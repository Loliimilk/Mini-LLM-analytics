# Sales planner evaluation

[Live results and recorded outputs from 24 December 2026](reports/2026-12-24/README.md)

The [question set](datasets/sales.csv) has 12 development cases and 8 check cases.
Both splits are public. Use development failures to improve the planner, freeze
the configuration, then run the check split once. Report all attempts separately.
These cases cover one sales schema and a small set of English questions.

## Reproduce a live run

From the repository root, install the locked environment and configure the
[provider](../README.md#ask-a-question-with-ai). Start your model server first.
The evaluation calls the same service as **Ask AI**. The offline demo is not used.

```sh
uv sync --locked
uv run --locked python -m mini_llm_analytics.evaluation --split dev
```

Inspect the results before continuing. Record any changes, repeat development
cases if needed, then freeze the model, prompt, source and data for the comparison.

```sh
uv run --locked python -m mini_llm_analytics.evaluation --split check
```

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
| Plan accuracy | Exact operation, status filter and category filter across numeric questions |
| Numeric accuracy | Exact whole number and unit across numeric questions |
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

The four non-numeric cases cover a request for clarification, two unsupported
questions and an unknown category. A technical failure never earns credit for
refusing to calculate. A valid plan can still choose the wrong filters.
