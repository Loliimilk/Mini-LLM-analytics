# Mini-LLM Analytics

**How much did we sell?** The answer depends on which deals count. The sample
contains 100 deals worth 9,538,000 RUB. Only 86 were paid, worth 8,129,000 RUB.
Including pending and cancelled deals adds 1,409,000 RUB.

Start with the sample or upload one sales table. Choose **Explore** to compare
groups, **Demo** to try preset questions offline or **Ask AI** to submit a
question to a model. Python computes every numeric result locally.

## Live results

### Extended planner

Local Qwen3.5 4B answered **18 of 20** new questions correctly on a second
sales table. It passed all 16 calculations, including eight breakdowns, and
two of four non-numeric cases. Median latency was 11.73 s and p95 was 12.47 s.
The [extension report](evals/reports/extension-2026-12-24/README.md) shows how
the model mapped an unknown category, Books, to a valid but unrelated filter,
Clothing. Check the interpreted filters even when the result looks plausible.

The two reports use different prompts, questions and data. Their percentages
cannot establish whether the new planner improved on the original tasks.

### Original planner (sum and count)

On 24 December 2026, local Qwen3.5 4B passed **7 of 8 check questions**,
including all six numeric cases. The initial planner answered an ambiguous
sales question with the total for all deals. After revisions it asked which
deals to include. An unknown category still triggered a validation error on
the check split. The app withheld the number.

| Split | Correct | Median | p95 | Input / output tokens |
| --- | ---: | ---: | ---: | ---: |
| Development, final prompt | 12/12 | 8.82 s | 15.86 s | 4,085 / 195 |
| Check, same prompt | 7/8 | 7.86 s | 25.01 s | 2,720 / 138 |

This is a small public set. No paid API was used and local hardware costs
were not measured. The [evaluation report](evals/reports/2026-12-24/README.md)
includes the prompt revisions, failed cases, retries and per-question records.

## Run locally

From the repository root, use uv 0.14.0. If needed, install it with
`python -m pip install uv==0.14.0` in a separate tools environment.
The project pins Python 3.12.16 in `.python-version` and dependencies in `uv.lock`.

```sh
uv sync --locked
uv run --locked streamlit run streamlit_app.py --server.address=127.0.0.1
```

Open [the local app](http://127.0.0.1:8501). Switch between **All**, **Paid**,
**Pending** and **Cancelled**. Both the totals and the visible rows should change.
Select **Paid** and **Electronics** together. The sample should show 27 deals
worth 3,111,000 RUB. Open **Calculation details** to inspect the plan and result.

## Compare groups

Keep **Paid**, change **Category** back to **All**, set **Measure** to
**Average deal amount** and choose **Category** under **Group by**.
The Electronics bar represents 3,111,000 RUB divided by 27 deals, or
115,222.22 RUB per deal. The table beside the chart gives the exact displayed
amounts. The matching rows below let you check which deals were included.

The app filters first, then calculates one value per observed category or
status. Empty groups are omitted. An actual zero stays in the table.
The chart uses approximate coordinates for drawing. Use the table or JSON for
precise values. The model cannot provide plotting instructions or chart data.

## Try the offline demo

Select **Demo**. You can use this mode without Ollama, API credentials or an
internet connection after installation. Each question has a handwritten plan.
The answers are calculated on the current table. No model is called or scored.

1. Select **How much did we sell?** The app asks which deals to include.
2. Choose **Paid only**. On the sample, inspect 86 matching rows, the filter
   and the total of 8,129,000 RUB. Open **Calculation details** for the JSON plan.
3. Select **What was our net profit after taxes?** The app explains which data
   is missing and withholds a number.
4. Choose **What is the average paid amount by category?** to see a chart.
5. Upload the two-row CSV below and repeat the paid total question. The amount
   changes to 120 RUB. **Download sample CSV** always returns the bundled file.

## Ask a question with AI

The planner uses an OpenAI-compatible Chat Completions endpoint with JSON Schema
support. For a local run with Ollama and an installed `qwen3.5:4b` model, start
Ollama and create a project-root `.env` from [.env.example](.env.example).

```dotenv
API_URL=http://127.0.0.1:11434/v1
MODEL=qwen3.5:4b
API_KEY=
```

For a remote provider, set the HTTPS base URL, a compatible model ID and its key.
Environment variables take precedence over `.env`. Keep credentials out of Git.
Check the provider and model shown in the app before using **Ask**. Remote calls
may incur charges. The manual controls never submit questions.

1. Select **Ask AI** and enter **What is the total amount of paid deals?**
2. Click **Ask**. Each question starts a new query without previous filters or history.
3. Check that the selected status is **Paid**, the category is **All** and the
   sample result is 8,129,000 RUB across 86 deals. Compare with manual mode.

The request includes the question, planning instructions and the fixed schema.
It excludes uploaded rows, file names and computed totals. Do not put sensitive
details in the question. The planner can ask for clarification, flag an unknown
category or decline unsupported requests. Rephrase ambiguous questions in full.

The SDK can retry a transient failure once. The connection timeout is 5 seconds.
The read timeout per attempt is 90 seconds locally and 30 seconds remotely.
Failed or malformed responses show no result. **Retry** sends another request.
A valid plan can still use the wrong filter, so inspect it before relying on its answer.

## Try your own data

Save this example as `sales.csv` in UTF-8 and upload it in the sidebar.
**All** should show 2 deals worth 145 RUB. **Paid** should show 1 deal worth 120 RUB.
Clear the upload to return to the sample. Replacing a file resets filters,
measure, grouping, selected example and the last AI question and answer.

```csv
category,status,amount_rub
Sports,Paid,120
Furniture,Pending,25
```

| Required column | Accepted values |
| --- | --- |
| `category` | Clothing, Electronics, Furniture, Home appliances, Sports |
| `status` | Paid, Pending, Cancelled |
| `amount_rub` | Whole rubles from 0 to 999,999,999,999,999. Use plain digits in text fields. |

Headers and labels are case-insensitive. The loader trims surrounding spaces and
accepts the Russian equivalents used in the original sales table. Column order
does not matter. Extra columns are read for structural checks and removed before
display. Each row represents one deal, including repeated rows.

- Use one file up to 5 MiB, 10,000 data rows and 64 columns, with a single header row.
- CSV accepts UTF-8 with or without a BOM. Use commas or semicolons consistently.
  Quote fields containing a delimiter. Every row must match the header width.
- Excel accepts one worksheet. Export values only. XLSX uploads are limited to
  25 MiB of expanded content and reject formula cells. Legacy XLS may contain
  stale cached formula results. Verify the values or export a fresh CSV.
- If validation fails, the preview shows the issue and withholds the entire
  result. It never silently drops a malformed record or rounds fractional rubles.
  Row numbers count the header as row 1 and a quoted multiline CSV record as one row.

Use trusted files on a local server. The upload goes to the Streamlit process.
The app does not save the upload to disk or attach it to model requests.

## Check the data

The [bundled CSV](src/mini_llm_analytics/sales.csv) contains only category, status
and the deal amount in whole rubles. It preserves the counts and sums per category
and status from the original sales example. The rows were shuffled and amounts
redistributed within groups containing multiple deals. Single-deal groups keep
their original amount. Group counts, sums and means are preserved. Minimums
and maximums describe the redistributed sample only.

| Status | Deals | Amount (RUB) |
| --- | ---: | ---: |
| Paid | 86 | 8,129,000 |
| Pending | 11 | 1,137,000 |
| Cancelled | 3 | 272,000 |
| All | 100 | 9,538,000 |

## Run a query in Python

The app builds a plan from the controls. You can also supply a plan directly.
Choose one operation per question. Use `count` for deals or `sum`, `average`,
`min` or `max` for amounts. Both filters must be present. Use the exact English
labels above or `None` for an unrestricted field. Model responses must include
`group_by` with `category`, `status` or null. Local plans default to no grouping.

```python
from mini_llm_analytics.executor import execute_query
from mini_llm_analytics.sample import load_sample

plan = {
    "operation": "sum",
    "filters": {"status": "Paid", "category": "Electronics"},
}
result = execute_query(load_sample(), plan)
assert result.status == "success"
assert (result.value, result.unit, result.matched_rows) == (3_111_000, "RUB", 27)

plan.update(operation="average", group_by="category")
plan["filters"]["category"] = None
result = execute_query(load_sample(), plan)
assert result.groups["Electronics"] == "115222.22"
assert result.value is None
```

Average amounts use decimal arithmetic and round half up to the nearest
kopeck. JSON preserves the two decimal places as a string. All other results
use integers. A grouped result stores one number per label in `groups`.

No plan can select a custom column or supply an expression. Missing required keys and extra fields produce
`invalid_response`. An unlisted category such as Toys gives `unknown_category`.
Valid filters that match nothing give `no_matching_rows`. None of these states
has a numeric answer. A real deal worth zero rubles still counts as a deal.

## Run the checks

```sh
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest --cov=mini_llm_analytics --cov-report=term-missing
uv run --locked pytest tests/test_executor.py -k reference_calculations
```

Tests cover CSV quoting, malformed rows, both Excel formats, sales validation,
reference totals and file replacement in Streamlit. The tiny XLS fixture contains
the two synthetic deals above. [CI](.github/workflows/ci.yml) installs a non-editable
copy to verify that the package includes its sample file.

The [original reference set](evals/datasets/sales.csv) contains 12 development and 8 check
questions. The calculation tests supply the expected operations and filters for
all 16 numeric cases. They verify the executor independently of language parsing.
The four remaining questions describe clarification and refusal behavior.
The [extension](evals/datasets/extension.csv) adds 20 questions on a second
[synthetic table](evals/datasets/extension_sales.csv), including eight breakdowns.
Planner tests use simulated HTTP responses. The archive test re-scores previously
recorded model outputs. Neither test sends a live request.

## Run a live evaluation

With the local model server running, use the commands below from the repository
root. Each command creates a new run under `evals/runs/`. Inspect development
errors and freeze the planner before using the check split.

```sh
uv run --locked python -m mini_llm_analytics.evaluation --split dev
uv run --locked python -m mini_llm_analytics.evaluation --split check
uv run --locked python -m mini_llm_analytics.evaluation --split extension
```

See the [evaluation guide](evals/README.md) for scoring rules, cost estimation
and the explicit opt-in for paid endpoints. To audit the saved results without
a model, run `uv run --locked pytest tests/test_evaluation.py -k replay`.

## Architecture and limits

- [streamlit_app.py](streamlit_app.py) starts the preview.
- [loader.py](src/mini_llm_analytics/loader.py) checks file structure before creating a DataFrame.
- [sales.py](src/mini_llm_analytics/sales.py) validates sales fields and normalizes labels.
- [sample.py](src/mini_llm_analytics/sample.py) sends the bundled CSV through the same checks.
- [demo.py](src/mini_llm_analytics/demo.py) pairs offline questions with preset decisions.
- [schemas.py](src/mini_llm_analytics/schemas.py) defines the plan and result formats.
- [planner.py](src/mini_llm_analytics/planner.py) requests and validates a single model decision.
- [service.py](src/mini_llm_analytics/service.py) routes numeric decisions to the local executor.
- [executor.py](src/mini_llm_analytics/executor.py) validates plans and calculates results.
- [evaluation.py](src/mini_llm_analytics/evaluation.py) measures and scores live answers.
- [app.py](src/mini_llm_analytics/app.py) displays the result and the exact rows used.

The preview executes no generated code. It does not automatically load the original
tables or PDF. Their provenance has not been verified. Keep them out of demos,
model requests and shared reports.

## Legacy experiment

The [original LangChain agent](experiments/legacy_agent/README.md) is preserved
separately. **It can execute model-generated Python without a sandbox.** Never
expose it as a public service. The main package and its tests do not depend on it.
