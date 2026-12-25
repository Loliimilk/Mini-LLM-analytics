# Running Mini-LLM Analytics

[Project overview](../README.md) · [One-minute demo](walkthrough.md) · [Evaluation guide](../evals/README.md)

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
worth $27,079. Open **Calculation details** to inspect the plan and result.

## Compare groups

Keep **Paid**, change **Category** back to **All**, set **Measure** to
**Average deal amount** and choose **Category** under **Group by**.
The Electronics bar represents $27,079 divided by 27 deals, or
$1,002.93 per deal. The table beside the chart gives the exact displayed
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
   and the total of $69,519. Open **Calculation details** for the JSON plan.
3. Select **What was our net profit after taxes?** The app explains which data
   is missing and withholds a number.
4. Choose **What is the average paid amount by category?** to see a chart.
5. Select **Use sales profile for uploads**, upload the [two-row CSV](#sales-profile)
   and repeat the paid total question. The amount
   changes to $120. **Download sample CSV** always returns the bundled file.

## Ask a question with AI

The planner uses an OpenAI-compatible Chat Completions endpoint with JSON Schema
support. For a local run with Ollama and an installed `qwen3.5:4b` model, start
Ollama and create a project-root `.env` from [.env.example](../.env.example).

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
   sample result is $69,519 across 86 deals. Compare with manual mode.

The request includes the question, planning instructions and the fixed schema.
It excludes uploaded rows, file names and computed totals. Do not put sensitive
details in the question. The planner can ask for clarification, flag an unknown
category or decline unsupported requests. Rephrase ambiguous questions in full.

The SDK can retry a transient failure once. The connection timeout is 5 seconds.
The read timeout per attempt is 90 seconds locally and 30 seconds remotely.
Failed or malformed responses show no result. **Retry** sends another request.
A valid plan can still use the wrong filter, so inspect it before relying on its answer.

## Try your own data

Upload the [vehicle log](../evals/general/vehicles.csv) with **Use sales profile
for uploads** turned off. The table overview shows four rows and four columns.
The three distinct values of `vehicle_id` include `001` twice in the original log.
One repair cost is missing. No currency is supplied. The file alone cannot
establish what one row represents or which field identifies a vehicle.

The app suggests types locally using the header and all nonblank cells. It
keeps every column. Blank and whitespace-only cells count as missing. Distinct
counts exclude blanks. Confirm an identifier to preserve its text, including
leading zeros. Use **Read as** to correct a suggestion. Previewing values is
optional and shows up to five nonblank cells from just the selected column.

Try [mixed.csv](../evals/general/mixed.csv). Select `when` and compare
**Date (DD/MM/YYYY)** with **Date (MM/DD/YYYY)**. The first date could mean
3 April or 4 March. Check the source convention before applying the type.
For numbers, choose the example that matches the decimal and grouping
separators. The app preserves decimal text through conversion. Excel may
already have rounded values or discarded leading zeros in numeric cells.

Conversions always start from the original cells. A single invalid value
blocks the change and reports its row. A rejected replacement identifies
the previous file. A successful replacement starts with fresh suggestions,
even when the filename is unchanged. **Return to sample** removes the
active table and upload from the session.

The overview makes no model calls. Use the [Python API](table-queries.md)
to calculate results on other tables. The current Streamlit calculation
controls and natural-language questions are limited to sales.

## Sales profile

In [React](ui-parity.md), select **Use sales profile** in the upload dialog
before choosing a file. The option applies to that upload only.

In Streamlit, select **Use sales profile for uploads** in the sidebar to use Explore, Demo
or Ask AI with your own sales data. The selection applies to subsequent uploads
until turned off. This profile always validates the original cells independently
of type choices in the overview.

Save this separate two-row example as `sales.csv` in UTF-8 and upload it in the sidebar.
**All** should show 2 deals worth $145. **Paid** should show 1 deal worth $120.
Choose **Return to sample** to clear the upload. Replacing a file resets filters,
measure, grouping, selected example and the last AI question and answer.

```csv
category,status,amount_usd
Sports,Paid,120
Furniture,Pending,25
```

| Required column | Accepted values |
| --- | --- |
| `category` | Clothing, Electronics, Furniture, Home appliances, Sports |
| `status` | Paid, Pending, Cancelled |
| `amount_usd` | Whole US dollars from 0 to 999,999,999,999,999. Use plain digits in text fields. |

Use a single currency per file. Older uploads with `amount_rub` keep their
original unit. A file with both amount columns is rejected. The app does
not convert currencies.

Headers and labels are case-insensitive. The loader trims surrounding spaces and
accepts the Russian equivalents used in the original sales table. Column order
does not matter. Extra columns stay in the general overview and are omitted
from the sales results. Each row represents one deal, including repeated rows.

## File requirements

- Use one file up to 5 MiB, 10,000 data rows and 64 columns, with a single header row.
- CSV accepts UTF-8 with or without a BOM. Use commas or semicolons consistently.
  Single-column files use CSV comma quoting rules. Quote fields containing a
  delimiter. Every row must match the header width.
- Excel accepts one worksheet. Export values only. XLSX uploads are limited to
  25 MiB of expanded content and reject formula cells. Legacy XLS may contain
  stale cached formula results. Verify the values or export a fresh CSV.
- If validation fails, the app shows the issue and withholds results for the
  rejected file. It never silently drops a malformed record or rounds fractional amounts.
  Row numbers count the header as row 1 and a quoted multiline CSV record as one row.

Use trusted files on a local server. The upload goes to the Streamlit process.
The app does not save the upload to disk or attach it to model requests.

## Check the data

The [bundled CSV](../src/mini_llm_analytics/sales.csv) contains only category, status
and a synthetic whole-dollar amount. The demo retains the category and status
counts from the earlier sample. Prices were generated independently for this
example. No exchange rate or currency conversion was used.

| Status | Deals | Amount (USD) |
| --- | ---: | ---: |
| Paid | 86 | $69,519 |
| Pending | 11 | $11,051 |
| Cancelled | 3 | $3,529 |
| All | 100 | $84,099 |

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
assert (result.value, result.unit, result.matched_rows) == (27_079, "USD", 27)

plan.update(operation="average", group_by="category")
plan["filters"]["category"] = None
result = execute_query(load_sample(), plan)
assert result.groups["Electronics"] == "1002.93"
assert result.value is None
```

Average amounts use decimal arithmetic and round half up to the nearest
cent for USD. JSON preserves the two decimal places as a string. All other results
use integers. A grouped result stores one number per label in `groups`.

The sales API accepts no custom column or expression. It returns `invalid_response`
for missing required keys or extra fields. A direct plan with an unlisted category
such as Toys gives `unknown_category`. A live model response containing a category
outside its schema fails earlier as `invalid_response`. The model can also return
the explicit `unknown_category` decision.
Valid filters that match nothing give `no_matching_rows`. None of these states
has a numeric answer. A real deal worth zero dollars still counts as a deal.

## Run the checks

```sh
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest --cov=mini_llm_analytics --cov-report=term-missing
uv run --locked pytest tests/test_executor.py -k reference_calculations
uv run --locked pytest tests/test_calculations.py
```

Tests cover CSV quoting, malformed rows, both Excel formats, sales validation,
reference totals and file replacement in Streamlit. The tiny XLS fixture contains
the two synthetic deals above. [CI](../.github/workflows/ci.yml) installs a non-editable
copy to verify that the package includes its sample file.
A separate browser job runs [the frontend checks](../frontend/README.md#check-the-build)
with FastAPI and Chromium. It requires no model or provider credentials.

The [calculation tests](../tests/test_calculations.py) compare the executor
against Python's standard library on both public tables. Each table covers
six category choices, four status choices, five operations and three grouping
choices, including unrestricted filters and no grouping. These 720 checks
exercise the calculation logic, including empty selections. They do not measure
how well a model understands questions.

The [original reference set](../evals/datasets/sales.csv) contains 12 development and 8 check
questions. The calculation tests supply the expected operations and filters for
all 16 numeric cases. They verify the executor independently of language parsing.
The four remaining questions describe clarification and refusal behavior.
The [extension](../evals/datasets/extension.csv) adds 20 questions on a second
[synthetic table](../evals/datasets/extension_sales.csv), including eight breakdowns.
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

See the [evaluation guide](../evals/README.md) for scoring rules, cost estimation
and the explicit opt-in for paid endpoints. To audit the saved results without
a model, run `uv run --locked pytest tests/test_evaluation.py -k replay`.

## Architecture and limits

- [streamlit_app.py](../streamlit_app.py) starts the preview.
- [loader.py](../src/mini_llm_analytics/loader.py) checks file structure before creating a DataFrame.
- [profiler.py](../src/mini_llm_analytics/profiler.py) suggests column types and checks overrides.
- [profile_view.py](../src/mini_llm_analytics/profile_view.py) keeps the active upload and type choices in the current session.
- [sales.py](../src/mini_llm_analytics/sales.py) validates sales fields and normalizes labels.
- [sample.py](../src/mini_llm_analytics/sample.py) sends the bundled CSV through the same checks.
- [demo.py](../src/mini_llm_analytics/demo.py) pairs offline questions with preset decisions.
- [schemas.py](../src/mini_llm_analytics/schemas.py) defines the plan and result formats.
- [planner.py](../src/mini_llm_analytics/planner.py) requests and validates a single model decision.
- [service.py](../src/mini_llm_analytics/service.py) routes numeric decisions to the local executor.
- [executor.py](../src/mini_llm_analytics/executor.py) adapts the sales API to the shared executor.
- [table_executor.py](../src/mini_llm_analytics/table_executor.py) validates typed filters, selects rows and calculates results.
- [evaluation.py](../src/mini_llm_analytics/evaluation.py) measures and scores live answers.
- [app.py](../src/mini_llm_analytics/app.py) displays the result and the exact rows used.

The main app executes no generated code. Use the bundled sample or the synthetic
extension file for demonstrations. The original tables and PDF have unverified
provenance. Keep them out of commits, model requests and shared reports.
The ignore rules protect local copies from accidental addition. Earlier Git
revisions may still contain these files.

## Legacy experiment

The [original LangChain agent](../experiments/legacy_agent/README.md) is preserved
separately. **It can execute model-generated Python without a sandbox.** Never
expose it as a public service. The main package and its tests do not depend on it.
