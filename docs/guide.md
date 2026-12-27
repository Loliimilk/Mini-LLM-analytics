# Running Mini-LLM Analytics

[Project overview](../README.md) · [Guided demo](walkthrough.md) · [Evaluation guide](../evals/general/README.md)

## Run locally

Use [uv](https://docs.astral.sh/uv/) 0.14.0, [Node.js](https://nodejs.org/)
24 and pnpm 11.25.0. With Python and Node.js available, you can install the
tools in a dedicated development environment.

```sh
python -m pip install uv==0.14.0
npm install --global --ignore-scripts pnpm@11.25.0
```

From the repository root, run

```sh
uv run --locked mini-llm-analytics
```

uv uses Python 3.12.16 and `uv.lock`. The launcher installs frontend packages
with the frozen pnpm lockfile and dependency scripts disabled. It type-checks
and builds React, then starts FastAPI at [127.0.0.1:8000](http://127.0.0.1:8000).
The first installation needs network access or populated package caches.
Stop the server with Ctrl+C. If the port is busy, append `--port 8080`
and open [127.0.0.1:8080](http://127.0.0.1:8080).

Reuse the existing build offline when the frontend has not changed.

```sh
uv run --offline --locked mini-llm-analytics --skip-build
```

After a frontend change, repeat the normal launch command. See the
[development setup](../frontend/README.md#run-locally) for live reloading.
Only run the launcher from a trusted checkout. It runs the project's build scripts.

## Compare groups

The sample opens with paid sales by category. Choose **Measure** →
**Average amount**. The Electronics bar represents $27,079 divided by
27 deals, or $1,002.93 per deal. Select Electronics and **Filter to this group**.
Inspect the individual amounts under **Source rows**.

The app filters first, then calculates one value per observed category or
status. Empty groups are omitted. An actual zero stays in the table.
The chart uses approximate coordinates for drawing. Use the table for
precise values. The model cannot provide plotting instructions or chart data.

## Try the offline demo

Open **Examples** on the sample or a validated sales upload. Each sales
preset uses a handwritten plan. The app calculates the result on the current
table without calling a model.

1. Select **How much did we sell?** The app asks which deals to include.
2. Choose **Paid only**. Check the sample total of $69,519 for 86 deals.
   Expand **How it’s calculated** to see the JSON plan.
3. Try **What was our net profit after taxes?** The app explains the missing data.
4. Choose **What is the average paid amount by category?** to see the chart.
5. Upload the [two-row CSV](#sales-profile) with **Use sales profile** checked.
   Run **What is the total amount of paid deals?** The result changes to $120.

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
Enable planning explicitly in the process environment. In PowerShell, run

```powershell
$env:TABLE_AI = "1"
uv run --locked mini-llm-analytics
```

On macOS or Linux, run `TABLE_AI=1 uv run --locked mini-llm-analytics`.
Restart after configuration changes. Without this flag the server ignores
provider settings. Manual controls and sales presets always work offline.

1. On the sample, enter **Count all paid electronics deals.** and select **Ask**.
   Exact matches for example questions always run locally as presets.
2. Check the model, host and data to be shared. Choose **Send to model** only
   if you approve the request. Remote providers may charge for it.
3. Check that the proposed count uses **Paid** and **Electronics**.
   Choose **Run calculation** and verify 27 of 100 deals.

The sales request includes your question and fixed instructions and schema.
On a [general upload](../frontend/README.md#ask-about-an-upload), review the
column labels or aliases, optional row definition and any fixed units you
choose to share. Neither workflow attaches cell samples, filenames or computed
totals. Keep private details out of your question and optional description.
Each question starts from the entire table.

When the app [asks for clarification](../frontend/README.md#clarify-a-question),
choose a shared field or use **Review fields** to change what you share.
For example, "How many distinct vehicles in 2024?" could refer to the
sale year or the date of an accident. Choose one and review the added
sentence before sending again. A local check can ask this question
without contacting the provider. **Edit question** retains your sharing
choices for the current table revision and provider. Verify the aliases
and the complete question before each request.

Some questions need more than one choice. On the [rental log](../evals/followup-v1/rentals.csv),
ask **What is the total per branch in 2025?** Share all six fields.
Choose `start_date` for the period and `used_days` for the measure.
Review each added sentence. The app keeps the date when you select
the measure. Editing the original question clears those choices.

Check any proposed plan before running it. It should sum `used_days` by
`branch` for rentals starting in 2025. Verify South **5** and North **1**
from rows 2, 3, 4 and 6. If the model declines, you can reproduce the
same result manually with **Measure**, **Group by** and **Filters**.
Using `due_date` instead would give South **4** and North **8**.

On a general upload, the review screen checks the model's category filters
against the local table. If the proposed `unpaid` has only one matching
spelling, choose **Use Unpaid** to change the draft. Check the revised
filters before selecting **Run calculation**. **Restore model proposal**
undoes local edits. When several spellings match, open **Filters** to enter
the exact value. You can also keep the original spelling to check for an
empty result. None of these actions sends another request to the model.

For **Text** filters, select **Show spelling** to reveal a single match
from your table. For example, a filter for `rye` misses `Rye` in the
[tray data](../evals/followup-check-v1/germination_trays.csv). Select
**Use Rye** to update the draft, then review it before running. For an
average of `seeds_sown`, rows 3, 6 and 7 give **72**. If several spellings
exist or the value is absent, use **Edit filter** to review the column
and value. A spelling match alone cannot verify the intended meaning.

The SDK can retry a transient failure once. The connection timeout is 5 seconds.
The read timeout per attempt is 90 seconds locally and 30 seconds remotely.
Failed or malformed responses leave the previous calculation in place.
A valid plan can still use the wrong filter, so inspect it before relying on its answer.

### Defining a limit

On the [rental log](../evals/followup-v1/rentals.csv), ask **How many
long rentals did we have in 2025?** Select the date and numeric fields.
Use `start_date` for the year. When asked which rows qualify, choose
`used_days`, **more than** and **1**. The rule applies to this question.
Review the added sentence before choosing **Send to model**. It includes
the number. For a private rule, close the dialog and use **Filters**.

Check that the proposed calculation counts rows with the correct dates
and comparison. If the model declines, you can reproduce the answer
locally. Choose **Count rows**, set `start_date` from 2025-01-01 through
2025-12-31 inclusive and compare these two definitions.

| Definition | Rows after the header | Count |
| --- | --- | ---: |
| More than 1 day | 2, 4 | 2 |
| At least 1 day | 2, 3, 4, 6 | 4 |

These are reference answers for the sample. The [model experiment](../evals/reports/followup-threshold-v1-2026-12-27/README.md)
records what the planner actually returned.

## Try your own data

Upload the [vehicle log](../evals/general/vehicles.csv) with **Use sales profile** turned off. The table overview shows four rows and four columns.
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
When read as **Identifier**, Excel numbers `120` and `120.0` both match
the code `120`. Text cells keep their spelling, so the codes `00120` and
`120.0` stay distinct. Store codes as text when their spelling matters.

Conversions always start from the original cells. A single invalid value
blocks the change and reports its row. A rejected replacement identifies
the previous file. A successful replacement starts with fresh suggestions,
even when the filename is unchanged. **Return to sales sample** removes the
active table and upload from the session.

The overview makes no model calls. Use the [manual controls](../frontend/README.md#analyze-an-upload)
or the [Python API](table-queries.md) for calculations.

## Sales profile

Select **Use sales profile** in the upload dialog before choosing a file.
The option applies to that upload only. Validation keeps three fields and
discards other columns from the active session. To inspect every column,
open the original file again with the checkbox off.

Save this example as `sales.csv` in UTF-8. After upload, the total is $145
across two deals. Filter to **Paid** to see one deal worth $120.
Select the filename and **Return to sales sample** to restore the sample.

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
- Excel data ends at the last row with a value. A formatted empty cell
  below the table adds no records. Blank rows between records keep their
  positions and count toward the row limit. Zero and `false` are values.
  An explicit CSV record such as `,` in a two-column file still counts.
- If validation fails, the app shows the issue and withholds results for the
  rejected file. It never silently drops a malformed record or rounds fractional amounts.
  Row numbers count the header as row 1 and a quoted multiline CSV record as one row.

Use trusted files on a local server. The upload goes to the FastAPI process.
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
reference totals and local session boundaries. The tiny XLS fixture contains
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

For general tables, [collect and score each split](../evals/general/README.md#collect-new-decisions)
separately. To check the [published decisions](../evals/reports/general-2026-12-25/README.md)
offline, run `uv run --locked pytest tests/test_general_reports.py`.

### Fixed-schema sales planner

With the local model server running, use the commands below from the repository
root. Each command creates a new run under `evals/runs/`. Inspect development
errors and freeze the planner before using the check split.

```sh
uv run --locked python -m mini_llm_analytics.evaluation --split dev
uv run --locked python -m mini_llm_analytics.evaluation --split check
uv run --locked python -m mini_llm_analytics.evaluation --split extension
```

See the [evaluation guide](../evals/README.md) for scoring rules, cost estimation
and the explicit opt-in for paid endpoints. To check all published archives
without calling a model, run `uv run --locked pytest -m replay`. For sales
alone, use `uv run --locked pytest tests/test_evaluation.py -k replay`.

## Architecture and limits

- [web.py](../src/mini_llm_analytics/web.py) launches the browser workspace and [API](../src/mini_llm_analytics/api.py).
- [loader.py](../src/mini_llm_analytics/loader.py) checks file structure before creating a DataFrame.
- [profiler.py](../src/mini_llm_analytics/profiler.py) suggests column types and checks overrides.
- [sessions.py](../src/mini_llm_analytics/sessions.py) manages in-memory uploads and type revisions.
- [sales.py](../src/mini_llm_analytics/sales.py) validates sales fields and normalizes labels.
- [sample.py](../src/mini_llm_analytics/sample.py) sends the bundled CSV through the same checks.
- [demo.py](../src/mini_llm_analytics/demo.py) pairs offline questions with preset decisions.
- [schemas.py](../src/mini_llm_analytics/schemas.py) defines the plan and result formats.
- [planner.py](../src/mini_llm_analytics/planner.py) requests and validates a single model decision.
- [service.py](../src/mini_llm_analytics/service.py) routes numeric decisions to the local executor.
- [executor.py](../src/mini_llm_analytics/executor.py) adapts the sales API to the shared executor.
- [table_executor.py](../src/mini_llm_analytics/table_executor.py) validates typed filters, selects rows and calculates results.
- [evaluation.py](../src/mini_llm_analytics/evaluation.py) measures fixed-schema sales answers.
- [general_eval.py](../src/mini_llm_analytics/general_eval.py) records decisions by profile.
- [general_score.py](../src/mini_llm_analytics/general_score.py) checks plans, answers and selected rows offline.
- [table_planner.py](../src/mini_llm_analytics/table_planner.py) limits proposals to approved fields.
- [App.tsx](../frontend/src/App.tsx) selects the sales or general workspace.

The main app executes no generated code. Use the bundled sample or the synthetic
extension file for demonstrations. The original tables and PDF have unverified
provenance. Keep them out of commits, model requests and shared reports.
The ignore rules protect local copies from accidental addition. Earlier Git
revisions may still contain these files.

## Legacy experiment

The [original LangChain agent](../experiments/legacy_agent/README.md) is preserved
separately. **It can execute model-generated Python without a sandbox.** Never
expose it as a public service. The main package and its tests do not depend on it.
