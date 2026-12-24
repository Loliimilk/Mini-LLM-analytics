# Mini-LLM Analytics

**How much did we sell?** The answer depends on which deals count. The sample
contains 100 deals worth 9,538,000 RUB. Only 86 were paid, worth 8,129,000 RUB.
Including pending and cancelled deals adds 1,409,000 RUB.

The current app is a local Streamlit preview. Start with the sample or upload
one sales table. Select **Paid** to see the total and inspect the rows behind
it. The preview needs no credentials and makes no model calls. Natural language
queries and live model evaluations are planned.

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

## Try your own data

Save this example as `sales.csv` in UTF-8 and upload it in the sidebar.
**All** should show 2 deals worth 145 RUB. **Paid** should show 1 deal worth 120 RUB.
Clear the upload to return to the sample. Replacing a file resets both filters.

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
The app does not save it to disk or send its contents to an LLM.

## Check the data

The [bundled CSV](src/mini_llm_analytics/sales.csv) contains only category, status
and the deal amount in whole rubles. It preserves the counts and sums per category
and status from the original sales example. The rows were shuffled and amounts
redistributed within groups containing multiple deals. Single-deal groups keep
their original amount. The sample is suitable for testing counts and sums.
Individual deal values and distributions do not represent the original data.

| Status | Deals | Amount (RUB) |
| --- | ---: | ---: |
| Paid | 86 | 8,129,000 |
| Pending | 11 | 1,137,000 |
| Cancelled | 3 | 272,000 |
| All | 100 | 9,538,000 |

## Run a query in Python

The app builds a plan from the controls. You can also supply a plan directly.
Only `sum` (whole rubles) and `count` (deals) are supported. Both filters must
be present. Use the exact English labels above or `None` for an unrestricted field.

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
```

Changing the operation to `count` returns 27 deals. No plan can select a custom
column or supply an expression. Missing keys and extra fields produce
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

The [reference set](evals/datasets/sales.csv) contains 12 development and 8 check
questions. The calculation tests supply the expected operations and filters for
all 16 numeric cases. They verify the executor independently of language parsing.
The four remaining questions describe clarification and refusal behavior for a
future planner. These checks do not measure LLM accuracy.

## Architecture and limits

- [streamlit_app.py](streamlit_app.py) starts the preview.
- [loader.py](src/mini_llm_analytics/loader.py) checks file structure before creating a DataFrame.
- [sales.py](src/mini_llm_analytics/sales.py) validates sales fields and normalizes labels.
- [sample.py](src/mini_llm_analytics/sample.py) sends the bundled CSV through the same checks.
- [schemas.py](src/mini_llm_analytics/schemas.py) defines the plan and result formats.
- [executor.py](src/mini_llm_analytics/executor.py) validates plans and calculates results.
- [app.py](src/mini_llm_analytics/app.py) displays the result and the exact rows used.

The preview executes no generated code. It does not automatically load the original
tables or PDF. Their provenance has not been verified. Keep them out of demos,
model requests and shared reports.

The planned query flow is a structured model proposal, local validation and
a calculation in Python. A valid proposal can still select the wrong filter.
Future evaluations will check both the proposed operation and the final answer.

## Legacy experiment

The [original LangChain agent](experiments/legacy_agent/README.md) is preserved
separately. **It can execute model-generated Python without a sandbox.** Never
expose it as a public service. The main package and its tests do not depend on it.
