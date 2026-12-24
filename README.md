# Mini-LLM Analytics

**How much did we sell?** The answer depends on which deals count. The sample
contains 100 deals worth 9,538,000 RUB. Only 86 were paid, worth 8,129,000 RUB.
Including pending and cancelled deals adds 1,409,000 RUB.

The current app is a local Streamlit preview. Select **Paid** to see the total
and inspect the rows behind it. The preview needs no credentials and makes no
model calls. Natural language queries and live model evaluations are planned.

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

These figures are reference totals. They do not measure LLM accuracy.

## Run the checks

```sh
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest --cov=mini_llm_analytics --cov-report=term-missing
```

The tests check the sample schema, status totals, independent reads and Streamlit
filter behavior without an API key. [CI](.github/workflows/ci.yml) installs a
non-editable copy to verify that the package includes its sample file.

## Architecture and limits

- [streamlit_app.py](streamlit_app.py) starts the preview.
- [sample.py](src/mini_llm_analytics/sample.py) reads the bundled CSV using pandas.
- [app.py](src/mini_llm_analytics/app.py) filters rows and displays the result.

The preview accepts no uploads and executes no generated code. It does not read
the original tables or require the original PDF. Their provenance has not been
verified. Keep them out of demos, model requests and shared reports.

The planned query flow is a structured model proposal, local validation and
a calculation in Python. A valid proposal can still select the wrong filter.
Future evaluations will check both the proposed operation and the final answer.

## Legacy experiment

The [original LangChain agent](experiments/legacy_agent/README.md) is preserved
separately. **It can execute model-generated Python without a sandbox.** Never
expose it as a public service. The main package and its tests do not depend on it.
