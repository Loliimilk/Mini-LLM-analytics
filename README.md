# Mini-LLM Analytics

Ask a question about a sales spreadsheet, inspect the filters and check the rows
behind the answer. A language model proposes a query plan. Python validates the
plan and calculates the result locally.

**“How much did we sell?”** The [sample](src/mini_llm_analytics/sales.csv) contains
100 deals worth **$84,099**. Only 86 were paid, worth **$69,519**. Counting
pending and cancelled deals would overstate paid sales by **$14,580**.
All amounts in the demo are synthetic US dollar values.

[Watch a live query (1 min, MP4)](docs/media/sales-walkthrough.mp4) · [Guided demo](docs/walkthrough.md) · [Evaluation report](evals/reports/extension-2026-12-24/README.md) · [Python checks](https://github.com/Loliimilk/Mini-LLM-analytics/actions/workflows/ci.yml)

![Offline demo showing average paid deal amounts across five categories and 86 matching rows](docs/media/paid-by-category.png)

## Try it without an API key

From the repository root with [uv 0.14.0](docs/guide.md#run-locally), run

```sh
uv sync --locked
uv run --locked streamlit run streamlit_app.py --server.address=127.0.0.1
```

Open [localhost:8501](http://127.0.0.1:8501), choose **Demo** and select
**How much did we sell?** Choose **Paid only**. Check the **$69,519**
total and inspect **Calculation details**. To reproduce the chart above, select
**What is the average paid amount by category?**

| Mode | Who chooses the plan? | What to check |
| --- | --- | --- |
| Explore | You set the measure, filters and grouping | Verify the result manually |
| Demo | Preset questions use handwritten plans | Replace the sample and watch the answer change |
| [Ask AI](docs/guide.md#ask-a-question-with-ai) | A configured model interprets your question | Check whether the filters match your intent |

## Where the model failed

In an [archived Qwen3.5 4B run](evals/reports/extension-2026-12-24/README.md),
the model mapped **Books** to **Clothing**. Clothing is a valid category, so
the plan passed validation. On the test table it matched no rows. Replaying the
same plan on the bundled sample counted seven clothing deals. The UI now shows
the selected filters even for empty results. The model can still make this mistake.

| Recorded run | Correct | Median | p95 |
| --- | ---: | ---: | ---: |
| [Extended planner, second table](evals/reports/extension-2026-12-24/README.md) | 18/20 | 11.73 s | 12.47 s |
| [Original planner, check split](evals/reports/2026-12-24/README.md) | 7/8 | 7.86 s | 25.01 s |

These runs predate the USD sample and use [archived inputs](evals/README.md#verify-the-archived-results-offline).
The extended planner passed all 16 calculations and two of four non-numeric
cases. These small public sets use different questions, prompts and tables.
Compare individual failures before drawing conclusions about accuracy. The runs
used local inference. Electricity and hardware costs were not measured.

## How a question becomes a result

```mermaid
flowchart LR
    Q[Question] --> M[LLM planner]
    M --> V{Validate plan}
    V -->|Allowed| P[Python executor]
    V -->|Other outcome| S[Explain or ask for clarification]
    F[CSV or Excel] --> D[Validated rows]
    D --> P
    P --> R[Result and matching rows]
```

The [Streamlit sales planner](src/mini_llm_analytics/planner.py) sends the question, instructions
and a fixed schema. Uploaded rows stay in the app. Keep sensitive details out of
the question. The [sales contract](src/mini_llm_analytics/schemas.py) allows
five operations and two dimensions. The app never executes model-generated code.

Upload a CSV or Excel file to [inspect its columns locally](docs/guide.md#try-your-own-data).
Try the [vehicle log](evals/general/vehicles.csv) to see how four accident records
can contain just three distinct vehicle IDs. The general table view supports
type review and column statistics. The Streamlit calculation controls and AI
questions still require the [sales profile](docs/guide.md#sales-profile).

The [general Python API](docs/table-queries.md) can filter and aggregate other
tables offline. In the vehicle log, two vehicles had accidents in 2024 and two
were sold in 2024. The counts agree but the vehicles differ. The example checks
which rows each filter actually selected.

The [local FastAPI service](docs/local-api.md) exposes the same table engine
over HTTP. Open a file, review column types, submit a structured plan and
inspect a page of matching rows. Manual analysis works without a model or API key.
The [React workspace](frontend/README.md) lets you check column types,
filter an uploaded table and compare groups. Try the
[vehicle log walkthrough](frontend/README.md#analyze-an-upload).
Switch from counting accidents to counting vehicles, then inspect the
source rows behind each result. Reopen earlier calculations from the
[history drawer](frontend/README.md#revisit-a-calculation) in the same tab.
For [optional natural language questions](frontend/README.md#ask-about-an-upload),
review the question and column labels before sharing them with a model.
Inspect the proposed measure, filters and grouping before running the
calculation locally. This workflow is separate from the sales evaluation above.

For the [sales workflow in React](docs/ui-parity.md), open the bundled sample
or check **Use sales profile** before selecting a compatible file. Review
the calculation and matching deals, try offline questions or approve a
question for the configured model. Streamlit remains available during migration.

The separate [legacy experiment](experiments/legacy_agent/README.md) can execute
generated Python without a sandbox. Keep it out of deployments.

## Verify the results

```sh
uv run --locked pytest tests/test_evaluation.py -k replay
uv run --locked pytest --cov=mini_llm_analytics --cov-report=term-missing
```

The first command verifies the input files, reruns saved plans locally and
re-scores all recorded answers. The second runs the full test suite.
The [evaluation guide](evals/README.md) explains how to collect
fresh model responses and measure accuracy, latency, retries and token usage.

[Setup and file formats](docs/guide.md) · [Python example](docs/guide.md#run-a-query-in-python) · [Source map](docs/guide.md#architecture-and-limits)
