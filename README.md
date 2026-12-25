# Mini-LLM Analytics

Ask a question about a CSV or Excel file, review how the model interpreted it
and check the rows behind the answer. **React** shows the plan. **FastAPI**
validates it. **Python** calculates the result locally.

[Guided demo](docs/walkthrough.md) · [Evaluation report](evals/reports/extension-2026-12-24/README.md) · [Python and browser checks](https://github.com/Loliimilk/Mini-LLM-analytics/actions/workflows/ci.yml)

## Try it without an API key

Install [uv 0.14.0, Node.js 24 and pnpm 11.25.0](docs/guide.md#run-locally).
From the repository root, run

```sh
uv run --locked mini-llm-analytics
```

Open [the workspace](http://127.0.0.1:8000). The first run installs the
locked dependencies, builds React and starts one local server. On later
runs, add `--skip-build` to reuse an unchanged frontend.

**How much did we sell?** The [sample](src/mini_llm_analytics/sales.csv)
contains 100 deals worth **$84,099**. Only 86 were paid, worth **$69,519**.
Including pending and cancelled deals would overstate paid sales by **$14,580**.
Choose **Examples** → **How much did we sell?** to try both interpretations offline.

![React workspace showing paid sales by category and the matching rows](docs/media/react-sales.png)

## Try a different table

Upload the [vehicle log](evals/general/vehicles.csv) using the default settings.
Group by `accident_date` with the **Year** interval. In 2024 there were
**three accidents involving two vehicles**. Change **Measure** from
**Count rows** to **Count distinct** on `vehicle_id`. Check the repeated ID
`001` in the source rows. [Follow the steps](docs/walkthrough.md#count-vehicles-and-accidents)
or [inspect a real Qwen proposal](docs/walkthrough.md#review-a-real-model-proposal).

| Task | What happens |
| --- | --- |
| Review a table | Inspect suggested types, missing values and original cells before confirming changes. |
| Analyze manually | Filter, group and compare values. Reopen earlier calculations from tab-local history. |
| Try a preset | Sales examples use handwritten plans on the active sales table. |
| [Ask a model](docs/guide.md#ask-a-question-with-ai) | Approve the provider and shared inputs. Inspect the proposed operation and filters before execution. |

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
    Q[Question and approved schema] --> M[LLM planner]
    M --> V{Validate proposal}
    V -->|Supported| R[Review in React]
    V -->|Other outcome| S[Explain or clarify]
    R -->|Approved| P[Validate and execute in Python]
    C[Manual controls or preset] --> P
    F[CSV or Excel] --> D[Local typed table]
    D --> P
    P --> A[Result and matching rows]
```

The [general planner](src/mini_llm_analytics/table_planner.py) receives the question,
selected field descriptions and optional context about what a row means.
Preview the data, rename sensitive labels and correct the proposed calculation
locally before running it. The [sales planner](src/mini_llm_analytics/planner.py)
uses a fixed schema. Neither attaches rows or filenames. Questions, labels
and row descriptions can contain private information. The application
never executes model-generated code.

The [local API](docs/local-api.md) checks column IDs, types, operations and
the table revision. The [shared executor](docs/table-queries.md) calculates
the answer and identifies the source rows. The model can still choose the
wrong field. In the vehicle log, two vehicles had accidents in 2024 and two
were sold in 2024. The counts agree but the vehicles differ.

Use this on a trusted local machine. There is no multi-user authentication.
The [legacy experiment](experiments/legacy_agent/README.md) can execute
generated Python without a sandbox and is excluded from the app.

## Verify the results

```sh
uv run --locked pytest tests/test_evaluation.py -k replay
uv run --locked pytest --cov=mini_llm_analytics --cov-report=term-missing
```

The first command verifies the input files, reruns saved plans locally and
re-scores all recorded answers. The second runs the Python suite.
[Frontend checks](frontend/README.md#check-the-build) cover TypeScript,
React and real browser workflows against the local API.
The [evaluation guide](evals/README.md) explains how to collect
fresh model responses and measure accuracy, latency, retries and token usage.

[Setup and file formats](docs/guide.md) · [Python example](docs/guide.md#run-a-query-in-python) · [Source map](docs/guide.md#architecture-and-limits)
