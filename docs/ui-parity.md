# Moving from Streamlit to React

The [React workspace](../README.md#try-it-without-an-api-key) and FastAPI now
run together. Streamlit was retired after the sales workflow checks.
The [last version with both interfaces](https://github.com/Loliimilk/Mini-LLM-analytics/tree/b582ce399733770b628d11b2d2502f3298a7adc9)
and the [original Streamlit recording](media/sales-walkthrough.mp4) document the
previous interface. The recording shortens a 42-second model request to about
three seconds. Use the [current walkthrough](walkthrough.md) to reproduce the calculation.

| Streamlit task | Where to find it in React | What to check |
| --- | --- | --- |
| Explore sales | Measure, Filters and Group by | Choose total, count, average, minimum or maximum. Group by status or category or use a single result. |
| Change data | Upload file | Keep the default for general tables. Check **Use sales profile** before selecting a compatible sales file. |
| Run a demo | Examples | The nine original questions work on the selected sales table without a model. |
| Ask AI | Ask, then Send to model | Review the provider, question and proposed calculation before running it. Matching presets always run offline. |
| Check an answer | How it’s calculated and Source rows | Inspect the local plan, active filters, matching row numbers and amounts. |
| Download the sample | Select **sales.csv** in the header | Download the full sample or use **Export CSV** for the selected sample rows. Uploads have no export button. |
| Return to the sample | Select the uploaded filename | A new session replaces the previous table and history. |

## What changes

The sample opens on paid sales by category. The expected total is $69,519
across 86 of 100 deals. Choose all statuses to include pending and cancelled
deals. An uploaded sales file starts with all deals and no grouping.
Only counts and sums support shares. Averages and extrema use bars or a
table because the group values do not add up to the overall answer.

The sales profile validates every row and keeps only category, status and
one whole, nonnegative amount field. The header determines USD or RUB.
There is no conversion. See the [accepted labels and limits](guide.md#sales-profile).
Reopen the original file with the sales checkbox off for other categories,
additional columns or custom types. The original file stays unchanged.

Sales questions use a fixed schema. General questions use the column labels
you approve. Questions start from the whole table. A model can misunderstand
a valid question, so check the filters before choosing **Run calculation**.
If the model asks for clarification, edit the full question. Only the preset
about ambiguous sales totals has shortcuts for paid or all deals.

## How to verify the migration

Run the [frontend checks](../frontend/README.md#check-the-build) and the
[Python checks](../README.md#verify-the-results). The
[comparison tests](../frontend/e2e/parity.spec.ts) send plans from the
React client to FastAPI. They calculate expectations independently from
the two synthetic CSV files using their known three-field layout.

Each file has 6 category choices, 4 status choices, 5 measures and 3 grouping
options. Across both files this covers 720 plans. The checks compare overall
and grouped values at display precision, group membership counts and exact
source row numbers for each of the 48 filter selections.

The [browser tests](../frontend/e2e/sales.spec.ts) also exercise file changes,
large amounts, pagination, failed uploads and approval dialogs. Automated
browser checks simulate model responses. These tests measure calculation
and interface behavior. For model quality use the [separate evaluations](../evals/).
