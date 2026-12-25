# React workspace

This is the browser client for the [local table API](../docs/local-api.md).
The sales sample is interactive. Filter by status and category, change the
measure or grouping, inspect the contributing deals and export the selected
sample rows. Both the sample and uploaded tables have a history drawer.

**Ask** matches the questions listed under **Examples**. These are preset
plans. The client makes no LLM calls. Preset questions and export
are available on the sales sample. Uploaded tables use the controls below.
To use the existing sales AI workflow, run [Streamlit](../README.md#try-it-without-an-api-key).

## Review a table

1. Choose **Upload file** and open a CSV, XLS or XLSX file. Try the
   [vehicle log](../evals/general/vehicles.csv). Check the first five rows.
   Cancel to keep your current table or select **Use this file** to replace it.
2. Select a column heading or **Review columns**. Compare distinct and
   missing counts. A suggested type is an inference, not a verified fact.
3. Use **Read as** to preview a change against the original cells.
   Try converting `vehicle_id` to a number to see why identifiers can lose
   leading zeros. Select **Cancel** to keep the current interpretation.
4. Choose **Confirm type** or **Apply type** to save an interpretation for
   this session. A conversion must succeed on every nonblank value. Each
   saved edit creates a fresh revision, clears the analysis and returns to
   the first page. Review types before setting up filters.
5. Select the filename and **Return to sales sample** to leave the uploaded
   table. Refreshing the browser also starts a fresh session. The local
   file is never modified.

## Analyze an upload

Try these steps on the [vehicle log](../evals/general/vehicles.csv). Each
row represents one recorded accident. A vehicle can appear more than once.

1. Select **Group by**, choose `accident_date`, set **Interval** to **Year**
   and apply. The default row count shows three accidents in 2024 and one
   in 2025.
2. Select **Measure**, choose **Count distinct** and pick `vehicle_id`.
   The same three rows in 2024 represent two vehicles. Overall distinct
   counts use the full selection because groups can overlap.
3. Switch to **Average** on `repair_cost`. The three known costs average
   400. The fourth row stays visible with an **Excluded** label. The dash
   for 2025 means that no cost was recorded.
4. Select the 2024 group and choose **Filter to this group**. The two
   date bounds identify the year. Click a filter to edit it or its cross
   to remove it. **Reset** returns to the unfiltered table overview.

**Filters** combines up to eight conditions. Text matches are exact and
case-sensitive. Use the missing or present checks for blanks. Numeric
columns also support sums, minimums and maximums. If the engine detects
mixed units, filter to a single unit before calculating.

The chart selector shows compatible views. A donut compares a small number
of nonnegative parts of a total, such as row counts. Bars compare values
including averages. Negative values and all-zero series use a table.
Groups and source rows have independent pages. See the
[calculation rules](../docs/table-queries.md) for limits and unit handling.

## Revisit a calculation

Select **History** next to the row count on an upload or in the sample
question bar. The drawer lists up to 20 distinct calculations, newest first.
Each entry shows the local time, measure, filters and result. With six or
more entries, search by title, filter text or displayed value.

- Select an earlier entry to run its plan again against the current table.
  The chart and source rows start from their default view. Running the same
  calculation again moves it to the top, even if the filters changed order.
- **Reset** on an upload keeps history. Removing an entry or choosing
  **Clear history** keeps the displayed result. **Undo** restores the last
  deletion while the drawer is open.
- Cancelling a file preview leaves the current history intact. Accepting a
  replacement file, saving a column type or reloading the page starts fresh.
  If the API reports an expired upload session, upload the file again.

History lives in the current tab's memory. It contains plans, including
filter values, and result summaries. The client keeps source rows and
session tokens out of these entries and does not persist them in browser
storage. Close the drawer before sharing your screen if filters are private.

## Run locally

Use Python 3.12 with uv 0.14.0, Node.js 24 and pnpm 11.25.0. In the first
terminal, start the API from the repository root.

```sh
uv sync --locked
uv run --locked uvicorn mini_llm_analytics.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

In the second terminal, start the frontend from the repository root.

```sh
cd frontend
pnpm install --frozen-lockfile --ignore-scripts
pnpm dev
```

Open [the workspace](http://127.0.0.1:5173). Vite proxies requests under
`/api/v1` to the local Python process. Both servers bind to loopback. Keep
API credentials out of client code and Vite environment variables.

## Check the build

Run these commands in `frontend/`.

```sh
pnpm run format:check
pnpm test
pnpm build
```

For browser tests, leave ports 8001 and 4173 free. The test script creates
a separate build in `dist-e2e`. Playwright starts FastAPI and Vite. With
uv available on PATH, run

```sh
pnpm exec playwright install chromium
pnpm run test:e2e
```

To use an existing Chrome installation, skip the browser download and set
`PLAYWRIGHT_CHANNEL=chrome` before running the tests. In PowerShell, use
`$env:PLAYWRIGHT_CHANNEL = "chrome"`.

## Data flow

The React components use `sales.ts` for the sample and `analysis.ts` for
uploaded tables. Plans refer to column IDs and the current profile revision.
`api.ts` sends the same plan for the result and the source rows, with
the session token in the authorization header. Python computes aggregates. The browser
formats amounts, draws SVG sectors and pages through the matching rows.
The bundled sample fits in one API response of at most 100 rows. This
assumption is specific to the sample. Uploaded tables have independent
sessions. The client closes discarded previews and requests one page of
ten rows at a time for the active upload. Type checks run on the server
using the same conversion code for preview and confirmation.
