# React workspace

This is the browser client for the [local table API](../docs/local-api.md).
The sales sample is interactive. Filter by status and category, change the
measure or grouping, inspect the contributing deals and export the selected
sample rows. History is kept in memory for the current tab.

**Ask** matches the questions listed under **Examples**. These are preset
plans. The client makes no LLM calls. Calculations in this UI currently
apply to the built-in sales sample. Uploaded tables support type review
and row inspection.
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
   saved edit creates a fresh revision and returns to the first page.
5. Select the filename and **Return to sales sample** to leave the uploaded
   table. Refreshing the browser also starts a fresh session. The local
   file is never modified.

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

The React components use `sales.ts` to map the current selections to column
IDs from the sample profile. `api.ts` sends the plan and the session token
to FastAPI. Python computes the result and group averages. The browser
formats amounts, draws SVG sectors and pages through the matching rows.
The bundled sample fits in one API response of at most 100 rows. This
assumption is specific to the sample. Uploaded tables have independent
sessions. The client closes discarded previews and requests one page of
ten rows at a time for the active upload. Type checks run on the server
using the same conversion code for preview and confirmation.
