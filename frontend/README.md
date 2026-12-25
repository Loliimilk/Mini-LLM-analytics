# React workspace

This is the browser client for the [local table API](../docs/local-api.md).
The sales sample is interactive. Filter by status and category, change the
measure or grouping, inspect the contributing deals and export the selected
sample rows. History is kept in memory for the current tab.

**Ask** matches the questions listed under **Examples**. These are preset
plans. The client makes no LLM calls. **Upload file** previews the first five
rows and the column profile in a separate session. The sample stays active.
To use the existing sales AI workflow, run [Streamlit](../README.md#try-it-without-an-api-key).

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

For browser tests, stop the development servers and leave ports 8000 and
4173 free. Playwright starts FastAPI and serves the production build. With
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
assumption is specific to the sample. Uploaded files use a separate preview
request and the client closes their session when that request finishes.
