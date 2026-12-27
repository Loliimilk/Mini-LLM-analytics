# React workspace

This is the browser client for the [local table API](../docs/local-api.md).
The sales sample is interactive. Filter by status and category, change the
measure or grouping, inspect the contributing deals and export the selected
sample rows. Both the sample and uploaded tables have a history drawer.

## Analyze sales

The sample opens on paid sales by category. Select **sales.csv** to download
all 100 synthetic deals. **Export CSV** saves just the matching sample rows.
For your own sales data, check **Use sales profile** in **Upload file**
before choosing a file. The preview keeps only the three validated sales
fields. The first calculation includes all statuses. Open a file with the
checkbox off to retain other columns and review their types.

Try **Examples** with either sales table. Matching preset questions run
offline, including a clarification about paid deals. Other questions need
[optional planning](#ask-about-an-upload). Review the provider and question
before sending, then check the proposed calculation. The sales model gets
a fixed schema with supported labels. It does not get the rows or filename.
Read the [workflow comparison and limitations](../docs/ui-parity.md).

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

Filter labels quote exact text, categories and identifiers. For example,
`status is "missing"` matches the word in the file. `status is missing`
selects blank cells. In grouped results, blanks appear as **Missing value**.
The same words in a source cell appear in quotes.

The display uses `␠` for leading, trailing or repeated spaces. `"Paid␠"`
has one trailing space and matches different rows from `"Paid"`. Enter the
actual space in **Filters**. Group selection and **History** keep the exact
source value, including spaces. A literal `␠` in the file appears as `\u2420`.

The chart selector shows compatible views. A donut compares a small number
of nonnegative parts of a total, such as row counts. Bars compare values
including averages. Negative values and all-zero series use a table.
Groups and source rows have independent pages. See the
[calculation rules](../docs/table-queries.md) for limits and unit handling.

If a calculation is interrupted, the previous result stays visible and
the failed attempt stays out of **History**. **Retry calculation** runs
the same plan locally without asking the model again. **Reset** clears
the displayed result and pending retry. If the table changed, choose
**Refresh table** and rebuild the calculation from the new overview.

## Ask about an upload

Question planning is off by default. Configure a provider with structured
JSON support using [the project settings](../.env.example). Keep API keys
in the backend environment. Set `TABLE_AI=1` in the API process environment
before starting the server. In PowerShell, run the following from the
repository root with your local provider already running.

```powershell
$env:TABLE_AI = "1"
uv run --locked uvicorn mini_llm_analytics.api:app --host 127.0.0.1 --port 8000 --no-access-log
```

1. Upload the [vehicle log](../evals/general/vehicles.csv). Ask
   **How many distinct vehicle IDs had an accident in 2024?**
2. Select **Ask** to review the provider, question and columns. For this question,
   share only `vehicle_id` and `accident_date`. Remote providers start with
   all fields unchecked. You may replace sensitive labels with
   aliases. An unchanged example uses the selected alias. If you edit
   the question yourself, check the text for private names.
3. Optionally explain what one row represents. For this log, enter
   **One accident for one vehicle.** Expand **Preview data sent to model**
   to check the question, column descriptions and any optional context.
   **Send to model** submits the reviewed data.
   The [API contract](../docs/local-api.md#optional-question-planning)
   describes exactly what leaves the service. Remote requests can cost money.
4. Check for a distinct count of `vehicle_id` filtered by `accident_date`
   from January 1 through December 31, 2024. Each question starts from the
   full table, independently of previous filters. Use **Measure**, **Filters**
   or **Group by** to correct the draft locally. **Apply** updates the draft
   only. **Restore model proposal** discards your edits.
5. **Run calculation** uses the same local Python executor as a manual plan.
   The expected answer is two vehicles across three rows. Reopening the
   calculation from history needs no further model request.

The review asks you to check distinct counts on unconfirmed fields and
time filters or groupings when several date or year columns exist.
Changing the draft resets this confirmation. You can use any local field
in a correction. Changes are never sent back to the model. A clarification
or refusal keeps the previous calculation visible and offers no run button.

The model sees no cell samples. For an exact category filter, the local
service checks the spelling against the column. If the proposal says
`unpaid` and the only matching spelling is `Unpaid`, select **Use Unpaid**
to change the draft. If several spellings match, enter the exact one in
**Filters**. You can also keep the original spelling and run an empty
selection. Check the filters and source rows for unintended matches.
An exact filter on the grouping column can leave at most one group.
The review flags this combination so you can keep or edit it.
**Model request** shows measured latency, attempts and available token
counts before you run.

A **Text** filter can refer to a name or other private value. The
proposal flags spelling mismatches without including alternatives.
**Show spelling** requests one value from the local API. **Hide spelling**
discards it. **Use** applies it to the draft only. **Edit filter** opens
the relevant condition when there is no unique match. Changing the
question leaves these local edits out of the next model request.
The checks cover the original proposal. Manually entered values still
require your review.

### Clarify a question

When two dates could define a period, choose the intended shared field
and select **Review clarification**. For a count, choose distinct values
or **Count rows**. A cutoff means strictly before the date you enter.
The next review shows the exact sentence added to the question. The field
binding stays in the local API. The sentence, including any value you type,
goes into the reviewed model request. Nothing is resubmitted until you
choose **Send to model**.

For **How many distinct vehicles grouped by year?** on the
[vehicle log](../evals/general/vehicles.csv), check the event before running.
Grouping `sale_year` directly gives one vehicle in 2022 and two in 2024.
Grouping `accident_date` by **Year** gives two in 2024 and one in 2025.

If no date or year is shared, use **Review fields** to select one.
If a date column was read as text, open **Review columns** from the
clarification. In the [mixed example](../evals/general/mixed.csv),
`03/04/2024` could mean March 4 or April 3. Preview both formats and
choose the one specified by the source. Saving clears the previous
draft. Enter your question again and review the fields before sending.

For example, **What is the total in 2024?** can require two choices.
Choose the date field first. If the app also asks for a measure, choose
the amount column. Review both sentences together. Changing the measure
keeps the date. Choosing a different calculation, time condition, status or limit
replaces the previous choice for that part of the question.

For questions about “long rentals” or “small orders”, define the term
for this question. Choose a shared numeric field, a comparison and a limit.
The form shows whether an exact match counts. **Review clarification**
lets you inspect the sentence before you send it. Use **Remove limit**
to drop just that choice when several are active. If the limit is private,
use **Filters** locally instead. See the [worked example](../docs/guide.md#defining-a-limit).

Use **Remove clarification** for one choice, or the individual removal
buttons for multiple choices. Renaming a shared field updates the question
and preview. Unchecking a required field blocks sending until you select
it again or remove the choice.

**Review fields** lets you add a withheld field explicitly or correct a
label. You can also keep the field private and use the local controls.
**Edit question** returns to the search box and retains the sharing choices,
aliases and row description for this table revision and provider. Changing
the question clears previous clarifications. Cancellation, switching
files, changing column types or switching providers clears the draft.
Local checks can stop a request before any provider call. The dialog
distinguishes this case from a proposal rejected after the call.

### Local CPU option

If a local provider fails to allocate its CPU weight repacking buffer,
you can run a compatible Qwen GGUF file with `llama-server` directly.
The following configuration was used for a local smoke test. Replace
the model path with the location of your installed file.

```sh
llama-server -m /path/to/qwen3.5-4b.gguf --alias qwen3.5:4b --host 127.0.0.1 --port 11438 --no-repack --no-warmup --no-webui --log-disable --reasoning off -c 4096 -b 64 -ub 32 -t 3 -np 1 --sleep-idle-seconds 60
```

In the API terminal, set the following process variables before starting
FastAPI with `TABLE_AI=1`. The placeholder key overrides any remote key
in the project settings. The first request after idle sleep can take longer.

```powershell
$env:API_URL = "http://127.0.0.1:11438/v1"
$env:MODEL = "qwen3.5:4b"
$env:API_KEY = "local"
```

## Revisit a calculation

Select **History** in the question bar. The drawer lists up to 20 distinct calculations, newest first.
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

For a normal local run, use [the one-command launcher](../docs/guide.md#run-locally).
The steps below are for development with live reloading. Stop the combined
server first if it is using port 8000. Use Python 3.12 with uv 0.14.0,
Node.js 24 and pnpm 11.25.0. In the first terminal, start the API from the
repository root.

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

The [Git attributes](.gitattributes) keep Prettier inputs on LF even
when a Windows checkout uses `core.autocrlf=true`.

Run these commands in `frontend/`.

```sh
pnpm run format:check
pnpm test
pnpm build
```

For browser tests, leave port 8001 free. The test script rebuilds
`dist`. Playwright starts the same single-server launcher as the normal
workspace with planning disabled. With uv available on PATH, run

```sh
pnpm exec playwright install chromium
pnpm run test:e2e
```

To use an existing Chrome installation, skip the browser download and set
`PLAYWRIGHT_CHANNEL=chrome` before running the tests. In PowerShell, use
`$env:PLAYWRIGHT_CHANNEL = "chrome"`.

## Data flow

The React components use `sales.ts` for the sales profile and `analysis.ts`
for general tables. Plans refer to column IDs and the current profile revision.
`api.ts` sends the same plan for the result and the source rows, with
the session token in the authorization header. Python computes aggregates. The browser
formats amounts, draws SVG sectors and pages through the matching rows.
The bundled sample fits in one API response of at most 100 rows. This
assumption is specific to the sample. Uploaded tables have independent
sessions. The client closes discarded previews and requests eight rows per
page for sales uploads and ten for general tables. Type checks run on the server
using the same conversion code for preview and confirmation.
