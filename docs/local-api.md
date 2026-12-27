# Local table API

The FastAPI application runs structured calculations on one table per session.
It uses the same loader, profiler and executor as the Python examples.
Manual operations work offline. Only `POST /plan` and `POST /sales/plan`
can call a configured model. The [workspace launcher](guide.md#run-locally)
serves both React and these routes. The command below starts only the API.

## Start the server

From the repository root with [uv and Python 3.12](guide.md#run-locally), run

```sh
uv sync --locked
uv run --locked uvicorn mini_llm_analytics.api:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
```

Open [health](http://127.0.0.1:8000/api/v1/health) or the
[OpenAPI schema](http://127.0.0.1:8000/openapi.json). The schema is available
offline without a third-party documentation viewer.

This is a local, single-process service. Bind it to loopback and use a
same-origin frontend or a local development proxy. There is no user login,
public deployment configuration or shared storage across workers. Processes
on the same machine can open sessions. The bearer token grants access to the
entire table. Keep it in memory, out of URLs, logs, screenshots and browser
storage. Only use trusted local files.

## Try a calculation

Run this example in a second terminal with `uv run --locked python`.
It opens the synthetic sales table, checks the paid total and reads a page
of matching rows. The last request releases the session.

```python
import httpx

with httpx.Client(base_url="http://127.0.0.1:8000/api/v1/", trust_env=False) as client:
    opened = client.post("samples/sales").raise_for_status().json()
    client.headers["Authorization"] = "Bearer " + opened["token"]
    try:
        profile = opened["profile"]
        ids = {c["name"]: c["id"] for c in profile["columns"]}
        plan = {
            "revision": profile["revision"],
            "operation": "sum",
            "column": ids["amount_usd"],
            "filters": [{"column": ids["status"], "operator": "eq", "value": "Paid"}],
            "group_by": {"column": ids["category"]},
        }
        result = client.post("query", json=plan).raise_for_status().json()
        assert result["status"] == "success"
        assert (result["value"], result["unit"], result["matched_rows"]) == ("69519", "USD", 86)
        page = client.post("rows?offset=0&limit=5", json=plan).raise_for_status().json()
        assert len(page["rows"]) == 5
    finally:
        client.delete("table").raise_for_status()
```

## HTTP contract

Paths below start with `/api/v1`. Opening a table returns HTTP 201 and
a token, profile and nullable `sales_examples` map. Each subsequent table request needs the
`Authorization: Bearer <token>` header.

| Method and path | Request | Result |
| --- | --- | --- |
| `GET /health` | None | Process readiness |
| `POST /samples/sales` | None | A new copy of the bundled USD sample |
| `GET /samples/sales.csv` | None | Original synthetic CSV, independent of the current session |
| `POST /tables?format=csv` | File bytes with `Content-Type: application/octet-stream` | A new session for a CSV, XLSX or XLS file |
| `POST /tables?format=csv&profile=sales` | Same file bytes | Validated three-column sales session with offline questions |
| `GET /table` | None | Current revision, row count and column metadata |
| `POST /table/preview` | Column ID, current revision and proposed reading | Distinct and missing counts and up to five nonblank original and interpreted values |
| `POST /table/spelling` | Current revision, text column ID and one proposed value | One optional spelling for local review |
| `PATCH /table` | One column edit | Updated profile with a new revision |
| `GET /planner` | None | Availability and, when enabled, the host, model and loopback flag |
| `POST /plan` | Approved question, labels and revision | Proposed plan with local category and text checks or a nonnumeric decision |
| `POST /sales/plan` | Approved question and revision for a sales session | Fixed-schema decision for review and request metrics |
| `POST /query` | A [table plan](table-queries.md#build-a-plan) | Applied plan, counts, overall value, unit and groups |
| `POST /rows?offset=0&limit=25` | The same plan | Matching rows in file order, up to 100 per request |
| `DELETE /table` | None | HTTP 204 and release of the session |

For an upload, use `format=csv`, `format=xlsx` or `format=xls`. Send the
file itself, without a multipart envelope or a filename. The server accepts
up to 5 MiB, 10,000 rows and 64 columns. JSON requests are limited to 64 KiB.
The loader applies the same [file checks](guide.md#try-your-own-data) as the UI.

To change a column, send its ID and current revision with one edit, for
example `{"revision":"<current revision>","column":"c2","reading":"Year"}`.
Use the exact reading labels from the profile's `readings` list.
Send the same request to `POST /table/preview` first to validate the entire
column without changing the revision. The sample values returned by this
endpoint are private. Their row numbers start at one after the header.
Conversion error messages use file row numbers including the header.
For numeric units,
replace `reading` with `"unit":"USD"` or `"source":"c3"` for a column of
unit labels. The sample and explicit [sales uploads](ui-parity.md) receive
the unit from the validated amount header. General uploads retain the
original columns. See [unit handling](table-queries.md#check-units-and-results)
for the executor's checks on currency columns.

A successful edit, including confirmation, invalidates previous plans. Use
the returned revision for new requests. A rejected edit leaves the previous
profile intact. If two edits use the same revision, only one can succeed.
A request already running can finish on the earlier snapshot. Check the
response revision against the active profile before rendering a result.

After a temporary failure of `POST /query`, the client can submit the same
plan again on the current revision. This repeats the local calculation
without another `POST /plan` or provider call. On HTTP 409, fetch the
profile with `GET /table` and rebuild the plan. Replacing the revision
on the old plan could apply its rules to columns with different meanings.

Decimals are JSON strings to preserve precision. Counts and years are integers.
Dates use ISO format. Missing cells are null. Each row has a one-based
`number` after the header, typed `cells` in profile order and a `contributes`
flag for the selected measure. Offset is zero-based within the matching rows.
Profiles contain column names. Plans, group keys and row pages can expose
private values. Avoid logging responses.

## Optional question planning

The server reads provider settings at startup only if the process environment
contains `TABLE_AI=1`. See [the browser workflow](../frontend/README.md#ask-about-an-upload).
Invalid configuration leaves manual operations available. Keep the server
on a trusted machine. A local process with API access can create its own
session and submit approved requests. These can incur provider charges.

With the same bearer token used for the vehicle log, read `GET /planner`.
If enabled, review the data before sending a request like this one to
`POST /plan`. Replace the revision, host and model with the values from
the current session and provider. Use the actual IDs from the profile.

```json
{
  "revision": "<current revision>",
  "host": "127.0.0.1",
  "model": "qwen3.5:4b",
  "approved": true,
  "question": "How many distinct vehicle IDs had an accident in 2024?",
  "row_definition": "One accident for one vehicle.",
  "columns": [
    {"id": "c1", "label": "vehicle_id"},
    {"id": "c3", "label": "accident_date"}
  ]
}
```

Supply a question of up to 500 characters and 1–64 different columns with
unique labels of up to 80 characters. An optional `row_definition` can add
up to 240 characters explaining what one row represents. Use printable text.
For a fixed unit, the client can explicitly include `unit` in the corresponding
column object. The server verifies it against the current profile. Per-row
unit values cannot be shared this way.

The provider receives the question, selected IDs, labels, types, confirmation
flags and any approved row definition or units, with fixed instructions and
the output schema. The server derives types and confirmation flags from the
current revision. The service never attaches cell samples, lists of values,
paths, filenames, revisions or session tokens. User-entered text can still
contain private information. Review it before submission.

The optional `focus` field records explicit choices for a general table.
For one choice send an object. When the user selects a cutoff, the reviewed question
includes the sentence "Only include rows where due_date is before 2026-04-01."
The API request also carries this local constraint.

```json
{"focus": {"kind": "cutoff", "column": "c3", "value": "2026-04-01"}}
```

For two to four choices, send an array in the order the user made them.
For example, the user can choose the date first and the measure next.

```json
{
  "focus": [
    {"kind": "date_field", "column": "c2"},
    {"kind": "measure", "column": "c6"}
  ]
}
```

The client keeps one choice for the calculation (`measure`, `identifier`
or `rows`), one for time (`date_field` or `cutoff`), one for `status`
and one numeric `threshold`.
Changing a choice replaces that part only. The API rejects conflicting
choices, invalid array lengths and references outside the shared columns.
Omit `focus` when there is no choice.

The service sends the reviewed question to the model only after local
checks pass. It never attaches `focus` to the provider payload.
Each follow-up requires the current revision, provider, shared columns
and a new explicit approval. The optional column ID must be shared.

| Kind | Constraint on the returned plan |
| --- | --- |
| `measure` | Aggregate the selected numeric column. |
| `identifier` | Count distinct values of the specified column. |
| `rows` | Count rows. Omit column and value. |
| `date_field` | Use the selected date or year for the period. |
| `status` | Filter a category or text column by the exact value. |
| `cutoff` | Use a date strictly before the ISO date in `value`. An inclusive end on the previous day is equivalent. |
| `threshold` | Apply one comparison to the selected numeric column, with the exact operator and decimal value. |

Only `status`, `cutoff` and `threshold` take a value. A cutoff requires
a date column. Unknown, stale and incompatible choices fail locally.

For example, the user may define a long rental as more than one day
of actual use. The reviewed question includes “Only include rows where
used_days is more than 1.” The API receives the following local binding.

```json
{"focus": {"kind": "threshold", "column": "c6", "operator": "gt", "value": "1"}}
```

Only a threshold accepts an operator. Choose `gt` (more than), `gte`
(at least), `lt` (less than) or `lte` (at most). Use a decimal string
with an optional leading minus and a decimal point for fractions.
The server checks numeric equivalence with decimal arithmetic. A value
of `1.00` equals `1`. Replacing `gt` with `gte`, dropping the condition or
adding another filter on that field withholds the plan. These conditions
apply to rows before grouping. They do not filter group totals.

The app asks about a recognized undefined relative size after time and
measure choices, before contacting the provider. The chosen value becomes
part of the next question. The user must approve sending that text.
Use manual filters for limits that should stay on the local machine.

The [local checks](../src/mini_llm_analytics/intent_checks.py) can return a
null plan with a `review_issue` code and the usual `status` and `reason`.
The codes are `missing_measure`, `measure`, `date_field`, `date_order`, `no_shared_date`, `cutoff`,
`status`, `grouping`, `threshold`, `operation`, `group_threshold`, `filter` and `identifier`.

For a recognized time period the local check distinguishes three situations.

| `review_issue` | What to do |
| --- | --- |
| `date_field` | Choose between eligible events or check that the proposal used the intended event. |
| `no_shared_date` | No shared column is typed as a date or year. Review the shared fields or correct a reading. The broader `reason` is `date_field`. |
| `date_order` | A shared, unconfirmed text column admits two different date orders. Preview the values locally and confirm a format before asking again. |

The date-order hint only runs when no eligible time field is shared.
All nonblank strings in a candidate column must fit both day/month/year
and month/day/year, with at least one difference. This check neither
converts values nor attaches them to a model request.

For a yearly breakdown, a `year` column uses `interval: "value"` and a
`date` column uses `interval: "year"`. Filtering the selected event while
grouping a different one does not satisfy the clarification.

A cutoff for overdue rows can leave the status unresolved. When a shared
status field is available, the app can ask which exact value to use.
The `grouping` check covers explicit breakdowns such as "per branch"
when the shared label is `branch`. A request for an unknown grouping
such as "per manager" can also trigger a clarification. If the owner
defines one item per row, "average per item" can describe a single mean.
An explicit grouping field still takes precedence.

On follow-up proposals the `operation` check covers conversions, pairs
of measures and explicit combinations of two shared grouping labels.
For example, “per region and carrier” needs two grouping keys. The
executor supports only one. A `filter` issue can also withhold a plan
that drops a short service condition such as “offered free parking”.
It looks for the words in a filtered alias or an exact text value.
A synonym can trigger a needless clarification. The check cannot
establish that a service was actually provided. See the [original
failures and offline replay](../evals/reports/threshold-planning-2026-12-27/README.md).

The `threshold` check asks for a definition of phrases such as "long
rentals" or "major events". A `filter` issue can also flag a numeric
limit absent from the approved question and row definition. For simple
phrases like "more than 200 visits", a unique shared `visit_count`
lets the check verify the field, value and strict comparison. It can
miss a paraphrase or withhold a valid limit written in words.
The [follow-up report](../evals/reports/followup-check-v1-2026-12-27/README.md)
shows which errors these checks caught and which still reached review.

With zero attempts the
decision was local, provider latency is zero and token counts are null.
After a model request, a blocked proposal retains its timing and usage.
The client never receives the blocked calculation as a runnable plan.

These are narrow English checks on approved labels, types, explicit
choices and selected phrases. They cover some common measures, time
periods, grouped thresholds and filter mistakes. Aliases, unfamiliar
terminology and compound questions can lead to incorrect or missed
warnings. The [development report](../evals/reports/intent-review-2026-12-27/README.md)
separates intercepted mistakes from successful follow-ups.

The server binds the draft to the current revision, checks every reference
against the selected subset and rejects incompatible operations and operands.
It checks the session again after the model returns. A `review` response
includes a plan for inspection and a null `reason`. The client can edit the
plan locally before submitting it to `POST /query` and `POST /rows`. Both
routes repeat the same validation used for manual calculations.

The local API returns `category_checks` alongside the original `plan`.
This array is empty for nonnumeric decisions and when all checked labels
match exactly. Only equality filters on category columns qualify. Each
check refers to a zero-based `index` in the original `plan.filters` array.
For example, a proposal filtering for `unpaid` can produce this entry.

```json
{"index": 0, "status": "suggestion", "candidate": "Unpaid"}
```

| Status | Meaning | Candidate |
| --- | --- | --- |
| `suggestion` | Exactly one distinct spelling matches after Unicode case folding. | Exact local label |
| `ambiguous` | Several spellings match. Review the intended value. | `null` |
| `unmatched` | No matching label can be offered as a printable filter of up to 512 characters. | `null` |

These checks use the whole column on the same table revision. They never
send cell values or additional requests to the model. A candidate is private
table data. Keep it local. To accept one, replace the original filter value
in the reviewed plan before calling `POST /query`. Leave the filter unchanged
to allow an empty result. Equality remains exact and case-sensitive.

For **Text** columns, `text_checks` contains only the original filter
index and a status. An exact match needs no entry. The statuses are
`available` for one printable alternative, `ambiguous` for several
spellings and `unmatched` when none can be offered. These checks cover
equality predicates in the original proposal. Neither a blocked plan
nor an identifier filter produces a text warning.

Only **Show spelling** requests the alternative from the local service.
Send the session bearer token and the following JSON body to
`POST /table/spelling`, substituting the current revision and column ID.

```json
{"revision": "0123456789abcdef0123456789abcdef", "column": "c1", "value": "rye"}
```

The response is `{"candidate":"Rye"}` if that is the only distinct
case-folded match, differs from the filter and fits the printable
512-character limit. Otherwise the candidate is null. A stale revision
returns 409. A non-text column or blank input returns 422. The lookup
requires the same table access as previewing rows. It never calls the
provider or changes the plan. Treat any returned spelling as private.
The [offline replay](../evals/reports/text-review-2026-12-27/README.md)
measures simulated acceptance separately from the original decisions.

The [structured response](../src/mini_llm_analytics/table_planner.py) separates
row counts from operations that require a target column. A nonnumeric
decision has only an operation and a reason. The API returns a null plan
and a fixed reason code. React supplies the explanation locally.

| Status | Allowed reasons | Next step |
| --- | --- | --- |
| `clarify` | `date_field`, `date_order`, `identifier`, `column_type`, `scope` | Check the type or specify the missing definition in the next question. |
| `unsupported` | `missing_data`, `operation` | Review available fields and supported calculations. |

Unexpected properties, mismatched reasons and partial calculations are
rejected. No model-generated code or expressions run. Validation cannot
establish whether the model understood the question.

For the sales sample or an upload opened with `profile=sales`, use
`POST /sales/plan` with the same revision, host, model, approval and question
fields. Omit `columns`, `row_definition` and `focus`. The provider receives the question and a fixed sales
contract including the predefined categories and statuses. The response
includes a `decision` and timing and token fields. The client maps a numeric
decision to local column IDs for review and execution. A clarification,
unsupported request or unknown category produces no calculation. Editing
a column ends eligibility for this endpoint. Reopen the file to validate it
again. The offline examples in the opening response require no provider.

Latency covers the provider call including retries. At most one SDK retry
is allowed. Token counts describe the final completion when available.
No monetary cost is inferred from a missing rate or missing token count.

## Failure handling

HTTP 200 can still mean `no_matching_rows`, `no_values` or `incompatible_units`.
Display the status before formatting a result. A zero value is a valid result.

| HTTP status | Client action |
| --- | --- |
| 401 | Open a fresh session. The token is missing, invalid, expired or closed. |
| 403 | Use a same-origin request. |
| 409 | Fetch the current profile and rebuild the plan or edit. |
| 413 or 415 | Check the body size or upload media type. |
| 422 | Check the request, file structure, conversion or plan. The API omits raw validation inputs. |
| 502 | The provider failed or its response was invalid. Check the provider or rephrase the question. |
| 503 | Close an unused table for a capacity error. For a disabled planner, use the manual controls. |
| 504 | The model timed out. Retry or switch to manual analysis. |

The process holds at most four sessions. After 30 idle minutes the token
expires. Expired entries are removed on the next session operation. Closing
a tab alone does not release a table. Explicitly delete old sessions when
switching files. Restarting the process discards all sessions.

Run `uv run --locked pytest tests/test_api.py tests/test_table_planner.py tests/test_category_checks.py` for the HTTP contract tests.
