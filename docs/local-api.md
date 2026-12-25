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
| `PATCH /table` | One column edit | Updated profile with a new revision |
| `GET /planner` | None | Availability and, when enabled, the host, model and loopback flag |
| `POST /plan` | Approved question, labels and revision | Proposed plan for review or a nonnumeric decision |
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

The server binds the draft to the current revision, checks every reference
against the selected subset and rejects incompatible operations and operands.
It checks the session again after the model returns. A `review` response
includes a plan for inspection and a null `reason`. The client can edit the
plan locally before submitting it to `POST /query` and `POST /rows`. Both
routes repeat the same validation used for manual calculations.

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
fields. Omit `columns` and `row_definition`. The provider receives the question and a fixed sales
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

Run `uv run --locked pytest tests/test_api.py tests/test_table_planner.py` for the HTTP contract tests.
