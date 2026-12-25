# Local table API

The FastAPI application runs structured calculations on one table per session.
It uses the same loader, profiler and executor as the Python examples. It does
not call a model. The Streamlit UI still works independently.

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
`{token, profile}`. Each subsequent table request needs the
`Authorization: Bearer <token>` header.

| Method and path | Request | Result |
| --- | --- | --- |
| `GET /health` | None | Process readiness |
| `POST /samples/sales` | None | A new copy of the bundled USD sample |
| `POST /tables?format=csv` | File bytes with `Content-Type: application/octet-stream` | A new session for a CSV, XLSX or XLS file |
| `GET /table` | None | Current revision, row count and column metadata |
| `POST /table/preview` | Column ID, current revision and proposed reading | Distinct and missing counts and up to five nonblank original and interpreted values |
| `PATCH /table` | One column edit | Updated profile with a new revision |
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
unit labels. Only the bundled sample receives its fixed USD label automatically
from the API. See [unit handling](table-queries.md#check-units-and-results)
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
| 503 | Close an unused table before opening another. |

The process holds at most four sessions. After 30 idle minutes the token
expires. Expired entries are removed on the next session operation. Closing
a tab alone does not release a table. Explicitly delete old sessions when
switching files. Restarting the process discards all sessions.

Run `uv run --locked pytest tests/test_api.py` for the HTTP contract tests.
