"""Exercise the HTTP boundary without a running server, API key or model."""

import asyncio
from decimal import Decimal
from io import BytesIO
from pathlib import Path
from threading import Barrier

import httpx
import pytest
from openpyxl import Workbook

from mini_llm_analytics import sessions
from mini_llm_analytics.api import PLAN_LIMIT, PREFIX, UPLOAD_LIMIT, create_app
from mini_llm_analytics.profiler import TableProfile

pytestmark = pytest.mark.anyio
BINARY = {"Content-Type": "application/octet-stream"}


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def client():
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app()), base_url="http://127.0.0.1"
    ) as client:
        yield client


async def open_table(client, data=None, extension="csv"):
    if data is None:
        response = await client.post(f"{PREFIX}/samples/sales")
    else:
        response = await client.post(
            f"{PREFIX}/tables?format={extension}", content=data, headers=BINARY
        )
    assert response.status_code == 201
    assert response.headers["cache-control"] == "no-store"
    body = response.json()
    return {"Authorization": "Bearer " + body["token"]}, body["profile"]


def count(profile):
    return {"revision": profile["revision"], "operation": "count_rows", "filters": []}


async def test_health_schema_and_local_browser_boundary(client):
    assert (await client.get(f"{PREFIX}/health")).json() == {"status": "ok"}
    schema = (await client.get("/openapi.json")).json()
    assert schema["paths"][f"{PREFIX}/query"]["post"]["security"]
    assert schema["paths"][f"{PREFIX}/tables"]["post"]["requestBody"]["content"].keys() == {
        "application/octet-stream"
    }
    external = await client.get(f"{PREFIX}/health", headers={"Host": "example.org"})
    assert external.status_code == 400
    cross = await client.post(f"{PREFIX}/samples/sales", headers={"Sec-Fetch-Site": "cross-site"})
    assert cross.status_code == 403
    assert "access-control-allow-origin" not in cross.headers


async def test_usd_sample_uses_all_matching_rows(client):
    headers, profile = await open_table(client)
    assert profile["total_rows"] == 100
    assert profile["columns"][2]["unit"] == "USD"
    plan = {
        **count(profile),
        "operation": "sum",
        "column": "c3",
        "filters": [{"column": "c2", "operator": "eq", "value": "Paid"}],
        "group_by": {"column": "c1"},
    }
    response = await client.post(f"{PREFIX}/query", headers=headers, json=plan)
    assert response.status_code == 200
    data = response.json()
    assert data["matched_rows"] == data["contributing_rows"] == 86
    assert (data["value"], data["unit"]) == ("69519", "USD")
    assert len(data["groups"]) == 5
    assert sum(int(group["value"]) for group in data["groups"]) == 69519
    assert "row_numbers" not in data and "cells" not in response.text
    rows = await client.post(f"{PREFIX}/rows?offset=85&limit=5", headers=headers, json=plan)
    assert len(rows.json()["rows"]) == 1
    assert rows.json()["rows"][0]["cells"][1] == "Paid"


async def test_types_and_pagination_preserve_vehicle_identity(client):
    headers, profile = await open_table(client, Path("evals/general/vehicles.csv").read_bytes())
    assert [c["kind"] for c in profile["columns"]] == ["identifier", "year", "date", "number"]
    assert profile["columns"][3]["missing"] == 1
    assert "values" not in profile["columns"][0]
    plan = {
        **count(profile),
        "operation": "average",
        "column": "c4",
        "group_by": {"column": "c3", "interval": "year"},
    }
    data = (await client.post(f"{PREFIX}/query", headers=headers, json=plan)).json()
    assert data["value"] == "400" and data["contributing_rows"] == 3
    assert [(g["key"], g["value"]) for g in data["groups"]] == [(2024, "400"), (2025, None)]
    page = await client.post(f"{PREFIX}/rows?offset=2&limit=2", headers=headers, json=plan)
    assert page.json()["rows"] == [
        {"number": 3, "cells": ["002", 2024, "2024-06-08", "400"], "contributes": True},
        {"number": 4, "cells": ["003", 2024, "2025-03-20", None], "contributes": False},
    ]
    for params in ("offset=-1", "limit=0", "limit=101"):
        r = await client.post(f"{PREFIX}/rows?{params}", headers=headers, json=plan)
        assert r.status_code == 422


@pytest.mark.parametrize("extension", ["xls", "xlsx"])
async def test_excel_upload(client, extension):
    if extension == "xls":
        data = (Path(__file__).parent / "fixtures" / "sales.xls").read_bytes()
    else:
        book = Workbook()
        book.active.append(["category", "status", "amount"])
        book.active.append(["Sports", "Paid", 120])
        book.active.append(["Furniture", "Pending", 25])
        buffer = BytesIO()
        book.save(buffer)
        book.close()
        data = buffer.getvalue()
    headers, profile = await open_table(client, data, extension)
    plan = {**count(profile), "operation": "sum", "column": "c3"}
    response = await client.post(f"{PREFIX}/query", headers=headers, json=plan)
    value = response.json()["value"]
    assert isinstance(value, str) and Decimal(value) == 145


async def test_excel_tail_is_trimmed_without_renumbering_interior_gaps(client):
    book = Workbook()
    for row in (["order_id", "amount"], ["A", 10], [], ["B", 20]):
        book.active.append(row)
    book.active["B10"].number_format = "0.00"
    buffer = BytesIO()
    book.save(buffer)
    book.close()
    headers, profile = await open_table(client, buffer.getvalue(), "xlsx")
    assert profile["total_rows"] == 3 and profile["columns"][1]["missing"] == 1
    plan = {**count(profile), "operation": "sum", "column": "c2"}
    answer = (await client.post(f"{PREFIX}/query", headers=headers, json=plan)).json()
    assert (answer["value"], answer["matched_rows"], answer["contributing_rows"]) == ("30", 3, 2)
    source = (await client.post(f"{PREFIX}/rows", headers=headers, json=plan)).json()
    assert [(r["number"], r["contributes"]) for r in source["rows"]] == [
        (1, True),
        (2, False),
        (3, True),
    ]


async def test_upload_boundaries_and_errors_do_not_echo_data(client):
    path = f"{PREFIX}/tables?format=csv"
    wrong_type = await client.post(path, json={"data": "private-marker"})
    assert wrong_type.status_code == 415
    for data in (b"name,name\nprivate-marker,2", b"private-marker\nbroken,width"):
        result = await client.post(path, content=data, headers=BINARY)
        assert result.status_code == 422 and result.json()["code"] == "invalid_data"
        assert "private-marker" not in result.text
    declared = {**BINARY, "Content-Length": str(UPLOAD_LIMIT + 1)}
    assert (await client.post(path, content=b"x", headers=declared)).status_code == 413

    async def chunks():
        chunk = b"x" * 65536
        for _ in range(UPLOAD_LIMIT // len(chunk)):
            yield chunk
        yield b"x"

    oversized = await client.post(path, content=chunks(), headers=BINARY)
    assert oversized.status_code == 413 and oversized.json()["code"] == "body_too_large"
    await open_table(client, b"name\n" + b"x" * PLAN_LIMIT)


async def test_private_validation_errors_and_decimal_precision(client):
    headers, profile = await open_table(client, b"id,value\nprivate-marker,0.10\n002,0.20")
    assert "private-marker" not in str(profile)
    plan = {**count(profile), "operation": "sum", "column": "c2"}
    path = f"{PREFIX}/query"
    result = await client.post(path, headers=headers, json=plan)
    assert result.json()["value"] == "0.30"
    assert "private-marker" not in result.text
    for change in (
        {"operation": "private-marker"},
        {"extra": "private-marker"},
        {"filters": [{"column": "c2", "operator": "eq", "value": 0.1}]},
        {"filters": [{"column": "c2", "operator": "eq", "value": "private-marker"}]},
        {"column": "c1"},
        {"column": "c8"},
    ):
        result = await client.post(path, headers=headers, json={**plan, **change})
        assert result.status_code == 422
        assert result.json()["code"] in {"invalid_request", "invalid_plan"}
        assert "private-marker" not in result.text
    bad = await client.post(
        path, headers={**headers, "Content-Type": "application/json"}, content=b'{"private-marker":'
    )
    assert bad.status_code == 422 and "private-marker" not in bad.text
    large = await client.post(path, headers=headers, json={"extra": "x" * PLAN_LIMIT})
    assert large.status_code == 413


async def test_type_edit_is_atomic_and_invalidates_old_plans(client):
    headers, profile = await open_table(client, b"when\n13/02/2024")
    path = f"{PREFIX}/table"
    change = {"revision": profile["revision"], "column": "c1", "reading": "Year"}
    failed = await client.patch(path, headers=headers, json=change)
    assert failed.status_code == 422
    assert (await client.get(path, headers=headers)).json() == profile
    change["reading"] = "Date (DD/MM/YYYY)"
    edited = (await client.patch(path, headers=headers, json=change)).json()
    assert edited["revision"] != profile["revision"]
    assert edited["columns"][0]["kind"] == "date" and edited["columns"][0]["confirmed"]
    assert (await client.patch(path, headers=headers, json=change)).status_code == 409
    for endpoint in ("query", "rows"):
        stale = await client.post(f"{PREFIX}/{endpoint}", headers=headers, json=count(profile))
        assert stale.status_code == 409 and stale.json()["code"] == "stale_revision"
    rows = await client.post(f"{PREFIX}/rows", headers=headers, json=count(edited))
    assert rows.json()["rows"][0]["cells"] == ["2024-02-13"]


async def test_conversion_preview_uses_original_cells_without_mutating_the_profile(client):
    headers, profile = await open_table(
        client, b"code,notes\n,private-marker\n007,a\n7,b\n8,c\n9,d\n10,e\n11,f"
    )
    assert "Number (1,234.56)" in profile["readings"]
    path = f"{PREFIX}/table"
    change = {"revision": profile["revision"], "column": "c1", "reading": "Number (1,234.56)"}
    response = await client.post(f"{path}/preview", headers=headers, json=change)
    assert response.status_code == 200 and "private-marker" not in response.text
    data = response.json()
    assert data["revision"] == profile["revision"]
    assert data["distinct"] == 5 and data["missing"] == 1
    assert len(data["examples"]) == 5
    assert data["examples"][0] == {"number": 2, "original": "007", "interpreted": "7"}
    assert (await client.get(path, headers=headers)).json() == profile
    saved = (await client.patch(path, headers=headers, json=change)).json()
    assert saved["columns"][0]["distinct"] == 5
    stale = await client.post(f"{path}/preview", headers=headers, json=change)
    assert stale.status_code == 409
    change.update(revision=saved["revision"], reading="Identifier")
    restored = await client.post(f"{path}/preview", headers=headers, json=change)
    assert restored.json()["examples"][0]["interpreted"] == "007"


async def test_preview_checks_beyond_visible_rows_and_leaves_prior_version_intact(client):
    headers, profile = await open_table(client, b"value\n1\n2\n3\n4\n5\nprivate-marker")
    change = {"revision": profile["revision"], "column": "c1", "reading": "Number (1,234.56)"}
    response = await client.post(f"{PREFIX}/table/preview", headers=headers, json=change)
    assert response.status_code == 422 and "row 7" in response.text
    assert "private-marker" not in response.text
    assert (await client.get(f"{PREFIX}/table", headers=headers)).json() == profile


async def test_two_concurrent_edits_have_only_one_winner(client, monkeypatch):
    headers, profile = await open_table(client, b"value\n2024")
    pending = Barrier(2, timeout=5)
    original = TableProfile.with_reading

    def convert(*args):
        updated = original(*args)
        pending.wait()
        return updated

    monkeypatch.setattr(TableProfile, "with_reading", convert)
    path = f"{PREFIX}/table"
    change = {"revision": profile["revision"], "column": "c1"}
    replies = await asyncio.gather(
        *(
            client.patch(path, headers=headers, json={**change, "reading": reading})
            for reading in ("Year", "Identifier")
        )
    )
    assert sorted(r.status_code for r in replies) == [200, 409]
    saved = (await client.get(path, headers=headers)).json()
    assert saved == next(r.json() for r in replies if r.status_code == 200)


async def test_units_and_empty_results(client):
    headers, profile = await open_table(client, b"label,amount\nUSD,0\nEUR,5\nGBP,")
    change = {"revision": profile["revision"], "column": "c2", "source": "c1"}
    profile = (await client.patch(f"{PREFIX}/table", headers=headers, json=change)).json()
    plan = {**count(profile), "operation": "sum", "column": "c2"}
    for label, status, value in [
        (None, "incompatible_units", None),
        ("GBP", "no_values", None),
        ("JPY", "no_matching_rows", None),
        ("USD", "success", "0"),
    ]:
        if label:
            plan["filters"] = [{"column": "c1", "operator": "eq", "value": label}]
        result = await client.post(f"{PREFIX}/query", headers=headers, json=plan)
        assert result.status_code == 200
        assert (result.json()["status"], result.json()["value"]) == (status, value)
    assert result.json()["unit"] == "USD"


async def test_sessions_do_not_share_state_or_reuse_closed_tokens(client):
    first, a = await open_table(client, b"label\nprivate-marker")
    second, b = await open_table(client)
    assert first != second and a["revision"] != b["revision"]
    assert (await client.get(f"{PREFIX}/table", headers=first)).json() == a
    stale = await client.post(f"{PREFIX}/rows", headers=second, json=count(a))
    assert stale.status_code == 409
    assert (await client.delete(f"{PREFIX}/table", headers=first)).status_code == 204
    for headers in ({}, first, {"Authorization": "Bearer private-marker"}):
        denied = await client.post(f"{PREFIX}/rows", headers=headers, json=count(a))
        assert denied.status_code == 401 and "private-marker" not in denied.text
    assert (await client.get(f"{PREFIX}/table", headers=second)).json() == b


async def test_session_limit_and_idle_expiration(client, monkeypatch):
    now = 100
    monkeypatch.setattr(sessions, "monotonic", lambda: now)
    opened = [await open_table(client) for _ in range(sessions.MAX_SESSIONS)]
    assert (await client.post(f"{PREFIX}/samples/sales")).status_code == 503
    now += sessions.IDLE_SECONDS - 1
    path = f"{PREFIX}/table"
    assert (await client.get(path, headers=opened[0][0])).status_code == 200
    now += 1
    assert (await client.get(path, headers=opened[1][0])).status_code == 401
    assert (await client.get(path, headers=opened[0][0])).status_code == 200
    await open_table(client)


async def test_sales_opt_in_normalizes_validates_and_preserves_generic_upload(client):
    from mini_llm_analytics.demo import EXAMPLES
    from mini_llm_analytics.sample import sample_bytes

    data = b"status,tag,amount_usd,category\npaid,private,0120,sports\nPending,other,25,furniture"
    generic = await client.post(PREFIX + "/tables?format=csv", headers=BINARY, content=data)
    assert len(generic.json()["profile"]["columns"]) == 4
    assert not generic.json()["sales_examples"]
    url = PREFIX + "/tables?format=csv&profile=sales"
    opened = (await client.post(url, headers=BINARY, content=data)).json()
    assert opened["sales_examples"] == {k: v.model_dump() for k, v in EXAMPLES.items()}
    profile = opened["profile"]
    assert [c["name"] for c in profile["columns"]] == ["category", "status", "amount_usd"]
    assert profile["columns"][2]["unit"] == "USD"
    headers = {"Authorization": "Bearer " + opened["token"]}
    page = await client.post(PREFIX + "/rows", json=count(profile), headers=headers)
    assert page.json()["rows"][0]["cells"] == ["Sports", "Paid", "120"]
    assert "private" not in page.text
    question = {
        "question": "How much?",
        "revision": profile["revision"],
        "approved": True,
        "host": "localhost",
        "model": "offline",
    }
    assert (
        await client.post(PREFIX + "/sales/plan", headers=headers, json=question)
    ).status_code == 503
    for bad in [
        data.replace(b"0120", b"1.50"),
        data.replace(b"sports", b"unknown"),
        data.replace(b"tag", b"amount_rub"),
    ]:
        result = await client.post(url, headers=BINARY, content=bad)
        assert result.status_code == 422 and "private" not in result.text
    sample = await client.get(PREFIX + "/samples/sales.csv")
    assert sample.content == sample_bytes()
    assert sample.headers["content-disposition"] == 'attachment; filename="sales.csv"'
