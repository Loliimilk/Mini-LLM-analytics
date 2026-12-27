"""Recompute the threshold references directly from the CSV files."""

import csv
import json
import operator
from datetime import date
from pathlib import Path
from statistics import mean

import pytest

ROOT = Path("evals/followup-threshold-check-v1")
CASES = {
    case["id"]: case
    for case in map(json.loads, (ROOT / "cases.jsonl").read_text(encoding="utf-8").splitlines())
}
COMPARE = {"gt": operator.gt, "gte": operator.ge, "lt": operator.lt, "lte": operator.le}


def records(case):
    with (ROOT / f"{case['table']}.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == case["share"]
        return dict(enumerate(reader, 1))


def selected(case, field, comparison, cutoff):
    first, threshold = case["choices"]
    condition = {"operator": comparison, "value": str(cutoff)}
    assert threshold == {"kind": "threshold", "choice": field, **condition}
    assert case["filters"] == [{"column": field, **condition}]
    rows = records(case)
    if case["op"] == "count_rows":
        assert first == {"kind": "date_field", "choice": "delivery_date"}
        assert case["where"] == {"delivery_date": {"year": 2024}}
        rows = {
            i: r for i, r in rows.items() if date.fromisoformat(r["delivery_date"]).year == 2024
        }
    else:
        assert first == {"kind": "measure", "choice": case["column"]}
        assert "where" not in case
    boundary = {i for i, row in rows.items() if int(row[field]) == cutoff}
    assert boundary
    assert boundary.intersection(case["rows"]) == (
        boundary if comparison in ("gte", "lte") else set()
    )
    matches = {i: r for i, r in rows.items() if COMPARE[comparison](int(r[field]), cutoff)}
    assert list(matches) == case["rows"]
    return matches.values()


def test_large_shipments_by_delivery_year():
    case = CASES["large-shipments-by-delivery-year"]
    assert (case["op"], case["unit"]) == ("count_rows", "rows")
    assert len(selected(case, "weight_kg", "gt", 10)) == case["value"]


def test_boxes_per_carrier():
    case = CASES["small-shipments-total-per-carrier"]
    assert (case["op"], case["column"], case["group_by"]) == ("sum", "boxes", "carrier")
    totals = {}
    for row in selected(case, "weight_kg", "lte", 20):
        carrier = row["carrier"]
        totals[carrier] = totals.get(carrier, 0) + int(row["boxes"])
    assert totals == case["value"]


def test_average_attendance():
    case = CASES["short-workshops-average"]
    assert (case["op"], case["column"]) == ("average", "attendees")
    rows = selected(case, "duration_minutes", "lt", 20)
    assert mean(int(row["attendees"]) for row in rows) == case["value"]


def test_longest_workshop_per_topic():
    case = CASES["large-workshops-maximum-per-topic"]
    assert (case["op"], case["column"], case["group_by"]) == ("max", "duration_minutes", "topic")
    rows = selected(case, "attendees", "gte", 20)
    assert {
        topic: max(int(r["duration_minutes"]) for r in rows if r["topic"] == topic)
        for topic in {r["topic"] for r in rows}
    } == case["value"]


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("small-shipments-minimum-per-region-and-carrier", "operation"),
        ("large-workshops-with-childcare", "missing_data"),
    ],
)
def test_unsupported_questions(name, reason):
    case = CASES[name]
    assert set(case) == {"id", "table", "share", "row", "question", "choices", "status", "reason"}
    assert (case["status"], case["reason"]) == ("unsupported", reason)
    columns = records(case)[1].keys()
    if reason == "operation":
        assert "per region and carrier" in case["question"]
        assert {"region", "carrier"} <= columns
    else:
        assert "childcare" in case["question"]
        assert all("childcare" not in name for name in columns)
