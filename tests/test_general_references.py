"""Check hand-written references independently of the planner and calculation code."""

import csv
import json
from datetime import date
from decimal import Decimal
from pathlib import Path
from statistics import mean

import pytest

from mini_llm_analytics.executor import execute_query
from mini_llm_analytics.loader import read_table
from mini_llm_analytics.profiler import Reading, profile_table
from mini_llm_analytics.sales import load_sales
from mini_llm_analytics.table_executor import execute_table

ROOT = Path("evals/general")
PROFILES = json.loads((ROOT / "profiles.json").read_text(encoding="utf-8"))
CASES = {
    split: [
        json.loads(line, parse_float=Decimal)
        for line in (ROOT / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    for split in ("dev", "check")
}


def records(profile):
    with (ROOT / profile["file"]).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def test_splits_keep_control_tables_and_questions_out_of_development():
    seen_ids, seen_questions, seen_tables = set(), set(), set()
    for split, cases in CASES.items():
        assert cases
        for case in cases:
            assert PROFILES[case["table"]]["split"] == split
            assert case["id"] and case["id"] not in seen_ids
            question = case["question"].strip().casefold()
            assert question and question not in seen_questions
            seen_ids.add(case["id"])
            seen_questions.add(question)
            seen_tables.add(case["table"])
    assert seen_tables == PROFILES.keys()
    assert {p["file"] for p in PROFILES.values() if p["split"] == "dev"}.isdisjoint(
        p["file"] for p in PROFILES.values() if p["split"] == "check"
    )


@pytest.mark.parametrize("name", PROFILES)
def test_loader_preserves_fixture_cells_before_profiling(name):
    profile = PROFILES[name]
    path = ROOT / profile["file"]
    raw = read_table(path.read_bytes(), path.name)
    assert list(raw.columns) == list(profile["columns"])
    assert raw.to_dict("records") == records(profile)
    assert set(profile["share"]) <= profile["columns"].keys()
    assert all(profile["columns"][key] == "number" for key in profile["units"])


def test_fixture_boundaries():
    # The control changes only names and order. The unconfirmed upload lacks row semantics.
    assert records(PROFILES["vehicles"]) == records(PROFILES["unconfirmed"])
    assert PROFILES["unconfirmed"]["row"] is None
    assert "identifier" not in PROFILES["unconfirmed"]["columns"].values()
    renamed = {
        "registration": "vehicle_id",
        "sold_in": "sale_year",
        "reported_on": "accident_date",
        "expense": "repair_cost",
    }
    assert [
        {new: row[old] for old, new in renamed.items()} for row in records(PROFILES["incidents"])
    ] == records(PROFILES["vehicles"])
    assert PROFILES["mixed"]["share"] == ["code", "when", "reading", "delta"]


def test_equal_counts_cannot_distinguish_the_two_vehicle_questions():
    cases = {case["id"]: case for case in CASES["dev"]}
    vehicles = records(PROFILES["vehicles"])

    def ids(case):
        return {vehicles[i - 1]["vehicle_id"] for i in case["rows"]}

    assert cases["v02"]["value"] == cases["v03"]["value"] == 2
    assert ids(cases["v02"]) == {"001", "002"}
    assert ids(cases["v03"]) == {"002", "003"}


def test_decision_rubric():
    decisions = {
        case["reason"]: (case["table"], case["status"])
        for cases in CASES.values()
        for case in cases
        if "reason" in case
    }
    assert decisions == {
        "payment_scope": ("sales", "clarification_required"),
        "year_basis": ("vehicles", "clarification_required"),
        "vehicle_key": ("unconfirmed", "clarification_required"),
        "date_order": ("mixed", "clarification_required"),
        "mixed_values": ("mixed", "clarification_required"),
        "ticket_date_basis": ("tickets", "clarification_required"),
        "missing_sales_population": ("vehicles", "unsupported"),
        "missing_rating": ("tickets", "unsupported"),
    }


def test_existing_sales_executor_matches_the_numeric_references():
    path = ROOT / PROFILES["sales"]["file"]
    sales = load_sales(path.read_bytes(), path.name)
    for case in CASES["dev"]:
        if case["table"] != "sales" or "value" not in case:
            continue
        plan = {
            "operation": "count" if case["op"] == "count_rows" else case["op"],
            "filters": {"category": None, "status": None, **case.get("where", {})},
            "group_by": case.get("group_by"),
        }
        result = execute_query(sales, plan)
        assert result.status == "success"
        assert result.matched_rows == len(case["rows"])
        assert result.unit == ("deals" if case["unit"] == "rows" else case["unit"])
        assert (result.groups if plan["group_by"] else result.value) == case["value"]


def _fixture_table(profile):
    """Apply the fixture owner's declared roles independently of type suggestions."""
    path = ROOT / profile["file"]
    table = profile_table(read_table(path.read_bytes(), path.name))
    for column in table.columns:
        kind = profile["columns"][column.name]
        reading = next(option for option in Reading if option.kind == kind)
        table = table.with_reading(column.id, reading)
        if column.name in profile["units"]:
            table = table.with_unit(column.id, profile["units"][column.name])
    return table


def _manual_filters(case, ids):
    for key, value in case.get("where", {}).items():
        if value is None:
            yield {"column": ids[key], "operator": "is_missing"}
        elif isinstance(value, dict):
            year = value["year"]
            yield {"column": ids[key], "operator": "gte", "value": f"{year}-01-01"}
            yield {"column": ids[key], "operator": "lt", "value": f"{year + 1}-01-01"}
        else:
            yield {"column": ids[key], "operator": "eq", "value": value}


@pytest.mark.parametrize(
    "case",
    [case for cases in CASES.values() for case in cases if "op" in case],
    ids=lambda case: case["id"],
)
def test_table_executor_against_handwritten_answers(case):
    table = _fixture_table(PROFILES[case["table"]])
    ids = {c.name: c.id for c in table.columns}
    proposal = {
        "revision": table.revision,
        "operation": case["op"],
        "column": ids.get(case.get("column")),
        "filters": list(_manual_filters(case, ids)),
        "group_by": {"column": ids[case["group_by"]]} if "group_by" in case else None,
    }
    answer = execute_table(table, proposal)
    assert answer.status == case.get("status", "success")
    assert answer.total_rows == len(table.raw)
    assert list(answer.row_numbers) == case["rows"]
    assert list(answer.excluded_rows) == case.get("excluded", [])
    assert answer.contributing_rows == len(case["rows"]) - len(case.get("excluded", []))
    assert answer.unit == case.get("unit")
    if "group_by" in case:
        assert {group.key: group.value for group in answer.groups} == case["value"]
    else:
        assert answer.value == case.get("value")
        assert not answer.groups


def matches(cell, condition, role):
    if condition is None:
        return cell == ""
    if isinstance(condition, dict):
        assert role == "date" and set(condition) == {"year"}
        return bool(cell) and date.fromisoformat(cell).year == condition["year"]
    return cell == str(condition)


def aggregate(rows, op, column):
    if op == "count_rows":
        return len(rows)
    if op == "count_distinct":
        return len({row[column] for row in rows})
    return {"sum": sum, "min": min, "max": max, "average": mean}[op](
        Decimal(row[column]) for row in rows
    )


@pytest.mark.parametrize("case", CASES["dev"] + CASES["check"], ids=lambda c: c["id"])
def test_reference(case):
    profile = PROFILES[case["table"]]
    status = case.get("status", "success")
    if status in {"clarification_required", "unsupported"}:
        assert set(case) == {"id", "table", "question", "status", "reason"}
        assert case["reason"].strip()
        return

    op, column = case["op"], case.get("column")
    filters, group = case.get("where", {}), case.get("group_by")
    fields = set(filters) | {key for key in (column, group) if key is not None}
    assert fields <= set(profile["share"])
    if op == "count_rows":
        assert column is None
        unit = "rows"
    elif op == "count_distinct":
        assert profile["columns"][column] == "identifier"
        unit = "distinct values"
    else:
        assert profile["columns"][column] == "number"
        unit = profile["units"].get(column)

    selected = {
        index: row
        for index, row in enumerate(records(profile), start=1)
        if all(
            matches(row[key], condition, profile["columns"][key])
            for key, condition in filters.items()
        )
    }
    assert list(selected) == case["rows"]
    excluded = [i for i, row in selected.items() if column and row[column] == ""]
    assert excluded == case.get("excluded", [])
    used = [row for i, row in selected.items() if i not in excluded]
    if not used:
        assert status == ("no_values" if selected else "no_matching_rows")
        assert "value" not in case and "unit" not in case
        return

    assert status == "success"
    assert case["unit"] == unit
    if group:
        expected = {
            label: aggregate([row for row in used if row[group] == label], op, column)
            for label in {row[group] for row in used}
        }
    else:
        expected = aggregate(used, op, column)
    assert expected == case["value"]
