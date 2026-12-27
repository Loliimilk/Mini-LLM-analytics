"""Recompute the business references from CSV without calling application code."""

import csv
import json
import operator
from datetime import date
from decimal import Decimal
from pathlib import Path
from statistics import mean

import pytest

ROOT = Path("evals/business-v1")
PROFILES = json.loads((ROOT / "profiles.json").read_text(encoding="utf-8"))
CASES = {
    split: [
        json.loads(line, parse_float=Decimal)
        for line in (ROOT / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    for split in ("dev", "check")
}
COMPARE = {
    "eq": operator.eq,
    "lt": operator.lt,
    "lte": operator.le,
    "gt": operator.gt,
    "gte": operator.ge,
}


def test_business_splits_keep_families_and_questions_separate():
    ids, questions = set(), set()
    files = {"dev": set(), "check": set()}
    for split, cases in CASES.items():
        assert len(cases) == 12
        variants = {"plain", "conversational"}
        if split == "dev":
            variants.add("technical")
        for case in cases:
            profile = PROFILES[case["table"]]
            assert profile["split"] == split
            files[split].add(profile["file"])
            assert case["id"] and case["id"] not in ids
            ids.add(case["id"])
            assert case["questions"].keys() == variants
            for text in case["questions"].values():
                key = " ".join(text.casefold().split()).rstrip("?.!")
                assert key and key not in questions
                questions.add(key)
    assert files["dev"].isdisjoint(files["check"])


def matches(row, condition, columns):
    name = condition["column"]
    op, value = condition["operator"], condition["value"]
    cell = row[name]
    if op in ("is_missing", "is_present"):
        assert value is None
        return (cell == "") == (op == "is_missing")
    assert value is not None
    convert = {"date": date.fromisoformat, "number": Decimal}.get(columns[name], str)
    return cell != "" and COMPARE[op](convert(cell), convert(value))


def aggregate(rows, op, column):
    if op == "count_rows":
        return len(rows)
    values = [row[column] for row in rows if row[column] != ""]
    if not values:
        return None
    if op == "count_distinct":
        return len(set(values))
    function = {"sum": sum, "min": min, "max": max, "average": mean}[op]
    return function(Decimal(value) for value in values)


@pytest.mark.parametrize("case", CASES["dev"] + CASES["check"], ids=lambda c: c["id"])
def test_business_reference(case):
    status = case.get("status", "success")
    if status in {"clarification_required", "unsupported"}:
        assert set(case) == {"id", "table", "questions", "status", "reason"}
        assert case["reason"].strip()
        return

    profile = PROFILES[case["table"]]
    columns = profile["columns"]
    op, column, group = case["op"], case.get("column"), case.get("group_by")
    assert (op == "count_rows") == (column is None)
    referenced = {condition["column"] for condition in case["filters"]}
    referenced.update(name for name in (column, group) if name is not None)
    assert referenced <= set(profile["share"]) <= columns.keys()
    with (ROOT / profile["file"]).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == list(columns)
        selected = {
            n: row
            for n, row in enumerate(reader, 1)
            if all(matches(row, condition, columns) for condition in case["filters"])
        }
    assert list(selected) == case["rows"]
    excluded = [n for n, row in selected.items() if column and row[column] == ""]
    assert excluded == case.get("excluded", [])
    if len(excluded) == len(selected):
        assert status == ("no_values" if selected else "no_matching_rows")
        assert "unit" not in case and "value" not in case
        return

    assert status == "success"
    if op in {"count_rows", "count_distinct"}:
        assert case["unit"] == ("rows" if op == "count_rows" else "distinct values")
    else:
        assert columns[column] == "number"
        assert case["unit"] == profile["units"].get(column)

    rows = list(selected.values())
    if group:
        expected = {
            key: aggregate([r for r in rows if r[group] == key], op, column)
            for key in {r[group] for r in rows}
        }
    else:
        expected = aggregate(rows, op, column)
    assert expected == case["value"]
