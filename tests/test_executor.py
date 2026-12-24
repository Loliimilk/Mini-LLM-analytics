"""Verify calculations with known plans. These tests never interpret question text."""

import csv
from pathlib import Path
from typing import get_args

import pandas as pd
import pytest
from pydantic import ValidationError

from mini_llm_analytics.executor import execute_query, execute_with_rows
from mini_llm_analytics.sales import CATEGORIES, STATUSES, load_sales
from mini_llm_analytics.sample import load_sample
from mini_llm_analytics.schemas import Category, DealStatus, Filters, QueryPlan, QueryResult

CASES = Path(__file__).resolve().parents[1] / "evals" / "datasets" / "sales.csv"
PAID = {"status": "Paid", "category": None}


def _numeric_cases():
    with CASES.open(encoding="utf-8", newline="") as source:
        rows = [row for row in csv.DictReader(source) if row["expected_value"]]
    assert len(rows) == 16 and len({row["id"] for row in rows}) == 16
    return rows


@pytest.mark.parametrize("case", _numeric_cases(), ids=lambda c: f"{c['split']}-{c['id']}")
def test_reference_calculations(case):
    proposal = {
        "operation": case["operation"],
        "filters": {"status": case["status"] or None, "category": case["category"] or None},
    }
    result = execute_query(load_sample(), proposal)
    assert result.status == "success"
    assert result.plan.model_dump() == {**proposal, "group_by": None}
    assert result.value == int(case["expected_value"])
    assert result.unit == case["unit"]
    assert result.total_rows == 100
    assert QueryResult.model_validate_json(result.model_dump_json()) == result


def test_schema_and_loader_use_the_same_catalog():
    assert set(get_args(DealStatus)) == set(STATUSES)
    assert set(get_args(Category)) == set(CATEGORIES)


def test_both_filters_are_required_even_when_null():
    with pytest.raises(ValidationError):
        QueryPlan.model_validate({"operation": "count", "filters": {"status": None}})
    plan = QueryPlan(operation="count", filters=Filters(status=None, category=None))
    with pytest.raises(ValidationError):
        plan.filters.status = "Paid"


@pytest.mark.parametrize(
    "proposal",
    [
        None,
        "sum",
        [],
        {"operation": "mean", "filters": PAID},
        {"operation": "sum"},
        {"operation": "sum", "filters": None},
        {"operation": "sum", "filters": {}, "value": 100},
        {"operation": "sum", "filters": PAID, "column": "client"},
        {"operation": "sum", "filters": PAID, "code": "arbitrary text"},
        {"operation": "average", "filters": PAID, "group_by": "client"},
        {"operation": "min", "filters": PAID, "group_by": ["category", "status"]},
        {"operation": "max", "filters": PAID, "chart": "arbitrary text"},
        {"operation": "count", "filters": {**PAID, "manager": "private"}},
        {"operation": "count", "filters": {**PAID, "status": "All"}},
        {"operation": "count", "filters": {**PAID, "status": True}},
        {"operation": "count", "filters": {**PAID, "category": ["Sports"]}},
        {"operation": "sum", "filters": {**PAID, "category": ""}},
        {"operation": "sum", "filters": {"status": "unknown", "category": "Toys"}},
    ],
)
def test_invalid_proposals_cannot_fall_back_to_an_unfiltered_total(proposal):
    result, rows = execute_with_rows(load_sample(), proposal)
    assert rows is None
    assert result.status == "invalid_response"
    assert result.plan is None
    assert result.matched_rows is None
    assert result.value is None and result.unit is None
    assert "private" not in result.model_dump_json()


def test_unknown_category_is_not_a_valid_filter_with_no_matches():
    result, rows = execute_with_rows(
        load_sample(), {"operation": "sum", "filters": {"status": None, "category": "Toys"}}
    )
    assert rows is None
    assert result.status == "unknown_category"
    assert result.plan is None and result.value is None
    assert result.matched_rows is None and result.unit is None


def test_changed_data_changes_the_result_without_modifying_input():
    data = (
        b"category,status,amount_rub\n"
        b"Sports,Paid,80\nSports,Pending,1000\nFurniture,Paid,500\nSports,Paid,20"
    )
    sales = load_sales(data, "sales.csv")
    original = sales.copy(deep=True)
    filters = Filters(status="Paid", category="Sports")
    plan = QueryPlan(operation="sum", filters=filters)
    first = execute_query(sales, plan)
    assert (first.value, first.matched_rows, first.total_rows) == (100, 2, 4)
    pd.testing.assert_frame_equal(sales, original)

    changed = load_sales(data.replace(b"Paid,80", b"Paid,81"), "sales.csv")
    assert execute_query(changed, plan).value == 101
    count = execute_query(changed, QueryPlan(operation="count", filters=filters))
    assert (count.value, count.unit, count.matched_rows) == (2, "deals", 2)


@pytest.mark.parametrize("operation", ["sum", "count", "average", "min", "max"])
def test_no_matches_are_distinct_from_a_zero_amount(operation):
    sales = load_sales(b"category,status,amount_rub\nSports,Paid,0", "free.csv")
    empty = execute_query(
        sales, {"operation": operation, "filters": {"status": "Pending", "category": "Sports"}}
    )
    assert empty.status == "no_matching_rows"
    assert empty.plan.filters.status == "Pending"
    assert empty.matched_rows == 0 and empty.total_rows == 1
    assert empty.value is None and empty.unit is None
    actual = execute_query(sales, {"operation": operation, "filters": PAID})
    assert actual.status == "success"
    assert actual.value == {"count": 1, "average": "0.00"}.get(operation, 0)


@pytest.mark.parametrize(
    ("operation", "expected"),
    [
        ("sum", {"Sports": 11, "Furniture": 9}),
        ("count", {"Sports": 3, "Furniture": 1}),
        ("average", {"Sports": "3.67", "Furniture": "9.00"}),
        ("min", {"Sports": 0, "Furniture": 9}),
        ("max", {"Sports": 7, "Furniture": 9}),
    ],
)
def test_grouping_filters_before_aggregation(operation, expected):
    data = (
        b"category,status,amount_rub\nSports,Paid,0\nSports,Paid,4\nSports,Paid,7\n"
        b"Sports,Pending,1000\nFurniture,Paid,9\nClothing,Pending,1"
    )
    sales = load_sales(data, "sales.csv")
    plan = {"operation": operation, "filters": PAID, "group_by": "category"}
    result, rows = execute_with_rows(sales, plan)
    assert result.status == "success" and result.value is None
    assert result.groups == expected
    assert result.matched_rows == len(rows) == 4
    assert result.total_rows == 6 and set(rows["status"]) == {"Paid"}
    assert QueryResult.model_validate_json(result.model_dump_json()) == result
    empty = execute_query(sales, {**plan, "filters": {**PAID, "status": "Cancelled"}})
    assert empty.status == "no_matching_rows" and empty.groups is None


def test_average_rounds_half_up_even_for_large_amounts():
    data = (
        b"category,status,amount_rub\n"
        + b"Sports,Paid,999999999999998\n" * 199
        + b"Sports,Paid,999999999999999\n"
    )
    sales = load_sales(data, "sales.csv")
    result = execute_query(sales, {"operation": "average", "filters": PAID})
    assert result.value == "999999999999998.01"
