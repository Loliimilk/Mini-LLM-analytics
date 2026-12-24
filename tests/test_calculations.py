"""Compare every supported plan on both demo tables with plain Python."""

import csv
from decimal import ROUND_HALF_UP, Decimal
from itertools import product
from pathlib import Path
from typing import get_args

import pytest

from mini_llm_analytics.executor import execute_query
from mini_llm_analytics.sales import load_sales
from mini_llm_analytics.schemas import Category, DealStatus, Dimension, Operation


def _reference(rows, operation):
    amounts = [int(row["amount_usd"]) for row in rows]
    if operation == "average":
        mean = Decimal(sum(amounts)) / len(amounts)
        return str(mean.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    return {"sum": sum, "count": len, "min": min, "max": max}[operation](amounts)


@pytest.mark.parametrize(
    "source",
    [Path("src/mini_llm_analytics/sales.csv"), Path("evals/datasets/extension_sales.csv")],
)
def test_all_plans_against_csv_records(source):
    # Read the expected rows independently of the application's loader and pandas.
    with source.open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    sales = load_sales(source.read_bytes(), source.name)
    for category, status, operation, dimension in product(
        (None, *get_args(Category)),
        (None, *get_args(DealStatus)),
        get_args(Operation),
        (None, *get_args(Dimension)),
    ):
        filters = {"category": category, "status": status}
        plan = {"operation": operation, "filters": filters, "group_by": dimension}
        result = execute_query(sales, plan)
        rows = [
            row
            for row in records
            if all(value is None or row[key] == value for key, value in filters.items())
        ]
        assert result.total_rows == len(records), plan
        assert result.matched_rows == len(rows), plan
        if not rows:
            assert result.status == "no_matching_rows", plan
            assert (result.value, result.groups, result.unit) == (None, None, None), plan
            continue

        assert result.status == "success", plan
        assert result.unit == ("deals" if operation == "count" else "USD"), plan
        if dimension is None:
            assert result.groups is None, plan
            assert result.value == _reference(rows, operation), plan
        else:
            assert result.value is None, plan
            assert result.groups == {
                label: _reference([row for row in rows if row[dimension] == label], operation)
                for label in {row[dimension] for row in rows}
            }, plan
