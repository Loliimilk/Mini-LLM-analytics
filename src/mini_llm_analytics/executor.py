"""Deterministic operations on a validated sales table."""

from decimal import ROUND_HALF_UP, Decimal

import pandas as pd
from pydantic import ValidationError

from mini_llm_analytics.sales import AMOUNT_UNITS, amount_column
from mini_llm_analytics.schemas import Amount, Filters, Operation, QueryPlan, QueryResult


def _aggregate(amounts: pd.Series, operation: Operation) -> Amount:
    if operation == "count":
        return len(amounts)
    if operation == "min":
        return int(amounts.min())
    if operation == "max":
        return int(amounts.max())
    total = int(amounts.sum())
    if operation == "average":
        mean = Decimal(total) / len(amounts)
        return str(mean.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    return total


def select_deals(sales: pd.DataFrame, filters: Filters) -> pd.DataFrame:
    """Apply both filters by equality, with no expression evaluation."""
    selected = sales
    if filters.status is not None:
        selected = selected.loc[selected["status"] == filters.status]
    if filters.category is not None:
        selected = selected.loc[selected["category"] == filters.category]
    return selected


def execute_query(sales: pd.DataFrame, proposal: object) -> QueryResult:
    """Run a query against load_sales output and return only the summary."""
    result, _ = execute_with_rows(sales, proposal)
    return result


def execute_with_rows(
    sales: pd.DataFrame, proposal: object
) -> tuple[QueryResult, pd.DataFrame | None]:
    """Give the local preview the exact rows used for the calculation."""
    total = len(sales)
    try:
        plan = QueryPlan.model_validate(proposal)
    except ValidationError as error:
        # A category outside the catalog is different from a malformed plan.
        issues = error.errors(include_url=False)
        if (
            len(issues) == 1
            and issues[0]["loc"] == ("filters", "category")
            and isinstance(issues[0].get("input"), str)
            and issues[0]["input"].strip()
        ):
            return QueryResult(status="unknown_category", total_rows=total), None
        return QueryResult(status="invalid_response", total_rows=total), None

    selected = select_deals(sales, plan.filters)
    if selected.empty:
        result = QueryResult(status="no_matching_rows", plan=plan, total_rows=total, matched_rows=0)
        return result, selected

    column = amount_column(selected)
    value = groups = None
    if plan.group_by is None:
        value = _aggregate(selected[column], plan.operation)
    else:
        groups = {
            label: _aggregate(rows[column], plan.operation)
            for label, rows in selected.groupby(plan.group_by, observed=True)
        }
    result = QueryResult(
        status="success",
        plan=plan,
        total_rows=total,
        matched_rows=len(selected),
        value=value,
        groups=groups,
        unit="deals" if plan.operation == "count" else AMOUNT_UNITS[column],
    )
    return result, selected
