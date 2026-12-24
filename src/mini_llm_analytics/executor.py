"""Deterministic operations on a validated sales table."""

import pandas as pd
from pydantic import ValidationError

from mini_llm_analytics.schemas import Filters, QueryPlan, QueryResult


def _select_deals(sales: pd.DataFrame, filters: Filters) -> pd.DataFrame:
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

    selected = _select_deals(sales, plan.filters)
    if selected.empty:
        result = QueryResult(status="no_matching_rows", plan=plan, total_rows=total, matched_rows=0)
        return result, selected

    if plan.operation == "sum":
        value = int(selected["amount_rub"].sum())
        unit = "RUB"
    else:
        value = len(selected)
        unit = "deals"
    result = QueryResult(
        status="success",
        plan=plan,
        total_rows=total,
        matched_rows=len(selected),
        value=value,
        unit=unit,
    )
    return result, selected
