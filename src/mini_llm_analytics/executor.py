"""Translate the original sales API to and from the shared table executor."""

from decimal import ROUND_HALF_UP, Decimal

import pandas as pd
from pydantic import ValidationError

from mini_llm_analytics.profiler import profile_table
from mini_llm_analytics.sales import AMOUNT_UNITS, amount_column
from mini_llm_analytics.schemas import Amount, Filters, Operation, QueryPlan, QueryResult
from mini_llm_analytics.table_executor import execute_table


def _sales_value(value: Decimal | int, operation: Operation) -> Amount:
    if operation == "average":
        return str(Decimal(value).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    return int(value)


def select_deals(sales: pd.DataFrame, filters: Filters) -> pd.DataFrame:
    """Recreate a saved answer's preview with the same selection logic."""
    _, selected = execute_with_rows(sales, QueryPlan(operation="count", filters=filters))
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

    column = amount_column(sales)
    table = profile_table(sales)
    ids = {c.name: c.id for c in table.columns}
    table = table.with_unit(ids[column], AMOUNT_UNITS[column])
    count = plan.operation == "count"
    answer = execute_table(
        table,
        {
            "revision": table.revision,
            "operation": "count_rows" if count else plan.operation,
            "column": None if count else ids[column],
            "filters": [
                {"column": ids[key], "operator": "eq", "value": label}
                for key, label in plan.filters.model_dump(exclude_none=True).items()
            ],
            "group_by": {"column": ids[plan.group_by]} if plan.group_by else None,
        },
    )
    if answer.status not in ("success", "no_matching_rows"):
        return QueryResult(status="invalid_response", total_rows=total), None
    selected = sales.iloc[[i - 1 for i in answer.row_numbers]]
    if answer.status == "no_matching_rows":
        result = QueryResult(status="no_matching_rows", plan=plan, total_rows=total, matched_rows=0)
        return result, selected

    value = groups = None
    if plan.group_by is None:
        value = _sales_value(answer.value, plan.operation)
    else:
        groups = {g.key: _sales_value(g.value, plan.operation) for g in answer.groups}
    result = QueryResult(
        status="success",
        plan=plan,
        total_rows=total,
        matched_rows=len(selected),
        value=value,
        groups=groups,
        unit="deals" if count else answer.unit,
    )
    return result, selected
