"""Local spelling checks for validated category filters awaiting user review."""

from typing import Literal

from pydantic import BaseModel, Field

from mini_llm_analytics.profiler import Reading, TableProfile
from mini_llm_analytics.schemas import MAX_FILTERS, FilterText, TablePlan
from mini_llm_analytics.sessions import StaleRevision


class CategoryCheck(BaseModel):
    index: int = Field(ge=0, lt=MAX_FILTERS)
    status: Literal["suggestion", "ambiguous", "unmatched"]
    candidate: FilterText | None = Field(default=None, repr=False)


def category_checks(table: TableProfile, plan: TablePlan) -> list[CategoryCheck]:
    """Suggest exact spellings without modifying the proposal or relaxing equality."""
    if plan.revision != table.revision:
        raise StaleRevision
    columns = {c.id: c for c in table.columns if c.reading == Reading.CATEGORY}
    checks = []
    for index, condition in enumerate(plan.filters):
        column = columns.get(condition.column)
        value = condition.value
        if column is None or condition.operator != "eq" or not isinstance(value, str):
            continue
        if value in column.values:
            continue

        # Count distinct spellings across the column, regardless of other filters.
        folded = value.casefold()
        matches = {v for v in column.values if v is not None and v.casefold() == folded}
        if len(matches) > 1:
            checks.append(CategoryCheck(index=index, status="ambiguous"))
        elif matches and (candidate := matches.pop()).isprintable() and len(candidate) <= 512:
            checks.append(CategoryCheck(index=index, status="suggestion", candidate=candidate))
        else:
            checks.append(CategoryCheck(index=index, status="unmatched"))
    return checks
