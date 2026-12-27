"""Local spelling checks for validated equality filters awaiting user review."""

from typing import Literal

from pydantic import BaseModel, Field

from mini_llm_analytics.profiler import Column, Reading, TableProfile
from mini_llm_analytics.schemas import MAX_FILTERS, FilterText, TablePlan
from mini_llm_analytics.sessions import StaleRevision


class CategoryCheck(BaseModel):
    index: int = Field(ge=0, lt=MAX_FILTERS)
    status: Literal["suggestion", "ambiguous", "unmatched"]
    candidate: FilterText | None = Field(default=None, repr=False)


class TextCheck(BaseModel):
    """Free text can include names. Reveal no cell values with the model proposal."""

    index: int = Field(ge=0, lt=MAX_FILTERS)
    status: Literal["available", "ambiguous", "unmatched"]


def _spelling(
    column: Column, value: str
) -> tuple[Literal["suggestion", "ambiguous", "unmatched"], str | None] | None:
    if value in column.values:
        return None
    # Count distinct spellings across the column, regardless of other filters.
    folded = value.casefold()
    matches = {v for v in column.values if v is not None and v.casefold() == folded}
    if len(matches) > 1:
        return "ambiguous", None
    if matches and (candidate := matches.pop()).isprintable() and len(candidate) <= 512:
        return "suggestion", candidate
    return "unmatched", None


def _checks(table: TableProfile, plan: TablePlan, reading: Reading) -> list[CategoryCheck]:
    if plan.revision != table.revision:
        raise StaleRevision
    columns = {c.id: c for c in table.columns if c.reading == reading}
    checks = []
    for index, condition in enumerate(plan.filters):
        column = columns.get(condition.column)
        value = condition.value
        if column is None or condition.operator != "eq" or not isinstance(value, str):
            continue
        if match := _spelling(column, value):
            status, candidate = match
            checks.append(CategoryCheck(index=index, status=status, candidate=candidate))
    return checks


def category_checks(table: TableProfile, plan: TablePlan) -> list[CategoryCheck]:
    """Suggest exact category spellings without changing the plan or relaxing equality."""
    return _checks(table, plan, Reading.CATEGORY)


def text_checks(table: TableProfile, plan: TablePlan) -> list[TextCheck]:
    return [
        TextCheck(index=c.index, status="available" if c.status == "suggestion" else c.status)
        for c in _checks(table, plan, Reading.TEXT)
    ]


def text_spelling(table: TableProfile, column: str, value: str) -> str | None:
    """Look up one spelling only after an explicit local request."""
    field = next((c for c in table.columns if c.id == column), None)
    if field is None or field.reading != Reading.TEXT or not value.strip():
        raise ValueError("Select a text field and a nonblank value.")
    match = _spelling(field, value)
    return match[1] if match else None
