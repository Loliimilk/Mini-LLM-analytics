"""Strict, serializable contracts for local sales queries."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, StringConstraints

DealStatus = Literal["Paid", "Pending", "Cancelled"]
Category = Literal["Clothing", "Electronics", "Furniture", "Home appliances", "Sports"]
Operation = Literal["sum", "count", "average", "min", "max"]
Dimension = Literal["category", "status"]
# Preserve two decimal places in JSON without a binary floating-point conversion.
Amount = int | Annotated[str, StringConstraints(pattern=r"^[0-9]+\.[0-9]{2}$")]


class _StrictModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        hide_input_in_errors=True,
        revalidate_instances="always",
    )


class Filters(_StrictModel):
    """Both keys are required. Only an explicit null removes a filter."""

    status: DealStatus | None
    category: Category | None


class QueryPlan(_StrictModel):
    """Local plans from earlier reports omit group_by and return a scalar."""

    operation: Operation
    filters: Filters
    group_by: Dimension | None = None


class PlannerDecision(_StrictModel):
    """The model must explicitly specify a dimension or null."""

    operation: Literal[Operation, "clarify", "unsupported", "unknown_category"]
    filters: Filters
    group_by: Dimension | None


class QueryResult(_StrictModel):
    """A summary for display or scoring, without any individual records."""

    status: Literal[
        "success",
        "no_matching_rows",
        "unknown_category",
        "invalid_response",
        "clarification_required",
        "unsupported",
        "timeout",
        "provider_error",
        "invalid_question",
    ]
    total_rows: int
    plan: QueryPlan | None = None
    matched_rows: int | None = None
    value: Amount | None = None
    groups: dict[Category | DealStatus, Amount] | None = None
    unit: Literal["USD", "RUB", "deals"] | None = None
