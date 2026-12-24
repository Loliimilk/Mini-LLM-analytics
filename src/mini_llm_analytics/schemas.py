"""Strict, serializable contracts for local sales queries."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

DealStatus = Literal["Paid", "Pending", "Cancelled"]
Category = Literal["Clothing", "Electronics", "Furniture", "Home appliances", "Sports"]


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
    """Sum whole rubles or count deals. The caller cannot choose a column or expression."""

    operation: Literal["sum", "count"]
    filters: Filters


class PlannerDecision(_StrictModel):
    """Model output. Only sum and count can become executable plans."""

    operation: Literal["sum", "count", "clarify", "unsupported", "unknown_category"]
    filters: Filters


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
    value: int | None = None
    unit: Literal["RUB", "deals"] | None = None
