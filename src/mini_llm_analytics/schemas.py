"""Strict query contracts for local tables and the existing sales planner."""

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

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


ColumnId = Annotated[str, StringConstraints(pattern=r"^c[1-9][0-9]?$")]
TableOperation = Literal["count_rows", "count_distinct", "sum", "average", "min", "max"]
MAX_FILTERS = 8
FilterText = Annotated[str, StringConstraints(min_length=1, max_length=512)]


class Condition(_StrictModel):
    """Decimal fractions use strings to avoid binary rounding at the JSON boundary."""

    column: ColumnId
    operator: Literal["eq", "lt", "lte", "gt", "gte", "is_missing", "is_present"]
    value: FilterText | int | bool | None = None

    @model_validator(mode="after")
    def check_operand(self):
        unary = self.operator in ("is_missing", "is_present")
        if unary != (self.value is None):
            raise ValueError("Only missing-value checks omit the operand.")
        return self


class GroupBy(_StrictModel):
    column: ColumnId
    interval: Literal["value", "year"] = "value"


class TablePlan(_StrictModel):
    """Column IDs are local to one specific version of an uploaded table."""

    revision: Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{32}$")]
    operation: TableOperation
    column: ColumnId | None = None
    filters: tuple[Condition, ...] = Field(max_length=MAX_FILTERS)
    group_by: GroupBy | None = None

    @field_validator("filters", mode="before")
    @classmethod
    def freeze_filters(cls, value):
        if isinstance(value, (tuple, list)):
            if len(value) > MAX_FILTERS:
                raise ValueError("Too many conditions.")
            return tuple(value)
        return value

    @model_validator(mode="after")
    def check_target(self):
        if (self.operation == "count_rows") != (self.column is None):
            raise ValueError("Only a row count has no target column.")
        return self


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
