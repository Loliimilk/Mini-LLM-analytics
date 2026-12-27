"""Execute only validated operations on a snapshot of local, typed cells."""

import operator
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from decimal import ROUND_HALF_UP, Decimal, localcontext
from typing import Literal

from pydantic import ValidationError

from mini_llm_analytics.profiler import Column, TableProfile
from mini_llm_analytics.schemas import Condition, TableOperation, TablePlan

_COMPARISONS = {
    "eq": operator.eq,
    "lt": operator.lt,
    "lte": operator.le,
    "gt": operator.gt,
    "gte": operator.ge,
}
_CURRENCY_HEADERS = {"currency", "currency_code", "валюта"}
_AMOUNT_HEADERS = {"amount", "price", "unit_price", "cost"}
DISPLAY_GROUPS = 20
_MAX_INTEGER = 10**512


@dataclass(frozen=True)
class GroupResult:
    key: str | int | bool | date | Decimal | None
    value: int | Decimal | None
    matched_rows: int
    contributing_rows: int


@dataclass(frozen=True)
class TableResult:
    status: Literal[
        "success",
        "no_matching_rows",
        "no_values",
        "invalid_plan",
        "stale_plan",
        "incompatible_units",
    ]
    total_rows: int
    plan: TablePlan | None = None
    # Positions are local to the source file, starting at 1 after the header.
    row_numbers: tuple[int, ...] = field(default=(), repr=False)
    excluded_rows: tuple[int, ...] = field(default=(), repr=False)
    value: int | Decimal | None = None
    unit: str | None = None
    groups: tuple[GroupResult, ...] = ()

    @property
    def matched_rows(self) -> int | None:
        return len(self.row_numbers) if self.plan else None

    @property
    def contributing_rows(self) -> int | None:
        return len(self.row_numbers) - len(self.excluded_rows) if self.plan else None

    @property
    def visible_groups(self) -> tuple[GroupResult, ...]:
        return self.groups[:DISPLAY_GROUPS]

    @property
    def hidden_groups(self) -> int:
        return max(0, len(self.groups) - DISPLAY_GROUPS)


def _operand(condition: Condition, column: Column):
    value = condition.value
    if value is None:
        return None
    kind = column.reading.kind
    if condition.operator != "eq" and kind not in {"number", "year", "date"}:
        raise ValueError
    if kind == "boolean":
        if type(value) is bool:
            return value
    elif kind == "year":
        if type(value) is int and 1000 <= value <= 9999:
            return value
    elif kind == "date":
        if isinstance(value, str) and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
            return date.fromisoformat(value)
    elif kind == "number":
        if type(value) is int and abs(value) < _MAX_INTEGER:
            return Decimal(value)
        if isinstance(value, str) and re.fullmatch(r"-?[0-9]+(?:\.[0-9]+)?", value):
            return Decimal(value)
    elif isinstance(value, str) and value.strip():
        return value
    raise ValueError


def validate_columns(plan: TablePlan, columns: dict[str, Column]) -> list[tuple]:
    """Bind all references to permitted columns before accessing any cells."""
    target = columns[plan.column] if plan.column else None
    if plan.operation not in ("count_rows", "count_distinct") and (
        target is None or target.reading.kind != "number"
    ):
        raise ValueError
    if plan.group_by:
        dimension = columns[plan.group_by.column]
        if plan.group_by.interval == "year" and dimension.reading.kind != "date":
            raise ValueError
    return [(f.operator, columns[f.column], _operand(f, columns[f.column])) for f in plan.filters]


def _select(total: int, predicates: list[tuple]) -> list[int]:
    rows = list(range(total))
    for op, column, value in predicates:
        cells = column.values
        if op == "is_missing":
            rows = [i for i in rows if cells[i] is None]
        elif op == "is_present":
            rows = [i for i in rows if cells[i] is not None]
        else:
            compare = _COMPARISONS[op]
            rows = [i for i in rows if cells[i] is not None and compare(cells[i], value)]
    return rows


def _aggregate(op: TableOperation, target: Column | None, rows: list[int], key=None) -> GroupResult:
    if target is None:
        return GroupResult(key, len(rows), len(rows), len(rows))
    values = [target.values[i] for i in rows if target.values[i] is not None]
    result = None
    if values:
        if op == "count_distinct":
            result = len(set(values))
        elif op == "min":
            result = min(values)
        elif op == "max":
            result = max(values)
        else:
            # Align all decimal places and reserve enough digits to carry the row count.
            places = max(v.adjusted() for v in values) - min(v.as_tuple().exponent for v in values)
            with localcontext() as ctx:
                ctx.prec = max(28, places + 1 + len(str(len(values))))
                ctx.rounding = ROUND_HALF_UP
                total = sum(values, Decimal(0))
                result = total / len(values) if op == "average" else total
    return GroupResult(key, result, len(rows), len(values))


def _header(column: Column) -> str:
    return "_".join(column.name.casefold().split())


def _unit(table: TableProfile, target: Column, rows: list[int]) -> str | None:
    # Checking for mixed units and assigning a label are separate decisions.
    unit = target.unit
    auto_label = sum(c.reading.kind == "number" for c in table.columns) == 1
    for column in table.columns:
        if target.unit_source:
            if column.id != target.unit_source:
                continue
        else:
            if column.id == target.id:
                continue
            header = _header(column)
            if header in _CURRENCY_HEADERS:
                # A currency column alone does not turn a quantity into money.
                if _header(target) not in _AMOUNT_HEADERS:
                    auto_label = False
            elif header not in {"unit", "units"} or column.reading.kind == "number":
                # Numeric "units" often counts items. Currency codes still need validation.
                continue
        for i in rows:
            if target.values[i] is None:
                continue
            label = column.values[i]
            if not isinstance(label, str) or not label.strip() or len(label) > 64:
                raise ValueError
            if unit is not None and unit != label.strip():
                raise ValueError
            unit = label.strip()
    return unit if target.unit_source or auto_label else target.unit


def execute_table(table: TableProfile, proposal: object) -> TableResult:
    """Return a whole-selection aggregate and optional groups, with no row data."""
    total = len(table.columns[0].values)
    columns = {c.id: c for c in table.columns}
    try:
        plan = TablePlan.model_validate(proposal)
        if plan.revision != table.revision:
            return TableResult("stale_plan", total)
        rows = _select(total, validate_columns(plan, columns))
        target = columns[plan.column] if plan.column else None
    except (ValidationError, KeyError, ValueError):
        return TableResult("invalid_plan", total)

    if not rows:
        return TableResult("no_matching_rows", total, plan)
    positions = tuple(i + 1 for i in rows)
    excluded = tuple(i + 1 for i in rows if target and target.values[i] is None)
    if len(excluded) == len(rows):
        return TableResult("no_values", total, plan, positions, excluded)

    if plan.operation == "count_rows":
        unit = "rows"
    elif plan.operation == "count_distinct":
        unit = "distinct values"
    else:
        try:
            unit = _unit(table, target, rows)
        except ValueError:
            return TableResult("incompatible_units", total, plan, positions, excluded)

    overall = _aggregate(plan.operation, target, rows)
    groups = []
    if plan.group_by:
        dimension = columns[plan.group_by.column]
        buckets = defaultdict(list)
        for i in rows:
            key = dimension.values[i]
            if key is not None and plan.group_by.interval == "year":
                key = key.year
            buckets[key].append(i)
        for key, indices in buckets.items():
            groups.append(_aggregate(plan.operation, target, indices, key))
    return TableResult(
        "success", total, plan, positions, excluded, overall.value, unit, tuple(groups)
    )
