"""Local column suggestions and reversible conversions for a single table."""

import re
from dataclasses import dataclass, field, replace
from datetime import date, datetime, time
from decimal import Decimal
from enum import StrEnum
from uuid import uuid4

import pandas as pd

from mini_llm_analytics.loader import DataError, is_blank


class Reading(StrEnum):
    TEXT = "Text"
    IDENTIFIER = "Identifier"
    CATEGORY = "Category"
    YEAR = "Year"
    BOOLEAN = "Boolean"
    ISO = "Date (YYYY-MM-DD)"
    DMY = "Date (DD/MM/YYYY)"
    MDY = "Date (MM/DD/YYYY)"
    DOT = "Number (1,234.56)"
    COMMA = "Number (1.234,56)"

    @property
    def kind(self) -> str:
        if self in (Reading.DOT, Reading.COMMA):
            return "number"
        if self in (Reading.ISO, Reading.DMY, Reading.MDY):
            return "date"
        return self.value.lower()


@dataclass(frozen=True)
class Column:
    id: str
    name: str
    inferred: Reading
    reading: Reading
    values: tuple
    missing: int
    distinct: int
    confirmed: bool = False
    unit: str | None = None
    unit_source: str | None = None


@dataclass(frozen=True)
class TableProfile:
    raw: pd.DataFrame
    columns: tuple[Column, ...]
    # dataclasses.replace creates a fresh revision on every accepted edit.
    revision: str = field(default_factory=lambda: uuid4().hex, init=False, compare=False)

    def with_unit(
        self, column_id: str, unit: str | None = None, *, source: str | None = None
    ) -> "TableProfile":
        """Bind local unit metadata or a per-row unit column, never supplied by a plan."""
        if unit is None and source is None:
            raise DataError("Specify a unit or its source column.")
        if unit is not None and (not isinstance(unit, str) or not 1 <= len(unit.strip()) <= 64):
            raise DataError("Use a short, non-empty unit.")
        if source is not None and not any(
            c.id == source and c.reading.kind in {"text", "category", "identifier"}
            for c in self.columns
        ):
            raise DataError("Choose a column containing unit labels.")
        if not any(c.id == column_id and c.reading.kind == "number" for c in self.columns):
            raise DataError("Choose a numeric column for the unit.")
        return replace(
            self,
            columns=tuple(
                replace(c, unit=unit.strip() if unit else None, unit_source=source)
                if c.id == column_id
                else c
                for c in self.columns
            ),
        )

    def with_reading(self, column_id: str, reading: Reading) -> "TableProfile":
        """Reparse original cells. A failed conversion cannot change the active profile."""
        for index, col in enumerate(self.columns):
            if col.id == column_id:
                updated = col
                if reading != col.reading:
                    updated = _column(
                        index, col.name, self.raw[col.name].tolist(), col.inferred, reading
                    )
                    if reading.kind == "number":
                        updated = replace(updated, unit=col.unit, unit_source=col.unit_source)
                return replace(
                    self,
                    columns=self.columns[:index]
                    + (replace(updated, confirmed=True),)
                    + self.columns[index + 1 :],
                )
        raise DataError("Select a column in the current table.")


_NUMBER = re.compile(r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?")
_DATE_FORMATS = {Reading.DMY: "%d/%m/%Y", Reading.MDY: "%m/%d/%Y"}


def _convert(value: object, reading: Reading):
    if is_blank(value):
        return None
    # Excel may store the same numeric ID as 120 or 120.0. Preserve literal text codes.
    if reading == Reading.IDENTIFIER and isinstance(value, float) and value.is_integer():
        return str(int(value))
    if reading in (Reading.TEXT, Reading.IDENTIFIER, Reading.CATEGORY):
        return str(value)
    text = str(value).strip()
    if reading == Reading.BOOLEAN:
        if text.casefold() in ("true", "false"):
            return text.casefold() == "true"
    elif reading in (Reading.DOT, Reading.COMMA, Reading.YEAR):
        # Excel already gives us numeric values independently of its display locale.
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            number = Decimal(text)
        else:
            if reading == Reading.YEAR and not re.fullmatch(r"[0-9]{4}", text):
                raise ValueError
            if reading == Reading.COMMA:
                text = text.translate(str.maketrans(".,", ",."))
            if not _NUMBER.fullmatch(text):
                raise ValueError
            number = Decimal(text.replace(",", ""))
        if number.is_finite():
            if reading != Reading.YEAR:
                return number
            if 1000 <= number <= 9999 and number == int(number):
                return int(number)
    elif isinstance(value, datetime):
        if value.time() == time.min:
            return value.date()
    elif isinstance(value, date):
        return value
    elif reading == Reading.ISO:
        if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", text):
            return date.fromisoformat(text)
    elif reading in _DATE_FORMATS:
        return datetime.strptime(text, _DATE_FORMATS[reading]).date()
    raise ValueError


def _suggest(name: str, cells: list) -> Reading:
    present = [v for v in cells if not is_blank(v)]
    if not present:
        return Reading.TEXT
    words = set(re.findall(r"[^\W_]+", name.casefold()))
    if words & {"id", "identifier", "code", "sku", "vin", "zip", "код", "ид"}:
        return Reading.IDENTIFIER
    if words & {"year", "год"}:
        return Reading.YEAR
    if words & {"category", "status", "категория", "статус"}:
        return Reading.CATEGORY
    first = present[0]
    if isinstance(first, date) or re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", str(first).strip()):
        return Reading.ISO
    if str(first).strip().casefold() in ("true", "false"):
        return Reading.BOOLEAN
    # Leave ambiguous grouping marks and leading zeros untouched until confirmed.
    for value in present:
        if isinstance(value, str):
            text = value.strip()
            if (
                not _NUMBER.fullmatch(text)
                or "," in text
                or re.match(r"[+-]?0[0-9]", text)
                or re.fullmatch(r"[+-]?[1-9][0-9]{0,2}\.[0-9]{3}", text)
            ):
                return Reading.TEXT
    return Reading.DOT


def _column(index: int, name: str, cells: list, inferred: Reading, reading: Reading) -> Column:
    values = []
    failures = []
    for row, value in enumerate(cells, start=2):
        try:
            values.append(_convert(value, reading))
        except ValueError:
            failures.append(row)
    if failures:
        examples = ", ".join(map(str, failures[:5]))
        if len(failures) == 1:
            raise DataError(f"Cannot convert the cell in file row {examples}.")
        raise DataError(f"Cannot convert {len(failures):,} cells. Check file rows {examples}.")
    return Column(
        id=f"c{index + 1}",
        name=name,
        inferred=inferred,
        reading=reading,
        values=tuple(values),
        missing=values.count(None),
        distinct=len(set(values) - {None}),
    )


def profile_table(raw: pd.DataFrame) -> TableProfile:
    """Check all nonblank values before suggesting a type. Never discard an outlier."""
    columns = []
    for index, (name, series) in enumerate(raw.items()):
        cells = series.tolist()
        proposed = _suggest(name, cells)
        try:
            column = _column(index, name, cells, proposed, proposed)
        except DataError:
            column = _column(index, name, cells, Reading.TEXT, Reading.TEXT)
        columns.append(column)
    return TableProfile(raw, tuple(columns))
