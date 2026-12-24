"""Validate the sales contract and expose only fields used by the demo."""

import re

import pandas as pd

from mini_llm_analytics.loader import DataError, read_table

_ALIASES = {
    "category": "категория",
    "status": "статус",
    "amount_rub": "сумма_сделки_руб",
}
AMOUNT_UNITS = {"amount_usd": "USD", "amount_rub": "RUB"}
STATUSES = {"Paid": "Оплачено", "Pending": "В обработке", "Cancelled": "Отменено"}
CATEGORIES = {
    "Clothing": "Одежда",
    "Electronics": "Электроника",
    "Furniture": "Мебель",
    "Home appliances": "Бытовая техника",
    "Sports": "Спорт",
}


def _label(value: object, labels: dict[str, str], field: str, row: int) -> str:
    text = value.strip().casefold() if isinstance(value, str) else ""
    for english, russian in labels.items():
        if text in (english.casefold(), russian.casefold()):
            return english
    raise DataError(f"Row {row}: invalid {field}. Choose from {', '.join(labels)}.")


def amount_column(sales: pd.DataFrame) -> str:
    """Derive the unit from exactly one recognized header, never from a model."""
    columns = [name for name in AMOUNT_UNITS if name in sales.columns]
    if len(columns) != 1:
        raise DataError("Use exactly one amount column: amount_usd or amount_rub.")
    return columns[0]


def _amount(value: object, row: int, column: str) -> int:
    # XLS reports numeric cells as floats, including integer amounts.
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    text = str(value).strip()
    if not re.fullmatch(r"[0-9]{1,15}", text):
        raise DataError(
            f"Row {row}: {column} must be a non-negative whole number "
            "(up to 15 digits, no separators)."
        )
    return int(text)


def load_sales(data: bytes, filename: str) -> pd.DataFrame:
    """Reject the entire input on any invalid row. Never drop a filterable field."""
    return validate_sales(read_table(data, filename))


def validate_sales(table: pd.DataFrame) -> pd.DataFrame:
    """Apply the sales profile without changing the source table."""
    aliases = {alias: key for key, alias in _ALIASES.items()}
    table = table.rename(columns=lambda name: aliases.get(name.casefold(), name.casefold()))
    if not table.columns.is_unique:
        raise DataError("Duplicate sales columns. Use only one name for each field.")
    column = amount_column(table)
    columns = ["category", "status", column]
    missing = [key for key in columns if key not in table.columns]
    if missing:
        raise DataError(f"Missing required columns: {', '.join(missing)}.")

    records = []
    total = 0
    rows = table[columns].itertuples(index=False, name=None)
    for number, (category, status, amount) in enumerate(rows, start=2):
        category = _label(category, CATEGORIES, "category", number)
        status = _label(status, STATUSES, "status", number)
        amount = _amount(amount, number, column)
        total += amount
        if total > 2**63 - 1:
            raise DataError("The total exceeds the supported integer range. Split the file.")
        records.append((category, status, amount))
    return pd.DataFrame(records, columns=columns)
