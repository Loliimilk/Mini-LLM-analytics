"""Validate the sales contract and expose only fields used by the demo."""

import re

import pandas as pd

from mini_llm_analytics.loader import DataError, read_table

_COLUMNS = {
    "category": "категория",
    "status": "статус",
    "amount_rub": "сумма_сделки_руб",
}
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


def _amount(value: object, row: int) -> int:
    # XLS reports numeric cells as floats, including integer amounts.
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    text = str(value).strip()
    if not re.fullmatch(r"[0-9]{1,15}", text):
        raise DataError(
            f"Row {row}: amount_rub must be whole, non-negative rubles "
            "(up to 15 digits, no separators)."
        )
    return int(text)


def load_sales(data: bytes, filename: str) -> pd.DataFrame:
    """Reject the entire input on any invalid row. Never drop a filterable field."""
    table = read_table(data, filename)
    aliases = {alias: key for key, alias in _COLUMNS.items()}
    table.columns = [aliases.get(name.casefold(), name.casefold()) for name in table.columns]
    if not table.columns.is_unique:
        raise DataError("Duplicate sales columns. Use only one name for each field.")
    missing = [key for key in _COLUMNS if key not in table.columns]
    if missing:
        raise DataError(f"Missing required columns: {', '.join(missing)}.")

    records = []
    total = 0
    rows = table[list(_COLUMNS)].itertuples(index=False, name=None)
    for number, (category, status, amount) in enumerate(rows, start=2):
        category = _label(category, CATEGORIES, "category", number)
        status = _label(status, STATUSES, "status", number)
        amount = _amount(amount, number)
        total += amount
        if total > 2**63 - 1:
            raise DataError("The total exceeds the supported integer range. Split the file.")
        records.append((category, status, amount))
    return pd.DataFrame(records, columns=list(_COLUMNS))
