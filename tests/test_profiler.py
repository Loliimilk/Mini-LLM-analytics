"""Profile the entire column and make type corrections without losing source cells."""

from datetime import date, datetime
from decimal import Decimal
from io import BytesIO
from pathlib import Path

import pytest
from openpyxl import Workbook

from mini_llm_analytics.loader import DataError, read_table
from mini_llm_analytics.profiler import Reading, profile_table
from mini_llm_analytics.sales import validate_sales

FIXTURES = Path("evals/general")


def profile(csv):
    return profile_table(read_table(csv.encode(), "table.csv"))


def workbook(*rows):
    book = Workbook()
    for row in rows:
        book.active.append(row)
    data = BytesIO()
    book.save(data)
    book.close()
    return profile_table(read_table(data.getvalue(), "table.xlsx"))


def test_accident_log_has_no_implicit_business_key_or_currency():
    table = profile((FIXTURES / "vehicles.csv").read_text())
    key, year, accident, cost = table.columns
    assert [c.id for c in table.columns] == ["c1", "c2", "c3", "c4"]
    assert key.reading == Reading.IDENTIFIER and not key.confirmed
    assert key.values == ("001", "001", "002", "003")
    assert year.reading == Reading.YEAR and year.values == (2022, 2022, 2024, 2024)
    assert accident.reading.kind == "date" and accident.values[0] == date(2024, 1, 15)
    assert cost.reading.kind == "number"
    assert (cost.missing, cost.distinct, cost.values[-1]) == (1, 3, None)
    confirmed = table.with_reading(key.id, Reading.IDENTIFIER)
    assert confirmed.columns[0].confirmed and not key.confirmed
    assert confirmed.columns[1] is year
    with pytest.raises(DataError, match="current table"):
        table.with_reading("missing", Reading.TEXT)


def test_native_excel_values_match_csv():
    book = workbook(
        ["car_id", "year", "date", "amount", "flag"],
        ["001", 2024, datetime(2024, 2, 29), 1.5, True],
        ["002", 2023, None, 0, False],
    )
    csv = profile("car_id,year,date,amount,flag\n001,2024,2024-02-29,1.5,true\n002,2023,,0,false")
    assert book.columns == csv.columns
    assert book.columns[4].values == (True, False)
    assert book.with_reading("c4", Reading.COMMA).columns[3].values == (Decimal("1.5"), 0)
    assert book.with_reading("c3", Reading.DMY).columns[2].values[0] == date(2024, 2, 29)
    with pytest.raises(DataError):
        book.with_reading("c5", Reading.DOT)


def test_excel_time_is_not_silently_truncated():
    book = workbook(["event"], [datetime(2024, 2, 29, 15, 20)])
    assert book.columns[0].reading == Reading.TEXT
    with pytest.raises(DataError):
        book.with_reading("c1", Reading.ISO)


def test_legacy_excel_preserves_columns_after_sales_projection():
    path = Path("tests/fixtures/sales.xls")
    table = profile_table(read_table(path.read_bytes(), path.name))
    assert table.columns[-1].values == (120, 25)
    assert validate_sales(table.raw)["amount_rub"].tolist() == [120, 25]


def test_sales_alias_projection_cannot_change_generic_source():
    table = profile("Категория,статус,сумма_сделки_руб,extra\nСпорт,Оплачено,50,001")
    assert validate_sales(table.raw).values.tolist() == [["Sports", "Paid", 50]]
    assert list(table.raw.columns) == ["Категория", "статус", "сумма_сделки_руб", "extra"]
    assert table.columns[-1].values == ("001",)


def test_text_dates_and_codes_are_reversible():
    table = profile((FIXTURES / "mixed.csv").read_text())
    code, when, reading, delta, header = table.columns
    assert code.distinct == 2 and code.values[0] == "0007"
    assert when.reading == reading.reading == Reading.TEXT
    assert header.values == ("alpha", "beta", "gamma")
    assert delta.values == (Decimal("-1.25"), 0, Decimal("1.25"))
    numeric = table.with_reading(code.id, Reading.DOT)
    assert numeric.columns[0].distinct == 1
    assert numeric.with_reading(code.id, Reading.TEXT).columns[0].values == code.values
    day_first = table.with_reading(when.id, Reading.DMY)
    assert day_first.columns[1].values == (date(2024, 4, 3), date(2024, 3, 4), None)
    month_first = day_first.with_reading(when.id, Reading.MDY)
    assert month_first.columns[1].values[0] == date(2024, 3, 4)
    assert when.values[0] == "03/04/2024"


def test_single_column_and_exact_decimal_precision():
    col = profile("price\n123456789012345678901234567890.123456789\n0").columns[0]
    assert col.values == (Decimal("123456789012345678901234567890.123456789"), 0)
    assert col.reading.kind == "number"
    with pytest.raises(DataError, match="expected 1"):
        profile("price\n1,5")


@pytest.mark.parametrize(
    ("literal", "mode", "expected"),
    [
        ("1.234", Reading.DOT, "1.234"),
        ("1.234", Reading.COMMA, "1234"),
        ("1.234,56", Reading.COMMA, "1234.56"),
        ("1,234.56", Reading.DOT, "1234.56"),
        ("-1,25", Reading.COMMA, "-1.25"),
    ],
)
def test_ambiguous_numbers_require_an_explicit_choice(literal, mode, expected):
    table = profile(f"amount;note\n{literal};x")
    assert table.columns[0].reading == Reading.TEXT
    assert table.with_reading("c1", mode).columns[0].values == (Decimal(expected),)


@pytest.mark.parametrize(
    ("literal", "mode"),
    [
        ("2023-02-29", Reading.ISO),
        ("31/04/2024", Reading.DMY),
        ("13/01/2024", Reading.MDY),
        ("1,23,456", Reading.DOT),
        ("2,024", Reading.YEAR),
        ("2000.5", Reading.YEAR),
        ("1e300", Reading.DOT),
        ("Infinity", Reading.DOT),
        ("NaN", Reading.DOT),
        ("1", Reading.BOOLEAN),
    ],
)
def test_invalid_conversions_are_atomic_and_do_not_echo_data(literal, mode):
    table = profile(f"field;extra\n{literal};x")
    with pytest.raises(DataError) as error:
        table.with_reading("c1", mode)
    assert str(error.value) == "Cannot convert the cell in file row 2."
    assert table.raw.iat[0, 0] == literal


def test_empty_column_whitespace_and_late_outlier():
    table = profile("amount,other\n" + "0, \n" * 999 + "private-value,")
    amount, other = table.columns
    assert amount.reading == Reading.TEXT and amount.distinct == 2
    assert other.missing == 1000 and other.distinct == 0
    with pytest.raises(DataError, match="file row 1001") as error:
        table.with_reading("c1", Reading.DOT)
    assert "private" not in str(error.value)
    assert amount.values[-1] == "private-value"


def test_conversion_reports_failure_count_and_bounded_row_list():
    table = profile("x\n" + "private\n" * 7)
    with pytest.raises(DataError) as error:
        table.with_reading("c1", Reading.DOT)
    assert str(error.value) == "Cannot convert 7 cells. Check file rows 2, 3, 4, 5, 6."
