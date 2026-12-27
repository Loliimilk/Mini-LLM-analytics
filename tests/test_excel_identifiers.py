"""Whole Excel numbers identify the same record regardless of numeric storage."""

from io import BytesIO
from pathlib import Path

from openpyxl import Workbook

from mini_llm_analytics.loader import read_table
from mini_llm_analytics.profiler import Reading, profile_table
from mini_llm_analytics.table_executor import execute_table


def test_xlsx_numeric_ids_match_without_merging_text_codes():
    book = Workbook()
    sheet = book.active
    sheet.append(["order_id", "amount"])
    sheet.append(["120.0", 10])
    sheet["A2"].data_type = "n"  # Preserve the numeric spelling 120.0 in the worksheet XML.
    sheet.append([120, 20])
    sheet.append(["00120", 30])
    sheet.append(["120.0", 40])
    sheet.append(["120", 50])
    sheet.append([True, 60])
    sheet.append([120.5, 70])
    sheet.append([None, 80])
    data = BytesIO()
    book.save(data)
    book.close()

    table = profile_table(read_table(data.getvalue(), "orders.xlsx"))
    key = table.columns[0]
    assert key.reading == Reading.IDENTIFIER
    assert key.values == ("120", "120", "00120", "120.0", "120", "True", "120.5", None)
    assert key.distinct == 5
    distinct = execute_table(
        table,
        {
            "revision": table.revision,
            "operation": "count_distinct",
            "column": "c1",
            "filters": [{"column": "c2", "operator": "lte", "value": 20}],
        },
    )
    assert distinct.value == 1
    total = execute_table(
        table,
        {
            "revision": table.revision,
            "operation": "sum",
            "column": "c2",
            "filters": [{"column": "c1", "operator": "eq", "value": "120"}],
        },
    )
    assert total.row_numbers == (1, 2, 5)
    assert total.value == 80


def test_xls_whole_numbers_are_normalized_only_when_read_as_ids():
    path = Path(__file__).parent / "fixtures" / "sales.xls"
    table = profile_table(read_table(path.read_bytes(), path.name))
    ids = table.with_reading("c3", Reading.IDENTIFIER)
    assert ids.columns[2].values == ("120", "25")
    for reading in (Reading.TEXT, Reading.CATEGORY):
        assert ids.with_reading("c3", reading).columns[2].values == ("120.0", "25.0")
    assert ids.with_reading("c3", Reading.DOT).columns[2].values == table.columns[2].values
