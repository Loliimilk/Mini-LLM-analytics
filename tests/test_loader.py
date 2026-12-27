"""Format handling and structural checks before sales validation."""

from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pytest
from openpyxl import Workbook

from mini_llm_analytics import loader
from mini_llm_analytics.loader import DataError, read_table
from mini_llm_analytics.sales import load_sales


@pytest.mark.parametrize(
    ("text", "comment"),
    [
        ('item,comment\nbed,blue\nchair,"oak; new"', "oak; new"),
        ('item;comment\nbed;blue\nchair;"oak, new"', "oak, new"),
        ('\ufeffitem,comment\r\nbed,blue\r\nchair,"oak, ""new""\nfinish"', 'oak, "new"\nfinish'),
    ],
)
def test_quoted_fields_preserve_punctuation_and_line_breaks(text, comment):
    table = read_table(text.encode(), "quoted.CSV")
    assert table.shape == (2, 2)
    assert table.iloc[1].tolist() == ["chair", comment]


def test_quoted_header_does_not_override_delimiter():
    table = read_table(b'"item;code",comment\n001,blue', "codes.csv")
    assert table["item;code"].tolist() == ["001"]


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"", "empty"),
        (b"\xef\xbb\xbf \n", "empty"),
        (b"a,b\n", "at least one data row"),
        (b"a,b\n1,2,3", "Row 2: expected 2 fields, found 3"),
        (b"a,b\n1,2\n3", "Row 3: expected 2 fields, found 1"),
        (b"a,b\n1,2\n\n3,4", "Row 3: expected 2 fields, found 0"),
        (b"a;B; b \n1;2;3", "Duplicate"),
        (b"a, ,b\n1,2,3", "non-empty"),
        (b"a,b;c\n1,2;3", "commas or semicolons"),
        (b"a\tb\n1\t2", "commas or semicolons"),
        (b'a,b\n1,"unfinished', "Invalid CSV near line 2"),
        (b"a,b\n1,\xff", "UTF-8"),
        (b"a,b\n1,\x00", "null bytes"),
    ],
)
def test_invalid_csv_is_rejected_before_type_inference(content, message):
    with pytest.raises(DataError, match=message):
        read_table(content, "bad.csv")


@pytest.mark.parametrize(
    ("filename", "message"),
    [
        ("bad.xls", "Expected an XLS"),
        ("bad.xlsx", "Cannot read"),
        ("bad.csv.exe", "Choose a CSV"),
    ],
)
def test_invalid_files_do_not_leak_content_or_paths(filename, message):
    with pytest.raises(DataError, match=message) as error:
        read_table(b"private-input", f"private-path/{filename}")
    assert "private" not in str(error.value)


def test_upload_limits(monkeypatch):
    with pytest.raises(DataError, match="no larger"):
        read_table(b"x" * (loader.MAX_FILE_MIB * 1024**2 + 1), "large.csv")
    monkeypatch.setattr(loader, "MAX_COLUMNS", 2)
    monkeypatch.setattr(loader, "MAX_ROWS", 1)
    assert read_table(b"a,b\n1,2", "ok.csv").shape == (1, 2)
    with pytest.raises(DataError, match="columns"):
        read_table(b"a,b,c\n1,2,3", "wide.csv")
    with pytest.raises(DataError, match="data rows"):
        read_table(b"a,b\n1,2\n3,4", "long.csv")


def test_xlsx_expansion_limit(monkeypatch):
    monkeypatch.setattr(loader, "MAX_XLSX_BYTES", 1000)
    data = BytesIO()
    with ZipFile(data, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("xl/workbook.xml", "X" * 1001)
    with pytest.raises(DataError, match="expanded"):
        read_table(data.getvalue(), "large.xlsx")


def _workbook(*rows, extra_sheet=False, format_cell=None):
    book = Workbook()
    for row in rows:
        book.active.append(row)
    if format_cell:
        book.active[format_cell].number_format = "0.00"
    if extra_sheet:
        book.create_sheet()
    data = BytesIO()
    book.save(data)
    book.close()
    return data.getvalue()


def test_both_excel_formats_give_the_same_result():
    legacy = Path(__file__).parent / "fixtures" / "sales.xls"
    xlsx = _workbook(
        ["category", "status", "amount_rub"],
        ["Sports", "Paid", 120],
        ["Furniture", "Pending", 25],
    )
    expected = load_sales(legacy.read_bytes(), legacy.name)
    assert expected.values.tolist() == [["Sports", "Paid", 120], ["Furniture", "Pending", 25]]
    assert expected.equals(load_sales(xlsx, "sales.XLSX"))


def test_excel_optional_trailing_cells_can_be_blank():
    data = _workbook(["item", "comment"], ["chair"])
    assert read_table(data, "table.xlsx").iloc[0].tolist() == ["chair", None]


def test_spreadsheet_formatting_does_not_add_records_or_hide_real_overflow(monkeypatch):
    rows = (["item", "amount"], ["A", 10], ["B", 20])
    expected = read_table(_workbook(*rows), "orders.xlsx")
    formatted = _workbook(*rows, format_cell="B10")
    assert read_table(formatted, "orders.xlsx").equals(expected)
    monkeypatch.setattr(loader, "MAX_ROWS", 2)
    assert read_table(formatted, "orders.xlsx").equals(expected)
    with pytest.raises(DataError, match="data rows"):
        read_table(_workbook(rows[0], rows[1], [], rows[2]), "overflow.xlsx")
    with pytest.raises(DataError, match="at least one data row"):
        read_table(_workbook(rows[0], format_cell="B10"), "empty.xlsx")
    monkeypatch.setattr(loader, "XLSX_MAX_ROW", 9)
    with pytest.raises(DataError, match="Excel row limit"):
        read_table(formatted, "overflow.xlsx")


def test_only_empty_excel_tails_are_ignored():
    rows = (["item", "amount"], ["A", 1], [], [None, 0], [False], ["  ", None])
    table = read_table(_workbook(*rows, format_cell="C10"), "orders.xlsx")
    assert table.values.tolist() == [["A", 1], [None, None], [None, 0], [False, None]]
    with pytest.raises(DataError, match="Row 4: expected 2 fields, found 3"):
        read_table(_workbook(*rows[:3], [None, None, 1]), "wide.xlsx")
    with pytest.raises(DataError, match="Row 4 contains a formula"):
        read_table(_workbook(*rows[:3], [None, "=1+2"]), "formula.xlsx")
    assert read_table(b"item,amount\nA,1\n,", "data.csv").shape == (2, 2)


def test_xlsx_with_stale_dimensions_does_not_lose_deals():
    data = _workbook(["category", "status", "amount_rub"], ["Sports", "Paid", 120])
    output = BytesIO()
    with ZipFile(BytesIO(data)) as original, ZipFile(output, "w") as modified:
        for name in original.namelist():
            contents = original.read(name)
            if name == "xl/worksheets/sheet1.xml":
                assert b'dimension ref="A1:C2"' in contents
                contents = contents.replace(b'dimension ref="A1:C2"', b'dimension ref="A1:A1"')
            modified.writestr(name, contents)
    assert load_sales(output.getvalue(), "sales.xlsx")["amount_rub"].tolist() == [120]


def test_reject_ambiguous_or_empty_sheet():
    with pytest.raises(DataError, match="one worksheet"):
        read_table(_workbook(["a", "b"], extra_sheet=True), "two.xlsx")
    with pytest.raises(DataError, match="header row"):
        read_table(_workbook(), "empty.xlsx")


@pytest.mark.parametrize(
    ("amount", "message"),
    [
        (True, "amount_rub"),
        (None, "amount_rub"),
        (1.1, "amount_rub"),
        ("=10+20", "formula"),
        ("#DIV/0!", "Excel error"),
    ],
)
def test_excel_amounts_are_not_silently_converted(amount, message):
    data = _workbook(["category", "status", "amount_rub"], ["Sports", "Paid", amount])
    with pytest.raises(DataError, match=message):
        load_sales(data, "sales.xlsx")
