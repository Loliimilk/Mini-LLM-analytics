"""Read a single table from in-memory bytes, without inferring CSV types."""

import csv
from collections.abc import Iterable, Iterator, Sequence
from contextlib import closing
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import xlrd
from openpyxl import load_workbook
from openpyxl.xml.constants import MAX_ROW as XLSX_MAX_ROW

MAX_FILE_MIB = 5
MAX_ROWS = 10_000
MAX_COLUMNS = 64
MAX_XLSX_BYTES = 25 * 1024**2


class DataError(ValueError):
    """A user-facing data issue. Never include file contents in the message."""


def is_blank(value: object) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _delimiter(header: str) -> str:
    candidates = []
    for delimiter in (",", ";"):
        try:
            fields = next(csv.reader([header], delimiter=delimiter, strict=True))
        except csv.Error:
            continue
        if len(fields) > 1:
            candidates.append(delimiter)
    if not candidates and "\t" not in header:
        # A single-column file needs no separator. Still check every record's width.
        return ","
    if len(candidates) != 1:
        raise DataError("Use either commas or semicolons to separate the CSV header fields.")
    return candidates[0]


def _read_csv(data: bytes) -> pd.DataFrame:
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise DataError("Save the CSV as UTF-8 and try again.") from None
    if not text.strip():
        raise DataError("The CSV is empty. Add a header and at least one row.")
    if "\x00" in text:
        raise DataError("The CSV contains null bytes. Export it as UTF-8 text.")

    source = StringIO(text, newline="")
    delimiter = _delimiter(source.readline())
    source.seek(0)
    reader = csv.reader(source, delimiter=delimiter, strict=True)
    try:
        return _table(reader)
    except csv.Error:
        raise DataError(
            f"Invalid CSV near line {reader.line_num}. Check quoting and field size."
        ) from None


def _table(rows: Iterable[Sequence[object]], *, excel: bool = False) -> pd.DataFrame:
    records = iter(rows)
    header = next(records, ())
    if not header:
        raise DataError("The table needs a header row.")
    if len(header) > MAX_COLUMNS:
        raise DataError(f"Use at most {MAX_COLUMNS} columns.")
    names = [name.strip() if isinstance(name, str) else "" for name in header]
    if not all(names):
        raise DataError("Every column needs a non-empty text header.")
    if len({name.casefold() for name in names}) != len(names):
        raise DataError("Duplicate column names. Give each column a unique name.")

    values = []
    for number, row in enumerate(records, start=2):
        # A formatted cell can extend a worksheet far past its last record.
        # Restore skipped rows only if a later value makes them interior gaps.
        if excel and all(is_blank(v) for v in row):
            continue
        if number > MAX_ROWS + 1:
            raise DataError(f"Use at most {MAX_ROWS:,} data rows.")
        if excel:
            while len(values) < number - 2:
                values.append([None] * len(names))
            if len(row) < len(names):
                row = list(row) + [None] * (len(names) - len(row))
        if len(row) != len(names):
            raise DataError(f"Row {number}: expected {len(names)} fields, found {len(row)}.")
        values.append(row)
    if not values:
        raise DataError("Add at least one data row below the header.")
    return pd.DataFrame(values, columns=names, dtype=object)


def _xlsx_rows(sheet) -> Iterator[list[object]]:
    # Ignore stale worksheet dimensions that can silently truncate the data.
    sheet.reset_dimensions()
    for number, row in enumerate(sheet.iter_rows(), start=1):
        if number > XLSX_MAX_ROW:
            raise DataError("The worksheet exceeds the Excel row limit.")
        if any(cell.data_type in ("f", "e") for cell in row):
            raise DataError(f"Row {number} contains a formula or Excel error. Paste values only.")
        yield [cell.value for cell in row]


def _xls_rows(book: xlrd.book.Book) -> Iterator[list[object]]:
    sheet = book.sheet_by_index(0)
    for index in range(sheet.nrows):
        # Dates and booleans are stored as numbers in XLS. Do not treat them as money.
        values = []
        for cell in sheet.row(index):
            if cell.ctype == xlrd.XL_CELL_ERROR:
                raise DataError(f"Row {index + 1} contains an Excel error. Paste values only.")
            if cell.ctype == xlrd.XL_CELL_DATE:
                values.append(xlrd.xldate_as_datetime(cell.value, book.datemode))
            elif cell.ctype == xlrd.XL_CELL_BOOLEAN:
                values.append(bool(cell.value))
            else:
                values.append(cell.value)
        yield values


def _read_excel(data: bytes, extension: str) -> pd.DataFrame:
    one_sheet = "Use an Excel workbook with exactly one worksheet."
    try:
        if extension == ".xls":
            if xlrd.inspect_format(content=data) != "xls":
                raise DataError("Expected an XLS workbook. Check the file extension.")
            with xlrd.open_workbook(
                file_contents=data, on_demand=True, ragged_rows=True, logfile=StringIO()
            ) as book:
                if book.nsheets != 1:
                    raise DataError(one_sheet)
                return _table(_xls_rows(book), excel=True)

        with ZipFile(BytesIO(data)) as archive:
            if sum(entry.file_size for entry in archive.infolist()) > MAX_XLSX_BYTES:
                raise DataError("The expanded XLSX workbook exceeds 25 MiB. Export a smaller file.")
        with closing(load_workbook(BytesIO(data), read_only=True, keep_links=False)) as book:
            if len(book.worksheets) != 1:
                raise DataError(one_sheet)
            return _table(_xlsx_rows(book.worksheets[0]), excel=True)
    except DataError:
        raise
    except Exception:
        # Parser errors can include private workbook content or internal paths.
        raise DataError(
            "Cannot read the workbook. Export a valid, unencrypted Excel file."
        ) from None


def read_table(data: bytes, filename: str) -> pd.DataFrame:
    """Read CSV, XLSX or XLS bytes. The filename is used only to select a format."""
    if not data:
        raise DataError("The file is empty. Add a header and at least one row.")
    if len(data) > MAX_FILE_MIB * 1024**2:
        raise DataError(f"Choose a file no larger than {MAX_FILE_MIB} MiB.")
    extension = Path(filename).suffix.lower()
    if extension == ".csv":
        return _read_csv(data)
    if extension in (".xlsx", ".xls"):
        return _read_excel(data, extension)
    raise DataError("Choose a CSV, XLSX or XLS file.")
