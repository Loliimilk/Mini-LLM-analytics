"""Session-local inspection of uploaded tables."""

from dataclasses import dataclass

import pandas as pd
import streamlit as st
from streamlit.typing import UploadedFile

from mini_llm_analytics.loader import DataError, read_table
from mini_llm_analytics.profiler import Reading, TableProfile, profile_table
from mini_llm_analytics.sales import validate_sales


@dataclass
class ActiveFile:
    file_id: str
    name: str
    table: TableProfile
    sales: pd.DataFrame | None = None


def open_upload(upload: UploadedFile, use_sales: bool) -> ActiveFile | None:
    """Replace the active file only after validation. Scope all data to this session."""
    current = st.session_state.get("active_file")
    try:
        if current is None or upload.file_id != current.file_id:
            raw = read_table(upload.getvalue(), upload.name)
            sales = validate_sales(raw) if use_sales else None
            name = upload.name.replace("\\", "/").rsplit("/", 1)[-1]
            current = ActiveFile(upload.file_id, name, profile_table(raw), sales)
            st.session_state.active_file = current
        elif use_sales and current.sales is None:
            current.sales = validate_sales(current.table.raw)
    except DataError as error:
        st.error(str(error))
        if current is not None:
            if current.file_id == upload.file_id:
                st.info("Turn off the sales profile to inspect this table.")
            else:
                st.warning("Replacement rejected. The previous table is still active.")
            st.text(current.name)
            if not use_sales:
                show_profile(current)
        else:
            if use_sales:
                st.info("Turn off the sales profile to try a general table.")
            st.info("Replace the file or choose Return to sample.")
        return None
    return current


def show_profile(source: ActiveFile) -> None:
    table = source.table
    st.title("Table overview")
    rows, cols = table.raw.shape
    st.caption(
        f"{rows:,} {'row' if rows == 1 else 'rows'} and "
        f"{cols} {'column' if cols == 1 else 'columns'}"
    )
    st.dataframe(
        [
            {
                "Column": col.name,
                "Suggested": col.inferred.value,
                "Confirmed": col.reading.value if col.confirmed else "—",
                "Missing": col.missing,
                "Distinct": col.distinct,
            }
            for col in table.columns
        ],
        hide_index=True,
        width="stretch",
    )
    st.caption("Counts use the confirmed type when available. Distinct counts exclude blanks.")
    st.subheader("Review a column")
    left, right = st.columns(2)
    by_name = {col.name: col for col in table.columns}
    name = left.selectbox("Column", list(by_name), key=f"column_{source.file_id}")
    col = by_name[name]
    choices = list(Reading)
    choice = right.selectbox(
        "Read as",
        [r.value for r in choices],
        index=choices.index(col.reading),
        key=f"reading_{source.file_id}_{col.id}",
    )
    reading = Reading(choice)
    try:
        preview = table.with_reading(col.id, reading)
    except DataError as error:
        st.error(str(error))
        st.caption("The current type and all original values are unchanged.")
        return
    changed = next(c for c in preview.columns if c.id == col.id)
    if reading != col.reading:
        st.caption(
            f"After conversion: {changed.distinct:,} distinct, {changed.missing:,} missing. "
            "The original cells stay available."
        )
    if st.checkbox("Preview up to five values", key=f"preview_{source.file_id}_{col.id}"):
        sample = []
        for raw, parsed in zip(table.raw[name], changed.values, strict=True):
            if parsed is not None:
                sample.append({"Original": str(raw), "Interpreted": str(parsed)})
            if len(sample) == 5:
                break
        if sample:
            st.dataframe(sample, hide_index=True)
        else:
            st.caption("This column is empty.")
    if reading == col.reading and col.confirmed:
        return
    if st.button("Confirm type" if reading == col.reading else "Apply type"):
        source.table = preview
        st.rerun()
