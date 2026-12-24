"""Preview the bundled sample or a validated local sales file."""

import streamlit as st

from mini_llm_analytics.loader import MAX_COLUMNS, MAX_FILE_MIB, MAX_ROWS, DataError
from mini_llm_analytics.sales import CATEGORIES, STATUSES, load_sales
from mini_llm_analytics.sample import load_sample


def _reset_filter() -> None:
    st.session_state["deal_status"] = "All"


def main() -> None:
    st.set_page_config(page_title="Sales overview | Mini-LLM Analytics")
    st.title("Sales overview")
    st.caption("Local processing · No model calls")
    with st.sidebar:
        st.header("Sales data")
        upload = st.file_uploader(
            "Replace the sample with a sales file",
            type=["csv", "xlsx", "xls"],
            max_upload_size=MAX_FILE_MIB,
            on_change=_reset_filter,
        )
        st.caption("Required columns: category, status, amount_rub.")
        with st.expander("File requirements"):
            st.write(f"Use up to {MAX_ROWS:,} deals and {MAX_COLUMNS} columns.")
            st.write("Use UTF-8 CSV or a single Excel sheet. Paste values only.")
            st.write(f"Categories: {', '.join(CATEGORIES)}.")
            st.write(f"Statuses: {', '.join(STATUSES)}.")
            st.write("Amounts must be non-negative whole rubles. Use digits only.")
    if upload is not None and upload.name.lower().endswith(".xls"):
        st.warning("XLS may contain stale formula results. Verify the values before using totals.")
    try:
        sales = load_sample() if upload is None else load_sales(upload.getvalue(), upload.name)
    except DataError as error:
        st.error(str(error))
        return
    st.caption("Bundled sample" if upload is None else "Uploaded sales data")
    status = st.radio(
        "Deal status",
        ["All", *STATUSES],
        horizontal=True,
        key="deal_status",
    )
    selected = sales if status == "All" else sales.loc[sales["status"] == status]
    if selected.empty:
        st.info("No deals match this status. Choose another status or select All.")
        return
    count, amount = st.columns(2)
    count.metric("Matching deals", f"{len(selected)} of {len(sales)}")
    amount.metric("Total deal amount", f"{selected['amount_rub'].sum():,} RUB")
    st.dataframe(
        selected,
        hide_index=True,
        column_config={
            "category": "Category",
            "status": "Status",
            "amount_rub": st.column_config.NumberColumn("Amount (RUB)", format="localized"),
        },
    )
