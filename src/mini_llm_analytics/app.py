"""Local data preview for the bundled sales sample."""

import streamlit as st

from mini_llm_analytics.sample import load_sample


def main() -> None:
    st.set_page_config(page_title="Sales overview | Mini-LLM Analytics")
    st.title("Sales overview")
    st.caption("Local sample data · No file uploads or model calls")
    sales = load_sample()
    status = st.radio(
        "Deal status",
        ["All", "Paid", "Pending", "Cancelled"],
        horizontal=True,
    )
    selected = sales if status == "All" else sales.loc[sales["status"] == status]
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
