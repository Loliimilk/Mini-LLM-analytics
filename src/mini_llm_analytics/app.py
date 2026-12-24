"""Preview sales manually or explicitly submit one question to a planner."""

import pandas as pd
import streamlit as st

from mini_llm_analytics.config import load_settings
from mini_llm_analytics.executor import execute_with_rows
from mini_llm_analytics.loader import MAX_COLUMNS, MAX_FILE_MIB, MAX_ROWS, DataError
from mini_llm_analytics.sales import CATEGORIES, STATUSES, load_sales
from mini_llm_analytics.sample import load_sample


def _clear_answer() -> None:
    st.session_state.pop("answer", None)


def _reset_filter() -> None:
    _clear_answer()
    st.session_state.pop("question", None)
    st.session_state["deal_status"] = "All"
    st.session_state["deal_category"] = "All"


def _ask(sales: pd.DataFrame) -> None:
    from mini_llm_analytics.planner import QUESTION_LIMIT
    from mini_llm_analytics.service import ask_sales

    try:
        settings = load_settings()
    except ValueError as error:
        st.info(f"{error} Copy .env.example to .env to configure the planner.")
        return
    st.text(f"Model: {settings.model} · Provider: {settings.host}")
    st.caption(
        "Only your question and the sales schema go to the provider. "
        "Leave out names, credentials and private details. Each question starts fresh."
    )
    question = st.text_input(
        "Question about this table",
        placeholder="What is the total amount of paid deals?",
        key="question",
        max_chars=QUESTION_LIMIT,
        on_change=_clear_answer,
    )
    if st.button("Ask", disabled=not question.strip(), type="primary"):
        _clear_answer()
        with st.spinner("Checking the question and calculating locally..."):
            st.session_state.answer = ask_sales(sales, question, settings)
    result = st.session_state.get("answer")
    if result is None:
        return
    if result.status == "success":
        label = "Total deal amount" if result.unit == "RUB" else "Number of deals"
        st.metric(label, f"{result.value:,} {result.unit}")
        filters = result.plan.filters
        st.caption(
            f"{result.matched_rows} of {result.total_rows} deals · "
            f"Status: {filters.status or 'All'} · Category: {filters.category or 'All'}"
        )
        with st.expander("Calculation details"):
            st.json(result.model_dump())
        return
    messages = {
        "clarification_required": "Do you mean all deals or only paid deals? Please specify.",
        "unsupported": "This table supports deal counts and amounts by status and category only.",
        "unknown_category": "Unknown category. Check the categories under File requirements.",
        "no_matching_rows": "No deals match the requested filters.",
        "invalid_question": "Enter a short sales question.",
        "invalid_response": "The model returned an invalid plan. Try asking again.",
        "timeout": "The model timed out. Try asking again.",
        "provider_error": "Model request failed. Check your provider settings and retry.",
    }
    if result.status in ("invalid_response", "timeout", "provider_error"):
        st.error(messages[result.status])
    else:
        st.info(messages[result.status])


def main() -> None:
    st.set_page_config(page_title="Sales overview | Mini-LLM Analytics")
    st.title("Sales overview")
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
    if st.toggle("Ask a question with AI", on_change=_clear_answer):
        _ask(sales)
        return
    st.caption("Manual filters · No model calls")
    status = st.radio(
        "Deal status",
        ["All", *STATUSES],
        horizontal=True,
        key="deal_status",
    )
    category = st.selectbox("Category", ["All", *CATEGORIES], key="deal_category")
    result, selected = execute_with_rows(
        sales,
        {
            "operation": "sum",
            "filters": {
                "status": None if status == "All" else status,
                "category": None if category == "All" else category,
            },
        },
    )
    if result.status == "no_matching_rows":
        st.info("No deals match these filters. Change the status or category.")
        return
    if result.status != "success" or selected is None:
        st.error("Cannot run these filters. Choose a listed status and category.")
        return
    count, amount = st.columns(2)
    count.metric("Matching deals", f"{result.matched_rows} of {result.total_rows}")
    amount.metric("Total deal amount", f"{result.value:,} {result.unit}")
    with st.expander("Calculation details"):
        st.json(result.model_dump())
    st.dataframe(
        selected,
        hide_index=True,
        column_config={
            "category": "Category",
            "status": "Status",
            "amount_rub": st.column_config.NumberColumn("Amount (RUB)", format="localized"),
        },
    )
