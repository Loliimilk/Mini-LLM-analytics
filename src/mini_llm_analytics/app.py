"""Explore sales manually, with a preset decision or with a live model."""

import pandas as pd
import streamlit as st

from mini_llm_analytics.config import load_settings
from mini_llm_analytics.demo import ALL_TOTAL, EXAMPLES, PAID_TOTAL
from mini_llm_analytics.executor import execute_with_rows, select_deals
from mini_llm_analytics.loader import MAX_COLUMNS, MAX_FILE_MIB, MAX_ROWS, DataError
from mini_llm_analytics.sales import CATEGORIES, STATUSES, load_sales
from mini_llm_analytics.sample import load_sample, sample_bytes
from mini_llm_analytics.schemas import QueryResult

MESSAGES = {
    "clarification_required": "Do you mean all deals or only paid deals? Specify the status.",
    "unsupported": "This table supports deal counts and amounts by status and category only.",
    "unknown_category": "Unknown category. Choose one of the categories in File requirements.",
    "no_matching_rows": "No deals match these filters. Try another status or category.",
    "invalid_question": "Enter a short sales question.",
    "invalid_response": "The model returned an invalid plan. Try rephrasing the question.",
    "timeout": "The model timed out. Check that the provider is running and try again.",
    "provider_error": "Model request failed. Check your provider settings and retry.",
}
ERRORS = {"invalid_response", "timeout", "provider_error"}


def _clear_answer() -> None:
    st.session_state.pop("answer", None)


def _reset_filters() -> None:
    st.session_state["deal_status"] = "All"
    st.session_state["deal_category"] = "All"


def _reset_source() -> None:
    _clear_answer()
    _reset_filters()
    st.session_state.pop("question", None)
    st.session_state.pop("example", None)


def _source() -> pd.DataFrame | None:
    with st.sidebar:
        st.subheader("Mini-LLM Analytics")
        st.caption("Upload a sales file to replace the sample.")
        upload = st.file_uploader(
            "Upload a sales file",
            type=["csv", "xlsx", "xls"],
            max_upload_size=MAX_FILE_MIB,
            on_change=_reset_source,
            label_visibility="collapsed",
        )
        with st.expander("File requirements"):
            st.write("Include category, status and amount_rub.")
            st.write(f"Use up to {MAX_ROWS:,} deals and {MAX_COLUMNS} columns.")
            st.write("Use UTF-8 CSV or a single Excel sheet. Paste values only.")
            st.write(f"Categories: {', '.join(CATEGORIES)}.")
            st.write(f"Statuses: {', '.join(STATUSES)}.")
            st.write("Amounts must be non-negative whole rubles. Use digits only.")
        st.download_button(
            "Download sample CSV",
            data=sample_bytes(),
            file_name="sales.csv",
            mime="text/csv",
            on_click="ignore",
            width="stretch",
        )
        if upload is not None:
            st.caption("Remove the upload to return to the sample.")
    if upload is not None and upload.name.lower().endswith(".xls"):
        st.warning("XLS may contain stale formula results. Verify the values before using totals.")
    try:
        sales = load_sample() if upload is None else load_sales(upload.getvalue(), upload.name)
    except DataError as error:
        st.error(str(error))
        st.write("Replace the file or remove it in the sidebar to return to the sample.")
        return None
    source = "Sample data" if upload is None else "Uploaded data"
    categories = sales["category"].nunique()
    st.caption(
        f"{source} · {len(sales):,} {'deal' if len(sales) == 1 else 'deals'} · "
        f"{categories} {'category' if categories == 1 else 'categories'}"
    )
    return sales


def _show_result(
    sales: pd.DataFrame, result: QueryResult, *, selected: pd.DataFrame | None = None
) -> None:
    manual = selected is not None
    if result.status != "success":
        notify = st.error if result.status in ERRORS else st.info
        notify(MESSAGES[result.status])
        if manual and result.status == "no_matching_rows":
            st.button("Reset filters", on_click=_reset_filters)
        return

    filters = result.plan.filters
    if manual:
        count, amount = st.columns(2)
        count.metric("Matching deals", f"{result.matched_rows:,} of {result.total_rows:,}")
        amount.metric("Total deal amount", f"{result.value:,} RUB")
    else:
        label = "Total deal amount" if result.unit == "RUB" else "Number of deals"
        unit = "deal" if result.unit == "deals" and result.value == 1 else result.unit
        st.metric(label, f"{result.value:,} {unit}")
        st.caption(
            f"{result.matched_rows:,} of {result.total_rows:,} deals · "
            f"Status: {filters.status or 'All'} · Category: {filters.category or 'All'}"
        )
        selected = select_deals(sales, filters)

    with st.expander("Calculation details"):
        if result.plan.operation == "sum":
            st.write("Python adds the amount in whole rubles for each matching deal.")
        else:
            st.write("Python counts each matching row as one deal.")
        st.json(result.model_dump())
    st.subheader("Matching rows")
    st.dataframe(
        selected,
        hide_index=True,
        column_config={
            "category": "Category",
            "status": "Status",
            "amount_rub": st.column_config.NumberColumn("Amount (RUB)", format="localized"),
        },
    )


def _ask(sales: pd.DataFrame) -> None:
    try:
        settings = load_settings()
    except ValueError as error:
        st.info(f"{error} Copy .env.example to .env to configure the planner.")
        st.write("Choose Demo to try example questions without a provider.")
        return

    from mini_llm_analytics.planner import QUESTION_LIMIT
    from mini_llm_analytics.service import ask_sales

    st.caption(f"Model: {settings.model} · Provider: {settings.host}")
    st.write("The provider receives your question and the sales schema. Leave out private details.")
    question = st.text_input(
        "Question about this table",
        placeholder="What is the total amount of paid deals?",
        key="question",
        max_chars=QUESTION_LIMIT,
        on_change=_clear_answer,
    )
    previous = st.session_state.get("answer")
    retry = previous is not None and previous.status in ERRORS
    if st.button("Retry" if retry else "Ask", type="primary"):
        _clear_answer()
        if not question.strip():
            st.info(MESSAGES["invalid_question"])
            return
        with st.spinner("Waiting for the model to choose filters..."):
            st.session_state.answer = ask_sales(sales, question, settings)
        st.rerun()
    if previous is not None:
        _show_result(sales, previous)


def _choose_example(question: str) -> None:
    st.session_state["example"] = question


def _demo(sales: pd.DataFrame) -> None:
    from mini_llm_analytics.service import resolve_decision

    st.caption("Offline demo · Preset plans use your table. No model calls.")
    question = st.selectbox("Example question", list(EXAMPLES), key="example")
    result = resolve_decision(sales, EXAMPLES[question])
    _show_result(sales, result)
    if result.status == "clarification_required":
        with st.container(horizontal=True):
            st.button("Paid only", on_click=_choose_example, args=(PAID_TOTAL,), type="primary")
            st.button("All deals", on_click=_choose_example, args=(ALL_TOTAL,))
    elif result.status == "unsupported":
        st.write("Net profit requires costs and taxes. This table only records deal amounts.")


def _explore(sales: pd.DataFrame) -> None:
    left, right = st.columns([3, 2], vertical_alignment="bottom")
    status = left.radio("Deal status", ["All", *STATUSES], horizontal=True, key="deal_status")
    category = right.selectbox("Category", ["All", *CATEGORIES], key="deal_category")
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
    _show_result(sales, result, selected=selected)


def main() -> None:
    st.set_page_config(page_title="Sales overview | Mini-LLM Analytics", layout="wide")
    st.html("""
        <style>
        .stMainBlockContainer {max-width: 64rem; padding-top: 4.5rem;}
        .stMainBlockContainer h1 {font-size: 2rem; letter-spacing: -0.02em; padding-bottom: 0;}
        .stMainBlockContainer h3 {font-size: 1.1rem; padding-bottom: .5rem;}
        [data-testid="stCaptionContainer"] {opacity: .85;}
        input::placeholder {color: currentColor; opacity: .8;}
        [data-testid="stMetricValue"] {font-variant-numeric: tabular-nums;}
        [data-testid="stMetricValue"] > div {white-space: normal; overflow-wrap: anywhere;}
        @media (max-width: 680px) {
            .stMainBlockContainer {padding-inline: 1rem;}
            [data-testid="stMetricValue"] {font-size: 1.6rem;}
        }
        </style>
    """)
    st.title("Sales overview")
    sales = _source()
    if sales is None:
        return
    mode = st.segmented_control(
        "Analysis mode",
        ["Explore", "Demo", "Ask AI"],
        default="Explore",
        required=True,
        label_visibility="collapsed",
        on_change=_clear_answer,
    )
    if mode == "Demo":
        _demo(sales)
    elif mode == "Ask AI":
        _ask(sales)
    else:
        _explore(sales)
