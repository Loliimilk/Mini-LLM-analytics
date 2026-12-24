"""Explore sales manually, with a preset decision or with a live model."""

from decimal import Decimal

import pandas as pd
import streamlit as st

from mini_llm_analytics.config import load_settings
from mini_llm_analytics.demo import ALL_TOTAL, EXAMPLES, PAID_TOTAL
from mini_llm_analytics.executor import execute_with_rows, select_deals
from mini_llm_analytics.loader import MAX_COLUMNS, MAX_FILE_MIB, MAX_ROWS
from mini_llm_analytics.profile_view import open_upload, show_profile
from mini_llm_analytics.sales import AMOUNT_UNITS, CATEGORIES, STATUSES, amount_column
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
LABELS = {
    "sum": "Total deal amount",
    "count": "Number of deals",
    "average": "Average deal amount",
    "min": "Minimum deal amount",
    "max": "Maximum deal amount",
}
EXPLANATIONS = {
    "sum": "Python adds the amounts of matching deals in the file's currency.",
    "count": "Python counts each matching row as one deal.",
    "average": "Python divides the sum by the deal count and rounds half up to two decimals.",
    "min": "Python selects the smallest matching amount, including zero.",
    "max": "Python selects the largest matching amount.",
}


def _clear_answer() -> None:
    st.session_state.pop("answer", None)


def _reset_filters() -> None:
    st.session_state["deal_status"] = "All"
    st.session_state["deal_category"] = "All"


def _reset_source() -> None:
    _clear_answer()
    _reset_filters()
    st.session_state.pop("operation", None)
    st.session_state.pop("group_by", None)
    st.session_state.pop("question", None)
    st.session_state.pop("example", None)


def _receive_file(key: str) -> None:
    # The browser can clear the widget while a replacement is still transferring.
    # Only an explicit return to the sample should discard the active table.
    upload = st.session_state.get(key)
    if upload is not None:
        st.session_state.selected_file = upload
        _reset_source()


def _return_to_sample() -> None:
    st.session_state.pop("selected_file", None)
    st.session_state.pop("active_file", None)
    _reset_source()


def _source() -> pd.DataFrame | None:
    upload = st.session_state.get("selected_file")
    key = f"upload_{upload.file_id}" if upload is not None else "upload_first"
    with st.sidebar:
        st.subheader("Mini-LLM Analytics")
        st.caption("Upload a table to inspect its columns.")
        use_sales = st.checkbox(
            "Use sales profile for uploads",
            key="use_sales",
            on_change=_reset_source,
            help="Enable sales calculations for a file with category, status and amount.",
        )
        st.file_uploader(
            "Replace file" if upload is not None else "Upload a table",
            type=["csv", "xlsx", "xls"],
            max_upload_size=MAX_FILE_MIB,
            key=key,
            on_change=_receive_file,
            args=(key,),
            label_visibility="visible" if upload is not None else "collapsed",
        )
        if upload is not None:
            st.button(
                "Return to sample",
                key="return_to_sample",
                on_click=_return_to_sample,
                width="stretch",
            )
        with st.expander("File requirements"):
            st.write(f"Use up to {MAX_ROWS:,} rows and {MAX_COLUMNS} columns.")
            st.write("Use UTF-8 CSV or a single Excel sheet. Paste values only.")
            st.write("Give each column a unique, non-empty name.")
            st.write("**Sales profile only**")
            st.write("Include category, status and amount_usd for US dollars.")
            st.write("Legacy files can use amount_rub instead. Use one currency per file.")
            st.write(f"Categories: {', '.join(CATEGORIES)}.")
            st.write(f"Statuses: {', '.join(STATUSES)}.")
            st.write("Use non-negative whole amounts. Use digits only.")
        st.download_button(
            "Download sample CSV",
            data=sample_bytes(),
            file_name="sales.csv",
            mime="text/csv",
            on_click="ignore",
            width="stretch",
        )
    if upload is None:
        sales = load_sample()
    else:
        current = open_upload(upload, use_sales)
        if current is None:
            return None
        st.text(current.name)
        if current.name.lower().endswith(".xls"):
            st.warning(
                "XLS may contain stale formula results. Verify the values before using totals."
            )
        if not use_sales:
            show_profile(current)
            return None
        sales = current.sales
        st.caption("Sales calculations use the original category, status and amount fields.")
    st.title("Sales overview")
    source = "Sample data" if upload is None else "Uploaded data"
    categories = sales["category"].nunique()
    st.caption(
        f"{source} · {len(sales):,} {'deal' if len(sales) == 1 else 'deals'} · "
        f"{categories} {'category' if categories == 1 else 'categories'} · "
        f"{AMOUNT_UNITS[amount_column(sales)]}"
    )
    return sales


def _metric_value(result: QueryResult) -> str:
    number = f"{Decimal(result.value):,}"
    if result.unit == "USD":
        return f"${number}"
    unit = "deal" if result.unit == "deals" and result.value == 1 else result.unit
    return f"{number} {unit}"


def _show_groups(result: QueryResult, label: str) -> None:
    dimension = result.plan.group_by.capitalize()
    measure = "Deals" if result.unit == "deals" else f"Amount ({result.unit})"
    st.subheader(f"{label} by {dimension.lower()}")
    chart, table = st.columns([3, 2])
    groups = sorted(result.groups.items(), key=lambda pair: Decimal(pair[1]), reverse=True)
    data = pd.DataFrame(
        {
            dimension: [name for name, _ in groups],
            measure: [float(value) for _, value in groups],
        }
    )
    chart.bar_chart(
        data,
        x=dimension,
        y=measure,
        horizontal=True,
        sort=False,
        color="#006c60",
        height=100 + 34 * len(groups),
    )
    # Keep the exact amounts beside the chart, even beyond JavaScript integer precision.
    table.table(
        {dimension: data[dimension], measure: [f"{Decimal(v):,}" for _, v in groups]},
        hide_index=True,
        border="horizontal",
    )


def _show_result(
    sales: pd.DataFrame, result: QueryResult, *, selected: pd.DataFrame | None = None
) -> None:
    manual = selected is not None
    if result.status != "success":
        notify = st.error if result.status in ERRORS else st.info
        notify(MESSAGES[result.status])
        if result.status == "no_matching_rows":
            if manual:
                st.button("Reset filters", on_click=_reset_filters)
            else:
                filters = result.plan.filters
                st.caption(
                    f"Check the selected filters · Status: {filters.status or 'All'} · "
                    f"Category: {filters.category or 'All'}"
                )
                with st.expander("Calculation details"):
                    st.json(result.model_dump())
        return

    filters = result.plan.filters
    label = LABELS[result.plan.operation]
    if result.groups:
        _show_groups(result, label)
    elif manual and result.plan.operation != "count":
        count, amount = st.columns(2)
        count.metric("Matching deals", f"{result.matched_rows:,} of {result.total_rows:,}")
        amount.metric(label, _metric_value(result))
    else:
        st.metric(label, _metric_value(result))
    if not manual or result.groups or result.plan.operation == "count":
        st.caption(
            f"{result.matched_rows:,} of {result.total_rows:,} deals · "
            f"Status: {filters.status or 'All'} · Category: {filters.category or 'All'}"
        )
    if not manual:
        selected = select_deals(sales, filters)

    with st.expander("Calculation details"):
        if result.groups:
            st.write("Filters apply first. Each bar uses only the matching deals in that group.")
        st.write(EXPLANATIONS[result.plan.operation])
        st.json(result.model_dump())
    st.subheader("Matching rows")
    column = amount_column(selected)
    st.dataframe(
        selected,
        hide_index=True,
        column_config={
            "category": "Category",
            "status": "Status",
            column: st.column_config.NumberColumn(
                f"Amount ({AMOUNT_UNITS[column]})", format="localized"
            ),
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
        with st.spinner("Waiting for the model to plan the calculation..."):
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
    left, right = st.columns([3, 2])
    operation = left.selectbox("Measure", list(LABELS), format_func=LABELS.get, key="operation")
    group = right.selectbox("Group by", ["None", "Category", "Status"], key="group_by")
    result, selected = execute_with_rows(
        sales,
        {
            "operation": operation,
            "group_by": None if group == "None" else group.lower(),
            "filters": {
                "status": None if status == "All" else status,
                "category": None if category == "All" else category,
            },
        },
    )
    _show_result(sales, result, selected=selected)


def main() -> None:
    st.set_page_config(page_title="Mini-LLM Analytics", layout="wide")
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
