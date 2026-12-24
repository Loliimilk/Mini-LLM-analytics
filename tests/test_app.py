"""Exercise the Streamlit entry point without credentials or a running server."""

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

from mini_llm_analytics.schemas import PlannerDecision

ENTRY_POINT = Path(__file__).resolve().parents[1] / "streamlit_app.py"


def test_local_preview_without_agent(monkeypatch):
    for name in ("API_KEY", "API_URL", "MODEL", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    app = AppTest.from_file(str(ENTRY_POINT), default_timeout=15).run()
    assert not app.exception
    assert [metric.value for metric in app.metric] == ["100 of 100", "$84,099"]
    assert len(app.dataframe[0].value) == 100

    app.radio[0].set_value("Paid").run()
    assert not app.exception
    assert [metric.value for metric in app.metric] == ["86 of 100", "$69,519"]
    visible = app.dataframe[0].value
    assert len(visible) == 86
    assert set(visible["status"]) == {"Paid"}
    assert "agent" not in sys.modules
    assert "experiments.legacy_agent.agent" not in sys.modules
    assert "langchain_experimental" not in sys.modules


def test_replace_invalid_and_clear_upload_without_stale_results():
    app = AppTest.from_file(str(ENTRY_POINT), default_timeout=15).run()
    app.checkbox(key="use_sales").check().run()
    header = b"category,status,amount_rub,client\n"
    first = header + b"Furniture,Paid,80,private\nSports,Pending,20,private"
    app.file_uploader[0].upload("sales.csv", first, "text/csv").run()
    assert not app.exception
    assert [metric.value for metric in app.metric] == ["2 of 2", "100 RUB"]
    assert "client" not in app.dataframe[0].value
    app.radio[0].set_value("Paid").run()
    assert app.metric[1].value == "80 RUB"

    replacement = header + b"Clothing,Pending,155,private"
    app.file_uploader[0].set_value(("sales.csv", replacement, "text/csv")).run()
    assert not app.exception
    assert app.radio[0].value == "All"
    assert [metric.value for metric in app.metric] == ["1 of 1", "155 RUB"]
    app.radio[0].set_value("Paid").run()
    assert app.info and not app.metric and not app.dataframe

    broken = header + b"Sports,Paid,private,private"
    app.file_uploader[0].set_value(("sales.csv", broken, "text/csv")).run()
    assert not app.exception
    assert "Row 2: amount_rub" in app.error[0].value
    assert "private" not in app.error[0].value
    assert not app.metric and not app.dataframe

    app.button(key="return_to_sample").click().run()
    assert not app.error and not app.exception
    assert app.metric[1].value == "$84,099"


def test_legacy_excel_displays_formula_warning():
    data = (Path(__file__).parent / "fixtures" / "sales.xls").read_bytes()
    app = AppTest.from_file(str(ENTRY_POINT), default_timeout=15).run()
    app.checkbox(key="use_sales").check().run()
    app.file_uploader[0].upload("example.xls", data, "application/vnd.ms-excel").run()
    assert not app.exception
    assert "stale formula results" in app.warning[0].value
    assert app.metric[1].value == "145 RUB"


def test_currency_follows_replacement_even_with_the_same_filename():
    app = AppTest.from_file(str(ENTRY_POINT), default_timeout=30).run()
    app.checkbox(key="use_sales").check().run()
    upload = b"category,status,amount_usd\nSports,Paid,50"
    for column, expected in [(b"amount_rub", "50 RUB"), (b"amount_usd", "$50")]:
        data = upload.replace(b"amount_usd", column)
        app.file_uploader[0].set_value(("sales.csv", data, "text/csv")).run()
        assert not app.exception and app.metric[1].value == expected
        assert column.decode() in app.dataframe[0].value


def test_category_and_status_match_visible_rows_and_reset_on_upload():
    app = AppTest.from_file(str(ENTRY_POINT), default_timeout=15).run()
    app.checkbox(key="use_sales").check().run()
    app.radio[0].set_value("Paid").run()
    app.selectbox[0].set_value("Electronics").run()
    assert not app.exception
    assert [metric.value for metric in app.metric] == ["27 of 100", "$27,079"]
    rows = app.dataframe[0].value
    assert len(rows) == 27 and rows["amount_usd"].sum() == 27_079
    assert set(rows["category"]) == {"Electronics"}
    assert set(rows["status"]) == {"Paid"}
    assert app.json

    data = b"category,status,amount_rub\nSports,Pending,120"
    app.file_uploader[0].upload("new.csv", data, "text/csv").run()
    assert not app.exception
    assert app.selectbox[0].value == app.radio[0].value == "All"
    assert app.metric[1].value == "120 RUB"


def test_ai_mode_requires_configuration(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for key in ("API_URL", "API_KEY", "MODEL"):
        monkeypatch.delenv(key, raising=False)
    app = AppTest.from_file(str(ENTRY_POINT), default_timeout=30).run()
    app.segmented_control[0].set_value("Ask AI").run()
    assert not app.exception and not app.metric and not app.button
    assert ".env.example" in app.info[0].value


def test_ask_requires_submission_and_clears_previous_result(monkeypatch):
    from mini_llm_analytics.planner import PlannerError

    calls = []

    def plan(question, settings, *, usage=None):
        calls.append(question)
        if len(calls) == 2:
            raise PlannerError("timeout")
        return PlannerDecision.model_validate(
            {
                "operation": "count",
                "filters": {"status": "Paid", "category": None},
                "group_by": None,
            }
        )

    monkeypatch.setattr("mini_llm_analytics.service.plan_question", plan)
    monkeypatch.setenv("MODEL", "test")
    monkeypatch.setenv("API_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setenv("API_KEY", "")
    app = AppTest.from_file(str(ENTRY_POINT), default_timeout=30).run()
    app.checkbox(key="use_sales").check().run()
    app.segmented_control[0].set_value("Ask AI").run()
    app.button[0].click().run()
    assert app.info and not app.metric and not calls
    app.text_input[0].set_value("Count paid deals").run()
    assert not calls
    app.button[0].click().run()
    app.run()
    assert not app.exception and app.metric[0].value == "86 deals"
    assert len(calls) == 1
    app.text_input[0].set_value("Count again").run()
    assert not app.metric
    app.button[0].click().run()
    assert "timed out" in app.error[0].value and not app.metric
    assert app.button[0].label == "Retry"
    app.button[0].click().run()
    assert not app.error and app.metric[0].value == "86 deals"
    data = b"category,status,amount_rub\nFurniture,Paid,2"
    app.file_uploader[0].upload("new.csv", data, "text/csv").run()
    assert not app.exception and not app.metric and not app.text_input[0].value
    assert len(calls) == 3


def test_offline_demo_recalculates_without_credentials_or_model(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    for key in ("API_URL", "API_KEY", "MODEL"):
        monkeypatch.delenv(key, raising=False)

    def unexpected_call(*args, **kwargs):
        raise AssertionError("The offline demo must never call a model")

    monkeypatch.setattr("mini_llm_analytics.service.plan_question", unexpected_call)
    app = AppTest.from_file(str(ENTRY_POINT), default_timeout=30).run()
    app.checkbox(key="use_sales").check().run()
    app.segmented_control[0].set_value("Demo").run()
    assert not app.exception
    assert any("Offline demo" in c.value for c in app.caption)
    assert app.metric[0].value == "$69,519"
    assert len(app.dataframe[0].value) == 86
    app.selectbox[0].set_value("How much did we sell?").run()
    app.button[1].click().run()
    assert app.metric[0].value == "$84,099"
    app.selectbox[0].set_value("How much did we sell?").run()
    app.button[0].click().run()
    assert app.metric[0].value == "$69,519"
    app.selectbox[0].set_value("How many electronics deals were paid?").run()
    assert app.metric[0].value == "27 deals"
    assert set(app.dataframe[0].value["category"]) == {"Electronics"}
    for question, message in [
        ("How much did we sell?", "only paid deals"),
        ("What was our net profit after taxes?", "supports deal counts"),
        ("How many toy deals were paid?", "Unknown category"),
    ]:
        app.selectbox[0].set_value(question).run()
        assert message in app.info[0].value
        assert not app.metric and not app.json and not app.dataframe

    data = b"category,status,amount_rub\nFurniture,Paid,80\nFurniture,Pending,35"
    app.file_uploader[0].upload("new.csv", data, "text/csv").run()
    assert not app.exception and app.metric[0].value == "80 RUB"
    app.selectbox[0].set_value("What is the total amount of all deals?").run()
    assert app.metric[0].value == "115 RUB"
    app.selectbox[0].set_value("How many electronics deals were paid?").run()
    assert "No deals" in app.info[0].value and not app.metric


def test_reset_empty_filters():
    app = AppTest.from_file(str(ENTRY_POINT), default_timeout=15).run()
    app.radio[0].set_value("Cancelled").run()
    app.selectbox[0].set_value("Sports").run()
    assert not app.metric and app.info
    app.button[0].click().run()
    assert not app.exception and not app.info
    assert app.metric[0].value == "100 of 100"


def test_ai_exposes_wrong_filter_even_when_no_rows_match(monkeypatch):
    # Reproduce the valid but unrelated category chosen for extension case 39.
    decision = PlannerDecision.model_validate(
        {
            "operation": "count",
            "filters": {"status": "Paid", "category": "Clothing"},
            "group_by": None,
        }
    )
    monkeypatch.setattr("mini_llm_analytics.service.plan_question", lambda *a, **kw: decision)
    monkeypatch.setenv("MODEL", "fixture")
    monkeypatch.setenv("API_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setenv("API_KEY", "")
    app = AppTest.from_file(str(ENTRY_POINT), default_timeout=30).run()
    app.checkbox(key="use_sales").check().run()
    data = (ENTRY_POINT.parent / "evals/datasets/extension_sales.csv").read_bytes()
    app.file_uploader[0].upload("sales.csv", data, "text/csv").run()
    app.segmented_control[0].set_value("Ask AI").run()
    app.text_input[0].set_value("How many paid deals were in the Books category?").run()
    app.button[0].click().run()
    assert not app.exception and not app.metric and not app.table
    assert "No deals" in app.info[0].value
    assert app.json and any("Status: Paid · Category: Clothing" in c.value for c in app.caption)


def test_explore_chart_uses_filtered_rows_and_clears_on_replacement():
    app = AppTest.from_file(str(ENTRY_POINT), default_timeout=30).run()
    app.checkbox(key="use_sales").check().run()
    app.radio[0].set_value("Paid").run()
    app.selectbox(key="operation").set_value("average").run()
    assert app.metric[1].value == "$808.36"
    app.selectbox(key="group_by").set_value("Category").run()
    assert not app.exception and not app.metric
    assert len(app.get("vega_lite_chart")) == 1
    amounts = app.table[0].value.set_index("Category")["Amount (USD)"].to_dict()
    assert amounts["Electronics"] == "1,002.93"
    assert len(amounts) == 5 and len(app.dataframe[0].value) == 86
    app.radio[0].set_value("Cancelled").run()
    app.selectbox(key="deal_category").set_value("Sports").run()
    assert app.info and not app.table and not app.get("vega_lite_chart")
    data = b"category,status,amount_rub\nFurniture,Paid,2"
    app.file_uploader[0].upload("new.csv", data, "text/csv").run()
    assert not app.exception and not app.table
    assert app.metric[1].value == "2 RUB"
    assert app.selectbox(key="group_by").value == "None"
    assert app.selectbox(key="operation").value == "sum"


def test_demo_and_manual_count_use_current_file():
    app = AppTest.from_file(str(ENTRY_POINT), default_timeout=30).run()
    app.checkbox(key="use_sales").check().run()
    data = b"category,status,amount_rub\nSports,Paid,1\nSports,Paid,2\nFurniture,Pending,4"
    app.file_uploader[0].upload("new.csv", data, "text/csv").run()
    app.selectbox(key="operation").set_value("count").run()
    assert len(app.metric) == 1 and app.metric[0].value == "3 deals"
    app.selectbox(key="group_by").set_value("Status").run()
    assert app.table[0].value.set_index("Status")["Deals"].to_dict() == {
        "Paid": "2",
        "Pending": "1",
    }
    app.segmented_control[0].set_value("Demo").run()
    app.selectbox(key="example").set_value("What is the average paid amount by category?").run()
    assert not app.exception and len(app.get("vega_lite_chart")) == 1
    assert app.table[0].value.to_dict("records") == [{"Category": "Sports", "Amount (RUB)": "1.50"}]
    app.selectbox(key="example").set_value(
        "What is the largest deal amount across all deals?"
    ).run()
    assert not app.table and not app.get("vega_lite_chart")
    assert app.metric[0].value == "4 RUB"
