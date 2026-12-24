"""Exercise file replacement, session boundaries and type corrections in Streamlit."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from mini_llm_analytics import profile_view
from mini_llm_analytics.profiler import Reading

DATA = Path("evals/general")


@pytest.fixture
def app(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Inspecting a table must not call a model")

    monkeypatch.setattr("mini_llm_analytics.service.plan_question", unexpected)
    return AppTest.from_file("../streamlit_app.py", default_timeout=30).run()


def upload(app, data, name="table.csv"):
    app.file_uploader[0].set_value((name, data, "text/csv")).run()
    assert not app.exception


def test_signals_and_confirmation(app):
    upload(app, (DATA / "vehicles.csv").read_bytes(), "cars.csv")
    assert app.title[0].value == "Table overview"
    assert app.text[0].value == "cars.csv"
    assert any("4 rows and 4 columns" in c.value for c in app.caption)
    assert not app.metric and not app.segmented_control
    summary = app.dataframe[0].value
    assert summary["Distinct"].tolist() == [3, 2, 4, 3]
    assert summary["Missing"].tolist() == [0, 0, 0, 1]
    assert not app.session_state.active_file.table.columns[0].confirmed
    assert app.button[0].label == "Confirm type"
    app.button[0].click().run()
    assert not app.exception
    assert app.session_state.active_file.table.columns[0].confirmed
    assert app.dataframe[0].value["Confirmed"][0] == "Identifier"


def test_preview_is_optional_and_failed_edit_never_drops_rows(app):
    upload(app, (DATA / "mixed.csv").read_bytes())
    app.selectbox[0].set_value("reading").run()
    app.selectbox[1].set_value(Reading.DOT.value).run()
    assert "file row 3" in app.error[0].value and "unknown" not in app.error[0].value
    assert not app.main.button and len(app.dataframe) == 1
    app.selectbox[0].set_value("when").run()
    app.selectbox[1].set_value(Reading.DMY.value).run()
    assert len(app.dataframe) == 1 and not app.error
    preview = next(box for box in app.checkbox if box.label.startswith("Preview"))
    preview.check().run()
    assert app.dataframe[1].value.iloc[0].tolist() == ["03/04/2024", "2024-04-03"]
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert app.session_state.active_file.table.columns[1].reading == Reading.DMY
    assert not app.main.button


def test_failed_replacement_preserves_active_name_and_edits_even_for_same_filename(app):
    upload(app, b"code\n007\n0007", "old.csv")
    app.selectbox[1].set_value(Reading.DOT.value).run()
    assert app.dataframe[0].value["Distinct"][0] == 2
    app.button[0].click().run()
    assert app.dataframe[0].value["Distinct"][0] == 1
    upload(app, b"a,a\nprivate,secret", "bad.csv")
    assert app.error and "Replacement rejected" in app.warning[0].value
    assert app.text[0].value == "old.csv" and app.dataframe[0].value["Distinct"][0] == 1
    upload(app, b"code\n007\n0007\n07", "old.csv")
    assert not app.error and not app.warning
    assert app.dataframe[0].value["Distinct"][0] == 3
    assert app.selectbox[1].value == "Identifier"
    app.file_uploader[0].clear().run()
    assert app.session_state.active_file.name == "old.csv"
    app.button(key="return_to_sample").click().run()
    assert "active_file" not in app.session_state
    assert "selected_file" not in app.session_state
    assert app.metric[1].value == "$84,099"


def test_invalid_first_upload_does_not_display_sample_results(app):
    upload(app, b"id,id\n1,2")
    assert app.error and not app.metric and not app.dataframe
    assert "active_file" not in app.session_state


def test_generic_and_sales_views_share_the_source_without_dropping_fields(app):
    upload(app, b"category,status,amount_usd,other\nSports,Paid,80,001")
    assert not app.metric and app.dataframe[0].value["Column"].tolist()[-1] == "other"
    app.checkbox(key="use_sales").check().run()
    assert app.metric[1].value == "$80"
    assert "other" not in app.dataframe[0].value
    app.checkbox(key="use_sales").uncheck().run()
    assert app.dataframe[0].value["Column"].tolist()[-1] == "other"
    upload(app, b"item\nsample")
    app.checkbox(key="use_sales").check().run()
    assert app.error and not app.metric
    app.checkbox(key="use_sales").uncheck().run()
    assert not app.error and app.dataframe[0].value["Column"].tolist() == ["item"]


def test_excel_is_only_parsed_once_per_upload(app, monkeypatch):
    calls = []
    original = profile_view.read_table

    def counted(data, name):
        calls.append(name)
        return original(data, name)

    monkeypatch.setattr(profile_view, "read_table", counted)
    data = Path("tests/fixtures/sales.xls").read_bytes()
    app.file_uploader[0].upload("sales.xls", data, "application/vnd.ms-excel").run()
    assert app.warning
    app.selectbox[0].set_value("status").run()
    app.button[0].click().run()
    app.checkbox(key="use_sales").check().run()
    assert not app.exception and app.metric[1].value == "145 RUB"
    assert calls == ["sales.xls"]


def test_preview_is_limited_and_switching_columns_hides_values(app):
    upload(app, b"number,empty\n" + b"7,\n" * 8)
    next(box for box in app.checkbox if box.label.startswith("Preview")).check().run()
    assert len(app.dataframe[1].value) == 5
    app.selectbox[0].set_value("empty").run()
    assert len(app.dataframe) == 1
    next(box for box in app.checkbox if box.label.startswith("Preview")).check().run()
    assert any("column is empty" in c.value for c in app.caption)
