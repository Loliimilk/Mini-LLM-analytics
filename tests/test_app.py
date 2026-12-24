"""Exercise the Streamlit entry point without credentials or a running server."""

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_local_preview_without_agent(monkeypatch):
    for name in ("API_KEY", "API_URL", "MODEL", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    entry_point = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    app = AppTest.from_file(str(entry_point), default_timeout=15).run()
    assert not app.exception
    assert [metric.value for metric in app.metric] == ["100 of 100", "9,538,000 RUB"]
    assert len(app.dataframe[0].value) == 100

    app.radio[0].set_value("Paid").run()
    assert not app.exception
    assert [metric.value for metric in app.metric] == ["86 of 100", "8,129,000 RUB"]
    visible = app.dataframe[0].value
    assert len(visible) == 86
    assert set(visible["status"]) == {"Paid"}
    assert "agent" not in sys.modules
    assert "experiments.legacy_agent.agent" not in sys.modules
    assert "langchain_experimental" not in sys.modules
