"""Every published decision log needs an offline replay in the advertised selection."""

from pathlib import Path

import pytest


@pytest.mark.replay
def test_replay_covers_every_archived_log(request):
    config = request.config
    if config.args != config.getini("testpaths") or any(
        config.getoption(option) not in ("", "replay") for option in ("keyword", "markexpr")
    ):
        pytest.skip("The archive inventory requires the full suite, -m replay or -k replay.")

    covered = {
        path
        for item in request.session.items
        for marker in item.iter_markers("replay")
        for path in marker.args
    }
    # scores.jsonl is derived from predictions.jsonl and checked by the same replay.
    logs = {p for p in Path("evals/reports").rglob("*.jsonl") if p.name != "scores.jsonl"}
    assert covered == logs
