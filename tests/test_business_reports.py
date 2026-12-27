"""Replay both development baselines and verify comparability without a model."""

import json
from pathlib import Path

import pytest

from mini_llm_analytics.general_eval import digest
from mini_llm_analytics.general_score import report

ARCHIVE = Path("evals/reports/business-v1-2026-12-27")
PROTOCOL = ARCHIVE.parent / "general-2026-12-25"


@pytest.mark.replay(
    ARCHIVE / "dev-raw/predictions.jsonl", ARCHIVE / "dev-confirmed/predictions.jsonl"
)
def test_replay_business_baselines():
    prompt = (PROTOCOL / "prompt.txt").read_text(encoding="utf-8")
    schema = json.loads((PROTOCOL / "schema.json").read_text(encoding="utf-8"))
    settings, inputs = {}, {}
    for context in ("raw", "confirmed"):
        folder = ARCHIVE / f"dev-{context}"
        meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        assert meta["prompt_sha256"] == digest(prompt)
        assert meta["schema_sha256"] == digest(json.dumps(schema, sort_keys=True))
        assert meta["context"] == context
        inputs[context] = meta["inputs_sha256"]
        settings[context] = {
            k: v for k, v in meta.items() if k not in {"context", "started_utc", "inputs_sha256"}
        }
        summary = report(folder)
        assert summary["suite"] == "business-v1" and summary["split"] == "dev"
        assert summary["overall"]["questions"] == 36
        assert summary["natural"]["questions"] == 24
        assert summary["by_phrasing"]["technical"]["questions"] == 12
        assert summary["families"]["total"] == 12

    assert settings["raw"] == settings["confirmed"]
    assert inputs["raw"].keys() == inputs["confirmed"].keys()
    assert all(v != inputs["confirmed"][k] for k, v in inputs["raw"].items())
