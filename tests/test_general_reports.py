"""Verify the frozen multi-table experiment without contacting the provider."""

import json
from pathlib import Path

import pytest

from mini_llm_analytics.config import Settings
from mini_llm_analytics.general_eval import digest, prepare
from mini_llm_analytics.general_score import Prediction, report, score

ARCHIVE = Path("evals/reports/general-2026-12-25")


@pytest.mark.replay(ARCHIVE / "dev/predictions.jsonl", ARCHIVE / "check/predictions.jsonl")
def test_replay_general_reports():
    prompt = (ARCHIVE / "prompt.txt").read_text(encoding="utf-8")
    schema = json.loads((ARCHIVE / "schema.json").read_text(encoding="utf-8"))
    settings = {}
    for split, size in (("dev", 20), ("check", 13)):
        folder = ARCHIVE / split
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["split"] == split
        assert manifest["prompt_sha256"] == digest(prompt)
        assert manifest["schema_sha256"] == digest(json.dumps(schema, sort_keys=True))
        settings[split] = {
            field: manifest[field]
            for field in (
                "model",
                "local_endpoint",
                "python",
                "temperature",
                "max_tokens",
                "max_retries",
                "reasoning_effort",
                "source_sha256",
                "usd_per_million_input_output",
            )
        }
        summary = report(folder)
        assert summary["overall"]["questions"] == size
        assert sum(p["questions"] for p in summary["by_profile"].values()) == size
    assert settings["dev"] == settings["check"]


@pytest.mark.replay
def test_post_hoc_redundant_presence_check():
    """Audit the original rubric separately. Never rewrite its reported scores."""
    for split in ("dev", "check"):
        trials, _ = prepare(split, Settings("http://127.0.0.1", "offline", ""))
        raw = (ARCHIVE / split / "predictions.jsonl").read_text(encoding="utf-8")
        changed = []
        for trial, line in zip(trials, raw.splitlines(), strict=True):
            prediction = Prediction.model_validate_json(line)
            if not prediction.plan:
                continue
            before = score(trial, prediction)
            filters = prediction.plan["filters"]
            # Every comparison in the executor already requires a nonblank operand.
            required = {
                f["column"] for f in filters if f["operator"] not in ("is_present", "is_missing")
            }
            reduced = [
                f for f in filters if f["operator"] != "is_present" or f["column"] not in required
            ]
            if len(reduced) == len(filters):
                continue
            plan = {**prediction.plan, "filters": reduced}
            after = score(trial, prediction.model_copy(update={"plan": plan}))
            assert before["observed"] == after["observed"]
            if before["correct"] != after["correct"]:
                assert after["correct"]
                changed.append(prediction.id)
        assert changed == (["t02"] if split == "check" else [])
