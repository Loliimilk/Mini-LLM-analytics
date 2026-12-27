"""Reproduce the prompt experiment on development data only, without provider calls."""

import json
from pathlib import Path

import pytest

from mini_llm_analytics.category_eval import assess
from mini_llm_analytics.config import Settings
from mini_llm_analytics.general_eval import BUSINESS_PROMPTS, digest, prepare
from mini_llm_analytics.general_score import Prediction, score

ROOT = Path("evals/reports/business-prompts-2026-12-27")
PREVIOUS = ROOT.parent / "business-v1-2026-12-27"
PROBES = ["d01-plain", "d04-conversational", "d06-plain", "d10-plain"]


def prompt_hash(path):
    return digest(path.read_text(encoding="utf-8").rstrip("\n"))


@pytest.mark.replay(ROOT / "dev-raw/predictions.jsonl", ROOT / "dev-confirmed/predictions.jsonl")
def test_replay_prompt_comparison():
    for context in ("raw", "confirmed"):
        pair = []
        for root, variant in ((PREVIOUS, "baseline"), (ROOT, "candidate")):
            folder = root / f"dev-{context}"
            meta = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
            assert meta.pop("prompt_sha256") == prompt_hash(BUSINESS_PROMPTS[variant])
            # Only the collector and the optional planner argument changed in this path.
            for module in ("table_planner.py", "general_eval.py"):
                meta["source_sha256"].pop(module)
            meta.pop("started_utc")
            pair.append(meta)
            audit = assess(folder)
            assert audit["context"] == context and audit["split"] == "dev"
            assert audit["natural"]["questions"] == 24
            assert audit["technical"]["questions"] == 12
            if variant == "candidate":
                saved = (folder / "suggestions.json").read_text(encoding="utf-8")
                assert saved == json.dumps(audit, indent=2, default=str) + "\n"
        assert pair[0] == pair[1]


@pytest.mark.replay(ROOT / "probes.jsonl", ROOT / "repeats.jsonl", ROOT / "guarded.jsonl")
def test_replay_development_probes_and_repeats():
    trials, inputs = prepare(
        "dev", Settings("http://127.0.0.1", "offline", ""), context="confirmed"
    )
    cases = {t.reference["id"]: t for t in trials}
    hashes = {
        "compact": prompt_hash(ROOT / "compact.txt"),
        "guarded": prompt_hash(ROOT / "guarded.txt"),
        "example": prompt_hash(BUSINESS_PROMPTS["candidate"]),
    }
    for name, variants, rounds, ids in (
        ("probes", ["compact", "example"], 1, PROBES),
        ("repeats", ["example"], 2, PROBES),
        (
            "guarded",
            ["guarded"],
            1,
            ["d01-plain", "d02-plain", "d04-conversational", "d10-plain", "d11-plain", "d12-plain"],
        ),
    ):
        rows = (ROOT / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
        expected = [(v, n, k) for v in variants for n in range(1, rounds + 1) for k in ids]
        for line, (variant, n, case) in zip(rows, expected, strict=True):
            record = json.loads(line)
            pred = Prediction.model_validate(record["prediction"])
            assert (record["variant"], record["round"], pred.id) == (variant, n, case)
            assert record["context"] == "confirmed"
            assert record["prompt_sha256"] == hashes[variant]
            assert record["input_sha256"] == inputs["inputs_sha256"][case]
            assert score(cases[case], pred)["correct"] is record["correct"]
