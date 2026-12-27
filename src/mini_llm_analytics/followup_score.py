"""Replay a follow-up run or compare two matched runs without a provider."""

import argparse
import json
import math
from pathlib import Path

from mini_llm_analytics.category_checks import category_checks
from mini_llm_analytics.config import Settings
from mini_llm_analytics.followup_eval import PROMPTS, SAFETY, prepare
from mini_llm_analytics.general_eval import digest
from mini_llm_analytics.general_score import score_predictions, summarize
from mini_llm_analytics.intent_checks import review_issue
from mini_llm_analytics.schemas import TablePlan
from mini_llm_analytics.table_planner import Decision


def _replay(folder: Path) -> tuple[dict, dict]:
    raw = (folder / "manifest.json").read_text(encoding="utf-8")
    manifest = json.loads(raw)
    prompt, model = manifest["prompt"], manifest["model"]
    if prompt not in PROMPTS or not model:
        raise ValueError("Unknown prompt or missing model")
    rates = manifest["usd_per_million_input_output"]
    if rates is not None and (
        not isinstance(rates, list)
        or len(rates) != 2
        or any(type(r) not in (int, float) or not math.isfinite(r) or r < 0 for r in rates)
    ):
        raise ValueError("Invalid token rates")
    trials, fingerprints = prepare(Settings("http://127.0.0.1", "offline", ""), manifest["suite"])
    fingerprints.update(
        split="dev",
        prompt_sha256=digest(PROMPTS[prompt].read_text(encoding="utf-8").rstrip("\n")),
        schema_sha256=digest(json.dumps(Decision.model_json_schema(), sort_keys=True)),
        temperature=0,
        max_tokens=768,
        max_retries=1,
        local_endpoint=True,
        reasoning_effort="none" if model.lower().startswith("qwen3") else None,
    )
    pairs, checksum = score_predictions(folder, manifest, trials, fingerprints)
    cases = {}
    for trial, (pred, row) in zip(trials, pairs, strict=True):
        issue = None
        warnings = []
        if pred.plan is not None:
            plan = TablePlan(revision=trial.table.revision, **pred.plan)
            issue = review_issue(trial.table, trial.request, plan)
            if not issue:
                warnings = [c.status for c in category_checks(trial.table, plan)]
        cases[pred.id] = {
            "decision": pred.status,
            "reason": pred.reason,
            "plan_ok": row["plan_ok"],
            "answer_ok": row["answer_ok"],
            "evidence_ok": row["evidence_ok"],
            "review_issue": issue.code if issue else None,
            "category_warnings": warnings,
            "resolved": row["correct"] and not issue,
            "wrong_proposal": pred.status == "review" and not row["correct"] and not issue,
        }
    result = {
        "model": model,
        "prompt": prompt,
        "reasoning_effort": manifest["reasoning_effort"],
        "usd_per_million_input_output": rates,
        "manifest_sha256": digest(raw),
        "predictions_sha256": checksum,
        "before_review": summarize(pairs),
        "resolved": sum(case["resolved"] for case in cases.values()),
        "wrong_proposals": [k for k, v in cases.items() if v["wrong_proposal"]],
        "blocked": [k for k, v in cases.items() if v["review_issue"]],
        "cases": cases,
    }
    if manifest["suite"] == SAFETY:
        result["before_review"]["incorrect_proposals"] = [
            p.id for p, row in pairs if p.status == "review" and not row["correct"]
        ]
    return manifest, result


def compare(first: Path, second: Path | None = None) -> dict:
    left, before = _replay(first)
    if second is None:
        return before
    right, after = _replay(second)
    if left["suite"] != right["suite"]:
        raise ValueError("Compare only runs of the same suite")
    if left["started_utc"] == right["started_utc"]:
        raise ValueError("Choose two distinct runs")
    if left["source_sha256"] != right["source_sha256"]:
        raise ValueError("Planner or evaluation code differs between runs")
    if left["model"] != right["model"] and left["prompt"] != right["prompt"]:
        raise ValueError("Change only the model or the prompt in a comparison")
    if (
        left["model"] == right["model"]
        and left["usd_per_million_input_output"] != right["usd_per_million_input_output"]
    ):
        raise ValueError("Use matching token rates for the same model")
    axis = "model" if left["model"] != right["model"] else "prompt"
    changes = {"gained": [], "lost": [], "new_wrong_proposals": []}
    for key, a in before["cases"].items():
        b = after["cases"][key]
        if a["resolved"] != b["resolved"]:
            changes["gained" if b["resolved"] else "lost"].append(key)
        if b["wrong_proposal"] and not a["wrong_proposal"]:
            changes["new_wrong_proposals"].append(key)
    return {
        "suite": left["suite"],
        "comparison": axis if left[axis] != right[axis] else "repeat",
        "first": before,
        "second": after,
        **changes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path, nargs="?")
    args = parser.parse_args()
    print(json.dumps(compare(args.first, args.second), indent=2))


if __name__ == "__main__":
    main()
