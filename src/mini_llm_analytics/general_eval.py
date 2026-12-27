"""Collect general planner decisions on the repository's synthetic evaluation splits."""

import argparse
import json
import math
import platform
from collections.abc import Iterator
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from decimal import Decimal
from functools import partial
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from typing import Literal

from mini_llm_analytics.config import Settings, load_settings
from mini_llm_analytics.evaluation import RUNS, estimate_usd
from mini_llm_analytics.loader import read_table
from mini_llm_analytics.planner import PlannerError, Usage
from mini_llm_analytics.profiler import Reading, TableProfile, profile_table
from mini_llm_analytics.table_planner import SYSTEM, Decision, PlanRequest, model_input, propose

ROOT = Path("evals/general")
BUSINESS_ROOT = Path("evals/business-v1")
SPLITS = ("dev", "check")
Split = Literal["dev", "check"]
CONTEXTS = ("raw", "confirmed")
Context = Literal["raw", "confirmed"]
BUSINESS_PROMPTS = {
    "baseline": Path("evals/reports/general-2026-12-25/prompt.txt"),
    "candidate": BUSINESS_ROOT / "candidate.txt",
}


@dataclass(frozen=True)
class Trial:
    reference: dict
    table: TableProfile
    request: PlanRequest


def digest(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def fixture(profile: dict, *, context: Context | None = None) -> TableProfile:
    """Keep automatic inference intact for raw uploads, otherwise apply owner settings."""
    root = BUSINESS_ROOT if context else ROOT
    path = (root / profile["file"]).resolve()
    if path.parent != root.resolve() and (
        context or path != (ROOT.parent / "datasets/extension_sales.csv").resolve()
    ):
        raise ValueError("Unexpected evaluation input")
    table = profile_table(read_table(path.read_bytes(), path.name))
    if [c.name for c in table.columns] != list(profile["columns"]):
        raise ValueError("Fixture headers do not match the declared profile")
    if context == "raw":
        return table
    for col in table.columns:
        kind = profile["columns"][col.name]
        table = table.with_reading(col.id, next(r for r in Reading if r.kind == kind))
        if col.name in profile["units"]:
            table = table.with_unit(col.id, profile["units"][col.name])
    uncertain = profile.get("unconfirmed", [])
    return replace(
        table,
        columns=tuple(
            replace(c, confirmed=False) if c.name in uncertain else c for c in table.columns
        ),
    )


def references(text: str, split: Split, context: Context | None) -> Iterator[dict]:
    """Expand a family only after selecting the split. Each phrasing gets a fresh request."""
    styles = (
        ("plain", "conversational", "technical") if split == "dev" else ("plain", "conversational")
    )
    seen = set()
    for line in text.splitlines():
        ref = json.loads(line, parse_float=Decimal)
        if context is None:
            yield ref
            continue
        questions = ref.pop("questions")
        family = ref.pop("id")
        if not family or set(questions) != set(styles):
            raise ValueError("Invalid question family")
        if context == "raw" and ref.get("op") in ("sum", "average", "min", "max"):
            # The executor only attaches a measure's unit after owner confirmation.
            ref["unit"] = None
        for style in styles:
            question = questions[style].strip()
            if not question or question.casefold() in seen:
                raise ValueError("Empty or repeated question")
            seen.add(question.casefold())
            yield dict(
                ref, id=f"{family}-{style}", family=family, phrasing=style, question=question
            )


def prepare(
    split: Split, settings: Settings, *, context: Context | None = None
) -> tuple[list[Trial], dict]:
    """Build and validate every approved input before the first provider call."""
    if split not in SPLITS:
        raise ValueError("Unknown split")
    if context is not None and context not in CONTEXTS:
        raise ValueError("Unknown business evaluation context")
    root = BUSINESS_ROOT if context else ROOT
    profiles = json.loads((root / "profiles.json").read_text(encoding="utf-8"))
    profiles = {k: v for k, v in profiles.items() if v["split"] == split}
    tables = {name: fixture(p, context=context) for name, p in profiles.items()}
    text = (root / f"{split}.jsonl").read_text(encoding="utf-8")
    inputs = {}
    trials = []
    for case in references(text, split, context):
        name = case["table"]
        if not case["id"] or case["id"] in inputs or name not in tables:
            raise ValueError("Invalid case ID or split")
        table = tables[name]
        profile = profiles[name]
        fields = {c.name: c for c in table.columns}
        request = PlanRequest(
            revision=table.revision,
            host=settings.host,
            model=settings.model,
            approved=True,
            question=case["question"],
            row_definition=None if context == "raw" else profile["row"],
            columns=[
                dict(id=fields[key].id, label=key, unit=fields[key].unit)
                for key in profile["share"]
            ],
        )
        payload = model_input(table, request)
        inputs[case["id"]] = digest(json.dumps(payload, ensure_ascii=False))
        trials.append(Trial(case, table, request))
    if not trials:
        raise ValueError("No evaluation cases")
    return trials, {
        **({"suite": "business-v1", "context": context} if context else {}),
        "cases_sha256": digest(text),
        "profiles_sha256": digest(json.dumps(profiles, sort_keys=True)),
        "tables_sha256": {
            name: digest((root / p["file"]).read_text(encoding="utf-8"))
            for name, p in profiles.items()
        },
        "inputs_sha256": inputs,
    }


def collect(
    split: Split,
    settings: Settings,
    rates: tuple[float, float] | None = None,
    *,
    context: Context | None = None,
    prompt: str | None = None,
) -> Path:
    if prompt is not None and (context is None or prompt not in BUSINESS_PROMPTS):
        raise ValueError("Select a business-v1 context and a known prompt")
    system = BUSINESS_PROMPTS[prompt].read_text(encoding="utf-8").rstrip("\n") if prompt else None
    trials, fingerprints = prepare(split, settings, context=context)
    suite = f"business-v1-{context}" if context else "general"
    return collect_trials(
        settings, trials, fingerprints, suite=suite, split=split, system=system, rates=rates
    )


def collect_trials(
    settings: Settings,
    trials: list[Trial],
    fingerprints: dict,
    *,
    suite: str,
    split: Split,
    system: str | None,
    rates: tuple[float, float] | None = None,
    extra_sources: tuple[str, ...] = (),
) -> Path:
    """Keep transport, error accounting and provenance identical across suites."""
    planner = propose if system is None else partial(propose, system=system)
    started = datetime.now(UTC)
    folder = RUNS / f"{started:%Y%m%dT%H%M%S%fZ}-{suite}-{split}"
    folder.mkdir(parents=True)
    metadata = {
        "started_utc": started.isoformat(),
        "split": split,
        "questions": len(trials),
        "model": settings.model,
        "local_endpoint": settings.local,
        "temperature": 0,
        "max_tokens": 768,
        "max_retries": 1,
        "reasoning_effort": "none"
        if settings.local and settings.model.lower().startswith("qwen3")
        else None,
        "python": platform.python_version(),
        "usd_per_million_input_output": rates,
        "prompt_sha256": digest(SYSTEM if system is None else system),
        "schema_sha256": digest(json.dumps(Decision.model_json_schema(), sort_keys=True)),
        "source_sha256": {
            name: digest(Path(__file__).with_name(name).read_text(encoding="utf-8"))
            for name in (
                "planner.py",
                "table_planner.py",
                "general_eval.py",
                "profiler.py",
                "table_executor.py",
                "schemas.py",
                *extra_sources,
            )
        },
        **fingerprints,
    }
    (folder / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(folder, flush=True)
    with (folder / "predictions.jsonl").open("x", encoding="utf-8") as log:
        for trial in trials:
            case = trial.reference
            usage = Usage()
            plan = reason = None
            start = perf_counter()
            try:
                reply = planner(trial.table, trial.request, settings, usage=usage)
                status, reason = reply.status, reply.reason
                if reply.plan:
                    plan = reply.plan.model_dump(mode="json", exclude={"revision"})
            except PlannerError as exc:
                status = str(exc)
                if status not in {"timeout", "invalid_response", "provider_error"}:
                    raise
            latency = round((perf_counter() - start) * 1000, 2)
            record = {
                "id": case["id"],
                "table": case["table"],
                "status": status,
                "reason": reason,
                "plan": plan,
                "latency_ms": latency,
                **asdict(usage),
                "estimated_usd": estimate_usd(usage, rates),
            }
            log.write(json.dumps(record) + "\n")
            log.flush()
            print(case["id"], status, latency, "ms", flush=True)
    return folder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument(
        "--business-v1", choices=CONTEXTS, help="Run the versioned business question suite"
    )
    parser.add_argument(
        "--business-prompt", choices=BUSINESS_PROMPTS, help="Use a frozen business-v1 prompt"
    )
    parser.add_argument("--allow-remote", action="store_true", help="Allow billable model calls")
    parser.add_argument("--usd-per-million", nargs=2, type=float, metavar=("INPUT", "OUTPUT"))
    args = parser.parse_args()
    if args.business_prompt and not args.business_v1:
        parser.error("--business-prompt requires --business-v1.")
    try:
        settings = load_settings()
    except ValueError as error:
        parser.error(str(error))
    if not settings.local and not args.allow_remote:
        parser.error("Remote evaluations require --allow-remote.")
    rates = args.usd_per_million
    if rates and any(not math.isfinite(rate) or rate < 0 for rate in rates):
        parser.error("Rates must be finite and non-negative.")
    collect(
        args.split,
        settings,
        tuple(rates) if rates else None,
        context=args.business_v1,
        prompt=args.business_prompt,
    )


if __name__ == "__main__":
    main()
