"""Replay general planner decisions offline against the committed reference answers."""

import argparse
import json
import math
from collections import Counter
from datetime import date
from pathlib import Path
from statistics import median
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from mini_llm_analytics.config import Settings
from mini_llm_analytics.evaluation import estimate_usd
from mini_llm_analytics.general_eval import CONTEXTS, Trial, digest, prepare
from mini_llm_analytics.planner import Usage
from mini_llm_analytics.schemas import TablePlan
from mini_llm_analytics.table_executor import execute_table, validate_columns
from mini_llm_analytics.table_planner import Clarify, Decline

# Resolve the fixture's detailed rubric to the model's closed set of reasons.
REASONS = {
    "payment_scope": "scope",
    "year_basis": "date_field",
    "ticket_date_basis": "date_field",
    "vehicle_key": "identifier",
    "date_order": "date_order",
    "mixed_values": "column_type",
    "missing_sales_population": "missing_data",
    "missing_rating": "missing_data",
}
ERRORS = {"timeout", "provider_error", "invalid_response"}


class Prediction(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    id: str
    table: str
    status: Literal[
        "review", "clarify", "unsupported", "timeout", "provider_error", "invalid_response"
    ]
    reason: str | None
    plan: dict | None
    latency_ms: float = Field(ge=0)
    attempts: list[int | None] = Field(max_length=2)
    input_tokens: int | None = Field(ge=0)
    output_tokens: int | None = Field(ge=0)
    estimated_usd: float | None = Field(ge=0)


def expected_plan(trial: Trial) -> TablePlan:
    """Translate independent fixture predicates without consulting the predicted selection."""
    ref = trial.reference
    ids = {c.name: c.id for c in trial.table.columns}
    filters = [
        {**condition, "column": ids[condition["column"]]} for condition in ref.get("filters", [])
    ]
    for key, value in ref.get("where", {}).items():
        col = ids[key]
        if isinstance(value, dict):
            year = value["year"]
            filters.extend(
                [
                    dict(column=col, operator="gte", value=f"{year}-01-01"),
                    dict(column=col, operator="lt", value=f"{year + 1}-01-01"),
                ]
            )
        elif value is None:
            filters.append(dict(column=col, operator="is_missing"))
        else:
            filters.append(dict(column=col, operator="eq", value=value))
    return TablePlan.model_validate(
        {
            "revision": trial.table.revision,
            "operation": ref["op"],
            "column": ids[ref["column"]] if "column" in ref else None,
            "group_by": {"column": ids[ref["group_by"]]} if "group_by" in ref else None,
            "filters": filters,
        }
    )


def signature(trial: Trial, plan: TablePlan) -> tuple:
    """Compare typed predicates, independent of order and date boundary notation."""
    shared = {field.id for field in trial.request.columns}
    columns = {c.id: c for c in trial.table.columns if c.id in shared}
    conditions = set()
    for op, col, value in validate_columns(plan, columns):
        if value is not None and col.reading.kind in {"year", "date"}:
            n = value.toordinal() if isinstance(value, date) else value
            if op in ("eq", "gte", "gt"):
                conditions.add((col.id, "gte", n + (op == "gt")))
            if op in ("eq", "lte", "lt"):
                conditions.add((col.id, "lt", n + (op != "lt")))
        else:
            conditions.add((col.id, op, value))
    if "family" in trial.reference:
        # A comparison already excludes blanks. Preserve the archived rubric for older runs.
        compared = {key for key, _, operand in conditions if operand is not None}
        conditions.difference_update((key, "is_present", None) for key in compared)
    return plan.operation, plan.column, plan.group_by, conditions


def score(trial: Trial, pred: Prediction) -> dict:
    ref = trial.reference
    if (pred.id, pred.table) != (ref["id"], ref["table"]):
        raise ValueError("Unexpected prediction ID or profile")
    numeric = "op" in ref
    expected = ref.get("status", "success")
    outcome = pred.status
    plan_ok = answer_ok = evidence_ok = False if numeric else None
    observed = None
    if pred.status == "review":
        if pred.reason is not None or pred.plan is None or "revision" in pred.plan:
            raise ValueError("Expected an unbound calculation")
        plan = TablePlan.model_validate({**pred.plan, "revision": trial.table.revision})
        actual = signature(trial, plan)
        result = execute_table(trial.table, plan)
        outcome = result.status
        value = {g.key: g.value for g in result.groups} if plan.group_by else result.value
        # A wrong grouping can produce dates or decimals, which JSON forbids as object keys.
        observed = {
            "value": (
                [{"key": g.key, "value": g.value} for g in result.groups]
                if any(not isinstance(g.key, str) for g in result.groups)
                else value
            ),
            "unit": result.unit,
            "rows": list(result.row_numbers),
            "excluded": list(result.excluded_rows),
        }
        if numeric:
            plan_ok = actual == signature(trial, expected_plan(trial))
            answer_ok = (
                outcome == expected and value == ref.get("value") and result.unit == ref.get("unit")
            )
            evidence_ok = observed["rows"] == ref["rows"] and observed["excluded"] == ref.get(
                "excluded", []
            )
    elif pred.plan is not None:
        raise ValueError("A nonnumeric decision cannot carry a plan")
    elif pred.status in ERRORS:
        if pred.reason is not None:
            raise ValueError("Unexpected reason for a technical failure")
    else:
        decision = Clarify if pred.status == "clarify" else Decline
        decision.model_validate({"operation": pred.status, "reason": pred.reason})
        if pred.status == "clarify":
            outcome = "clarification_required"
    correct = (
        (plan_ok and answer_ok and evidence_ok)
        if numeric
        else (expected == outcome and pred.reason == REASONS.get(ref["reason"], ref["reason"]))
    )
    return {
        "id": pred.id,
        "table": pred.table,
        **({k: ref[k] for k in ("family", "phrasing")} if "family" in ref else {}),
        "expected": expected,
        "outcome": outcome,
        "observed": observed,
        "plan_ok": plan_ok,
        "answer_ok": answer_ok,
        "evidence_ok": evidence_ok,
        "correct": correct,
    }


def summarize(pairs: list[tuple[Prediction, dict]]) -> dict:
    times = sorted(p.latency_ms for p, _ in pairs)
    scored = [s for _, s in pairs]
    numeric = [s for s in scored if s["plan_ok"] is not None]

    def total(field):
        values = [getattr(p, field) for p, _ in pairs]
        return None if None in values else sum(values)

    def category(label):
        group = [s for s in scored if s["expected"] == label]
        return {"correct": sum(s["correct"] for s in group), "questions": len(group)}

    return {
        "questions": len(scored),
        "correct": sum(s["correct"] for s in scored),
        "numeric_questions": len(numeric),
        "correct_plans": sum(s["plan_ok"] for s in numeric),
        "correct_answers": sum(s["answer_ok"] for s in numeric),
        "correct_selections": sum(s["evidence_ok"] for s in numeric),
        "clarifications": category("clarification_required"),
        "refusals": category("unsupported"),
        "technical_failures": sum(p.status in ERRORS for p, _ in pairs),
        "outcomes": dict(Counter(s["outcome"] for s in scored)),
        "failed_ids": [s["id"] for s in scored if not s["correct"]],
        "latency_p50_ms": median(times),
        "latency_p95_ms": times[math.ceil(0.95 * len(times)) - 1],
        "http_attempts": sum(len(p.attempts) for p, _ in pairs),
        "input_tokens": total("input_tokens"),
        "output_tokens": total("output_tokens"),
        "estimated_usd": total("estimated_usd"),
    }


def business_metrics(pairs: list[tuple[Prediction, dict]]) -> dict:
    """Keep control questions out of natural-language results and count each family once."""
    families: dict[str, dict[str, bool]] = {}
    styles = {}
    for pred, row in pairs:
        style = row["phrasing"]
        families.setdefault(row["family"], {})[style] = row["correct"]
        styles.setdefault(style, []).append((pred, row))

    def both(results):
        return results["plain"] and results["conversational"]

    natural = [pair for pair in pairs if pair[1]["phrasing"] != "technical"]
    return {
        "natural": summarize(natural),
        "by_phrasing": {style: summarize(group) for style, group in styles.items()},
        "families": {
            "total": len(families),
            "both_natural_correct": sum(both(v) for v in families.values()),
            "all_correct": sum(all(v.values()) for v in families.values()),
            "technical_passed_natural_missed": [
                k for k, v in families.items() if v.get("technical") and not both(v)
            ],
        },
        "false_refusals": [
            p.id for p, s in pairs if p.status == "unsupported" and s["plan_ok"] is not None
        ],
        "incorrect_proposals": [
            p.id for p, s in pairs if p.status == "review" and not s["correct"]
        ],
    }


def score_predictions(
    folder: Path, manifest: dict, trials: list[Trial], fingerprints: dict
) -> tuple[list[tuple[Prediction, dict]], str]:
    """Validate a complete recorded run before sharing its results across reports."""
    if any(manifest.get(key) != expected for key, expected in fingerprints.items()):
        raise ValueError("Evaluation inputs have changed")
    raw = (folder / "predictions.jsonl").read_text(encoding="utf-8")
    lines = raw.splitlines()
    if len(lines) != len(trials) or len(lines) != manifest["questions"]:
        raise ValueError("Incomplete evaluation")
    pairs = []
    for trial, line in zip(trials, lines, strict=True):
        pred = Prediction.model_validate_json(line)
        usage = Usage(pred.attempts, pred.input_tokens, pred.output_tokens)
        if pred.estimated_usd != estimate_usd(usage, manifest["usd_per_million_input_output"]):
            raise ValueError("Inconsistent cost estimate")
        pairs.append((pred, score(trial, pred)))
    return pairs, digest(raw)


def replay(folder: Path) -> tuple[list[dict], dict]:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    context = manifest.get("context")
    if "suite" in manifest or "context" in manifest:
        if manifest.get("suite") != "business-v1" or context not in CONTEXTS:
            raise ValueError("Invalid evaluation suite or context")
    trials, fingerprints = prepare(
        manifest["split"], Settings("http://127.0.0.1", "offline", ""), context=context
    )
    pairs, checksum = score_predictions(folder, manifest, trials, fingerprints)
    summary = {
        "split": manifest["split"],
        "predictions_sha256": checksum,
        "overall": summarize(pairs),
        "by_profile": {
            name: summarize([(p, s) for p, s in pairs if p.table == name])
            for name in sorted({p.table for p, _ in pairs})
        },
    }
    if context:
        summary.update(suite=manifest["suite"], context=context, **business_metrics(pairs))
    return [s for _, s in pairs], summary


def report(folder: Path, *, write: bool = False) -> dict:
    rows, summary = replay(folder)
    files = {
        "scores.jsonl": "".join(json.dumps(s, default=str) + "\n" for s in rows),
        "summary.json": json.dumps(summary, indent=2) + "\n",
    }
    for name, text in files.items():
        path = folder / name
        if write and not path.exists():
            with path.open("x", encoding="utf-8") as file:
                file.write(text)
        elif path.read_text(encoding="utf-8") != text:
            raise ValueError(f"Replay differs from {name}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--write",
        action="store_true",
        help="Create missing score files without overwriting existing results",
    )
    args = parser.parse_args()
    print(json.dumps(report(args.folder, write=args.write), indent=2))


if __name__ == "__main__":
    main()
