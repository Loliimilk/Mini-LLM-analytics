import { useState } from "react";
import type { Proposal, QuestionFocus, ReviewedInput } from "./api";
import { explanations } from "./PlanReview";
import q from "./question.module.css";
import s from "./workspace.module.css";

type Fields = ReviewedInput["columns"];

const groups = {
  measure: "calculation",
  identifier: "calculation",
  rows: "calculation",
  date_field: "period",
  cutoff: "period",
  status: "status",
};

export function withClarification(
  choices: QuestionFocus[],
  next: QuestionFocus,
) {
  return [
    ...choices.filter((choice) => groups[choice.kind] !== groups[next.kind]),
    next,
  ];
}

// Rebuild the sentence from the approved alias on every change.
export function clarification(focus: QuestionFocus, columns: Fields) {
  if (focus.kind === "rows") return "Count rows.";
  const label = columns.find((c) => c.id === focus.column)?.label;
  if (!label) return;
  switch (focus.kind) {
    case "measure":
      return "Use " + label + " as the measure.";
    case "identifier":
      return "Count distinct values of " + label + ".";
    case "date_field":
      return "Use " + label + " for the time period.";
    case "status":
      return (
        "Only include rows where " +
        label +
        " is " +
        JSON.stringify(focus.value) +
        "."
      );
    case "cutoff":
      return (
        "Only include rows where " + label + " is before " + focus.value + "."
      );
  }
}

// Match the API's status token on the approved alias, including paymentStatus.
function isStatusLabel(label: string) {
  return label
    .replace(/([a-z])([A-Z])/g, "$1 $2")
    .toLowerCase()
    .split(/[^\p{L}\p{N}]+/u)
    .includes("status");
}

function promptFor(
  proposal: Proposal,
  columns: Fields,
): {
  kind?: Exclude<QuestionFocus["kind"], "rows">;
  fields?: Fields;
  message: string;
} {
  const issue = proposal.review_issue ?? proposal.reason;
  switch (issue) {
    case "date_field": {
      const fields = columns.filter(
        (c) => c.type === "date" || c.type === "year",
      );
      return {
        kind: issue,
        fields,
        message:
          "Which date or year do you mean?" +
          (fields.length === 2
            ? " Choose " + fields.map((c) => c.label).join(" or ") + "."
            : ""),
      };
    }
    case "identifier":
      return {
        kind: issue,
        fields: columns,
        message: "Count rows or distinct values of one field?",
      };
    case "cutoff":
      return {
        kind: issue,
        fields: columns.filter((c) => c.type === "date"),
        message:
          "Which field must fall before the cutoff date? Specify any required status in your question.",
      };
    case "filter":
      return {
        message:
          "The proposed filters do not match the question. Edit the question to specify the fields, exact values and boundaries.",
      };
    case "threshold":
      return {
        message:
          "What qualifies as large or long? Edit the question to give a field, a comparison and a limit, such as more than 7 days.",
      };
    case "grouping":
      return {
        message:
          "The proposed breakdown does not match your question. Check the grouping field or use Group by locally.",
      };
    case "status":
    case "scope":
      return {
        kind: "status",
        fields: columns.filter(
          (c) =>
            (c.type === "category" || c.type === "text") &&
            (issue !== "status" || isStatusLabel(c.label)),
        ),
        message:
          issue === "status"
            ? "Which status counts as overdue? Choose its exact value or edit the question to specify the rule."
            : "Which records should be included? Specify an exact value or edit the question to explain the rule.",
      };
    case "missing_measure":
      return {
        message:
          "The requested measure could not be identified in the shared fields. Use Review fields to add or accurately label the relevant column, or calculate locally.",
      };
    case "missing_data":
    case "measure":
      return {
        kind: "measure",
        fields: columns.filter((c) => c.type === "number"),
        message:
          issue === "measure"
            ? "Which field should be measured? Specify the calculation in your question."
            : "The requested measure is unclear from the shared fields. Choose a field only if it represents the requested quantity.",
      };
    case "group_threshold":
      return {
        message:
          "Filters apply to individual rows. Filtering group totals is unavailable. Edit the question to request all group totals.",
      };
    default:
      return {
        message: issue
          ? explanations[issue]
          : "Specify the column, time period or records you mean.",
      };
  }
}

export function ClarifyQuestion({
  proposal,
  columns,
  choices,
  withheld,
  review,
}: {
  proposal: Proposal;
  columns: Fields;
  choices: QuestionFocus[];
  withheld: boolean;
  review: (focus: QuestionFocus) => void;
}) {
  const { kind, message, fields } = promptFor(proposal, columns);
  const [field, setField] = useState("");
  const [value, setValue] = useState("");
  const selected = fields?.find((c) => c.id === field);
  const literal = kind === "cutoff" || kind === "status";
  const previous = kind && choices.find((c) => groups[c.kind] === groups[kind]);
  const unchanged =
    previous &&
    previous.kind !== "rows" &&
    previous.kind === kind &&
    previous.column === field &&
    (!("value" in previous) || previous.value === value.trim());
  const canChoose = selected && (!literal || value.trim()) && !unchanged;
  function choose() {
    if (!selected || !kind) return;
    if (kind === "cutoff" || kind === "status") {
      if (value.trim())
        review({ kind, column: selected.id, value: value.trim() });
    } else {
      review({ kind, column: selected.id });
    }
  }
  return (
    <>
      <p role="status">{message}</p>
      {previous && (
        <p className={q.hint}>
          Your question already includes “{clarification(previous, columns)}”
          Choose a replacement or edit the question.
        </p>
      )}
      {kind && fields && fields.length > 0 && (
        <div className={q.clarify}>
          <label>
            Shared field
            <select
              value={field}
              onChange={(e) => {
                setField(e.target.value);
                setValue("");
              }}
            >
              <option value="">Choose a field</option>
              {fields.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.label}
                </option>
              ))}
            </select>
          </label>
          {literal && (
            <label>
              {kind === "cutoff" ? "Before (exclusive)" : "Exact value"}
              <input
                type={kind === "cutoff" ? "date" : "text"}
                value={value}
                autoComplete="off"
                maxLength={500}
                onChange={(e) => setValue(e.target.value)}
              />
            </label>
          )}
          <div className={q.edits}>
            <button
              className={s.primary}
              disabled={!canChoose}
              onClick={choose}
            >
              {kind === "identifier"
                ? "Count distinct values"
                : "Review clarification"}
            </button>
            {kind === "identifier" && (
              <button
                disabled={previous?.kind === "rows"}
                onClick={() => review({ kind: "rows" })}
              >
                Count rows
              </button>
            )}
          </div>
        </div>
      )}
      {kind && (
        <p className={q.hint}>
          {withheld &&
            "If a field is private, use Review fields to share it explicitly or keep it local. "}
          You can also close this window and use Measure, Group by and Filters
          locally.
        </p>
      )}
    </>
  );
}
