import { useState } from "react";
import type {
  LimitOperator,
  Proposal,
  QuestionFocus,
  ReviewedInput,
} from "./api";
import { comparisons, isDecimal } from "./analysis";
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
  threshold: "threshold",
};

const limits: Record<LimitOperator, string> = {
  gt: "more than",
  gte: "at least",
  lt: "less than",
  lte: "at most",
};

function limitHint(operator: LimitOperator | "", value: string) {
  if (value && !isDecimal(value.trim()))
    return "Use a decimal point and no thousands separators.";
  if (!operator || !value) return "Choose whether the limit itself counts.";
  const included = operator === "gte" || operator === "lte";
  return (
    "Values equal to " +
    value.trim() +
    (included ? " are included." : " are excluded.")
  );
}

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
    case "threshold":
      return (
        "Only include rows where " +
        label +
        " is " +
        limits[focus.operator] +
        " " +
        focus.value +
        "."
      );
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
  checkColumns?: boolean;
} {
  const issue = proposal.review_issue ?? proposal.reason;
  switch (issue) {
    case "date_order":
    case "column_type":
      return { message: explanations[issue], checkColumns: true };
    case "no_shared_date":
    case "date_field": {
      const fields = columns.filter(
        (c) => c.type === "date" || c.type === "year",
      );
      if (issue === "no_shared_date" || !fields.length)
        return {
          message:
            "No shared field is a date or year. Use Review fields to share one, or Review columns to check how the table was read.",
          checkColumns: true,
        };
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
    case "cutoff": {
      const fields = columns.filter((c) => c.type === "date");
      if (!fields.length)
        return {
          message:
            "A cutoff needs a full date. Use Review fields to share one, or Review columns to check its format.",
          checkColumns: true,
        };
      return {
        kind: issue,
        fields,
        message:
          "Which field must fall before the cutoff date? Specify any required status in your question.",
      };
    }
    case "filter":
      return {
        message:
          "The proposed filters do not match the question. Edit the question to specify the fields, exact values and boundaries.",
      };
    case "threshold": {
      const fields = columns.filter((c) => c.type === "number");
      return {
        kind: issue,
        fields,
        message: !fields.length
          ? "No numeric field is shared. Use Review fields to select one or edit the question."
          : proposal.attempts
            ? "The proposed limit did not match your rule. Use Review fields to retry or change the rule below."
            : "Which rows qualify? Set a limit for each row.",
      };
    }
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
  reviewColumns,
}: {
  proposal: Proposal;
  columns: Fields;
  choices: QuestionFocus[];
  withheld: boolean;
  review: (focus: QuestionFocus) => void;
  reviewColumns: () => void;
}) {
  const { kind, message, fields, checkColumns } = promptFor(proposal, columns);
  const previous = kind && choices.find((c) => groups[c.kind] === groups[kind]);
  const limit = previous?.kind === "threshold" ? previous : undefined;
  const [field, setField] = useState(limit?.column ?? "");
  const [value, setValue] = useState(limit?.value ?? "");
  const [operator, setOperator] = useState<LimitOperator | "">(
    limit?.operator ?? "",
  );
  const selected = fields?.find((c) => c.id === field);
  const literal = kind === "cutoff" || kind === "status";
  const numeric = kind === "threshold";
  const validLimit = isDecimal(value.trim());
  const unchanged =
    previous &&
    previous.kind !== "rows" &&
    previous.kind === kind &&
    previous.column === field &&
    (previous.kind !== "threshold" || previous.operator === operator) &&
    (!("value" in previous) || previous.value === value.trim());
  const canChoose =
    selected &&
    (!literal || value.trim()) &&
    (!numeric || (operator && validLimit)) &&
    !unchanged;
  function choose() {
    if (!canChoose || !selected || !kind) return;
    if (kind === "threshold") {
      if (operator)
        review({ kind, column: selected.id, operator, value: value.trim() });
    } else if (kind === "cutoff" || kind === "status") {
      if (value.trim())
        review({ kind, column: selected.id, value: value.trim() });
    } else {
      review({ kind, column: selected.id });
    }
  }
  return (
    <>
      <p role="status">{message}</p>
      {checkColumns && (
        <button className={s.option} onClick={reviewColumns}>
          Review columns
        </button>
      )}
      {previous && !numeric && (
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
          {numeric && (
            <>
              <div className={q.limit}>
                <label>
                  Comparison
                  <select
                    value={operator}
                    onChange={(e) =>
                      setOperator(e.target.value as LimitOperator | "")
                    }
                  >
                    <option value="">Choose a rule</option>
                    {(Object.keys(limits) as LimitOperator[]).map((op) => (
                      <option key={op} value={op}>
                        {comparisons[op]} {limits[op]}
                      </option>
                    ))}
                  </select>
                </label>
                <label>
                  Limit
                  <input
                    type="text"
                    inputMode="decimal"
                    autoComplete="off"
                    maxLength={500}
                    value={value}
                    aria-invalid={!!value && !validLimit}
                    aria-describedby="limit-help"
                    onChange={(e) => setValue(e.target.value)}
                  />
                </label>
              </div>
              <div id="limit-help" className={q.hint} aria-live="polite">
                {limitHint(operator, value)}
              </div>
            </>
          )}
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
      {kind && !numeric && (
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
