import { useState } from "react";
import { ChevronRight } from "lucide-react";
import { Filters, Grouping, Measure } from "./AnalysisControls";
import {
  cellLabel,
  columnName,
  filterLabel,
  fixedGroupColumn,
  titleFor,
} from "./analysis";
import type {
  CategoryCheck,
  Plan,
  Profile,
  Reason,
  ReviewedInput,
  Session,
  TextCheck,
} from "./api";
import { TextNotice } from "./TextNotice";
import { planKey } from "./history";
import r from "./planReview.module.css";
import q from "./question.module.css";
import s from "./workspace.module.css";

export const explanations: Record<Reason, string> = {
  date_field:
    "Which date or year should the filter use? Name the column and the period.",
  date_order:
    "The day and month could be reversed. In Review columns, check the preview and choose DD/MM/YYYY or MM/DD/YYYY before asking again.",
  identifier:
    "Which column identifies one item? Name it and specify whether to count rows or distinct values.",
  column_type:
    "Check the column type and any nonnumeric values in Review columns before calculating.",
  scope:
    "What should one row represent, and which records should be included? Specify the scope in your question.",
  missing_data:
    "The shared fields do not establish the requested fact. Check the available data and the population it covers.",
  operation:
    "This calculation is not supported. Try one measure with optional filters and one grouping.",
};

function checks(profile: Profile, plan: Plan) {
  const prompts: string[] = [];
  const target = profile.columns.find((c) => c.id === plan.column);
  if (plan.operation === "count_distinct" && target && !target.confirmed)
    prompts.push(
      "Count unique values in " + target.name + " and ignore blanks.",
    );
  const times = profile.columns.filter(
    (c) => c.kind === "year" || c.kind === "date",
  );
  if (times.length > 1) {
    const used = times.filter(
      (c) =>
        plan.group_by?.column === c.id ||
        plan.filters.some((f) => f.column === c.id),
    );
    if (used.length)
      prompts.push(
        "Use " +
          used.map((c) => c.name).join(" and ") +
          " for the time period.",
      );
  }
  return prompts;
}

type Editor = "Measure" | "Filters" | "Group by";

function ColumnDetails({
  profile,
  plan,
  sharedColumns,
}: {
  profile: Profile;
  plan: Plan;
  sharedColumns: ReviewedInput["columns"];
}) {
  const used = new Set([
    plan.column,
    plan.group_by?.column,
    ...plan.filters.map((f) => f.column),
  ]);
  const fields = profile.columns.filter((c) => used.has(c.id));
  if (!fields.length) return null;

  const labels = new Map(sharedColumns.map((c) => [c.id, c.label]));
  const confirmed = fields.filter((c) => c.confirmed).length;
  const inferred = fields.length - confirmed;
  const counts = [
    inferred && inferred + " inferred",
    confirmed && confirmed + " confirmed",
  ].filter(Boolean);
  return (
    <details className={r.types} open={fields.some((c) => !labels.has(c.id))}>
      <summary>
        <ChevronRight size={15} aria-hidden="true" />
        Column types ({counts.join(", ")})
      </summary>
      <dl>
        {fields.map((field) => {
          const label = labels.get(field.id);
          return (
            <div key={field.id}>
              <dt>
                <bdi>{field.name}</bdi>
                {!label ? (
                  <small>Local only</small>
                ) : label !== field.name ? (
                  <small>
                    Shared as <bdi>{label}</bdi>
                  </small>
                ) : null}
              </dt>
              <dd>
                {field.reading}, {field.confirmed ? "confirmed" : "inferred"}
              </dd>
            </div>
          );
        })}
      </dl>
    </details>
  );
}

function CategoryNotice({
  check,
  useLabel,
}: {
  check: CategoryCheck;
  useLabel: (value: string) => void;
}) {
  return (
    <div className={q.notice}>
      {check.status === "suggestion" ? (
        <>
          No exact match. The table uses different capitalization.
          <button type="button" onClick={() => useLabel(check.candidate)}>
            Use <bdi>{cellLabel(check.candidate)}</bdi>
          </button>
        </>
      ) : (
        <>
          {check.status === "ambiguous"
            ? "Several spellings exist, but none match exactly."
            : "No exact match in this column."}{" "}
          Edit the value in Filters or run as written for an empty result.
        </>
      )}
    </div>
  );
}

export function PlanReview({
  session,
  original,
  sharedColumns,
  categoryChecks = [],
  textChecks = [],
  apply,
  close,
}: {
  session: Session;
  original: Plan;
  sharedColumns: ReviewedInput["columns"];
  categoryChecks?: CategoryCheck[];
  textChecks?: TextCheck[];
  apply: (plan: Plan) => void;
  close: () => void;
}) {
  const [plan, setPlan] = useState(original);
  const [editor, setEditor] = useState<{
    name: Editor;
    filterIndex?: number;
  }>();
  const [confirmed, setConfirmed] = useState(false);
  const prompts = checks(session.profile, plan);
  const fixedGroup = fixedGroupColumn(plan);
  const edited = planKey(plan) !== planKey(original);
  function update(next: Plan) {
    setPlan(next);
    setConfirmed(false);
    setEditor(undefined);
  }
  if (editor) {
    const props = { session, plan, apply: update };
    return (
      <div className={q.editor}>
        <div className={s.split}>
          <h3>{editor.name}</h3>
          <button onClick={() => setEditor(undefined)}>Cancel edit</button>
        </div>
        {editor.name === "Measure" ? (
          <Measure {...props} />
        ) : editor.name === "Group by" ? (
          <Grouping {...props} />
        ) : (
          <Filters
            {...props}
            focusIndex={editor.filterIndex ?? 0}
            suggestValues={false}
          />
        )}
        <p className={q.hint}>
          Changes stay local. Review them before running.
        </p>
      </div>
    );
  }
  return (
    <>
      <div className={q.plan}>
        <div className={r.origin}>
          <span aria-live="polite">
            {edited ? "Edited locally" : "Model proposal"}
          </span>
          {edited && (
            <button className={q.restore} onClick={() => update(original)}>
              Restore model proposal
            </button>
          )}
        </div>
        <h3 dir="auto">{titleFor(session.profile, plan)}</h3>
        {plan.filters.length ? (
          <>
            {(plan.group_by || plan.filters.length > 1) && (
              <div className={q.hint}>
                {plan.group_by
                  ? "Match all filters before grouping."
                  : "Rows must match all filters."}
              </div>
            )}
            <ul aria-live="polite" className={r.filters}>
              {plan.filters.map((f, i) => {
                // Edits can shift filter indices. Only reuse checks for the same predicate.
                const matches = ({ index }: { index: number }) => {
                  const source = original.filters[index];
                  return (
                    source?.operator === "eq" &&
                    f.operator === "eq" &&
                    source.column === f.column &&
                    source.value === f.value
                  );
                };
                const check = categoryChecks.find(matches);
                const text = textChecks.find(matches);
                const useLabel = (value: string) =>
                  update({
                    ...plan,
                    filters: plan.filters.with(i, { ...f, value }),
                  });
                return (
                  <li key={i}>
                    <bdi>{filterLabel(session.profile, f)}</bdi>
                    {check && (
                      <CategoryNotice check={check} useLabel={useLabel} />
                    )}
                    {text && typeof f.value === "string" && (
                      <TextNotice
                        key={JSON.stringify([plan.revision, f.column, f.value])}
                        session={session}
                        status={text.status}
                        column={f.column}
                        value={f.value}
                        useLabel={useLabel}
                        edit={() =>
                          setEditor({ name: "Filters", filterIndex: i })
                        }
                      />
                    )}
                  </li>
                );
              })}
            </ul>
          </>
        ) : (
          <p>All rows</p>
        )}
        {fixedGroup && (
          <p className={q.hint} aria-live="polite">
            At most one group can match. Check the{" "}
            <bdi>{columnName(session.profile, fixedGroup)}</bdi> filter.
          </p>
        )}
        <ColumnDetails
          profile={session.profile}
          plan={plan}
          sharedColumns={sharedColumns}
        />
        <div className={q.edits}>
          {(["Measure", "Filters", "Group by"] as const).map((name) => (
            <button key={name} onClick={() => setEditor({ name })}>
              {name}
            </button>
          ))}
        </div>
        {prompts.length > 0 && (
          <label className={q.confirm}>
            <input
              type="checkbox"
              checked={confirmed}
              onChange={(e) => setConfirmed(e.target.checked)}
            />
            <span>{prompts.join(" ")}</span>
          </label>
        )}
      </div>
      <div className={s.split + " " + q.actions}>
        <button onClick={close}>Edit question</button>
        <button
          className={s.primary}
          disabled={prompts.length > 0 && !confirmed}
          onClick={() => apply(plan)}
        >
          Run calculation
        </button>
      </div>
    </>
  );
}
