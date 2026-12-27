import { useEffect, useId, useRef, useState } from "react";
import { Calculator, ChevronDown, Layers, ListFilter, X } from "lucide-react";
import {
  calculate,
  type Column,
  type Operation,
  type Operator,
  type Plan,
  type Session,
} from "./api";
import {
  basePlan,
  cellLabel,
  filterLabel,
  comparisons,
  conditionFor,
  eligible,
  hasMarkedSpaces,
  isTextColumn,
  maxFilters,
  measures,
  operators,
  textLiteral,
} from "./analysis";
import { Dialog } from "./Dialog";
import s from "./workspace.module.css";
import a from "./analysis.module.css";

type Apply = (plan: Plan) => void;
interface Props {
  session: Session;
  plan: Plan;
  apply: Apply;
}

export function Measure({ session, plan, apply }: Props) {
  const { columns } = session.profile;
  const [op, setOp] = useState(plan.operation);
  const [column, setColumn] = useState(plan.column);
  const choices = eligible(columns, op);
  const target = choices.find((c) => c.id === column) ?? choices[0];
  return (
    <form
      className={s.filters}
      onSubmit={(e) => {
        e.preventDefault();
        apply({ ...plan, operation: op, column: target?.id });
      }}
    >
      <label>
        Calculation
        <select value={op} onChange={(e) => setOp(e.target.value as Operation)}>
          {(Object.keys(measures) as Operation[]).map((key) => (
            <option
              key={key}
              value={key}
              disabled={key !== "count_rows" && !eligible(columns, key).length}
            >
              {measures[key]}
            </option>
          ))}
        </select>
      </label>
      {target && (
        <label>
          Column
          <select value={target.id} onChange={(e) => setColumn(e.target.value)}>
            {choices.map((c) => (
              <option key={c.id} value={c.id}>
                {c.name}
              </option>
            ))}
          </select>
        </label>
      )}
      {!columns.some((c) => c.kind === "number") && (
        <small>To calculate amounts, review a numeric column first.</small>
      )}
      <button className={s.primary}>Apply</button>
    </form>
  );
}

export function Grouping({ session, plan, apply }: Props) {
  const [column, setColumn] = useState(plan.group_by?.column ?? "");
  const [year, setYear] = useState(plan.group_by?.interval === "year");
  const selected = session.profile.columns.find((c) => c.id === column);
  return (
    <form
      className={s.filters}
      onSubmit={(e) => {
        e.preventDefault();
        apply({
          ...plan,
          group_by: column
            ? { column, interval: year ? "year" : "value" }
            : undefined,
        });
      }}
    >
      <label>
        Column
        <select
          value={column}
          onChange={(e) => {
            setColumn(e.target.value);
            setYear(false);
          }}
        >
          <option value="">No grouping</option>
          {session.profile.columns.map((c) => (
            <option key={c.id} value={c.id}>
              {c.name}
            </option>
          ))}
        </select>
      </label>
      {selected?.kind === "date" && (
        <label>
          Interval
          <select
            value={year ? "year" : "value"}
            onChange={(e) => setYear(e.target.value === "year")}
          >
            <option value="value">Exact date</option>
            <option value="year">Year</option>
          </select>
        </label>
      )}
      <button className={s.primary}>Apply</button>
    </form>
  );
}

type Draft = { column: string; operator: Operator; input: string };
function empty(column: string): Draft {
  return { column, operator: "eq", input: "" };
}

function FilterValue({
  session,
  column,
  draft,
  suggestValues,
  change,
}: {
  session: Session;
  column: Column;
  draft: Draft;
  suggestValues: boolean;
  change: (value: string) => void;
}) {
  const [suggestions, setSuggestions] = useState<string[]>([]);
  const list = useId();
  const suggest =
    suggestValues &&
    draft.operator === "eq" &&
    isTextColumn(column) &&
    column.distinct > 0 &&
    column.distinct <= 100;
  useEffect(() => {
    if (!suggest) return;
    let active = true;
    // Query the full column so options are independent of the current row page.
    calculate(session, {
      ...basePlan(session.profile),
      group_by: { column: column.id },
    })
      .then(({ groups }) => {
        if (active)
          setSuggestions(
            groups.flatMap((g) =>
              typeof g.key === "string" && g.key.length <= 512 ? [g.key] : [],
            ),
          );
      })
      .catch(() => {
        if (active) setSuggestions([]);
      });
    return () => {
      active = false;
    };
  }, [column, session, suggest]);
  if (draft.operator === "is_missing" || draft.operator === "is_present")
    return null;
  const props = {
    "aria-label": "Filter value",
    value: draft.input,
    required: true,
  };
  if (column.kind === "boolean")
    return (
      <select {...props} onChange={(e) => change(e.target.value)}>
        <option value="">Choose…</option>
        <option>true</option>
        <option>false</option>
      </select>
    );
  return (
    <>
      <input
        {...props}
        type={column.kind === "date" ? "date" : "text"}
        list={suggest ? list : undefined}
        autoComplete="off"
        maxLength={512}
        placeholder={
          column.kind === "year"
            ? "YYYY"
            : column.kind === "number"
              ? "e.g. 12.50"
              : "Value"
        }
        onChange={(e) => change(e.target.value)}
      />
      {suggest && (
        <datalist id={list}>
          {suggestions.map((value) => (
            <option key={value} value={value} label={cellLabel(value)} />
          ))}
        </datalist>
      )}
    </>
  );
}

export function Filters({
  session,
  plan,
  apply,
  focusIndex,
  suggestValues = true,
}: Props & { focusIndex: number; suggestValues?: boolean }) {
  const { columns } = session.profile;
  const [rows, setRows] = useState<Draft[]>(() =>
    plan.filters.length
      ? plan.filters.map((f) => ({
          column: f.column,
          operator: f.operator,
          input: String(f.value ?? ""),
        }))
      : [empty(columns[0]!.id)],
  );
  const [error, setError] = useState("");
  const area = useRef<HTMLDivElement>(null);
  const focus = useRef(focusIndex);
  useEffect(() => {
    const row = area.current?.children[focus.current];
    if (row instanceof HTMLElement) {
      row.querySelector("select")?.focus({ preventScroll: true });
      row.scrollIntoView({ block: "nearest" });
    }
    focus.current = -1;
  }, [rows.length]);
  function update(i: number, next: Draft) {
    setError("");
    setRows(rows.map((r, j) => (i === j ? next : r)));
  }
  return (
    <form
      className={a.filterForm}
      onSubmit={(event) => {
        event.preventDefault();
        try {
          const filters = rows.map((r) =>
            conditionFor(
              columns.find((c) => c.id === r.column)!,
              r.operator,
              r.input,
            ),
          );
          apply({ ...plan, filters });
        } catch (e) {
          setError((e as Error).message);
        }
      }}
    >
      <div className={s.split}>
        <strong>Match all filters</strong>
        <button type="button" onClick={() => apply({ ...plan, filters: [] })}>
          Clear all
        </button>
      </div>
      <div className={a.criteria} ref={area}>
        {rows.map((r, i) => {
          const column = columns.find((c) => c.id === r.column)!;
          return (
            <div key={i} className={a.condition}>
              <div>
                <select
                  aria-label="Filter column"
                  value={r.column}
                  onChange={(e) => update(i, empty(e.target.value))}
                >
                  {columns.map((c) => (
                    <option key={c.id} value={c.id}>
                      {c.name}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  aria-label="Remove condition"
                  onClick={() => {
                    setRows(rows.filter((_, j) => i !== j));
                    setError("");
                  }}
                >
                  <X />
                </button>
              </div>
              <div>
                <select
                  aria-label="Comparison"
                  value={r.operator}
                  onChange={(e) => {
                    const operator = e.target.value as Operator;
                    update(i, {
                      ...r,
                      operator,
                      input: operator.startsWith("is_") ? "" : r.input,
                    });
                  }}
                >
                  {operators(column).map((op) => (
                    <option key={op} value={op}>
                      {comparisons[op]}
                    </option>
                  ))}
                </select>
                <FilterValue
                  key={r.column}
                  session={session}
                  column={column}
                  draft={r}
                  suggestValues={suggestValues}
                  change={(input) => update(i, { ...r, input })}
                />
              </div>
              {isTextColumn(column) &&
                r.operator === "eq" &&
                hasMarkedSpaces(r.input) && (
                  <small className={a.exact}>
                    Matches {textLiteral(r.input)}. Each ␠ marks one space.
                  </small>
                )}
            </div>
          );
        })}
        {!rows.length && <p>All rows included</p>}
      </div>
      {error && <p role="alert">{error}</p>}
      <div className={s.split}>
        <button
          type="button"
          disabled={rows.length >= maxFilters}
          onClick={() => {
            focus.current = rows.length;
            const next =
              columns.find((c) => !rows.some((r) => r.column === c.id)) ??
              columns[0]!;
            setRows([...rows, empty(next.id)]);
          }}
        >
          + Add filter
        </button>
        <button className={s.primary}>Apply</button>
      </div>
    </form>
  );
}

const controls = [
  ["Measure", Calculator],
  ["Group by", Layers],
  ["Filters", ListFilter],
] as const;

export function AnalysisControls({ session, plan, apply }: Props) {
  const [menu, setMenu] = useState<{
    title: string;
    anchor: HTMLElement;
    focusIndex: number;
  }>();
  const props = {
    session,
    plan,
    apply: (next: Plan) => {
      setMenu(undefined);
      apply(next);
    },
  };
  return (
    <>
      <div className={s.tools}>
        {controls.map(([title, Icon]) => (
          <button
            key={title}
            aria-expanded={menu?.title === title}
            aria-haspopup="dialog"
            onClick={(e) =>
              setMenu({ title, anchor: e.currentTarget, focusIndex: 0 })
            }
          >
            <Icon />
            {title}
            {title === "Filters" && plan.filters.length > 0 && (
              <b>{plan.filters.length}</b>
            )}
            <ChevronDown size={14} />
          </button>
        ))}
      </div>
      {plan.filters.length > 0 && (
        <div className={s.conditions + " " + a.chips}>
          {plan.filters.map((f, i) => {
            const label = filterLabel(session.profile, f);
            return (
              <span key={i}>
                <button
                  title={label}
                  onClick={(e) =>
                    setMenu({
                      title: "Filters",
                      anchor: e.currentTarget,
                      focusIndex: i,
                    })
                  }
                >
                  {label}
                </button>
                <button
                  aria-label={"Remove " + label}
                  onClick={() =>
                    apply({
                      ...plan,
                      filters: plan.filters.filter((_, j) => i !== j),
                    })
                  }
                >
                  <X size={14} />
                </button>
              </span>
            );
          })}
        </div>
      )}
      {menu && (
        <Dialog
          title={menu.title}
          anchor={menu.anchor}
          close={() => setMenu(undefined)}
        >
          {menu.title === "Measure" ? (
            <Measure {...props} />
          ) : menu.title === "Group by" ? (
            <Grouping {...props} />
          ) : (
            <Filters {...props} focusIndex={menu.focusIndex} />
          )}
        </Dialog>
      )}
    </>
  );
}
