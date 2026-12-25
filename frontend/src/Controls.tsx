import { useState } from "react";
import {
  Calculator,
  Check,
  ChevronDown,
  ChevronRight,
  CornerDownLeft,
  History,
  Layers,
  ListFilter,
  Search,
  X,
} from "lucide-react";
import { Dialog } from "./Dialog";
import {
  examples,
  groupNames,
  measures,
  titleFor,
  type Selection,
} from "./sales";
import s from "./workspace.module.css";

export interface Entry {
  selection: Selection;
  value: string;
}

type Run = (selection: Selection) => void;

export function Question({ run, recent }: { run: Run; recent: Entry[] }) {
  const [dialog, setDialog] = useState<"History" | "Examples">();
  const [question, setQuestion] = useState("");
  const [unknown, setUnknown] = useState(false);

  function choose(selection: Selection) {
    setDialog(undefined);
    setQuestion("");
    setUnknown(false);
    run(selection);
  }

  return (
    <section className={s.ask}>
      <form
        onSubmit={(e) => {
          e.preventDefault();
          const text = question.trim().toLowerCase().replace(/\?$/, "");
          if (!text) return setDialog("Examples");
          const match = examples.find(
            (item) => item.question.toLowerCase().replace(/\?$/, "") === text,
          );
          if (match) choose(match.selection);
          else setUnknown(true);
        }}
      >
        <div className={s.query}>
          <Search size={20} />
          <input
            type="search"
            aria-label="Ask about this table"
            placeholder="Ask about this table"
            autoComplete="off"
            maxLength={500}
            value={question}
            onChange={(e) => {
              setQuestion(e.target.value);
              setUnknown(false);
            }}
          />
          <button type="button" onClick={() => setDialog("History")}>
            <History />
            History
          </button>
          <button type="button" onClick={() => setDialog("Examples")}>
            Examples
            <ChevronDown />
          </button>
        </div>
        <button type="submit" className={s.primary}>
          Ask
          <CornerDownLeft />
        </button>
      </form>
      {unknown && (
        <p role="status">
          Only preset questions are available here. Choose an example or adjust
          the filters.
        </p>
      )}
      {dialog && (
        <Dialog
          title={dialog}
          drawer={dialog === "History"}
          close={() => setDialog(undefined)}
        >
          {dialog === "Examples" ? (
            <>
              <p>Run a preset calculation on sales.csv.</p>
              {examples.map((item) => (
                <button
                  key={item.question}
                  className={s.option}
                  onClick={() => choose(item.selection)}
                >
                  {item.question}
                  <ChevronRight />
                </button>
              ))}
            </>
          ) : (
            <>
              <p>sales.csv</p>
              {recent.map(({ selection, value }, i) => (
                <button
                  key={JSON.stringify(selection)}
                  className={s.option}
                  aria-current={i === 0}
                  onClick={() => choose(selection)}
                >
                  <span>
                    {titleFor(selection)}
                    <small>
                      {[selection.status, selection.category]
                        .filter(Boolean)
                        .join(", ") || "All rows"}
                    </small>
                    <strong>{value}</strong>
                  </span>
                  {i ? <ChevronRight /> : <Check />}
                </button>
              ))}
            </>
          )}
        </Dialog>
      )}
    </section>
  );
}

function Filters({ selection, apply }: { selection: Selection; apply: Run }) {
  const [status, setStatus] = useState(selection.status);
  const [category, setCategory] = useState(selection.category);
  return (
    <form
      className={s.filters}
      onSubmit={(e) => {
        e.preventDefault();
        apply({ ...selection, status, category });
      }}
    >
      <label>
        Payment status
        <select value={status} onChange={(e) => setStatus(e.target.value)}>
          <option value="">All statuses</option>
          {["Paid", "Pending", "Cancelled"].map((name) => (
            <option key={name}>{name}</option>
          ))}
        </select>
      </label>
      <label>
        Category
        <select value={category} onChange={(e) => setCategory(e.target.value)}>
          <option value="">All categories</option>
          {[
            "Clothing",
            "Electronics",
            "Furniture",
            "Home appliances",
            "Sports",
          ].map((name) => (
            <option key={name}>{name}</option>
          ))}
        </select>
      </label>
      <div className={s.split}>
        <button
          type="button"
          onClick={() => apply({ ...selection, status: "", category: "" })}
        >
          Clear all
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

export function ReportHeading({
  selection,
  matched,
  total,
  run,
}: {
  selection: Selection;
  matched: number;
  total: number;
  run: Run;
}) {
  const [pop, setPop] = useState<{ title: string; anchor: HTMLElement }>();
  const fields = (["status", "category"] as const).filter(
    (key) => selection[key],
  );

  function apply(next: Selection) {
    setPop(undefined);
    run(next);
  }
  return (
    <div className={s.heading}>
      <div>
        <h1>{titleFor(selection)}</h1>
        <div className={s.conditions}>
          {matched} of {total} deals
          {fields.map((key) => (
            <span key={key}>
              <button
                onClick={(e) =>
                  setPop({ title: "Filters", anchor: e.currentTarget })
                }
              >
                {groupNames[key]} is {selection[key]}
              </button>
              <button
                aria-label={"Remove " + groupNames[key]}
                onClick={() => apply({ ...selection, [key]: "" })}
              >
                <X size={14} />
              </button>
            </span>
          ))}
        </div>
      </div>
      <div className={s.tools}>
        {controls.map(([title, Icon]) => (
          <button
            key={title}
            aria-expanded={pop?.title === title}
            aria-haspopup="dialog"
            onClick={(e) => setPop({ title, anchor: e.currentTarget })}
          >
            <Icon />
            {title}
            {title === "Filters" && fields.length > 0 && <b>{fields.length}</b>}
            <ChevronDown size={14} />
          </button>
        ))}
      </div>
      {pop && (
        <Dialog
          title={pop.title}
          anchor={pop.anchor}
          close={() => setPop(undefined)}
        >
          {pop.title === "Filters" ? (
            <Filters selection={selection} apply={apply} />
          ) : pop.title === "Measure" ? (
            (Object.keys(measures) as Selection["operation"][]).map((op) => (
              <button
                key={op}
                className={s.option}
                onClick={() => apply({ ...selection, operation: op })}
              >
                {op === "count_rows" ? "Count deals" : measures[op] + " amount"}
                {op === selection.operation && <Check />}
              </button>
            ))
          ) : (
            (Object.keys(groupNames) as Selection["group"][]).map((group) => (
              <button
                key={group}
                className={s.option}
                onClick={() => apply({ ...selection, group })}
              >
                {groupNames[group]}
                {group === selection.group && <Check />}
              </button>
            ))
          )}
        </Dialog>
      )}
    </div>
  );
}
