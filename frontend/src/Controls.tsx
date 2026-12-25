import { useState } from "react";
import {
  Calculator,
  Check,
  ChevronDown,
  ChevronRight,
  CornerDownLeft,
  Layers,
  ListFilter,
  Search,
  X,
} from "lucide-react";
import { SalesReview, type SalesRequest } from "./SalesReview";
import type { Session } from "./api";
import { Dialog } from "./Dialog";
import {
  examples,
  asSelection,
  groupNames,
  measures,
  titleFor,
  type Selection,
} from "./sales";
import s from "./workspace.module.css";

import { HistoryButton } from "./HistoryDrawer";
import type { HistoryState } from "./history";

type Run = (selection: Selection) => void;

export function Question({
  session,
  fileName,
  run,
  history,
  current,
}: {
  session: Session;
  fileName: string;
  run: Run;
  history: HistoryState<Selection>;
  current: string;
}) {
  const [showExamples, setShowExamples] = useState(false);
  const [question, setQuestion] = useState("");
  const [request, setRequest] = useState<SalesRequest>();
  const presets: SalesRequest[] = [
    ...examples.map((item) => ({
      question: item.question,
      decision: item.selection,
    })),
    ...Object.entries(session.sales_examples ?? {})
      .filter(([text]) => !examples.some((item) => item.question === text))
      .map(([question, decision]) => ({
        question,
        decision: asSelection(decision),
      })),
  ];
  function ask(item: SalesRequest) {
    setShowExamples(false);
    if (typeof item.decision === "object") choose(item.decision);
    else setRequest(item);
  }

  function choose(selection: Selection) {
    setShowExamples(false);
    setQuestion("");
    setRequest(undefined);
    run(selection);
  }

  return (
    <section className={s.ask}>
      <form
        onSubmit={(e) => {
          e.preventDefault();
          const text = question.trim().toLowerCase().replace(/\?$/, "");
          if (!text) return setShowExamples(true);
          const match = presets.find(
            (item) => item.question.toLowerCase().replace(/\?$/, "") === text,
          );
          ask(match ?? { question: question.trim() });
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
            }}
          />
          <HistoryButton
            file={fileName}
            history={history}
            current={current}
            restore={choose}
          />
          <button type="button" onClick={() => setShowExamples(true)}>
            Examples
            <ChevronDown />
          </button>
        </div>
        <button type="submit" className={s.primary}>
          Ask
          <CornerDownLeft />
        </button>
      </form>
      {request && (
        <SalesReview
          session={session}
          request={request}
          close={() => setRequest(undefined)}
          run={choose}
        />
      )}
      {showExamples && (
        <Dialog title="Examples" close={() => setShowExamples(false)}>
          <p>
            Try a preset on <bdi>{fileName}</bdi>. These examples run without a
            model.
          </p>
          {presets.map((item) => (
            <button
              key={item.question}
              className={s.option}
              onClick={() => ask(item)}
            >
              {item.question}
              <ChevronRight />
            </button>
          ))}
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
          {matched} of {total} {total === 1 ? "deal" : "deals"}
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
