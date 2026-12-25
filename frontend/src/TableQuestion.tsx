import { useEffect, useRef, useState, type ReactNode } from "react";
import {
  ChevronDown,
  ChevronRight,
  CornerDownLeft,
  Search,
} from "lucide-react";
import {
  messageFor,
  plannerInfo,
  proposePlan,
  type Plan,
  type PlannerInfo,
  type Proposal,
  type ReviewedInput,
  type Session,
} from "./api";
import { PlanReview, explanations } from "./PlanReview";
import { Dialog } from "./Dialog";
import s from "./workspace.module.css";
import q from "./question.module.css";

type Props = { session: Session; apply: (plan: Plan) => void };

type Example = {
  text: string;
  field?: string;
  render?: (label: string) => string;
};
function example(
  column: { id: string; name: string },
  render: (label: string) => string,
): Example {
  return { text: render(column.name), field: column.id, render };
}
function Review({
  session,
  question,
  preset,
  close,
  apply,
}: Props & { question: string; preset?: Example; close: () => void }) {
  const { profile } = session;
  const [provider, setProvider] = useState<PlannerInfo>();
  const [columns, setColumns] = useState(() =>
    profile.columns.map((c) => ({
      id: c.id,
      label: c.name.slice(0, 80),
      selected: false,
    })),
  );
  const [definition, setDefinition] = useState("");
  const [shareUnits, setShareUnits] = useState(false);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [proposal, setProposal] = useState<Proposal>();
  const controller = useRef<AbortController | undefined>(undefined);
  useEffect(() => {
    let mounted = true;
    plannerInfo(session)
      .then((data) => {
        if (!mounted) return;
        if (data.enabled && data.local)
          setColumns((items) => items.map((c) => ({ ...c, selected: true })));
        setProvider(data);
      })
      .catch((err) => {
        if (mounted) setError(messageFor(err));
      });
    return () => {
      mounted = false;
      controller.current?.abort();
    };
  }, [session]);
  const selected = columns.flatMap(({ id, label, selected }, i) => {
    if (!selected) return [];
    const c = profile.columns[i]!;
    return [
      {
        id,
        label: label.trim(),
        type: c.kind,
        confirmed: c.confirmed,
        ...(shareUnits && c.unit && !c.unit_source ? { unit: c.unit } : {}),
      },
    ];
  });
  const unitsAvailable = profile.columns.some(
    (c, i) => columns[i]?.selected && c.unit && !c.unit_source,
  );
  // A generated example must never silently reinsert a renamed or unchecked header.
  const source = selected.find((c) => c.id === preset?.field);
  const missingSource = !!preset?.field && !source;
  const input: ReviewedInput = {
    question: preset?.render && source ? preset.render(source.label) : question,
    columns: selected,
    ...(definition.trim() ? { row_definition: definition.trim() } : {}),
  };
  const names = new Set(selected.map((c) => c.label.toLowerCase()));
  const invalid = names.has("") || names.size !== selected.length;
  const blocked =
    invalid || !selected.length || missingSource || input.question.length > 500;
  async function send() {
    if (!provider?.enabled || busy || blocked) return;
    const pending = new AbortController();
    controller.current = pending;
    setError("");
    setBusy(true);
    try {
      const answer = await proposePlan(
        session,
        provider,
        input,
        pending.signal,
      );
      if (!pending.signal.aborted) setProposal(answer);
    } catch (err) {
      if (!pending.signal.aborted) setError(messageFor(err));
    } finally {
      if (!pending.signal.aborted) setBusy(false);
    }
  }
  const plan = proposal?.plan;
  const timeFields = selected.filter(
    (c) => c.type === "date" || c.type === "year",
  );
  return (
    <Dialog
      title={
        proposal?.status === "clarify"
          ? "Clarify question"
          : proposal?.status === "unsupported"
            ? "Unsupported question"
            : plan
              ? "Review calculation"
              : "Review question"
      }
      close={close}
    >
      <p className={q.question} dir="auto">
        {input.question}
      </p>
      {!provider && !error && <p role="status">Checking provider…</p>}
      {provider && !provider.enabled && (
        <p role="status">
          AI is disabled. Choose Measure, Group by or Filters to calculate
          locally. To enable questions, configure the provider and start the API
          with TABLE_AI=1.
        </p>
      )}
      {provider?.enabled && !proposal && (
        <>
          <div className={q.provider}>
            <strong>
              {provider.local ? "Local model" : "Remote provider"}
            </strong>
            <span>
              {provider.model} at {provider.host}
            </span>
          </div>
          {busy ? (
            <p role="status">
              Waiting for the model… Closing this window discards the reply.
            </p>
          ) : (
            <>
              <p>
                {provider.local
                  ? "Uncheck fields you want to keep private."
                  : "Select the fields to share. Review your question for sensitive text."}{" "}
                You can rename labels. The model receives the question, selected
                labels, IDs, types and confirmation flags. No rows or filenames
                are attached.
              </p>
              <div
                className={q.fields}
                role="group"
                aria-label="Columns to share"
              >
                {columns.map((item, i) => {
                  const c = profile.columns[i]!;
                  const update = (patch: Partial<typeof item>) =>
                    setColumns(
                      columns.map((v, j) => (i === j ? { ...v, ...patch } : v)),
                    );
                  return (
                    <div key={item.id}>
                      <input
                        aria-label={"Share " + c.name}
                        type="checkbox"
                        checked={item.selected}
                        onChange={(e) => update({ selected: e.target.checked })}
                      />
                      <input
                        title={c.name}
                        aria-label={"Label for " + c.name}
                        type="text"
                        autoComplete="off"
                        disabled={!item.selected}
                        maxLength={80}
                        value={item.label}
                        onChange={(e) => update({ label: e.target.value })}
                      />
                      <small>
                        {item.id} · {c.kind}
                        {c.confirmed ? " (confirmed)" : ""}
                      </small>
                    </div>
                  );
                })}
              </div>
              {invalid && (
                <p role="alert">
                  Give each selected field a unique, non-empty label.
                </p>
              )}
              {missingSource && !busy && (
                <p className={q.hint}>
                  Select the field used in this example or cancel and edit the
                  question.
                </p>
              )}
              {input.question.length > 500 && (
                <p role="alert">
                  Shorten the question or label to stay within 500 characters.
                </p>
              )}
              <label className={q.definition}>
                What does one row represent? (optional)
                <input
                  type="text"
                  autoComplete="off"
                  maxLength={240}
                  placeholder="e.g. One recorded accident"
                  value={definition}
                  onChange={(e) => setDefinition(e.target.value)}
                />
              </label>
              {unitsAvailable && (
                <label className={q.confirm}>
                  <input
                    type="checkbox"
                    checked={shareUnits}
                    onChange={(e) => setShareUnits(e.target.checked)}
                  />
                  Include fixed units for selected fields
                </label>
              )}
              <p className={q.hint}>
                {selected.length} of {columns.length} fields selected. Previous
                filters are ignored. Check the question and row description for
                private text.
              </p>
              {!blocked && (
                <details className={q.hint}>
                  <summary>Preview data sent to model</summary>
                  <p>
                    These are the table details and text sent with the fixed
                    planning instructions and output schema.
                  </p>
                  <pre className={q.preview}>
                    {JSON.stringify(input, null, 2)}
                  </pre>
                </details>
              )}
            </>
          )}
        </>
      )}
      {proposal && (
        <>
          {!plan && (
            <p role="status">
              {proposal.reason === "date_field" && timeFields.length > 1 ? (
                <>
                  Which date or year do you mean? Specify{" "}
                  <bdi>{timeFields.map((c) => c.label).join(" or ")}</bdi> in
                  the question.
                </>
              ) : proposal.reason ? (
                explanations[proposal.reason]
              ) : proposal.status === "clarify" ? (
                "Which values should be counted or measured? Specify the column, date range and whether you mean rows or distinct values."
              ) : (
                explanations.operation
              )}
            </p>
          )}
          <details className={q.hint}>
            <summary>Model request</summary>
            <p>
              {proposal.latency_ms.toLocaleString("en-US")} ms ·{" "}
              {proposal.attempts}{" "}
              {proposal.attempts === 1 ? "attempt" : "attempts"}
            </p>
            <p>
              Input tokens {proposal.input_tokens ?? "unknown"} · Output tokens{" "}
              {proposal.output_tokens ?? "unknown"}
            </p>
          </details>
        </>
      )}
      {error && <p role="alert">{error}</p>}
      {plan ? (
        <PlanReview
          session={session}
          original={plan}
          apply={apply}
          close={close}
        />
      ) : (
        <div className={s.split + " " + q.actions}>
          <button onClick={close}>
            {busy ? "Close" : proposal ? "Edit question" : "Cancel"}
          </button>
          {provider?.enabled && !busy && !proposal && (
            <button className={s.primary} disabled={blocked} onClick={send}>
              Send to model
            </button>
          )}
        </div>
      )}
    </Dialog>
  );
}

export function TableQuestion({
  session,
  apply,
  history,
}: Props & { history: ReactNode }) {
  const [question, setQuestion] = useState("");
  const [dialog, setDialog] = useState<"review" | "examples">();
  const input = useRef<HTMLInputElement>(null);
  const { columns } = session.profile;
  const numeric = columns.find((c) => c.kind === "number");
  const identifier =
    columns.find((c) => c.kind === "identifier") ?? columns[0]!;
  const date = columns.find((c) => c.kind === "date");
  const examples: Example[] = [
    { text: "How many rows are in this table?" },
    example(
      identifier,
      (name) => "How many distinct values are in " + name + "?",
    ),
    ...(numeric
      ? [example(numeric, (name) => "What is the average of " + name + "?")]
      : []),
    ...(date
      ? [example(date, (name) => "Count rows by year of " + name + ".")]
      : []),
  ].filter(({ text }) => text.length <= 500);
  function close() {
    setDialog(undefined);
    requestAnimationFrame(() => input.current?.focus({ preventScroll: true }));
  }
  return (
    <>
      <section className={s.ask + " " + q.ask}>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            setDialog(question.trim() ? "review" : "examples");
          }}
        >
          <div className={s.query}>
            <Search size={20} />
            <input
              ref={input}
              type="search"
              aria-label="Ask about this table"
              placeholder="Ask about this table"
              autoComplete="off"
              maxLength={500}
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
            />
            {history}
            <button type="button" onClick={() => setDialog("examples")}>
              Examples
              <ChevronDown />
            </button>
          </div>
          <button className={s.primary}>
            Ask
            <CornerDownLeft />
          </button>
        </form>
      </section>
      {dialog === "examples" && (
        <Dialog title="Examples" close={close}>
          <p>Choose a question to edit before sharing.</p>
          {examples.map(({ text }) => (
            <button
              key={text}
              className={s.option}
              onClick={() => {
                setQuestion(text);
                close();
              }}
            >
              {text}
              <ChevronRight />
            </button>
          ))}
        </Dialog>
      )}
      {dialog === "review" && (
        <Review
          question={question.trim()}
          preset={examples.find((e) => e.text === question.trim())}
          session={session}
          close={close}
          apply={(next) => {
            setDialog(undefined);
            apply(next);
          }}
        />
      )}
    </>
  );
}
