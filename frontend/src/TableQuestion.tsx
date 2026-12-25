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
  type Session,
} from "./api";
import { filterLabel, titleFor } from "./analysis";
import { Dialog } from "./Dialog";
import s from "./workspace.module.css";
import q from "./question.module.css";

type Props = { session: Session; apply: (plan: Plan) => void };

function Review({
  session,
  question,
  close,
  apply,
}: Props & { question: string; close: () => void }) {
  const { profile } = session;
  const [provider, setProvider] = useState<PlannerInfo>();
  const [columns, setColumns] = useState(() =>
    profile.columns.map((c) => ({
      id: c.id,
      label: c.name.slice(0, 80),
      selected: false,
    })),
  );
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
  const selected = columns
    .filter((c) => c.selected)
    .map(({ id, label }) => ({ id, label: label.trim() }));
  const names = new Set(selected.map((c) => c.label.toLowerCase()));
  const invalid = names.has("") || names.size !== selected.length;
  async function send() {
    if (!provider?.enabled || busy || invalid || !selected.length) return;
    const pending = new AbortController();
    controller.current = pending;
    setError("");
    setBusy(true);
    try {
      const answer = await proposePlan(
        session,
        provider,
        question,
        selected,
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
  return (
    <Dialog
      title={proposal ? "Review calculation" : "Review question"}
      close={close}
    >
      <p className={q.question} dir="auto">
        {question}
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
              <p className={q.hint}>
                {selected.length} of {columns.length} fields selected. This
                question starts from the full table. Include any filters in your
                question.
              </p>
            </>
          )}
        </>
      )}
      {proposal && (
        <>
          {plan ? (
            <div className={q.plan}>
              <h3>{titleFor(profile, plan)}</h3>
              {plan.filters.length ? (
                <ul>
                  {plan.filters.map((f, i) => (
                    <li key={i}>{filterLabel(profile, f)}</li>
                  ))}
                </ul>
              ) : (
                <p>All rows</p>
              )}
              <p>
                Check the measure and filters before running. The model can
                misunderstand your question.
              </p>
            </div>
          ) : (
            <p role="status">
              {proposal.status === "clarify"
                ? "Which values should be counted or measured? Specify the column, date range and whether you mean rows or distinct values."
                : "This question needs a different analysis. Try one measure with optional filters and one grouping."}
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
      <div className={s.split + " " + q.actions}>
        <button onClick={close}>
          {busy ? "Close" : proposal ? "Edit question" : "Cancel"}
        </button>
        {provider?.enabled && !busy && !proposal && (
          <button
            className={s.primary}
            disabled={invalid || !selected.length}
            onClick={send}
          >
            Send to model
          </button>
        )}
        {plan && (
          <button className={s.primary} onClick={() => apply(plan)}>
            Run calculation
          </button>
        )}
      </div>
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
  const examples = [
    "How many rows are in this table?",
    "How many distinct values are in " + identifier.name + "?",
    ...(numeric ? ["What is the average of " + numeric.name + "?"] : []),
    ...(date ? ["Count rows by year of " + date.name + "."] : []),
  ].filter((text) => text.length <= 500);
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
          {examples.map((text) => (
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
