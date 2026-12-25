import { useEffect, useState } from "react";
import { Dialog } from "./Dialog";
import {
  messageFor,
  plannerInfo,
  proposeSales,
  type PlannerInfo,
  type Session,
} from "./api";
import { asSelection, initial, titleFor, type Selection } from "./sales";
import s from "./workspace.module.css";

export type Decision = ReturnType<typeof asSelection>;
export type SalesRequest = { question: string; decision?: Decision };

export function SalesReview({
  request,
  session,
  close,
  run,
}: {
  request: SalesRequest;
  session: Session;
  close: () => void;
  run: (selection: Selection) => void;
}) {
  const [provider, setProvider] = useState<PlannerInfo>();
  const [answer, setAnswer] =
    useState<Awaited<ReturnType<typeof proposeSales>>>();
  const [controller] = useState(() => new AbortController());
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const decision = request.decision ?? (answer && asSelection(answer.decision));
  useEffect(() => {
    if (!request.decision)
      plannerInfo(session)
        .then(setProvider)
        .catch((err) => setError(messageFor(err)));
    return () => controller.abort();
  }, [request, session, controller]);
  async function send() {
    if (!provider?.enabled || busy) return;
    setBusy(true);
    setError("");
    try {
      setAnswer(
        await proposeSales(
          session,
          provider,
          request.question,
          controller.signal,
        ),
      );
    } catch (err) {
      setError(messageFor(err));
    } finally {
      setBusy(false);
    }
  }
  return (
    <Dialog
      title={
        decision === "clarify"
          ? "Which deals?"
          : decision
            ? "Review calculation"
            : "Review question"
      }
      close={close}
    >
      <p dir="auto">{request.question}</p>
      {!decision && (
        <>
          {!provider && !error && <p role="status">Checking provider…</p>}
          {provider && !provider.enabled && (
            <p>
              AI is disabled. Choose a preset under Examples or use the manual
              controls.
            </p>
          )}
          {provider?.enabled && (
            <>
              <strong>
                {provider.local ? "Local model" : "Remote provider"}
              </strong>
              <p>
                {provider.model} at {provider.host}
              </p>
              <p>
                Send your question and the fixed sales schema, including the
                list of supported categories and payment statuses. No rows,
                filenames or previous filters are sent. Remove private details
                from the question.
              </p>
              {busy && (
                <p role="status">
                  Waiting for the model… Closing this window discards the reply.
                </p>
              )}
            </>
          )}
          {error && <p role="alert">{error}</p>}
          <div className={s.split}>
            <button onClick={close}>{busy ? "Close" : "Cancel"}</button>
            {provider?.enabled && !busy && (
              <button className={s.primary} onClick={send}>
                Send to model
              </button>
            )}
          </div>
        </>
      )}
      {answer && (
        <details>
          <summary>
            Model request{" "}
            <span>{answer.latency_ms.toLocaleString("en-US")} ms</span>
          </summary>
          <p>
            Attempts {answer.attempts} · Input tokens{" "}
            {answer.input_tokens ?? "unknown"} · Output tokens{" "}
            {answer.output_tokens ?? "unknown"}
          </p>
        </details>
      )}
      {answer && decision === "clarify" && (
        <>
          <p role="status">
            Specify the payment status and repeat the full question, including
            any category or grouping.
          </p>
          <button onClick={close}>Edit question</button>
        </>
      )}
      {request.decision === "clarify" && (
        <>
          <p>Should the total include all deals or only paid deals?</p>
          <div className={s.split}>
            <button onClick={() => run({ ...initial, group: "", status: "" })}>
              All deals
            </button>
            <button
              className={s.primary}
              onClick={() => run({ ...initial, group: "" })}
            >
              Paid only
            </button>
          </div>
        </>
      )}
      {decision === "unsupported" && (
        <p role="status">
          This profile supports deal counts and amounts by category and payment
          status.
          {request.decision === "unsupported" &&
            " Net profit requires cost and tax data."}
        </p>
      )}
      {decision === "unknown_category" && (
        <p role="status">
          Unknown category. Check the categories under Filters.
        </p>
      )}
      {typeof decision === "object" && (
        <>
          <h3>{titleFor(decision)}</h3>
          <p>
            Payment status is {decision.status || "unrestricted"}. Category is{" "}
            {decision.category || "unrestricted"}.
          </p>
          <div className={s.split}>
            <button onClick={close}>Edit question</button>
            <button className={s.primary} onClick={() => run(decision)}>
              Run calculation
            </button>
          </div>
        </>
      )}
    </Dialog>
  );
}
