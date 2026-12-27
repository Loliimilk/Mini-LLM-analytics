import { useEffect, useRef, useState } from "react";
import { cellLabel } from "./analysis";
import {
  getTextSpelling,
  messageFor,
  type Session,
  type TextCheck,
} from "./api";
import r from "./planReview.module.css";
import q from "./question.module.css";

interface Props {
  session: Session;
  status: TextCheck["status"];
  column: string;
  value: string;
  useLabel: (value: string) => void;
  edit: () => void;
}

export function TextNotice({
  session,
  status,
  column,
  value,
  useLabel,
  edit,
}: Props) {
  const request = useRef<AbortController | null>(null);
  const [busy, setBusy] = useState(false);
  const [candidate, setCandidate] = useState<string | null>(null);
  const [error, setError] = useState("");
  useEffect(() => () => request.current?.abort(), []);

  // A new filter or revision unmounts this notice and discards the spelling.
  async function reveal() {
    if (busy) return;
    if (candidate) {
      setCandidate(null);
      return;
    }
    const controller = new AbortController();
    request.current = controller;
    setBusy(true);
    setError("");
    try {
      const match = await getTextSpelling(
        session,
        column,
        value,
        controller.signal,
      );
      if (controller.signal.aborted) return;
      if (match.candidate) setCandidate(match.candidate);
      else setError("No unique spelling found. Edit the filter instead.");
    } catch (e) {
      if (!controller.signal.aborted) setError(messageFor(e));
    } finally {
      if (!controller.signal.aborted) setBusy(false);
    }
  }

  return (
    <div className={q.notice}>
      {status === "available" ? (
        <>
          No exact match. One spelling differs by case.
          <div className={r.spellingActions}>
            <button
              type="button"
              aria-expanded={!!candidate}
              disabled={busy}
              onClick={reveal}
            >
              {busy
                ? "Checking…"
                : candidate
                  ? "Hide spelling"
                  : error
                    ? "Try again"
                    : "Show spelling"}
            </button>
            {candidate && (
              <button type="button" onClick={() => useLabel(candidate)}>
                Use <bdi>{cellLabel(candidate)}</bdi>
              </button>
            )}
          </div>
          {error && <span role="alert">{error}</span>}
        </>
      ) : (
        <>
          {status === "ambiguous"
            ? "Several spellings exist. This filter matches none of them."
            : "No exact match. This filter will return no rows."}
          <button type="button" onClick={edit}>
            Edit filter
          </button>
        </>
      )}
    </div>
  );
}
