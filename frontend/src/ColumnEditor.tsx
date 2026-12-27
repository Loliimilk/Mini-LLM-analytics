import { useEffect, useState } from "react";
import { Dialog } from "./Dialog";
import { cellLabel } from "./analysis";
import {
  ApiError,
  messageFor,
  previewReading,
  saveReading,
  type Column,
  type Profile,
  type ReadingPreview,
  type Session,
} from "./api";
import s from "./workspace.module.css";
import f from "./files.module.css";

interface Props {
  column: Column;
  session: Session;
  close: () => void;
  refresh: () => void;
  saved: (profile: Profile) => void;
}

export function ColumnEditor({
  column,
  session,
  close,
  refresh,
  saved,
}: Props) {
  const [reading, setReading] = useState(column.reading);
  const [preview, setPreview] = useState<ReadingPreview>();
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const [stale, setStale] = useState(false);
  function failed(err: unknown) {
    setError(messageFor(err));
    setStale(!(err instanceof ApiError) || err.status === 409);
  }
  useEffect(() => {
    let current = true;
    previewReading(session, column.id, reading)
      .then((result) => {
        if (current) setPreview(result);
      })
      .catch((err) => {
        if (current) failed(err);
      });
    return () => {
      current = false;
    };
  }, [column.id, reading, session]);

  const unchanged = reading === column.reading;
  async function apply() {
    if (!preview || saving) return;
    setSaving(true);
    try {
      saved(await saveReading(session, column.id, reading));
    } catch (err) {
      failed(err);
      setSaving(false);
    }
  }

  return (
    <Dialog title={column.name} close={close} locked={saving}>
      <p>Suggested type: {column.inferred}</p>
      <label className={f.reading}>
        Read as
        <select
          value={reading}
          disabled={saving || stale}
          onChange={(event) => {
            setPreview(undefined);
            setError("");
            setReading(event.target.value);
          }}
        >
          {session.profile.readings.map((type) => (
            <option key={type}>{type}</option>
          ))}
        </select>
      </label>
      {preview ? (
        <>
          <p>
            {preview.distinct.toLocaleString("en-US")} distinct values,{" "}
            {preview.missing.toLocaleString("en-US")} missing
          </p>
          {preview.examples.length ? (
            <table className={f.examples} aria-label="Conversion preview">
              <thead>
                <tr>
                  <th>Original</th>
                  <th>Preview</th>
                </tr>
              </thead>
              <tbody>
                {preview.examples.map((example) => (
                  <tr key={example.number}>
                    <td>{cellLabel(example.original)}</td>
                    <td>{cellLabel(example.interpreted)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <p>This column contains only blank cells.</p>
          )}
          {preview.distinct < column.distinct && (
            <p className={f.warning} role="status">
              Different values will merge. The distinct count drops from{" "}
              {column.distinct} to {preview.distinct}.
            </p>
          )}
          <p>
            All rows checked. Saving resets the analysis and history. You can
            change the type again using the original values.
          </p>
        </>
      ) : (
        !error && <p role="status">Checking all rows…</p>
      )}
      {error && <p role="alert">{error}</p>}
      <div className={s.split}>
        <button disabled={saving} onClick={close}>
          Cancel
        </button>
        {stale ? (
          <button className={s.primary} onClick={refresh}>
            Refresh table
          </button>
        ) : (
          <button
            className={s.primary}
            disabled={!preview || saving || (unchanged && column.confirmed)}
            onClick={apply}
          >
            {saving
              ? "Saving…"
              : unchanged
                ? column.confirmed
                  ? "Confirmed"
                  : "Confirm type"
                : "Apply type"}
          </button>
        )}
      </div>
    </Dialog>
  );
}
