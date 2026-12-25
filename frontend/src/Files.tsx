import { useEffect, useRef, useState } from "react";
import { ChevronDown, FileSpreadsheet, FileUp, Upload } from "lucide-react";
import {
  closeTable,
  getProfile,
  messageFor,
  openFile,
  readPage,
  type Profile,
  type Row,
  type Session,
} from "./api";
import { Dialog } from "./Dialog";
import { Columns } from "./Source";
import s from "./workspace.module.css";
import f from "./files.module.css";

export interface UploadedTable {
  name: string;
  session: Session;
}

export type OpenTable = (file: UploadedTable) => void;

function UploadForm({ onOpen }: { onOpen: OpenTable }) {
  const input = useRef<HTMLInputElement>(null);
  const staged = useRef<Session | undefined>(undefined);
  const [preview, setPreview] = useState<{
    name: string;
    profile: Profile;
    rows: Row[];
  }>();
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const generation = useRef(0);

  // The dialog owns the candidate until the user explicitly accepts it.
  function discard() {
    generation.current++;
    const current = staged.current;
    staged.current = undefined;
    if (current) return closeTable(current);
  }
  useEffect(() => {
    function onHide(e: PageTransitionEvent) {
      if (!e.persisted) void discard();
    }
    window.addEventListener("pagehide", onHide);
    return () => {
      window.removeEventListener("pagehide", onHide);
      void discard();
    };
  }, []);

  async function inspect(file?: File) {
    if (!file || busy) return;
    setError("");
    setPreview(undefined);
    setBusy(true);
    const previous = discard();
    const id = generation.current;
    try {
      await previous;
      if (id !== generation.current) return;
      const session = await openFile(file);
      if (id !== generation.current) return void closeTable(session);
      staged.current = session;
      const { rows } = await readPage(session, 5);
      if (id === generation.current)
        setPreview({ name: file.name, profile: session.profile, rows });
    } catch (err) {
      if (id !== generation.current) return;
      setError(messageFor(err));
      if (staged.current) void closeTable(staged.current);
      staged.current = undefined;
    } finally {
      if (id === generation.current) setBusy(false);
    }
  }

  async function accept() {
    const session = staged.current;
    if (!session || !preview || busy) return;
    setBusy(true);
    try {
      const profile = await getProfile(session);
      if (staged.current !== session) return;
      staged.current = undefined;
      onOpen({ name: preview.name, session: { ...session, profile } });
    } catch (err) {
      setError(messageFor(err));
      setBusy(false);
    }
  }

  return (
    <>
      <input
        ref={input}
        hidden
        type="file"
        accept=".csv,.xlsx,.xls"
        onChange={(e) => {
          void inspect(e.target.files?.[0]);
          e.target.value = "";
        }}
      />
      {preview ? (
        <>
          <h3 dir="auto">{preview.name}</h3>
          <p>
            {preview.profile.total_rows.toLocaleString("en-US")}{" "}
            {preview.profile.total_rows === 1 ? "row" : "rows"},{" "}
            {preview.profile.columns.length}{" "}
            {preview.profile.columns.length === 1 ? "column" : "columns"}
          </p>
          <div className={s.scroll} tabIndex={0}>
            <table aria-label="File preview">
              <thead>
                <tr>
                  {preview.profile.columns.map((c) => (
                    <th key={c.id}>{c.name}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {preview.rows.map((row) => (
                  <tr key={row.number}>
                    {row.cells.map((cell, i) => (
                      <td key={i}>{cell == null ? "—" : String(cell)}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <details className={f.suggestions}>
            <summary>
              Suggested types <ChevronDown />
            </summary>
            <Columns profile={preview.profile} />
          </details>
          <p>Opening this file replaces the current table and its history.</p>
          <div className={s.split}>
            <button disabled={busy} onClick={() => input.current?.click()}>
              Choose another
            </button>
            <button className={s.primary} disabled={busy} onClick={accept}>
              {busy ? "Opening…" : "Use this file"}
            </button>
          </div>
        </>
      ) : (
        <div
          className={s.drop}
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            void inspect(e.dataTransfer.files[0]);
          }}
        >
          <FileUp size={26} />
          <strong>Drop a CSV, XLSX or XLS file here</strong>
          <span>Up to 5 MiB. Processed by the local API.</span>
          <button
            className={s.primary}
            disabled={busy}
            onClick={() => input.current?.click()}
          >
            {busy ? "Reading…" : "Choose file"}
          </button>
        </div>
      )}
      {error && <p role="alert">{error}</p>}
    </>
  );
}

export function Header({
  name,
  profile,
  onDetails,
  onOpen,
}: {
  name?: string;
  profile?: Profile;
  onDetails: () => void;
  onOpen: OpenTable;
}) {
  const [upload, setUpload] = useState(false);
  return (
    <>
      <a className={s.skip} href="#workspace">
        Skip to analysis
      </a>
      <header className={s.header}>
        <div className={s.wrap}>
          <div className={s.brand}>
            <img src="/mark.svg" width="27" height="22" alt="" />
            Mini-LLM Analytics
          </div>
          {profile && (
            <div className={s.file}>
              <button onClick={onDetails} aria-haspopup="dialog">
                <FileSpreadsheet size={18} />
                <bdi className={f.filename}>{name ?? "sales.csv"}</bdi>
                <ChevronDown size={14} />
              </button>
              <div>
                {name === undefined && <b>Sample</b>}
                {profile.total_rows.toLocaleString("en-US")}{" "}
                {profile.total_rows === 1 ? "row" : "rows"}
                <span>
                  {profile.columns.length}{" "}
                  {profile.columns.length === 1 ? "column" : "columns"}
                </span>
              </div>
            </div>
          )}
          <button className={s.upload} onClick={() => setUpload(true)}>
            <Upload size={18} />
            Upload file
          </button>
        </div>
      </header>
      {upload && (
        <Dialog title="Upload file" close={() => setUpload(false)}>
          <UploadForm
            onOpen={(file) => {
              setUpload(false);
              onOpen(file);
            }}
          />
        </Dialog>
      )}
    </>
  );
}
