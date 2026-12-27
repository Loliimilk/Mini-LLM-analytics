import { useState } from "react";
import { ChevronDown, ChevronLeft, ChevronRight } from "lucide-react";
import { Donut } from "./Chart";
import { Dialog } from "./Dialog";
import {
  cellLabel,
  displayValue,
  groupFilters,
  groupName,
  hasMarkedSpaces,
  maxFilters,
  measures,
  modes,
} from "./analysis";
import type { Calculation, Group, Plan, Profile } from "./api";
import a from "./analysis.module.css";
import s from "./workspace.module.css";
import f from "./files.module.css";

const palette = [
  "#6051e4",
  "#4296ea",
  "#ab8bec",
  "#f5b545",
  "#ef7973",
  "#787ee9",
];
const groupSize = 10;
const messages = {
  no_matching_rows: "No rows match these filters.",
  no_values: "All matching values are missing.",
  incompatible_units:
    "Units are missing or inconsistent. Filter to a single unit before calculating.",
};

interface Props {
  plan: Plan;
  result: Calculation;
  profile: Profile;
  apply: (plan: Plan) => void;
}

export function AnalysisResult({ plan, result, profile, apply }: Props) {
  const [active, setActive] = useState<Group>();
  const [detail, setDetail] = useState<Group>();
  const [mode, setMode] = useState("auto");
  const [offset, setOffset] = useState(0);
  if (result.status !== "success")
    return (
      <p role="status" className={a.empty}>
        {messages[result.status]}
      </p>
    );
  const { groups, unit, contributing_rows, matched_rows } = result;
  const { donut, bars } = modes(plan, result);
  const automatic =
    donut && plan.group_by?.interval !== "year"
      ? "donut"
      : bars && groups.length <= 12
        ? "bars"
        : "table";
  const view = mode === "auto" ? automatic : mode;
  const ring = view === "donut";
  const max = bars ? Math.max(...groups.map((g) => Number(g.value))) : 0;
  const name = plan.group_by ? groupName(profile, plan.group_by) : "";
  const measure = plan.operation.startsWith("count")
    ? plan.operation === "count_rows"
      ? "Rows"
      : "Distinct"
    : measures[plan.operation];
  const visible = groups.slice(offset, offset + groupSize);
  const by = plan.group_by;
  const filters =
    detail && by
      ? groupFilters(
          by,
          detail.key,
          profile.columns.find((c) => c.id === by.column)?.kind,
        ).filter(
          (next) =>
            !plan.filters.some(
              (f) =>
                f.column === next.column &&
                f.operator === next.operator &&
                f.value === next.value,
            ),
        )
      : [];
  const focusedTotal = active
    ? displayValue(active.value, unit)
    : displayValue(result.value, unit);
  const focusedRows = active?.matched_rows ?? matched_rows;
  const focusedLabel = active ? cellLabel(active.key) : measure;
  const canFilter =
    filters.length + plan.filters.length <= maxFilters &&
    filters.every((f) => typeof f.value !== "string" || f.value.length <= 512);
  const total = displayValue(result.value, unit);
  const excluded = matched_rows - contributing_rows;
  return (
    <>
      <div className={a.result} role="region" aria-label="Calculation result">
        {ring ? (
          <div className={s.ring + " " + a.ring}>
            <Donut
              groups={groups}
              total={Number(result.value)}
              color={(_, index) => palette[index]!}
              active={active}
              onSelect={setDetail}
              onHover={setActive}
            />
            <div>
              <span title={focusedLabel}>{focusedLabel}</span>
              <strong data-short={focusedTotal.length <= 7}>
                {focusedTotal}
              </strong>
              {plan.operation !== "count_rows" && (
                <span>
                  {focusedRows} {focusedRows === 1 ? "row" : "rows"}
                </span>
              )}
            </div>
          </div>
        ) : (
          <div className={a.metric}>
            <span>{measures[plan.operation]}</span>
            <strong>{total}</strong>
            <span>
              {contributing_rows.toLocaleString("en-US")} contributing{" "}
              {contributing_rows === 1 ? "row" : "rows"}
            </span>
          </div>
        )}
        {groups.length > 0 && (
          <div className={a.breakdown}>
            <table aria-label="Group results">
              <thead>
                <tr>
                  <th>{name}</th>
                  {plan.operation !== "count_rows" && <th>Rows</th>}
                  <th>{measure}</th>
                  {ring && <th>Share</th>}
                </tr>
              </thead>
              <tbody>
                {visible.map((g, index) => (
                  <tr
                    key={offset + index}
                    data-active={g === active}
                    onMouseMove={() => {
                      if (active !== g) setActive(g);
                    }}
                    onMouseLeave={() => setActive(undefined)}
                    onClick={() => setDetail(g)}
                  >
                    <td>
                      <button
                        onFocus={() => setActive(g)}
                        onBlur={() => setActive(undefined)}
                      >
                        {ring && <i style={{ background: palette[index] }} />}
                        <bdi>{cellLabel(g.key)}</bdi>
                      </button>
                    </td>
                    {plan.operation !== "count_rows" && (
                      <td>{g.matched_rows.toLocaleString("en-US")}</td>
                    )}
                    <td>
                      <strong>{displayValue(g.value, unit)}</strong>
                      {view === "bars" && g.value !== null && (
                        <div className={a.track}>
                          <div
                            style={{
                              width: 100 * (Number(g.value) / max) + "%",
                            }}
                          />
                        </div>
                      )}
                    </td>
                    {ring && (
                      <td>
                        {(
                          100 *
                          (Number(g.value) / Number(result.value))
                        ).toFixed(1)}
                        %
                      </td>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
            {groups.length > groupSize && (
              <div className={f.pager}>
                <span aria-live="polite">
                  {offset + 1}–{offset + visible.length} of {groups.length}{" "}
                  groups
                </span>
                <button
                  aria-label="Previous groups"
                  disabled={!offset}
                  onClick={() => setOffset(offset - groupSize)}
                >
                  <ChevronLeft />
                </button>
                <button
                  aria-label="Next groups"
                  disabled={offset + groupSize >= groups.length}
                  onClick={() => setOffset(offset + groupSize)}
                >
                  <ChevronRight />
                </button>
              </div>
            )}
          </div>
        )}
      </div>
      <div className={s.details + " " + a.details}>
        <details>
          <summary>
            How it’s calculated <ChevronDown />
          </summary>
          <p>
            {contributing_rows.toLocaleString("en-US")} of{" "}
            {matched_rows.toLocaleString("en-US")} matching rows contributed.
            {excluded > 0 && " Missing values excluded: " + excluded + "."}
            {plan.operation === "count_distinct" &&
              " Each non-empty value counts once across the entire selection. The same value may appear in multiple groups."}
            {plan.operation === "average" &&
              " The average uses all non-empty values in the selection."}
            {plan.filters.length > 0 && " All active filters must match."}
          </p>
        </details>
        {bars && (
          <select
            aria-label="Chart type"
            value={mode}
            onChange={(e) => {
              setActive(undefined);
              setMode(e.target.value);
            }}
          >
            <option value="auto">Auto ({automatic})</option>
            {donut && <option value="donut">Donut</option>}
            <option value="bars">Bar chart</option>
            <option value="table">Table</option>
          </select>
        )}
      </div>
      {detail && (
        <Dialog
          title={cellLabel(detail.key)}
          close={() => setDetail(undefined)}
        >
          <p>{name}</p>
          {hasMarkedSpaces(detail.key) && (
            <p>Each ␠ marks one space. Spaces count when filtering.</p>
          )}
          <h3>
            {measure}: {displayValue(detail.value, unit)}
          </h3>
          <p>
            {detail.matched_rows} matching{" "}
            {detail.matched_rows === 1 ? "row" : "rows"},{" "}
            {detail.contributing_rows} contributing.
          </p>
          {!filters.length ? (
            <p>This filter is already active.</p>
          ) : canFilter ? (
            <button
              className={s.primary}
              onClick={() => {
                setDetail(undefined);
                apply({ ...plan, filters: [...plan.filters, ...filters] });
              }}
            >
              Filter to this group
            </button>
          ) : (
            <p>This group exceeds the filter limits.</p>
          )}
        </Dialog>
      )}
    </>
  );
}
