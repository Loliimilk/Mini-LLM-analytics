import { useCallback, useState } from "react";
import type { Calculation, Plan, Profile } from "./api";
import { displayValue, filterLabel, titleFor } from "./analysis";
import {
  format,
  titleFor as salesTitle,
  type Report,
  type Selection,
} from "./sales";

export interface Entry<T> {
  key: string;
  selection: T;
  title: string;
  filters: string;
  value: string;
  context: string;
  time: Date;
}

export function planKey(plan: Plan) {
  // Conditions are joined by AND. Changing their order leaves the query unchanged.
  const filters = plan.filters
    .map((f) => JSON.stringify([f.column, f.operator, f.value]))
    .sort();
  return JSON.stringify([
    plan.revision,
    plan.operation,
    plan.column,
    plan.group_by?.column,
    plan.group_by?.interval ?? "value",
    filters,
  ]);
}

export function salesKey(s: Selection) {
  return JSON.stringify([s.operation, s.group, s.status, s.category]);
}

function context(operation: Plan["operation"], result: Calculation) {
  const { matched_rows: matched, contributing_rows: used } = result;
  const rows =
    matched.toLocaleString("en-US") + (matched === 1 ? " row" : " rows");
  if (result.status !== "success") return matched ? rows + " matched" : "";
  if (operation === "count_rows") return matched === 1 ? "row" : "rows";
  return (
    "from " +
    (used === matched ? "" : used.toLocaleString("en-US") + " of ") +
    rows
  );
}

export function salesEntry(report: Report): Entry<Selection> {
  const { selection, result } = report;
  return {
    selection,
    key: salesKey(selection),
    time: new Date(),
    title: salesTitle(selection),
    filters:
      [selection.status, selection.category].filter(Boolean).join(", ") ||
      "All rows",
    value:
      result.value === null
        ? "No matches"
        : format(result.value, selection.operation, report.currency),
    context: context(selection.operation, result),
  };
}

export function tableEntry(
  profile: Profile,
  plan: Plan,
  result: Calculation,
): Entry<Plan> {
  const labels = {
    no_matching_rows: "No matching rows",
    no_values: "No values",
    incompatible_units: "Check units",
  };
  return {
    selection: plan,
    key: planKey(plan),
    time: new Date(),
    title: titleFor(profile, plan),
    filters:
      plan.filters.map((f) => filterLabel(profile, f)).join(" and ") ||
      "All rows",
    value:
      result.status === "success"
        ? displayValue(result.value, result.unit)
        : labels[result.status],
    context: context(plan.operation, result),
  };
}

export function remember<T>(entries: Entry<T>[], entry: Entry<T>) {
  return [entry, ...entries.filter((item) => item.key !== entry.key)].slice(
    0,
    20,
  );
}

export function matches<T>(entry: Entry<T>, search: string) {
  const { title, filters, value } = entry;
  return [title, filters, value, value.replaceAll(",", "")]
    .join(" ")
    .toLowerCase()
    .includes(search.trim().toLowerCase());
}

// The owner is mounted for one workspace revision. No tokens or source rows in entries.
export function useHistory<T>() {
  const [entries, replace] = useState<Entry<T>[]>([]);
  const record = useCallback(
    (entry: Entry<T>) => replace((previous) => remember(previous, entry)),
    [],
  );
  return { entries, replace, record };
}
export type HistoryState<T> = ReturnType<typeof useHistory<T>>;
