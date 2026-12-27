import { expect, it } from "vitest";
import { clarification, withClarification } from "./ClarifyQuestion";
import { isDecimal } from "./analysis";
import type { QuestionFocus, ReviewedInput } from "./api";

const date: QuestionFocus = { kind: "date_field", column: "c1" };
const cutoff: QuestionFocus = {
  kind: "cutoff",
  column: "c1",
  value: "2026-04-01",
};
const measure: QuestionFocus = { kind: "measure", column: "c2" };
const status: QuestionFocus = {
  kind: "status",
  column: "c3",
  value: 'Needs "QA"',
};

it("preserves independent choices and puts the replacement last", () => {
  const initial = [date, measure, status];
  const replaced = withClarification(initial, cutoff);
  expect(replaced).toEqual([measure, status, cutoff]);
  const rows = withClarification(replaced, { kind: "rows" });
  expect(rows).toEqual([status, cutoff, { kind: "rows" }]);
  const key: QuestionFocus = { kind: "identifier", column: "c4" };
  expect(withClarification(rows, key)).toEqual([status, cutoff, key]);
  const paid = { ...status, value: "Paid" };
  expect(withClarification(rows, paid)).toEqual([
    cutoff,
    { kind: "rows" },
    paid,
  ]);
  expect(initial).toEqual([date, measure, status]);
});

it("renders only selected aliases and hides a withheld condition including its value", () => {
  const columns: ReviewedInput["columns"] = [
    { id: "c1", label: "due", type: "date", confirmed: true },
    { id: "c3", label: "state", type: "category", confirmed: false },
  ];
  expect(clarification(cutoff, columns)).toBe(
    "Only include rows where due is before 2026-04-01.",
  );
  expect(clarification(status, columns)).toBe(
    'Only include rows where state is "Needs \\"QA\\"".',
  );
  expect(clarification(measure, columns)).toBeUndefined();
  expect(clarification(status, columns.slice(0, 1))).toBeUndefined();
});

it("keeps a numeric rule independent from the date, status and measure", () => {
  const threshold: QuestionFocus = {
    kind: "threshold",
    column: "c5",
    operator: "gt",
    value: "-0.010000000000000001",
  };
  const current = [date, status, measure];
  const all = withClarification(current, threshold);
  expect(all).toEqual([...current, threshold]);
  const replacement = { ...threshold, operator: "gte" as const };
  expect(withClarification(all, replacement)).toEqual([
    ...current,
    replacement,
  ]);
  const fields = [
    { id: "c5", label: "delta", type: "number", confirmed: true },
  ];
  for (const [operator, phrase] of [
    ["gt", "more than"],
    ["gte", "at least"],
    ["lt", "less than"],
    ["lte", "at most"],
  ] as const) {
    expect(clarification({ ...threshold, operator }, fields)).toBe(
      "Only include rows where delta is " + phrase + " -0.010000000000000001.",
    );
  }
  expect(clarification(threshold, [])).toBeUndefined();
  expect(
    clarification(threshold, [{ ...fields[0]!, label: "variance" }]),
  ).toContain("variance");
});

it("validates plain decimal input without floating-point conversion", () => {
  for (const item of ["0", "-1", "123.00", "9007199254740993.0001"])
    expect(isDecimal(item)).toBe(true);
  for (const item of ["", " ", "-", "1.", "1,23", "NaN", "1e2", "0xFF"])
    expect(isDecimal(item)).toBe(false);
});
