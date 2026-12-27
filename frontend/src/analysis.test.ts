import { describe, expect, it } from "vitest";
import {
  conditionFor,
  displayValue,
  eligible,
  fixedGroupColumn,
  groupFilters,
  modes,
  operators,
} from "./analysis";
import type { Calculation, Column, Plan } from "./api";

function column(kind: string): Column {
  return {
    id: "c1",
    name: "value",
    kind,
    reading: kind,
    confirmed: false,
    missing: 0,
    distinct: 2,
    inferred: kind,
  };
}
describe("typed plans", () => {
  it("flags only exact filters on the value grouping column", () => {
    const plan: Plan = {
      revision: "r",
      operation: "count_rows",
      filters: [{ column: "c1", operator: "eq", value: "2026-03-19" }],
    };
    expect(fixedGroupColumn(plan)).toBeUndefined();
    plan.group_by = { column: "c2" };
    expect(fixedGroupColumn(plan)).toBeUndefined();
    plan.group_by = { column: "c1", interval: "year" };
    expect(fixedGroupColumn(plan)).toBeUndefined();
    plan.group_by = { column: "c1" };
    expect(fixedGroupColumn(plan)).toBe("c1");
    plan.group_by.interval = "value";
    expect(fixedGroupColumn(plan)).toBe("c1");
    plan.filters = [{ column: "c1", operator: "gte", value: "2026-03-19" }];
    expect(fixedGroupColumn(plan)).toBeUndefined();
  });
  it("only offers numeric measures for numbers", () => {
    const columns = ["year", "identifier", "date", "number", "boolean"].map(
      column,
    );
    expect(eligible(columns, "sum")).toEqual([column("number")]);
    expect(eligible(columns, "count_rows")).toEqual([]);
    expect(eligible(columns, "count_distinct")).toEqual(columns);
    expect(operators(column("boolean"))).toEqual([
      "eq",
      "is_missing",
      "is_present",
    ]);
    expect(operators(column("date"))).toContain("gte");
  });
  it("keeps precise decimals and leading zeros", () => {
    const exact = "9007199254740993.01";
    expect(conditionFor(column("number"), "gt", exact).value).toBe(exact);
    expect(displayValue(exact, "USD")).toBe("9,007,199,254,740,993.01 USD");
    expect(conditionFor(column("identifier"), "eq", "007").value).toBe("007");
    expect(() => conditionFor(column("number"), "lt", "1,5")).toThrow();
  });
  it("retains false, zero and integer years and drops obsolete operands", () => {
    expect(conditionFor(column("boolean"), "eq", "false").value).toBe(false);
    expect(conditionFor(column("number"), "eq", "0").value).toBe("0");
    expect(conditionFor(column("year"), "eq", "2024").value).toBe(2024);
    expect(
      conditionFor(column("year"), "is_missing", "2024"),
    ).not.toHaveProperty("value");
    expect(() => conditionFor(column("year"), "eq", "24")).toThrow();
  });
  it("uses the entire calendar year or a missing key for drill-down", () => {
    const by = { column: "c2", interval: "year" } as const;
    expect(groupFilters(by, 2024)).toEqual([
      { column: "c2", operator: "gte", value: "2024-01-01" },
      { column: "c2", operator: "lte", value: "2024-12-31" },
    ]);
    expect(groupFilters(by, null)).toEqual([
      { column: "c2", operator: "is_missing" },
    ]);
    expect(groupFilters({ column: "c2" }, "-1.23E-7", "number")[0]?.value).toBe(
      "-0.000000123",
    );
    expect(groupFilters({ column: "c2" }, "1E-7", "text")[0]?.value).toBe(
      "1E-7",
    );
    expect(groupFilters({ column: "c2" }, false)[0]?.value).toBe(false);
  });
});

describe("chart options", () => {
  const plan: Plan = {
    operation: "sum",
    revision: "r",
    filters: [],
    column: "c1",
  };
  function result(...values: Calculation["value"][]): Calculation {
    return {
      status: "success",
      unit: null,
      matched_rows: values.length,
      contributing_rows: values.length,
      value: "3",
      groups: values.map((value, i) => ({
        key: String(i),
        value,
        matched_rows: 1,
        contributing_rows: 1,
      })),
    };
  }
  it("shows shares only for additive, complete group values", () => {
    expect(modes(plan, result("1", "2"))).toEqual({ bars: true, donut: true });
    for (const operation of [
      "count_distinct",
      "average",
      "min",
      "max",
    ] as const) {
      expect(modes({ ...plan, operation }, result("1", "2"))).toEqual({
        bars: true,
        donut: false,
      });
    }
    expect(modes(plan, result(null, "3"))).toEqual({
      bars: true,
      donut: false,
    });
  });
  it("falls back to a table for negative, zero or unrepresentable scales", () => {
    for (const values of [
      ["-1", "4"],
      ["0", "0"],
      ["1e-500", "3"],
      ["1e500", "3"],
    ]) {
      expect(modes(plan, result(...values))).toEqual({
        bars: false,
        donut: false,
      });
    }
  });
});
