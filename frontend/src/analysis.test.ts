import { describe, expect, it } from "vitest";
import {
  cellLabel,
  conditionFor,
  displayValue,
  eligible,
  filterLabel,
  fixedGroupColumn,
  groupFilters,
  modes,
  operators,
  textLiteral,
} from "./analysis";
import type { Calculation, Column, Condition, Plan } from "./api";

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
describe("exact value labels", () => {
  function label(
    kind: string,
    operator: Condition["operator"],
    value?: Condition["value"],
  ) {
    return filterLabel(
      { columns: [column(kind)], readings: [], total_rows: 1, revision: "r" },
      { column: "c1", operator, value },
    );
  }
  it("distinguishes text from presence checks and leaves typed scalars unquoted", () => {
    for (const word of ["missing", "present"] as const) {
      expect(label("category", "eq", word)).toBe('value is "' + word + '"');
      expect(
        label("category", word === "missing" ? "is_missing" : "is_present"),
      ).toBe("value is " + word);
    }
    expect(label("identifier", "eq", "001")).toBe('value is "001"');
    expect(label("text", "eq", "false")).toBe('value is "false"');
    expect(label("boolean", "eq", false)).toBe("value is false");
    expect(label("year", "eq", 2024)).toBe("value is 2024");
    expect(label("number", "gte", "0.00")).toBe("value ≥ 0.00");
    expect(label("date", "lt", "2024-01-01")).toBe("value < 2024-01-01");
  });

  it("keeps literal markers, blanks and whitespace distinct even after HTML collapses spaces", () => {
    const keys = [
      null,
      "Missing value",
      "(Missing)",
      "missing",
      "Paid",
      "Paid ",
      " Paid",
      "Paid  ",
      "Paid␠",
      "Paid\u00a0",
      "Paid\\u00a0",
      "Paid\t",
      "Paid\\t",
      "A B",
      "A  B",
      '"Paid␠"',
    ];
    const displayed = keys.map((v) => cellLabel(v).trim().replace(/\s+/g, " "));
    expect(new Set(displayed).size).toBe(keys.length);
    expect(cellLabel(null)).toBe("Missing value");
    expect(cellLabel("A B")).toBe("A B");
    expect(textLiteral(" Paid  ")).toBe('"␠Paid␠␠"');
    expect(textLiteral('A "B"\nC')).toBe('"A \\"B\\"\\nC"');
    expect(textLiteral("Paid␠")).toBe('"Paid\\u2420"');
    expect(textLiteral("A\u00a0B")).toBe('"A\\u00a0B"');
  });
});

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
