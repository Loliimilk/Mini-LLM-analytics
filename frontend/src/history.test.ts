import { describe, expect, it } from "vitest";
import type { Calculation, Plan, Profile } from "./api";
import {
  matches,
  planKey,
  remember,
  salesKey,
  tableEntry,
  type Entry,
} from "./history";
import { initial } from "./sales";

const plan: Plan = {
  revision: "one",
  operation: "count_rows",
  group_by: { column: "c2" },
  filters: [
    { column: "c1", operator: "eq", value: false },
    { column: "c2", operator: "is_present" },
  ],
};

describe("calculation history", () => {
  it("recognizes reordered filters and implicit value grouping without changing the saved plan", () => {
    const reversed = {
      ...plan,
      filters: [...plan.filters].reverse(),
      group_by: { column: "c2", interval: "value" } as const,
    };
    expect(planKey(reversed)).toBe(planKey(plan));
    expect(plan.filters[0]?.column).toBe("c1");
    expect(
      planKey({ ...plan, group_by: { column: "c2", interval: "year" } }),
    ).not.toBe(planKey(plan));
    expect(planKey({ ...plan, revision: "two" })).not.toBe(planKey(plan));
    expect(
      planKey({
        ...plan,
        filters: [
          { column: "c1", operator: "eq", value: "false" },
          plan.filters[1]!,
        ],
      }),
    ).not.toBe(planKey(plan));
  });

  it("uses the full sample selection regardless of field order", () => {
    const { operation, status, category, group } = initial;
    expect(salesKey({ group, status, operation, category })).toBe(
      salesKey(initial),
    );
    expect(salesKey({ ...initial, status: "Pending" })).not.toBe(
      salesKey(initial),
    );
  });

  function item(id: number): Entry<number> {
    return {
      key: String(id),
      time: new Date(0),
      selection: id,
      title: "Sum of cost",
      filters: "city is Berlin",
      value: "1,200 USD",
      context: "from 5 rows",
    };
  }
  it("keeps the most recent 20 distinct entries and moves a repeated calculation to the front", () => {
    let entries: Entry<number>[] = [];
    for (let i = 0; i < 21; i++) entries = remember(entries, item(i));
    expect(entries).toHaveLength(20);
    expect(entries.at(-1)?.selection).toBe(1);
    const updated = remember(entries, { ...item(2), value: "500" });
    expect(updated).toHaveLength(20);
    expect(updated[0]?.value).toBe("500");
    expect(updated.filter((e) => e.selection === 2)).toHaveLength(1);
    expect(entries[0]?.selection).toBe(20);
  });

  it("finds measures, filters and formatted amounts", () => {
    for (const search of ["CoSt", " berlin ", "1,200", "1200", "usd"])
      expect(matches(item(1), search)).toBe(true);
    expect(matches(item(1), "EUR")).toBe(false);
  });

  it("distinguishes zero from missing data or incompatible units without caching groups", () => {
    const profile: Profile = {
      columns: [],
      total_rows: 2,
      revision: "one",
      readings: [],
    };
    const query: Plan = {
      operation: "count_rows",
      revision: "one",
      filters: [],
    };
    const result: Calculation = {
      status: "success",
      value: 0,
      matched_rows: 2,
      contributing_rows: 2,
      unit: null,
      groups: [],
    };
    const entry = tableEntry(profile, query, result);
    expect(entry.value).toBe("0");
    expect(entry).not.toHaveProperty("groups");
    for (const [status, label] of [
      ["no_matching_rows", "No matching rows"],
      ["no_values", "No values"],
      ["incompatible_units", "Check units"],
    ] as const) {
      expect(
        tableEntry(profile, query, { ...result, status, value: null }).value,
      ).toBe(label);
    }
  });
});
