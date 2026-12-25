import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, calculate, openFile, type Session } from "./api";
import {
  compareSales,
  examples,
  format,
  initial,
  loadReport,
  salesPlan,
} from "./sales";

const session: Session = {
  token: "only-in-header",
  profile: {
    revision: "a".repeat(32),
    total_rows: 100,
    readings: ["Text", "Number (1,234.56)"],
    columns: ["status", "amount_usd", "category"].map((name, i) => ({
      name,
      id: "c" + (i + 1),
      kind: i === 1 ? "number" : "category",
      missing: 0,
      distinct: 2,
      inferred: "Text",
      reading: "Text",
      confirmed: false,
    })),
  },
};

afterEach(() => vi.unstubAllGlobals());

describe("sample plans", () => {
  it("uses the current profile IDs even when columns move", () => {
    expect(salesPlan(session, initial)).toEqual({
      revision: session.profile.revision,
      operation: "sum",
      column: "c2",
      filters: [{ column: "c1", operator: "eq", value: "Paid" }],
      group_by: { column: "c3" },
    });
  });
  it("omits a target for counts and omits the group for an overall result", () => {
    expect(
      salesPlan(session, {
        ...initial,
        operation: "count_rows",
        status: "",
        group: "",
      }),
    ).toEqual({
      revision: session.profile.revision,
      operation: "count_rows",
      filters: [],
    });
    expect(
      examples.every(
        (e) =>
          salesPlan(session, e.selection).revision === session.profile.revision,
      ),
    ).toBe(true);
  });
  it("does not interpret missing columns as an unfiltered query", () => {
    expect(() =>
      salesPlan(
        { ...session, profile: { ...session.profile, columns: [] } },
        initial,
      ),
    ).toThrow();
  });
  it("preserves exact amounts and rounds half cents up", () => {
    expect(format("100999999999999899", "sum", "RUB")).toBe(
      "100,999,999,999,999,899 RUB",
    );
    expect(format("1.005", "average")).toBe("$1.01");
    expect(format("999.995", "average")).toBe("$1,000.00");
    expect(format("0", "min")).toBe("$0");
  });
  it("orders exact sales values before rounding for display", () => {
    expect(
      compareSales("100999999999999899", "100999999999999900"),
    ).toBeLessThan(0);
    expect(compareSales("1.90", "1.9")).toBe(0);
    expect(compareSales("10.505", "10.501")).toBeGreaterThan(0);
    expect(compareSales(null, 0)).toBeLessThan(0);
  });
  it("formats sales and counts without losing zero", () => {
    expect(format("69519", "sum")).toBe("$69,519");
    expect(format("808.360465116", "average")).toBe("$808.36");
    expect(format(0, "count_rows")).toBe("0");
  });
});

describe("local HTTP boundary", () => {
  it("keeps the session out of request URLs and plans", async () => {
    const fetcher = vi
      .fn()
      .mockResolvedValue(
        Response.json(
          { code: "session_unavailable", message: "Expired" },
          { status: 401 },
        ),
      );
    vi.stubGlobal("fetch", fetcher);
    await expect(
      calculate(session, salesPlan(session, initial)),
    ).rejects.toEqual(new ApiError(401, "Expired"));
    const [url, options] = fetcher.mock.calls[0]!;
    expect(url).toBe("/api/v1/query");
    expect(options.headers.Authorization).toBe("Bearer " + session.token);
    expect(options.body).not.toContain(session.token);
  });
  it("sends bytes without including the filename", async () => {
    const fetcher = vi.fn().mockResolvedValue(Response.json(session));
    vi.stubGlobal("fetch", fetcher);
    const file = new File(["value\n5"], "private-name.CSV");
    await openFile(file);
    expect(fetcher).toHaveBeenCalledWith(
      "/api/v1/tables?format=csv",
      expect.objectContaining({
        body: file,
        headers: { "Content-Type": "application/octet-stream" },
      }),
    );
  });
  it("rejects unsupported files before transfer", async () => {
    const fetcher = vi.fn();
    vi.stubGlobal("fetch", fetcher);
    await expect(openFile(new File(["x"], "bad.exe"))).rejects.toMatchObject({
      status: 415,
    });
    expect(fetcher).not.toHaveBeenCalled();
  });
  it("does not publish a partial set of source rows", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) =>
        Response.json(
          url.includes("rows?")
            ? { rows: [] }
            : { status: "success", matched_rows: 5, groups: [] },
        ),
      ),
    );
    await expect(loadReport(session, initial)).rejects.toThrow(
      "Incomplete sample result",
    );
  });
});
