import { expect, test, type Page } from "@playwright/test";
import type {
  CategoryCheck,
  Condition,
  Plan,
  ReviewIssue,
  TextCheck,
} from "../src/api";

const text =
  "vehicle_id,sale_year,accident_date,repair_cost\n001,2022,2024-01-15,500\n001,2022,2024-05-10,300\n002,2024,2024-06-08,400\n003,2024,2025-03-20,";
const button = (page: Page, name: string) =>
  page.getByRole("button", { name, exact: true });
async function upload(page: Page, content: string, name = "vehicles.csv") {
  await button(page, "Upload file").click();
  await page.locator("input[type=file]").setInputFiles({
    name,
    mimeType: "text/csv",
    buffer: Buffer.from(content),
  });
}
async function activate(page: Page, content: string, name?: string) {
  await upload(page, content, name);
  await button(page, "Use this file").click();
  await expect(
    page.getByRole("heading", { name: "Table overview" }),
  ).toBeVisible();
  await expect(
    page.getByRole("region", { name: "Source rows" }).getByRole("cell").first(),
  ).toBeVisible();
}
test.beforeEach(async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("$69,519", { exact: true })).toBeVisible();
});
test.afterEach(async ({ page }) => {
  await page.goto("about:blank");
});

test("cancel, reject and replace files without leaking sample state or sessions", async ({
  page,
}) => {
  await activate(page, text);
  await expect(page.getByText("Sample", { exact: true })).toHaveCount(0);
  await expect(page.getByText("001", { exact: true })).toHaveCount(2);
  await expect(page.getByText("1 missing cell")).toBeVisible();
  await button(page, "History").click();
  await expect(page.getByText("No calculations yet")).toBeVisible();
  await expect(page.getByRole("dialog")).not.toContainText("sales.csv");
  await page.keyboard.press("Escape");
  await upload(page, "a,a\nx,y", "bad.csv");
  await expect(page.getByRole("alert")).toContainText("Duplicate");
  await page.keyboard.press("Escape");
  for (let i = 0; i < 4; i++) {
    await upload(page, "value\n9", "other.csv");
    await expect(button(page, "Use this file")).toBeVisible();
    await page.keyboard.press("Escape");
  }
  await expect(button(page, "vehicles.csv")).toBeVisible();
  await activate(page, "id\nabc", "sales.csv");
  await expect(page.getByText("abc")).toBeVisible();
  await expect(page.getByText("001", { exact: true })).toHaveCount(0);
  await button(page, "sales.csv").click();
  await button(page, "Return to sales sample").click();
  await expect(page.getByText("86 of 100 deals")).toBeVisible();
  // The dialog button may leave the pointer over a group instead of the total.
  await page.mouse.move(0, 0);
  await expect(page.getByText("$69,519", { exact: true })).toBeVisible();
});

test("validate the whole column, preview changes and recover original identifiers", async ({
  page,
}) => {
  await activate(
    page,
    "code,when,bad\n007,03/04/2024,1\n7,04/03/2024,2\n008,,3\n009,,4\n010,,5\n011,,invalid",
  );
  const dialog = page.getByRole("dialog");
  const select = dialog.getByRole("combobox");
  await button(page, "Edit bad").click();
  await select.selectOption("Number (1,234.56)");
  await expect(dialog.getByRole("alert")).toContainText("row 7");
  await expect(button(page, "Apply type")).toBeDisabled();
  await button(page, "Cancel").click();
  await button(page, "Review columns").click();
  await dialog.getByRole("button", { name: /^code/ }).click();
  await select.selectOption("Number (1,234.56)");
  await expect(dialog.getByRole("status")).toContainText(
    "Different values will merge",
  );
  await button(page, "Apply type").click();
  await expect(dialog).toHaveCount(0);
  await expect(page.getByRole("cell", { name: "7", exact: true })).toHaveCount(
    2,
  );
  await button(page, "Edit code").click();
  await select.selectOption("Identifier");
  await expect(
    dialog.getByRole("cell", { name: "007", exact: true }),
  ).toHaveCount(2);
  await button(page, "Apply type").click();
  await expect(dialog).toHaveCount(0);
  await expect(
    page.getByRole("cell", { name: "007", exact: true }),
  ).toBeVisible();
  await button(page, "Edit when").click();
  await select.selectOption("Date (DD/MM/YYYY)");
  await expect(dialog.getByText("2024-04-03")).toBeVisible();
  await button(page, "Apply type").click();
  await expect(dialog).toHaveCount(0);
  await expect(page.getByRole("cell", { name: "2024-04-03" })).toBeVisible();
});

test("a stale edit requires a refreshed profile before another save", async ({
  page,
}) => {
  await activate(page, text);
  await page.route(
    "**/api/v1/table",
    async (route) => {
      if (route.request().method() !== "PATCH") return route.continue();
      // A competing edit claims the same revision before the user's request arrives.
      const change = route.request().postDataJSON();
      const first = await route.fetch({
        postData: { ...change, reading: "Text" },
      });
      expect(first.status()).toBe(200);
      await route.continue();
    },
    { times: 1 },
  );
  await button(page, "Edit sale_year").click();
  await button(page, "Confirm type").click();
  await expect(page.getByRole("alert")).toContainText("Refresh");
  await button(page, "Refresh table").click();
  await expect(button(page, "Edit sale_year")).toContainText("Text");
});

test("long headers and filenames fit a narrow screen, and rows beyond 100 are accessible", async ({
  page,
}) => {
  await page.setViewportSize({ width: 320, height: 610 });
  const data = [
    "column".repeat(12) + ",available",
    ...Array.from({ length: 101 }, (_, i) => i + 1 + ",true"),
  ].join("\n");
  await activate(page, data, "filename".repeat(18) + ".csv");
  for (let i = 0; i < 10; i++) await button(page, "Next rows").click();
  await expect(page.getByText("101–101 of 101 rows")).toBeVisible();
  await expect(button(page, "Next rows")).toBeDisabled();
  await expect(
    page.getByRole("cell", { name: "true", exact: true }),
  ).toBeVisible();
  await button(page, "Review columns").click();
  expect(
    await page.evaluate(
      () =>
        document.documentElement.scrollWidth <=
        document.documentElement.clientWidth,
    ),
  ).toBe(true);
  expect(
    await page
      .getByRole("dialog")
      .evaluate((node) => node.scrollWidth <= node.clientWidth),
  ).toBe(true);
  await page.keyboard.press("Escape");
  await button(page, "Edit available").click();
  await button(page, "Confirm type").click();
  await expect(page.getByText("1–10 of 101 rows")).toBeVisible();
});

async function choose(page: Page, name: string, label: string) {
  await page
    .getByRole("dialog")
    .getByRole("combobox", { name, exact: true })
    .selectOption({ label });
}
async function measure(page: Page, operation: string, column?: string) {
  await button(page, "Measure").click();
  await choose(page, "Calculation", operation);
  if (column) await choose(page, "Column", column);
  await button(page, "Apply").click();
}
const result = (page: Page) =>
  page.getByRole("region", { name: "Calculation result" });
const source = (page: Page) =>
  page.getByRole("region", { name: "Source rows" });

test("vehicle log distinguishes incidents, unique vehicles and missing costs", async ({
  page,
}) => {
  await activate(page, text);
  await button(page, "Group by").click();
  await choose(page, "Column", "accident_date");
  await choose(page, "Interval", "Year");
  await button(page, "Apply").click();
  await expect(result(page).locator("strong").first()).toHaveText("4");
  await expect(
    result(page).getByRole("row").nth(1).getByRole("cell").last(),
  ).toHaveText("3");
  await measure(page, "Count distinct", "vehicle_id");
  await expect(
    page.getByRole("heading", { name: /^Distinct values/ }),
  ).toBeVisible();
  await expect(result(page)).toHaveCount(1);
  await expect(result(page).locator("strong").first()).toHaveText("3");
  await expect(
    result(page).getByRole("row").nth(1).getByRole("cell").last(),
  ).toHaveText("2");
  await expect(page.locator("option[value=donut]")).toHaveCount(0);
  await measure(page, "Average", "repair_cost");
  await expect(result(page).locator("strong").first()).toHaveText("400");
  await expect(source(page).getByText("Excluded")).toBeVisible();
  await expect(result(page).getByText("—")).toBeVisible();
  await button(page, "2025").click();
  await button(page, "Filter to this group").click();
  await expect(
    page.getByText("All matching values are missing."),
  ).toBeVisible();
  await expect(source(page).getByRole("row")).toHaveCount(2);
  await button(page, "Remove accident_date ≥ 2025-01-01").click();
  await expect(result(page).locator("strong").first()).toHaveText("400");
  await button(page, "Edit repair_cost").click();
  await button(page, "Confirm type").click();
  await expect(
    page.getByRole("heading", { name: "Table overview" }),
  ).toBeVisible();
  await expect(result(page)).toHaveCount(0);
  await expect(button(page, "Filters")).toBeVisible();
});

test("vehicle log supports interactive group slices and compact mobile filters", async ({
  page,
}) => {
  await activate(page, text);
  await button(page, "Group by").click();
  await choose(page, "Column", "vehicle_id");
  await button(page, "Apply").click();
  await expect(result(page).locator("circle")).toHaveCount(3);
  await page.mouse.move(0, 0);
  await page.setViewportSize({ width: 320, height: 590 });
  await button(page, "001").click();
  await button(page, "Filter to this group").click();
  await expect(source(page).getByRole("row")).toHaveCount(3);
  await button(page, 'vehicle_id is "001"').click();
  await button(page, "+ Add filter").click();
  await page
    .getByLabel("Filter column", { exact: true })
    .last()
    .selectOption({ label: "repair_cost" });
  await page.getByLabel("Comparison").last().selectOption("gt");
  await page.getByLabel("Filter value").last().fill("500");
  await expect(page.getByRole("dialog")).toBeInViewport({ ratio: 1 });
  expect(
    await page
      .getByRole("dialog")
      .evaluate((node) =>
        [node, ...node.querySelectorAll("div")].every(
          (el) => el.scrollWidth <= el.clientWidth,
        ),
      ),
  ).toBe(true);
  await button(page, "Apply").click();
  await expect(page.getByText("No rows match these filters.")).toBeVisible();
  await expect(source(page)).toHaveCount(0);
  expect(
    await page.evaluate(
      () =>
        document.documentElement.scrollWidth <=
        document.documentElement.clientWidth,
    ),
  ).toBe(true);
  await button(page, "Reset").click();
  await expect(source(page).getByRole("row")).toHaveCount(5);
});

test("exact status values and blank cells stay distinct through drill-down and history", async ({
  page,
}) => {
  await activate(
    page,
    'status,amount\nmissing,10\n,90\n(Missing),20\nPaid,30\n"Paid ",40',
    "orders.csv",
  );
  await measure(page, "Sum", "amount");
  await button(page, "Group by").click();
  await choose(page, "Column", "status");
  await button(page, "Apply").click();
  const groups = result(page).getByRole("table", { name: "Group results" });
  const dialog = page.getByRole("dialog");
  const group = (name: string) =>
    groups.getByRole("button", { name, exact: true });
  await expect(result(page).locator("circle")).toHaveCount(5);
  for (const name of [
    '"missing"',
    "Missing value",
    '"(Missing)"',
    "Paid",
    '"Paid␠"',
  ])
    await expect(group(name)).toHaveCount(1);

  for (const [name, chip, value, total] of [
    ['"missing"', 'status is "missing"', "missing", "10"],
    ["Missing value", "status is missing", null, "90"],
    ['"Paid␠"', 'status is "Paid␠"', "Paid ", "40"],
  ] as const) {
    await group(name).focus();
    await expect(result(page).getByTitle(name, { exact: true })).toHaveText(
      name,
    );
    await group(name).press("Enter");
    await expect(dialog).toHaveAccessibleName(name);
    if (value === "Paid ")
      await expect(dialog).toContainText("Each ␠ marks one space.");
    const request = page.waitForRequest("**/api/v1/query");
    await button(page, "Filter to this group").click();
    expect((await request).postDataJSON().filters).toEqual([
      value === null
        ? { column: "c1", operator: "is_missing" }
        : { column: "c1", operator: "eq", value },
    ]);
    await expect(result(page).locator("strong").first()).toHaveText(total);
    await expect(
      source(page).getByRole("cell", { name, exact: true }),
    ).toHaveCount(1);
    await expect(button(page, chip)).toBeVisible();
    if (value === "Paid ") {
      await button(page, chip).click();
      await expect(dialog.getByLabel("Filter value")).toHaveValue(value);
      await expect(dialog).toContainText('Matches "Paid␠"');
      await expect(dialog.locator('option[value="Paid "]')).toHaveAttribute(
        "label",
        name,
      );
      await page.keyboard.press("Escape");
    }
    await button(page, "Remove " + chip).click();
    await expect(result(page).locator("circle")).toHaveCount(5);
  }
  await page.setViewportSize({ width: 320, height: 568 });
  await button(page, "History").click();
  for (const label of [
    'status is "missing"',
    "status is missing",
    'status is "Paid␠"',
  ])
    await expect(dialog.getByText(label, { exact: true })).toHaveCount(1);
  await dialog.getByText('status is "Paid␠"', { exact: true }).click();
  await expect(button(page, 'status is "Paid␠"')).toBeVisible();
  await expect(result(page).locator("strong").first()).toHaveText("40");
});

test("quantity totals stay unitless when a currency column is present", async ({
  page,
}) => {
  await activate(page, "item,quantity,currency\nA,2,USD\nB,3,USD");
  await measure(page, "Sum", "quantity");
  await expect(result(page).locator("strong")).toHaveText("5");
});

test("numeric units and price can be summed independently", async ({
  page,
}) => {
  await activate(page, "item,units,price\nA,2,10\nB,3,20");
  await measure(page, "Sum", "units");
  await expect(result(page).locator("strong")).toHaveText("5");
  await measure(page, "Sum", "price");
  await expect(result(page).locator("strong")).toHaveText("30");
});

test("mixed currencies require a single unit and a real zero remains visible", async ({
  page,
}) => {
  await activate(page, "price,currency\n0,USD\n25,EUR\n30,EUR");
  await measure(page, "Sum", "price");
  await expect(
    page.getByText(/Units are missing or inconsistent/),
  ).toBeVisible();
  await button(page, "Filters").click();
  await choose(page, "Filter column", "currency");
  await page.getByLabel("Filter value").fill("USD");
  await button(page, "Apply").click();
  await expect(result(page).locator("strong")).toHaveText("0 USD");
  await expect(source(page).getByRole("row")).toHaveCount(2);
});
test("row and group paging are independent and failed changes preserve the last result", async ({
  page,
}) => {
  const rows = Array.from({ length: 26 }, (_, i) =>
    [i + 1, i % 2 === 0].join(","),
  );
  await activate(page, ["score,available", ...rows].join("\n"));
  await button(page, "Group by").click();
  await choose(page, "Column", "score");
  await button(page, "Apply").click();
  await button(page, "Next groups").click();
  await expect(page.getByText("11–20 of 26 groups")).toBeVisible();
  await expect(page.getByText("1–10 of 26 rows")).toBeVisible();
  await button(page, "Filters").click();
  await choose(page, "Filter column", "available");
  await choose(page, "Filter value", "false");
  await button(page, "Apply").click();
  await expect(page.getByText("1–10 of 13 groups")).toBeVisible();
  await button(page, "Next rows").click();
  await expect(page.getByText("11–13 of 13 rows")).toBeVisible();
  await expect(source(page).getByRole("row")).toHaveCount(4);
  await expect(source(page).getByRole("cell", { name: "false" })).toHaveCount(
    3,
  );
  const queries: Plan[] = [];
  page.on("request", (req) => {
    if (req.url().endsWith("/query")) queries.push(req.postDataJSON());
  });
  await page.route("**/api/v1/query", (route) => route.abort(), { times: 1 });
  await measure(page, "Maximum", "score");
  await expect(page.getByRole("alert")).toContainText(
    "The previous result is still shown.",
  );
  await expect(page.getByText("11–13 of 13 rows")).toBeVisible();
  await expect(result(page).locator("strong").first()).toHaveText("13");
  await button(page, "Retry calculation").click();
  await expect(result(page).locator("strong").first()).toHaveText("26");
  expect(queries).toHaveLength(2);
  expect(queries[1]).toEqual(queries[0]);
  await expect(page.getByRole("alert")).toHaveCount(0);
  await expect(page.getByText("1–10 of 13 rows")).toBeVisible();
});

test("reset discards a failed calculation and keeps successful history", async ({
  page,
}) => {
  await activate(page, text);
  await measure(page, "Count rows");
  await expect(result(page).locator("strong")).toHaveText("4");
  await page.route("**/api/v1/query", (route) => route.abort(), { times: 1 });
  await measure(page, "Sum", "repair_cost");
  await expect(button(page, "Retry calculation")).toBeVisible();
  await button(page, "Reset").click();
  await expect(page.getByRole("alert")).toHaveCount(0);
  await expect(result(page)).toHaveCount(0);
  await button(page, "History").click();
  const dialog = page.getByRole("dialog");
  await expect(dialog.getByText("1 calculation")).toBeVisible();
  await expect(dialog.getByText("Row count")).toBeVisible();
});

test("a revision change during a failed request prevents retrying the old plan", async ({
  page,
}) => {
  await activate(page, text);
  await measure(page, "Count rows");
  await expect(result(page).locator("strong")).toHaveText("4");
  await page.route(
    "**/api/v1/query",
    async (route) => {
      // Simulate a competing edit while the browser loses the calculation response.
      const request = route.request();
      const edit = await route.fetch({
        url: new URL("table", request.url()).href,
        method: "PATCH",
        postData: {
          revision: request.postDataJSON().revision,
          column: "c4",
          reading: "Text",
        },
      });
      expect(edit.status()).toBe(200);
      await route.abort();
    },
    { times: 1 },
  );
  await measure(page, "Sum", "repair_cost");
  const stale = page.waitForResponse("**/api/v1/query");
  await button(page, "Retry calculation").click();
  expect((await stale).status()).toBe(409);
  await expect(button(page, "Retry calculation")).toHaveCount(0);
  await button(page, "Refresh table").click();
  await expect(button(page, "Edit repair_cost")).toContainText("Text");
  await expect(result(page)).toHaveCount(0);
  await button(page, "History").click();
  await expect(page.getByText("No calculations yet")).toBeVisible();
});

test("a stale calculation requires a rebuild even if the revision is unchanged", async ({
  page,
}) => {
  await activate(page, text);
  await measure(page, "Count rows");
  await expect(result(page).locator("strong")).toHaveText("4");
  let queries = 0;
  page.on("request", (req) => {
    if (req.url().endsWith("/query")) queries++;
  });
  await page.route(
    "**/api/v1/query",
    (route) =>
      route.fulfill({ status: 409, json: { message: "Refresh the profile." } }),
    { times: 1 },
  );
  await measure(page, "Sum", "repair_cost");
  await expect(page.getByRole("alert")).toContainText("Refresh the profile.");
  await expect(button(page, "Retry calculation")).toHaveCount(0);
  const profile = page.waitForResponse(
    (res) => res.url().endsWith("/table") && res.request().method() === "GET",
  );
  await button(page, "Refresh table").click();
  expect((await profile).status()).toBe(200);
  await expect(page.getByRole("alert")).toHaveCount(0);
  await expect(
    page.getByRole("heading", { name: "Table overview" }),
  ).toBeVisible();
  await expect(result(page)).toHaveCount(0);
  expect(queries).toBe(1);
  await measure(page, "Sum", "repair_cost");
  await expect(result(page).locator("strong")).toHaveText("1,200");
  expect(queries).toBe(2);
});

test("upload history restores grouped filters via the API, survives reset and clears on a new revision", async ({
  page,
}) => {
  await activate(page, text);
  await button(page, "Group by").click();
  await choose(page, "Column", "accident_date");
  await choose(page, "Interval", "Year");
  await button(page, "Apply").click();
  await button(page, "2024").click();
  await button(page, "Filter to this group").click();
  await expect(source(page).getByRole("row")).toHaveCount(4);
  await measure(page, "Count distinct", "vehicle_id");
  await expect(result(page).locator("strong").first()).toHaveText("2");
  await button(page, "Reset").click();
  await upload(page, "item\nother");
  await expect(button(page, "Use this file")).toBeVisible();
  await page.keyboard.press("Escape");
  const dialog = page.getByRole("dialog");
  await button(page, "History").click();
  await expect(dialog.getByText("3 calculations")).toBeVisible();
  await expect(dialog.getByText("Current")).toHaveCount(0);
  const request = page.waitForRequest((req) => req.url().endsWith("/query"));
  await dialog
    .getByRole("button", { name: /Distinct values in vehicle_id/ })
    .click();
  expect((await request).postDataJSON()).toMatchObject({
    operation: "count_distinct",
    group_by: { interval: "year" },
    filters: [
      { operator: "gte", value: "2024-01-01" },
      { operator: "lte", value: "2024-12-31" },
    ],
  });
  await expect(source(page).getByRole("row")).toHaveCount(4);
  await expect(result(page).locator("strong").first()).toHaveText("2");
  await button(page, "History").click();
  await expect(dialog.getByText("3 calculations")).toBeVisible();
  await expect(dialog.locator("[aria-current=true]")).toContainText(
    "Distinct values",
  );
  await page.keyboard.press("Escape");
  await page.route("**/api/v1/query", (route) => route.abort(), { times: 1 });
  await measure(page, "Sum", "repair_cost");
  await expect(button(page, "Retry calculation")).toBeVisible();
  await button(page, "Edit repair_cost").click();
  await button(page, "Confirm type").click();
  await expect(button(page, "Retry calculation")).toHaveCount(0);
  await button(page, "History").click();
  await expect(dialog.getByText("No calculations yet")).toBeVisible();
});

test("upload history supports search, removal, undo and clear on a narrow screen", async ({
  page,
}) => {
  await activate(page, text);
  for (const op of [
    "Count rows",
    "Sum",
    "Minimum",
    "Maximum",
    "Average",
    "Count distinct",
  ]) {
    await measure(page, op);
    await expect(result(page)).toBeVisible();
  }
  await page.setViewportSize({ width: 320, height: 568 });
  await button(page, "History").click();
  const dialog = page.getByRole("dialog");
  await expect(dialog.getByText("6 calculations")).toBeVisible();
  const search = dialog.getByRole("searchbox");
  await search.fill("unknown");
  await expect(dialog.getByText("No matching calculations")).toBeVisible();
  await search.fill("1200");
  await expect(dialog.getByText("Sum of repair_cost")).toBeVisible();
  await button(page, "Remove from history").click();
  await expect(dialog.getByText("No matching calculations")).toBeVisible();
  await button(page, "Undo").click();
  await expect(dialog.getByText("Sum of repair_cost")).toBeVisible();
  await search.fill("");
  await expect(button(page, "Clear history")).toBeInViewport({ ratio: 1 });
  expect(await dialog.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(
    true,
  );
  await button(page, "Clear history").click();
  await expect(dialog.getByText("No calculations yet")).toBeVisible();
  await button(page, "Undo").click();
  await expect(dialog.getByText("6 calculations")).toBeVisible();
  await button(page, "Clear history").click();
  await page.keyboard.press("Escape");
  await expect(result(page).locator("strong").first()).toHaveText("3");
  await button(page, "History").click();
  await expect(dialog.getByText("No calculations yet")).toBeVisible();
  await expect(button(page, "Undo")).toHaveCount(0);
});

test("upload history is isolated across same-name files and expires with the session", async ({
  page,
}) => {
  await activate(page, text);
  await measure(page, "Sum", "repair_cost");
  await expect(result(page)).toBeVisible();
  await activate(page, "distance\n56\n33");
  await button(page, "History").click();
  await expect(page.getByText("No calculations yet")).toBeVisible();
  await page.keyboard.press("Escape");
  await measure(page, "Sum", "distance");
  await expect(result(page)).toContainText("89");
  await page.route("**/api/v1/query", (route) => route.abort(), { times: 1 });
  await measure(page, "Count rows");
  await expect(button(page, "Retry calculation")).toBeVisible();
  await page.route(
    "**/api/v1/query",
    (route) =>
      route.fulfill({ status: 401, json: { message: "Session expired." } }),
    { times: 1 },
  );
  await button(page, "Retry calculation").click();
  await expect(page.getByRole("alert")).toContainText("Session expired");
  await expect(button(page, "Retry calculation")).toHaveCount(0);
  await expect(button(page, "History")).toHaveCount(0);
  await expect(source(page)).toHaveCount(0);
  await button(page, "Return to sample").click();
  await button(page, "History").click();
  await expect(page.getByRole("dialog")).toContainText("sales.csv");
  await expect(page.getByRole("dialog")).not.toContainText("distance");
});

test("failed history requests leave the displayed result and current marker intact", async ({
  page,
}) => {
  await activate(page, text);
  await measure(page, "Count rows");
  await expect(result(page)).toContainText("4");
  await measure(page, "Sum", "repair_cost");
  await expect(result(page)).toContainText("1,200");
  await button(page, "History").click();
  const dialog = page.getByRole("dialog");
  await page.route("**/api/v1/query", (route) => route.abort(), { times: 1 });
  await dialog.getByRole("button", { name: /Row count/ }).click();
  await expect(page.getByRole("alert")).toContainText(
    "Could not apply changes",
  );
  await expect(result(page)).toContainText("1,200");
  await button(page, "History").click();
  await expect(dialog.locator("[aria-current=true]")).toContainText(
    "Sum of repair_cost",
  );
  await expect(dialog.getByText("2 calculations")).toBeVisible();
  await dialog.getByRole("button", { name: /Row count/ }).click();
  await expect(page.getByRole("heading", { name: "Row count" })).toBeVisible();
  await expect(page.getByRole("alert")).toHaveCount(0);
  await page.reload();
  await button(page, "History").click();
  await expect(dialog.getByText("1 calculation")).toBeVisible();
  await expect(dialog).not.toContainText("repair_cost");
});

test("AI review shares only approved fields and runs the plan through the local engine", async ({
  page,
}) => {
  let revision = "";
  page.on("response", async (response) => {
    if (response.url().includes("/tables?format=csv"))
      revision = (await response.json()).profile.revision;
  });
  const provider = {
    enabled: true,
    local: false,
    host: "example.invalid",
    model: "offline-test",
  };
  await page.route("**/api/v1/planner", (route) =>
    route.fulfill({ json: provider }),
  );
  let calls = 0;
  let queries = 0;
  page.on("request", (req) => {
    if (req.url().endsWith("/query")) queries++;
  });
  await page.route("**/api/v1/plan", async (route) => {
    calls++;
    expect(route.request().postDataJSON()).toEqual({
      host: provider.host,
      model: provider.model,
      approved: true,
      revision,
      question: "What is the average cost?",
      columns: [{ id: "c4", label: "cost" }],
    });
    await route.fulfill({
      json: {
        status: "review",
        latency_ms: 25,
        attempts: 1,
        input_tokens: 42,
        output_tokens: 11,
        plan: {
          revision,
          operation: "average",
          column: "c4",
          filters: [],
          group_by: null,
        },
      },
    });
  });
  await activate(page, text);
  await page.getByRole("searchbox").fill("What is the average cost?");
  await button(page, "Ask").click();
  const dialog = page.getByRole("dialog");
  await expect(dialog).toContainText("Remote provider");
  await button(page, "Cancel").click();
  expect(calls).toBe(0);
  await button(page, "Ask").click();
  await expect(button(page, "Send to model")).toBeDisabled();
  await dialog.getByRole("checkbox", { name: "Share repair_cost" }).check();
  await dialog
    .getByRole("textbox", { name: "Label for repair_cost" })
    .fill("cost");
  await button(page, "Send to model").click();
  await expect(dialog).toContainText("Average of repair_cost");
  await dialog.getByText("Column types (1 inferred)").click();
  await expect(dialog).toContainText("Shared as cost");
  expect(queries).toBe(0);
  await page.route(
    "**/api/v1/query",
    (route) =>
      route.fulfill({ status: 503, json: { message: "Try again later." } }),
    { times: 1 },
  );
  await button(page, "Run calculation").click();
  await expect(page.getByRole("alert")).toContainText("Try again later.");
  await button(page, "Retry calculation").click();
  await expect(result(page).locator("strong")).toHaveText("400");
  expect(queries).toBe(2);
  expect(calls).toBe(1);
  await button(page, "Reset").click();
  await button(page, "History").click();
  await dialog.getByRole("button", { name: /Average of repair_cost/ }).click();
  await expect(result(page).locator("strong")).toHaveText("400");
  expect(calls).toBe(1);
});

test("questions stay optional and failed or ambiguous proposals keep the previous calculation", async ({
  page,
}) => {
  await activate(page, text);
  await measure(page, "Count rows");
  await expect(result(page).locator("strong")).toHaveText("4");
  await button(page, "Examples").click();
  await button(page, "How many rows are in this table?").click();
  await button(page, "Ask").click();
  const dialog = page.getByRole("dialog");
  await expect(dialog).toContainText("AI is disabled");
  await button(page, "Cancel").click();
  await page.route("**/api/v1/planner", (route) =>
    route.fulfill({
      json: {
        enabled: true,
        local: true,
        host: "localhost",
        model: "offline-test",
      },
    }),
  );
  await page.getByRole("searchbox").fill("How many cars in 2024?");
  let attempts = 0;
  await page.route("**/api/v1/plan", (route) => {
    attempts++;
    if (attempts === 1)
      return route.fulfill({
        status: 504,
        json: { message: "The model timed out." },
      });
    return route.fulfill({
      json: {
        status: "clarify",
        reason: "date_field",
        plan: null,
        attempts: 1,
        latency_ms: 1,
        input_tokens: null,
        output_tokens: null,
      },
    });
  });
  await page.setViewportSize({ width: 320, height: 568 });
  await button(page, "Ask").click();
  await expect(dialog).toContainText("Local model");
  expect(await dialog.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(
    true,
  );
  await button(page, "Send to model").click();
  await expect(dialog.getByRole("alert")).toContainText("timed out");
  await button(page, "Send to model").click();
  await expect(dialog).toHaveAccessibleName("Clarify question");
  await expect(dialog.getByRole("status")).toContainText(
    "sale_year or accident_date",
  );
  await expect(button(page, "Run calculation")).toHaveCount(0);
  await button(page, "Edit question").click();
  await expect(result(page).locator("strong")).toHaveText("4");
  await button(page, "History").click();
  await expect(dialog.getByText("1 calculation")).toBeVisible();
});

test("generated questions use only the selected alias and reviewed row definition", async ({
  page,
}) => {
  const provider = {
    enabled: true,
    local: false,
    host: "example.invalid",
    model: "offline-test",
  };
  await page.route("**/api/v1/planner", (route) =>
    route.fulfill({ json: provider }),
  );
  let calls = 0;
  await page.route("**/api/v1/plan", (route) => {
    calls++;
    const data = route.request().postDataJSON();
    expect(data.question).toBe("What is the average of fee?");
    expect(data.columns).toEqual([{ id: "c4", label: "fee" }]);
    expect(data.row_definition).toBe("One recorded accident.");
    expect(route.request().postData()).not.toContain("repair_cost");
    return route.fulfill({
      json: {
        status: "clarify",
        reason: "date_field",
        plan: null,
        attempts: 1,
        latency_ms: 2,
      },
    });
  });
  await activate(page, text);
  await button(page, "Examples").click();
  await button(page, "What is the average of repair_cost?").click();
  await button(page, "Ask").click();
  const dialog = page.getByRole("dialog");
  await dialog.getByLabel("Share vehicle_id").check();
  await expect(button(page, "Send to model")).toBeDisabled();
  await dialog.getByLabel("Share vehicle_id").uncheck();
  await dialog.getByLabel("Share repair_cost").check();
  await dialog.getByLabel("Label for repair_cost").fill("fee");
  await dialog.getByLabel(/What does one row/).fill(" One recorded accident. ");
  await dialog.getByText("Preview data sent to model").click();
  const preview = JSON.parse((await dialog.locator("pre").textContent())!);
  expect(preview).toEqual({
    question: "What is the average of fee?",
    columns: [{ id: "c4", label: "fee", type: "number", confirmed: false }],
    row_definition: "One recorded accident.",
  });
  await dialog.getByLabel("Share repair_cost").uncheck();
  await expect(dialog.locator("pre")).toHaveCount(0);
  await expect(button(page, "Send to model")).toBeDisabled();
  await dialog.getByLabel("Share repair_cost").check();
  expect(calls).toBe(0);
  await button(page, "Send to model").click();
  await expect(dialog.getByRole("status")).toContainText(
    "No shared field is a date or year",
  );
  await expect(dialog.getByLabel("Shared field")).toHaveCount(0);
  await expect(button(page, "Run calculation")).toHaveCount(0);
  await button(page, "Edit question").click();
  await expect(page.getByRole("searchbox")).toHaveValue(
    "What is the average of fee?",
  );
  await page.getByRole("searchbox").press("End");
  await page.getByRole("searchbox").pressSequentially(" Use 2024.");
  await button(page, "Ask").click();
  await dialog.getByText("Preview data sent to model").click();
  await expect(dialog.locator("pre")).toContainText(
    "What is the average of fee? Use 2024.",
  );
  await expect(dialog.locator("pre")).not.toContainText("repair_cost");
  expect(calls).toBe(1);
});

test("a misleading time field can be corrected before any query, even on mobile", async ({
  page,
}) => {
  await page.setViewportSize({ width: 320, height: 568 });
  await activate(page, text);
  let queries = 0;
  let calls = 0;
  page.on("request", (req) => {
    if (req.url().endsWith("/query")) queries++;
  });
  await page.route("**/api/v1/planner", (route) =>
    route.fulfill({
      json: {
        enabled: true,
        local: true,
        host: "localhost",
        model: "offline-test",
      },
    }),
  );
  await page.route("**/api/v1/plan", (route) => {
    calls++;
    const plan = {
      revision: route.request().postDataJSON().revision,
      operation: "count_distinct",
      column: "c1",
      group_by: null,
      filters: [{ column: "c2", operator: "eq", value: 2024 }],
    };
    return route.fulfill({
      json: {
        status: "review",
        reason: null,
        plan,
        attempts: 1,
        latency_ms: 2,
      },
    });
  });
  await page
    .getByRole("searchbox")
    .fill("How many distinct vehicles had accidents in 2024?");
  await button(page, "Ask").click();
  await button(page, "Send to model").click();
  const dialog = page.getByRole("dialog");
  const run = dialog.getByRole("button", { name: "Run calculation" });
  await expect(run).toBeDisabled();
  await expect(dialog).toContainText("sale_year is 2024");
  await dialog.getByRole("checkbox").check();
  await dialog.getByRole("button", { name: "Filters", exact: true }).click();
  await choose(page, "Filter column", "accident_date");
  await choose(page, "Comparison", "≥");
  await dialog.getByLabel("Filter value").fill("2024-01-01");
  await dialog.getByRole("button", { name: "+ Add filter" }).click();
  await dialog
    .getByLabel("Filter column")
    .last()
    .selectOption({ label: "accident_date" });
  await dialog.getByLabel("Comparison").last().selectOption({ label: "≤" });
  await dialog.getByLabel("Filter value").last().fill("2024-12-31");
  expect(await dialog.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(
    true,
  );
  await dialog.getByRole("button", { name: "Apply", exact: true }).click();
  await expect(run).toBeDisabled();
  await expect(dialog).toContainText("Use accident_date");
  await dialog.getByRole("button", { name: "Group by", exact: true }).click();
  await choose(page, "Column", "vehicle_id");
  await dialog.getByRole("button", { name: "Apply", exact: true }).click();
  await expect(dialog).toContainText("by vehicle_id");
  await dialog.getByRole("button", { name: "Measure", exact: true }).click();
  await choose(page, "Calculation", "Count rows");
  await dialog.getByRole("button", { name: "Cancel edit" }).click();
  await expect(dialog).toContainText("Distinct values in vehicle_id");
  await dialog.getByRole("checkbox").check();
  expect(queries).toBe(0);
  await run.click();
  await expect(result(page).locator("strong").first()).toHaveText("2");
  await expect(source(page).getByRole("row")).toHaveCount(4);
  await expect(source(page).getByText("001", { exact: true })).toHaveCount(2);
  await expect(source(page).getByText("003", { exact: true })).toHaveCount(0);
  expect(calls).toBe(1);
});

async function mockClarifications(
  page: Page,
  issues: (ReviewIssue | "scope")[],
  plan: Omit<Plan, "revision"> = { operation: "count_rows", filters: [] },
) {
  const provider = {
    enabled: true,
    local: false,
    host: "example.invalid",
    model: "test",
  };
  const requests: Record<string, unknown>[] = [];
  await page.route("**/api/v1/planner", (route) =>
    route.fulfill({ json: provider }),
  );
  await page.route("**/api/v1/plan", (route) => {
    const body = route.request().postDataJSON();
    const issue = issues[requests.length];
    requests.push(body);
    const unsupported =
      issue === "missing_measure" || issue === "group_threshold";
    return route.fulfill({
      json: {
        status: issue ? (unsupported ? "unsupported" : "clarify") : "review",
        reason: issue ? "scope" : null,
        review_issue: issue === "scope" ? null : issue,
        plan: issue ? null : { revision: body.revision, ...plan },
        attempts:
          issue &&
          ["date_field", "date_order", "no_shared_date", "status"].includes(
            issue,
          )
            ? 0
            : 1,
        latency_ms: 1,
      },
    });
  });
  return { provider, requests };
}

test("confirm a date format and review the new revision before calculating", async ({
  page,
}) => {
  const { requests } = await mockClarifications(
    page,
    ["no_shared_date", "date_order"],
    {
      operation: "count_rows",
      filters: [
        { column: "c2", operator: "gte", value: "2024-03-01" },
        { column: "c2", operator: "lt", value: "2024-04-01" },
      ],
    },
  );
  await activate(
    page,
    "code,when\n0007,03/04/2024\n007,04/03/2024\n0007,",
    "events.csv",
  );
  const dialog = page.getByRole("dialog");
  const question = "How many observations are from March 2024?";
  await page.getByRole("searchbox").fill(question);
  await button(page, "Ask").click();
  await dialog.getByLabel("Share code").check();
  await button(page, "Send to model").click();
  await expect(dialog.getByRole("status")).toContainText(
    "No shared field is a date or year",
  );
  await expect(dialog).not.toContainText("when");
  await button(page, "Review fields").click();
  await dialog.getByLabel("Share code").uncheck();
  await dialog.getByLabel("Share when").check();
  await dialog.getByLabel("Label for when").fill("event");
  await button(page, "Send to model").click();
  await expect(dialog).toContainText("DD/MM/YYYY or MM/DD/YYYY");
  await expect(dialog).toContainText("Nothing was sent to the model.");
  await expect(dialog.getByRole("combobox")).toHaveCount(0);
  await expect(dialog).not.toContainText("03/04/2024");
  await dialog.getByRole("button", { name: "Review columns" }).click();
  await dialog.getByRole("button", { name: /^when/ }).click();
  await dialog.getByRole("combobox").selectOption("Date (DD/MM/YYYY)");
  await expect(dialog.getByText("2024-03-04")).toBeVisible();
  await button(page, "Apply type").click();
  await expect(dialog).toHaveCount(0);
  await expect(page.getByRole("searchbox")).toHaveValue("");
  await page.getByRole("searchbox").fill(question);
  await button(page, "Ask").click();
  await expect(dialog.getByLabel("Share when")).not.toBeChecked();
  await expect(button(page, "Send to model")).toBeDisabled();
  expect(requests).toHaveLength(2);
  await dialog.getByLabel("Share when").check();
  await button(page, "Send to model").click();
  await expect(button(page, "Run calculation")).toBeVisible();
  expect(requests[2]!.revision).not.toBe(requests[1]!.revision);
  expect(requests[2]!.columns).toEqual([{ id: "c2", label: "when" }]);
  await button(page, "Run calculation").click();
  await expect(result(page).locator("strong")).toHaveText("1");
  await expect(
    source(page).getByRole("cell", { name: "007", exact: true }),
  ).toBeVisible();
  expect(requests).toHaveLength(3);
});

test("a clarification uses only approved aliases and requires a separate send", async ({
  page,
}) => {
  await page.setViewportSize({ width: 320, height: 568 });
  const { requests, provider } = await mockClarifications(page, [
    "date_field",
    "date_field",
  ]);
  await activate(page, text);
  const dialog = page.getByRole("dialog");
  await page.getByRole("searchbox").fill("How many records in 2024?");
  await button(page, "Ask").click();
  await dialog.getByLabel("Share vehicle_id").check();
  await dialog.getByLabel("Label for vehicle_id").fill("asset");
  await dialog.getByLabel(/What does one row/).fill("One record.");
  await button(page, "Send to model").click();
  await expect(dialog).toContainText("Nothing was sent to the model.");
  await expect(dialog).not.toContainText("Model request");
  await expect(dialog).not.toContainText("accident_date");
  await expect(dialog).toContainText("No shared field is a date or year");
  await expect(dialog.getByLabel("Shared field")).toHaveCount(0);
  await button(page, "Review fields").click();
  await dialog.getByLabel("Share sale_year").check();
  await dialog.getByLabel("Label for sale_year").fill("sold");
  await dialog.getByLabel("Share accident_date").check();
  await dialog.getByLabel("Label for accident_date").fill("event");
  await button(page, "Send to model").click();
  await expect(dialog.getByRole("status")).toContainText("sold or event");
  await dialog.getByLabel("Shared field").selectOption("c3");
  await button(page, "Review clarification").click();
  await expect(dialog).toHaveAccessibleName("Review question");
  expect(requests).toHaveLength(2);
  await dialog.getByLabel("Share accident_date").uncheck();
  await expect(button(page, "Send to model")).toBeDisabled();
  await dialog.getByLabel("Share accident_date").check();
  await dialog.getByLabel("Label for accident_date").fill("occurred");
  await dialog.getByText("Preview data sent to model").click();
  const question =
    "How many records in 2024? Use occurred for the time period.";
  const preview = JSON.parse((await dialog.locator("pre").textContent())!);
  expect(preview.question).toBe(question);
  expect(preview).not.toHaveProperty("focus");
  expect(await dialog.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(
    true,
  );
  await button(page, "Send to model").click();
  await expect(dialog).toHaveAccessibleName("Review calculation");
  expect(requests[2]).toMatchObject({
    question,
    focus: { kind: "date_field", column: "c3" },
    columns: [
      { id: "c1", label: "asset" },
      { id: "c2", label: "sold" },
      { id: "c3", label: "occurred" },
    ],
    row_definition: "One record.",
  });
  expect(JSON.stringify(requests)).not.toMatch(
    /vehicle_id|sale_year|accident_date|repair_cost/,
  );
  await button(page, "Edit question").click();
  await page.getByRole("searchbox").fill("Count records");
  await button(page, "Ask").click();
  await expect(dialog.getByLabel("Label for vehicle_id")).toHaveValue("asset");
  await expect(dialog.getByLabel("Share repair_cost")).not.toBeChecked();
  await expect(dialog.getByLabel(/What does one row/)).toHaveValue(
    "One record.",
  );
  await button(page, "Send to model").click();
  await expect(dialog).toHaveAccessibleName("Review calculation");
  expect(requests[3]).not.toHaveProperty("focus");
  await button(page, "Edit question").click();
  provider.model = "different";
  await button(page, "Ask").click();
  await expect(page.getByText(/provider changed/)).toBeVisible();
  await expect(page.getByRole("searchbox")).toHaveValue("");
  expect(requests).toHaveLength(4);
});

test("a second choice keeps the date, respects aliases and needs fresh approval", async ({
  page,
}) => {
  await page.setViewportSize({ width: 320, height: 568 });
  const { requests } = await mockClarifications(
    page,
    ["date_field", "measure", "measure"],
    {
      operation: "sum",
      column: "c4",
      filters: [
        { column: "c2", operator: "gte", value: "2024-01-01" },
        { column: "c2", operator: "lt", value: "2025-01-01" },
      ],
    },
  );
  await activate(
    page,
    "ordered_on,paid_on,gross_usd,net_usd\n2023-12-30,2024-01-05,250,195\n2024-12-30,2025-01-04,100,75",
  );
  const base = "What is the total in 2024?";
  const dialog = page.getByRole("dialog");
  const send = button(page, "Send to model");
  const review = button(page, "Review clarification");
  const field = dialog.getByLabel("Shared field");
  await page.getByRole("searchbox").fill(base);
  await button(page, "Ask").click();
  for (const name of ["ordered_on", "paid_on", "gross_usd", "net_usd"])
    await dialog.getByLabel("Share " + name).check();
  await dialog.getByLabel("Label for paid_on").fill("settled");
  await send.click();
  await field.selectOption("c2");
  await review.click();
  await send.click();
  await field.selectOption("c3");
  await review.click();
  const date = { kind: "date_field", column: "c2" };
  await expect(dialog).toContainText(
    base + " Use settled for the time period. Use gross_usd as the measure.",
  );
  expect(requests).toHaveLength(2);
  await send.click();
  await expect(dialog).toContainText("Your question already includes");
  await field.selectOption("c3");
  await expect(review).toBeDisabled();
  await field.selectOption("c4");
  await review.click();
  await dialog.getByLabel("Share paid_on").uncheck();
  await expect(send).toBeDisabled();
  await expect(dialog.locator("pre")).toHaveCount(0);
  await dialog.getByLabel("Share paid_on").check();
  await dialog.getByLabel("Label for paid_on").fill("posted");
  await dialog.getByLabel("Label for net_usd").fill("net");
  await dialog.getByText("Preview data sent to model").click();
  const question =
    base + " Use posted for the time period. Use net as the measure.";
  const preview = JSON.parse((await dialog.locator("pre").textContent())!);
  expect(preview.question).toBe(question);
  expect(preview).not.toHaveProperty("focus");
  expect(await dialog.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(
    true,
  );
  expect(requests).toHaveLength(3);
  await send.click();
  await expect(dialog).toHaveAccessibleName("Review calculation");
  await expect(dialog).toContainText(question);
  expect(requests.map((r) => r.focus)).toEqual([
    undefined,
    date,
    [date, { kind: "measure", column: "c3" }],
    [date, { kind: "measure", column: "c4" }],
  ]);
  expect(requests[3]!.question).toBe(question);
  expect(JSON.stringify(requests[3])).not.toMatch(/paid_on|net_usd|settled/);
  await dialog.getByRole("checkbox").check();
  await button(page, "Run calculation").click();
  await expect(result(page).locator("strong").first()).toHaveText("195");
  await expect(source(page).getByRole("row")).toHaveCount(2);
});

test("review a limit with the approved alias, preserve the date and check the boundary rows", async ({
  page,
}) => {
  await page.setViewportSize({ width: 320, height: 640 });
  const { requests } = await mockClarifications(
    page,
    ["date_field", "threshold", "threshold"],
    {
      operation: "count_rows",
      filters: [
        { column: "c1", operator: "gte", value: "2025-01-01" },
        { column: "c1", operator: "lt", value: "2026-01-01" },
        { column: "c3", operator: "gte", value: "2.00" },
      ],
    },
  );
  await activate(
    page,
    "start_date,due_date,used_days,private\n2025-01-02,2025-01-04,2,x\n2025-01-03,2025-01-05,3,y\n2025-01-04,2025-01-05,1,z\n2024-12-29,2025-01-02,4,x",
    "rentals.csv",
  );
  const dialog = page.getByRole("dialog");
  const send = button(page, "Send to model");
  const review = button(page, "Review clarification");
  const field = dialog.getByLabel("Shared field");
  const comparison = dialog.getByLabel("Comparison");
  const limit = dialog.getByLabel("Limit", { exact: true });
  await page
    .getByRole("searchbox")
    .fill("How many long rentals did we have in 2025?");
  await button(page, "Ask").click();
  for (const column of ["start_date", "due_date", "used_days"])
    await dialog.getByLabel("Share " + column).check();
  await dialog.getByLabel("Label for used_days").fill("duration");
  await send.click();
  await field.selectOption("c1");
  await review.click();
  await send.click();
  await expect(field.locator("option")).toHaveText([
    "Choose a field",
    "duration",
  ]);
  await field.selectOption("c3");
  await limit.fill("2.00");
  await expect(review).toBeDisabled();
  await comparison.selectOption("gt");
  await limit.fill("2,00");
  await expect(review).toBeDisabled();
  await expect(dialog).toContainText("Use a decimal point");
  await limit.fill("2.00");
  await expect(dialog).toContainText("2.00 are excluded");
  expect(await dialog.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(
    true,
  );
  await review.click();
  await expect(dialog).toContainText(
    "Only include rows where duration is more than 2.00.",
  );
  expect(requests).toHaveLength(2);
  await dialog.getByLabel("Share used_days").uncheck();
  await expect(send).toBeDisabled();
  await expect(dialog).not.toContainText("2.00");
  await dialog.getByLabel("Share used_days").check();
  await dialog.getByLabel("Label for used_days").fill("days");
  await expect(dialog).toContainText(
    "Only include rows where days is more than 2.00.",
  );
  await send.click();
  await expect(dialog).toContainText("The proposed limit did not match");
  await expect(limit).toHaveValue("2.00");
  await expect(review).toBeDisabled();
  await comparison.selectOption("gte");
  await expect(dialog).toContainText("2.00 are included");
  await review.click();
  await expect(dialog).toContainText(
    "Only include rows where days is at least 2.00.",
  );
  await expect(button(page, "Remove limit")).toBeVisible();
  expect(requests).toHaveLength(3);
  await send.click();
  await expect(dialog).toHaveAccessibleName("Review calculation");
  expect(requests[3]?.focus).toEqual([
    { kind: "date_field", column: "c1" },
    { kind: "threshold", column: "c3", operator: "gte", value: "2.00" },
  ]);
  expect(JSON.stringify(requests)).not.toMatch(/used_days|private/);
  await dialog.getByRole("checkbox").check();
  await button(page, "Run calculation").click();
  await expect(result(page).locator("strong")).toHaveText("2");
  await expect(
    source(page).getByRole("cell", { name: "2025-01-02", exact: true }),
  ).toHaveCount(1);
  await expect(
    source(page).getByRole("cell", { name: "2025-01-03", exact: true }),
  ).toHaveCount(1);
});

test("clarifications are explicit, removable and never run an unsupported plan", async ({
  page,
}) => {
  const { requests } = await mockClarifications(page, [
    "cutoff",
    "status",
    "status",
    "identifier",
    "identifier",
    "measure",
    "missing_measure",
    "filter",
    "grouping",
    "threshold",
    "group_threshold",
  ]);
  await activate(
    page,
    "status,due_date,amount\nPaid,2026-03-01,200\nUnpaid,2026-04-02,300",
  );
  const dialog = page.getByRole("dialog");
  await page.getByRole("searchbox").fill("Which records?");
  await button(page, "Ask").click();
  for (const field of ["status", "due_date", "amount"])
    await dialog.getByLabel("Share " + field).check();
  const send = button(page, "Send to model");
  const select = dialog.getByLabel("Shared field");
  const review = button(page, "Review clarification");
  await send.click();
  await select.selectOption("c2");
  await expect(review).toBeDisabled();
  await dialog.getByLabel("Before (exclusive)").fill("2026-04-01");
  await review.click();
  await expect(dialog).toContainText(
    "Only include rows where due_date is before 2026-04-01.",
  );
  await send.click();
  await expect(dialog).toContainText("Which status counts as overdue?");
  await select.selectOption("c1");
  await dialog.getByLabel("Exact value").fill("a".repeat(450));
  await review.click();
  await expect(dialog.getByRole("alert")).toContainText("500 characters");
  await expect(send).toBeDisabled();
  await button(page, "Remove status").click();
  await send.click();
  await select.selectOption("c1");
  await dialog.getByLabel("Exact value").fill('Needs "QA"');
  await review.click();
  await send.click();
  await button(page, "Count rows").click();
  await send.click();
  await select.selectOption("c1");
  await button(page, "Count distinct values").click();
  await send.click();
  await select.selectOption("c3");
  await review.click();
  await send.click();
  await expect(dialog).toContainText("A local check stopped");
  await expect(dialog).toContainText("add or accurately label");
  await expect(select).toHaveCount(0);
  await button(page, "Review fields").click();
  await button(page, "Remove status").click();
  await expect(dialog).not.toContainText("Needs");
  await button(page, "Remove cutoff").click();
  await button(page, "Remove clarification").click();
  await send.click();
  await expect(dialog).toContainText("exact values and boundaries");
  await expect(select).toHaveCount(0);
  await button(page, "Review fields").click();
  await send.click();
  await expect(dialog).toContainText("The proposed breakdown does not match");
  await expect(select).toHaveCount(0);
  await button(page, "Review fields").click();
  await send.click();
  await expect(dialog).toContainText(
    "The proposed limit did not match your rule.",
  );
  await expect(select.locator("option")).toHaveText([
    "Choose a field",
    "amount",
  ]);
  await expect(review).toBeDisabled();
  await button(page, "Review fields").click();
  await send.click();
  await expect(dialog).toContainText("Filtering group totals is unavailable.");
  await expect(button(page, "Run calculation")).toHaveCount(0);
  const cutoff = { kind: "cutoff", column: "c2", value: "2026-04-01" };
  const status = { kind: "status", column: "c1", value: 'Needs "QA"' };
  expect(requests.map((r) => r.focus)).toEqual([
    undefined,
    cutoff,
    cutoff,
    [cutoff, status],
    [cutoff, status, { kind: "rows" }],
    [cutoff, status, { kind: "identifier", column: "c1" }],
    [cutoff, status, { kind: "measure", column: "c3" }],
    undefined,
    undefined,
    undefined,
    undefined,
  ]);
  expect(requests[3]!.question).toBe(
    "Which records? Only include rows where due_date is before 2026-04-01. Only include rows where status is " +
      JSON.stringify('Needs "QA"') +
      ".",
  );
});

test("overdue choices use approved status labels and keep the cutoff when corrected", async ({
  page,
}) => {
  const { requests } = await mockClarifications(page, [
    "cutoff",
    "status",
    "status",
    "measure",
    "scope",
  ]);
  const names = [
    "branch",
    "due_date",
    "state",
    "flag",
    "statuses",
    "gross",
    "net",
  ];
  await activate(
    page,
    names.join(",") +
      "\nEast,2026-03-01,Open,Unpaid,Open,200,125\nWest,2026-04-02,Closed,Paid,Closed,300,225",
  );
  const dialog = page.getByRole("dialog");
  await page
    .getByRole("searchbox")
    .fill("What is the overdue total per branch?");
  await button(page, "Ask").click();
  for (const name of names) await dialog.getByLabel("Share " + name).check();
  await dialog.getByLabel("Label for state").fill("order_status");
  await dialog.getByLabel("Label for flag").fill("paymentStatus");
  const send = button(page, "Send to model");
  const field = dialog.getByLabel("Shared field");
  const review = button(page, "Review clarification");
  await send.click();
  await field.selectOption("c2");
  await dialog.getByLabel("Before (exclusive)").fill("2026-04-01");
  await review.click();
  await send.click();
  await expect(field.locator("option")).toHaveText([
    "Choose a field",
    "order_status",
    "paymentStatus",
  ]);
  await field.selectOption("c4");
  await dialog.getByLabel("Exact value").fill("Paid");
  await review.click();
  await send.click();
  await field.selectOption("c4");
  await dialog.getByLabel("Exact value").fill("Paid");
  await expect(review).toBeDisabled();
  await dialog.getByLabel("Exact value").fill("Unpaid");
  await review.click();
  await send.click();
  await field.selectOption("c7");
  await review.click();
  await send.click();
  await expect(field.locator("option")).toContainText(["branch"]);
  expect(requests[4]).toMatchObject({
    question:
      'What is the overdue total per branch? Only include rows where due_date is before 2026-04-01. Only include rows where paymentStatus is "Unpaid". Use net as the measure.',
    focus: [
      { kind: "cutoff", column: "c2", value: "2026-04-01" },
      { kind: "status", column: "c4", value: "Unpaid" },
      { kind: "measure", column: "c7" },
    ],
  });
});

test("editing preserves review settings until cancellation, a different file or a changed revision", async ({
  page,
}) => {
  const { requests } = await mockClarifications(page, [
    "identifier",
    "identifier",
    "identifier",
  ]);
  await activate(page, text);
  const dialog = page.getByRole("dialog");
  const ask = button(page, "Ask");
  const search = page.getByRole("searchbox");
  for (const change of ["cancel", "revision", "file"]) {
    await search.fill("Count records");
    await ask.click();
    await expect(dialog.getByLabel("Share vehicle_id")).not.toBeChecked();
    await dialog.getByLabel("Share vehicle_id").check();
    await dialog.getByLabel("Label for vehicle_id").fill("asset");
    await button(page, "Send to model").click();
    await button(page, "Edit question").click();
    if (change === "cancel") {
      await button(page, "Examples").click();
      await expect(dialog).toHaveAccessibleName("Examples");
      await page.keyboard.press("Escape");
      await ask.click();
      await expect(dialog.getByLabel("Share vehicle_id")).toBeChecked();
      await expect(dialog.getByLabel("Share repair_cost")).not.toBeChecked();
      await expect(dialog.getByLabel("Label for vehicle_id")).toHaveValue(
        "asset",
      );
      await button(page, "Cancel").click();
    } else {
      if (change === "revision") {
        await button(page, "Edit sale_year").click();
        await button(page, "Confirm type").click();
      } else {
        await activate(page, text, "fresh.csv");
      }
      await expect(search).toHaveValue("");
    }
  }
  expect(requests).toHaveLength(3);
});

async function reviewFilters(
  page: Page,
  filters: Condition[],
  checks: CategoryCheck[],
  group_by?: Plan["group_by"],
  textChecks: TextCheck[] = [],
) {
  const requests = { plans: 0, queries: 0 };
  await page.route("**/api/v1/planner", (route) =>
    route.fulfill({
      json: {
        enabled: true,
        local: true,
        host: "localhost",
        model: "offline-test",
      },
    }),
  );
  await page.route("**/api/v1/plan", (route) => {
    requests.plans++;
    return route.fulfill({
      json: {
        status: "review",
        reason: null,
        latency_ms: 2,
        attempts: 1,
        plan: {
          revision: route.request().postDataJSON().revision,
          operation: "count_rows",
          filters,
          group_by,
        },
        category_checks: checks,
        text_checks: textChecks,
      },
    });
  });
  if (textChecks.length) {
    await activate(
      page,
      "crop,light_level\nRye,Full\nRye,Partial\nOats,Full\nOATS,Partial",
      "trays.csv",
    );
  } else {
    await activate(
      page,
      "category,status\nB2B,Unpaid\nb2b,Paid\nb2b,Unpaid",
      "bills.csv",
    );
  }
  page.on("request", (req) => {
    if (req.url().endsWith("/query")) requests.queries++;
  });
  await page.getByRole("searchbox").fill("How many rows match?");
  await button(page, "Ask").click();
  await button(page, "Send to model").click();
  await expect(page.getByRole("dialog")).toHaveAccessibleName(
    "Review calculation",
  );
  return requests;
}

test("review warns once about a fixed group without changing the plan", async ({
  page,
}) => {
  const requests = await reviewFilters(
    page,
    [
      { column: "c1", operator: "eq", value: "B2B" },
      { column: "c1", operator: "eq", value: "B2B" },
    ],
    [],
    { column: "c1", interval: "value" },
  );
  const dialog = page.getByRole("dialog");
  const warning = dialog.getByText(
    "At most one group can match. Check the category filter.",
  );
  await expect(warning).toHaveCount(1);
  await expect(button(page, "Run calculation")).toBeEnabled();
  await dialog.getByRole("button", { name: "Filters", exact: true }).click();
  await button(page, "Clear all").click();
  await expect(warning).toHaveCount(0);
  await button(page, "Restore model proposal").click();
  await expect(warning).toBeVisible();
  await dialog.getByRole("button", { name: "Group by", exact: true }).click();
  await dialog.getByLabel("Column").selectOption("c2");
  await button(page, "Apply").click();
  await expect(warning).toHaveCount(0);
  expect(requests).toEqual({ plans: 1, queries: 0 });
});

test("category spelling changes only on request and survives filter reordering", async ({
  page,
}) => {
  await page.setViewportSize({ width: 320, height: 568 });
  const requests = await reviewFilters(
    page,
    [
      { column: "c1", operator: "eq", value: "B2B" },
      { column: "c2", operator: "eq", value: "unpaid" },
    ],
    [{ index: 1, status: "suggestion", candidate: "Unpaid" }],
  );
  const dialog = page.getByRole("dialog");
  const use = button(page, "Use Unpaid");
  await expect(
    dialog.getByText('status is "unpaid"', { exact: true }),
  ).toBeVisible();
  expect(await dialog.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(
    true,
  );
  await use.click();
  await expect(
    dialog.getByText('status is "Unpaid"', { exact: true }),
  ).toBeVisible();
  await expect(use).toHaveCount(0);
  await button(page, "Restore model proposal").click();
  await expect(use).toBeVisible();
  await dialog.getByRole("button", { name: "Filters", exact: true }).click();
  await dialog.getByLabel("Remove condition").first().click();
  await button(page, "Apply").click();
  await use.click();
  expect(requests).toEqual({ plans: 1, queries: 0 });
  await button(page, "Run calculation").click();
  await expect(result(page).locator("strong")).toHaveText("2");
  expect(requests).toEqual({ plans: 1, queries: 1 });
});

test("ambiguous categories can be edited and unmatched categories can return no rows", async ({
  page,
}) => {
  const requests = await reviewFilters(
    page,
    [
      { column: "c1", operator: "eq", value: "B2b" },
      { column: "c2", operator: "eq", value: "Cancelled" },
    ],
    [
      { index: 0, status: "ambiguous", candidate: null },
      { index: 1, status: "unmatched", candidate: null },
    ],
  );
  const dialog = page.getByRole("dialog");
  await expect(dialog).toContainText("Several spellings");
  await expect(dialog.getByRole("button", { name: /^Use / })).toHaveCount(0);
  await dialog.getByRole("button", { name: "Filters", exact: true }).click();
  await dialog.getByLabel("Filter value").first().fill("B2B");
  await button(page, "Apply").click();
  await expect(dialog).not.toContainText("Several spellings");
  await expect(dialog).toContainText("No exact match in this column");
  await button(page, "Run calculation").click();
  await expect(page.getByText("No rows match these filters.")).toBeVisible();
  expect(requests).toEqual({ plans: 1, queries: 1 });
});

const rye: Condition = { column: "c1", operator: "eq", value: "rye" };
const available: TextCheck = { index: 0, status: "available" };

test("a local text lookup discloses one spelling only on demand and keeps it out of the next question", async ({
  page,
}) => {
  await page.setViewportSize({ width: 320, height: 568 });
  const lookups: unknown[] = [];
  const questions: string[] = [];
  page.on("request", (req) => {
    if (req.url().endsWith("/table/spelling")) lookups.push(req.postDataJSON());
    if (req.url().endsWith("/plan")) questions.push(req.postData()!);
  });
  const counters = await reviewFilters(page, [rye], [], undefined, [available]);
  const dialog = page.getByRole("dialog");
  const show = button(page, "Show spelling");
  const use = button(page, "Use Rye");
  await expect(dialog).not.toContainText("Rye");
  expect(lookups).toEqual([]);
  await show.press("Enter");
  await expect(use).toBeVisible();
  await expect(
    dialog.getByText('crop is "rye"', { exact: true }),
  ).toBeVisible();
  expect(lookups).toEqual([
    {
      column: "c1",
      value: "rye",
      revision: JSON.parse(questions[0]!).revision,
    },
  ]);
  expect(await dialog.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(
    true,
  );
  await button(page, "Hide spelling").click();
  await expect(use).toHaveCount(0);
  await show.click();
  await use.click();
  await expect(
    dialog.getByText('crop is "Rye"', { exact: true }),
  ).toBeVisible();
  await expect(dialog).toContainText("Edited locally");
  expect(counters).toEqual({ plans: 1, queries: 0 });
  await button(page, "Edit question").click();
  await button(page, "Ask").click();
  await button(page, "Send to model").click();
  await expect(show).toBeVisible();
  await expect(use).toHaveCount(0);
  expect(questions).toHaveLength(2);
  expect(questions[1]).toEqual(questions[0]);
  expect(questions[1]).not.toMatch(/Rye|text_checks|candidate/);
  await show.click();
  await use.click();
  await button(page, "Restore model proposal").click();
  await expect(show).toBeVisible();
  await expect(use).toHaveCount(0);
  await show.click();
  await use.click();
  await button(page, "Run calculation").click();
  await expect(result(page).locator("strong")).toHaveText("2");
  expect(counters).toEqual({ plans: 2, queries: 1 });
});

test("ambiguous and missing text allow a targeted edit or an intentionally empty result", async ({
  page,
}) => {
  const lookups: string[] = [];
  page.on("request", (req) => {
    if (req.url().endsWith("/table/spelling")) lookups.push(req.url());
  });
  const counters = await reviewFilters(
    page,
    [
      { ...rye, value: "oats" },
      { column: "c2", operator: "eq", value: "low" },
    ],
    [],
    undefined,
    [
      { index: 0, status: "ambiguous" },
      { index: 1, status: "unmatched" },
    ],
  );
  const dialog = page.getByRole("dialog");
  await expect(dialog).toContainText("Several spellings exist.");
  await expect(button(page, "Show spelling")).toHaveCount(0);
  await button(page, "Edit filter").last().click();
  await expect(dialog.getByLabel("Filter column").last()).toBeFocused();
  await dialog.getByLabel("Remove condition").first().click();
  await button(page, "Apply").click();
  await expect(dialog).not.toContainText("Several spellings");
  await expect(dialog).toContainText("This filter will return no rows.");
  await button(page, "Run calculation").click();
  await expect(page.getByText("No rows match these filters.")).toBeVisible();
  expect(counters).toEqual({ plans: 1, queries: 1 });
  expect(lookups).toEqual([]);
});

test("a failed spelling lookup can be retried without resending the question", async ({
  page,
}) => {
  await page.route(
    "**/api/v1/table/spelling",
    (route) =>
      route.fulfill({
        status: 503,
        json: { message: "Could not check the spelling." },
      }),
    { times: 1 },
  );
  const counters = await reviewFilters(page, [rye], [], undefined, [available]);
  await button(page, "Show spelling").click();
  await expect(page.getByRole("alert")).toContainText(
    "Could not check the spelling.",
  );
  await button(page, "Try again").click();
  await expect(button(page, "Use Rye")).toBeVisible();
  await expect(page.getByRole("alert")).toHaveCount(0);
  expect(counters).toEqual({ plans: 1, queries: 0 });
});
