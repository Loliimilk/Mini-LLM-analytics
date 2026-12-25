import { test, expect } from "@playwright/test";

test.beforeEach(async ({ page }) => {
  await page.goto("/");
  await expect(page.getByText("$69,519", { exact: true })).toBeVisible();
});

test.afterEach(async ({ page }) => {
  await page.goto("about:blank");
});

test("sample calculation, filtering, history and source rows", async ({
  page,
}) => {
  const button = (name: string) =>
    page.getByRole("button", { name, exact: true });
  await expect(page.getByText("86 of 100 deals")).toBeVisible();
  await button("Furniture").hover();
  await expect(page.locator("strong", { hasText: "$27,325" })).toHaveCount(2);
  await button("Filters 1").click();
  await page
    .getByRole("combobox", { name: "Payment status" })
    .selectOption("Pending");
  await button("Apply").click();
  await expect(page.getByText("$11,051", { exact: true })).toBeVisible();
  await button("History").click();
  await page
    .getByRole("dialog")
    .getByRole("button", { name: /Paid sales by category/ })
    .click();
  await expect(page.getByText("86 of 100 deals")).toBeVisible();
  await button("Next rows").click();
  await expect(page.getByText("9–16 of 86 rows")).toBeVisible();
  await button("Examples").click();
  await button("What is the total amount of all deals?").click();
  await expect(page.getByText("$84,099", { exact: true })).toBeVisible();
  await button("Measure").click();
  await button("Count deals").click();
  await expect(
    page.getByRole("heading", { name: "Deals", exact: true }),
  ).toBeVisible();
  await button("Group by").click();
  await button("Payment status").click();
  await expect(
    page.getByRole("heading", { name: "Deals by payment status" }),
  ).toBeVisible();
});

test("local file preview is isolated and retains leading zeros", async ({
  page,
}) => {
  await page.getByRole("button", { name: "Upload file" }).click();
  const dialog = page.getByRole("dialog");
  const input = dialog.locator('input[type="file"]');
  await input.setInputFiles({
    name: "bad.csv",
    mimeType: "text/csv",
    buffer: Buffer.from("x,x\nprivate,1"),
  });
  await expect(dialog.getByRole("alert")).toContainText("Duplicate");
  await expect(dialog).not.toContainText("private");
  await input.setInputFiles({
    name: "vehicles.csv",
    mimeType: "text/csv",
    buffer: Buffer.from("vehicle_id,year\n001,2024"),
  });
  await expect(dialog.getByRole("cell", { name: "001" })).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByText("$69,519", { exact: true })).toBeVisible();
});

test("responsive controls stay inside the viewport without moving the question", async ({
  page,
}) => {
  for (const [width, height] of [
    [320, 568],
    [375, 780],
    [640, 360],
    [790, 720],
    [820, 680],
    [1024, 680],
    [1366, 890],
  ] as const) {
    await page.setViewportSize({ width, height });
    expect(
      await page.evaluate(
        () =>
          document.documentElement.scrollWidth <=
          document.documentElement.clientWidth,
      ),
    ).toBe(true);
    const question = page.getByRole("searchbox");
    const start = await question.boundingBox();
    for (const name of ["Upload file", "History", "Filters 1"]) {
      await page.getByRole("button", { name, exact: true }).click();
      const dialog = page.getByRole("dialog");
      await expect(dialog).toBeVisible();
      expect(await question.boundingBox()).toEqual(start);
      const rect = await dialog.boundingBox();
      expect(rect!.x).toBeGreaterThanOrEqual(0);
      expect(rect!.y + rect!.height).toBeLessThanOrEqual(height + 1);
      await page.keyboard.press("Escape");
      await expect(dialog).toHaveCount(0);
    }
  }
});

test("an expired session can be reopened without silently changing the requested filters", async ({
  page,
}) => {
  await page.route(
    "**/api/v1/query",
    (route) =>
      route.fulfill({
        status: 401,
        json: { code: "session_unavailable", message: "Session expired." },
      }),
    { times: 1 },
  );
  await page.getByRole("button", { name: "Remove Payment status" }).click();
  await expect(page.getByRole("alert")).toContainText("Session expired.");
  await expect(page.getByText("$69,519", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Try again" }).click();
  await expect(page.getByText("$84,099", { exact: true })).toBeVisible();
});
