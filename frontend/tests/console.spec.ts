import { test, expect } from "@playwright/test";

test("landing, live request and responsive console", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("/");
  await page.evaluate(() => document.fonts.ready);
  if (process.env.UPDATE_SCREENSHOTS)
    await page.screenshot({ path: "../docs/home.png" });
  await page.getByText("Run prediction").click();
  await expect(page.getByText("setosa")).toBeVisible();
  await page.getByText("Open console").click();
  await expect(page.getByText("Live", { exact: true })).toBeVisible();
  // The first prediction may still be inside the current one-second sample.
  await page.waitForTimeout(1200);
  const before =
    (await (await page.request.get("/api/v1/metrics")).json()).totals
      .incoming || 0;
  await page.getByText("Send 16 requests").click();
  await expect(page.getByText("16 of 16 requests completed")).toBeVisible();
  await expect(page.getByText("success").first()).toBeVisible();
  await page.goto("/console#scheduler");
  await expect(page.getByText("Decision details")).toBeVisible();
  await expect(
    page.getByText("digit-cnn", { exact: true }).first(),
  ).toBeVisible();
  await page
    .getByRole("button", { name: "Close message" })
    .click({ timeout: 1000 })
    .catch(() => {});
  await page.waitForTimeout(450);
  if (process.env.UPDATE_SCREENSHOTS)
    await page.screenshot({ path: "../docs/scheduler.png" });
  await expect(page.locator(".flow b").first()).toHaveText(String(before + 16));
  await page.getByText("Configure").click();
  await page.getByText("Save settings").click();
  await expect(page.getByText("Scheduler updated")).toBeVisible();
  await page.getByText("Playground", { exact: true }).first().click();
  await page.getByRole("combobox").first().selectOption("sentiment");
  await page.getByText("Run prediction").click();
  await expect(page.getByText("Positive")).toBeVisible();
  await page.getByText("Latency predictor", { exact: true }).first().click();
  await expect(page.getByText("Held-out evaluation")).toBeVisible();
  await page.getByLabel("Toggle theme").click();
  await expect(page.locator(".console")).toHaveClass(/dark/);
  await page.waitForTimeout(450);
  await page.screenshot({ path: "test-results/dark.png" });
  await page.getByLabel("Toggle theme").click();
  await page.getByText("API keys", { exact: true }).first().click();
  await page.getByText("Create key").click();
  await expect(page.getByText("Dismiss")).toBeVisible();
  const prefix = (await page.locator(".inset code").innerText()).slice(0, 10);
  await page.getByText("Dismiss").click();
  page.once("dialog", (d) => d.accept());
  await page
    .locator(".worker")
    .filter({ hasText: prefix })
    .getByText("Revoke", { exact: true })
    .click();
  await expect(page.getByText("Key revoked")).toBeVisible();
  await page.setViewportSize({ width: 390, height: 844 });
  for (const path of [
    "/",
    "/console",
    "/console#models",
    "/console#playground",
    "/console#scheduler",
    "/console#benchmarks",
    "/console#predictor",
    "/console#keys",
    "/console#guide",
  ]) {
    await page.goto(path);
    await page.waitForTimeout(600);
    expect(
      await page.evaluate(() => document.documentElement.scrollWidth),
      path,
    ).toBeLessThanOrEqual(390);
    if (path === "/")
      await page.screenshot({ path: "test-results/mobile.png" });
  }
  expect(errors).toEqual([]);
});
test("register, inspect and remove an artifact", async ({ page }) => {
  await page.goto("/console#models");
  await page.getByText("Register model").click();
  const name = "test-" + Date.now();
  await page.getByLabel("Model ID").fill(name);
  await page.getByLabel("ONNX artifact").setInputFiles("../models/iris.onnx");
  await page.getByText("Validate and activate").click();
  await expect(page.getByText("Try model")).toBeVisible();
  page.once("dialog", (d) => d.accept());
  await page.getByText("Delete", { exact: true }).click();
  await expect(page.getByText(name, { exact: false })).toHaveCount(0);
});
test("run a bounded benchmark", async ({ page }) => {
  await page.goto("/console#benchmarks");
  await page.getByLabel("Seconds per policy").fill("1");
  await page.getByLabel("Requests / second").fill("10");
  const started = page.waitForResponse(
    (r) =>
      r.request().method() === "POST" && r.url().endsWith("/api/v1/benchmarks"),
  );
  await page.getByText("Run benchmark").click();
  const { id } = await (await started).json();
  await expect(page.getByText("Benchmark started")).toBeVisible();
  await expect(
    page.getByRole("option", {
      name: new RegExp(id.slice(0, 6) + ".*Complete"),
    }),
  ).toBeAttached({ timeout: 20000 });
  await page.locator("summary").click();
  await expect(
    page.getByText("Successful requests by batch size"),
  ).toBeVisible();
});
