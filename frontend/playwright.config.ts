import { defineConfig } from "@playwright/test";
export default defineConfig({
  testDir: "tests",
  workers: 1,
  timeout: 60000,
  use: {
    baseURL: process.env.BASE_URL || "http://127.0.0.1:3000",
    channel: process.platform === "win32" ? "chrome" : undefined,
    viewport: { width: 1440, height: 940 },
  },
  expect: { timeout: 10000 },
});
