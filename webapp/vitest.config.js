import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    environment: "jsdom",
    include: ["tests/js/**/*.test.js"],
    setupFiles: ["tests/js/setup.js"],
    coverage: {
      provider: "v8",
      include: ["static/js/**/*.js"],
      reporter: ["text-summary", "lcov"],
      reportsDirectory: "coverage-js",
    },
  },
});
