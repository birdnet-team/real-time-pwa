// The app's version for the pages: APP_VERSION of the service worker, so it is set in one place
const { readFileSync } = require("node:fs");
const { join } = require("node:path");

module.exports = function () {
  const sw = readFileSync(join(__dirname, "..", "..", "public", "sw.js"), "utf8");
  const m = sw.match(/const APP_VERSION = "([^"]+)"/);
  if (!m) throw new Error("APP_VERSION not found in public/sw.js");
  return { version: m[1] };
};
