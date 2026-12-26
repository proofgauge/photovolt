// Run against an already started local Studio. Playwright is a test-only dependency.
const assert = require("node:assert/strict");
const { chromium } = require("playwright");

async function main() {
  const root = new URL(process.argv[2]);
  assert.equal(root.protocol, "http:");
  assert.equal(root.hostname, "127.0.0.1");
  const browser = await chromium.launch({executablePath: process.env.CHROMIUM_PATH});
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.route("**/*", route =>
      new URL(route.request().url()).origin === root.origin ? route.continue() : route.abort());
    await page.goto(root.href, {waitUntil:"domcontentloaded"});
    await page.waitForLoadState("networkidle", {timeout:12000}).catch(() => {});
    for (const width of [1280, 900, 800, 768, 420, 390, 360, 320]) {
      await page.setViewportSize({width, height: 800});
      await page.evaluate(() => new Promise(resolve =>
        requestAnimationFrame(() => requestAnimationFrame(resolve))));
      const layout = await page.evaluate(() => {
        const controls = Array.from(document.querySelectorAll("button,select,input,textarea"))
          .filter(item => item.offsetWidth && item.offsetHeight);
        return {
          page: document.documentElement.scrollWidth,
          count: controls.length,
          outside: controls.filter(item => {
            const box = item.getBoundingClientRect();
            return box.left < -1 || box.right > window.innerWidth + 1;
          }).map(item => item.id || item.textContent.trim().slice(0, 40))
        };
      });
      assert.ok(layout.count > 0, "No controls rendered");
      assert.equal(layout.page, width, "Unexpected horizontal page scroll at " + width);
      assert.deepEqual(layout.outside, [], "Offscreen controls at " + width);
      await page.waitForFunction(() => document.getElementById("preview").naturalWidth > 0 &&
        document.getElementById("stats").textContent.includes("PRESET:"));
    }
    const download = page.locator("#dlJson");
    const before = await download.getAttribute("href");
    const range = page.locator('input[type="range"]:enabled').first();
    await range.evaluate(element => {
      for (let index = 0; index < 5; index++) {
        element.stepUp();
        element.dispatchEvent(new Event("input", {bubbles:true}));
      }
      assertPending();
      function assertPending() {
        if (document.querySelector("#dlJson").hasAttribute("href")) throw Error("Stale download");
      }
    });
    await page.waitForFunction(() => document.querySelector("#dlJson").hasAttribute("href"));
    assert.notEqual(await download.getAttribute("href"), before);
    await page.locator("#resetBtn").click();
    await page.waitForFunction(() => document.querySelector("#dlJson").hasAttribute("href"));
    assert.equal(await download.getAttribute("href"), before);
    await page.route("**/api/analyze?**", route => route.abort(), {times:1});
    await range.press("ArrowRight");
    await page.getByText("Preview unavailable.", {exact:false}).waitFor();
    assert.equal(await download.getAttribute("href"), null);
    await page.locator("#resetBtn").click();
    await page.waitForFunction(() => document.querySelector("#dlPng").hasAttribute("href"));
    assert.deepEqual(errors, []);
    const schemes = await page.locator("select").evaluateAll(fields =>
      fields.map(field => getComputedStyle(field).colorScheme));
    assert.ok(schemes.length > 0, "Expected a native menu");
    assert.ok(schemes.every(s => s.split(" ").includes("dark")),
      "Use a dark native menu background with the light Studio text");
    console.log("Studio passed at eight widths");
  } finally {
    await browser.close();
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
