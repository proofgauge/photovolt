// Run against an already started local Studio. Playwright is a test-only dependency.
const assert = require("node:assert/strict");
const { chromium, firefox, webkit } = require("playwright");

async function exportFile(page, selector, filename) {
  const editor = page.url();
  assert.equal(await page.locator(selector).getAttribute("download"), filename);
  const [download] = await Promise.all([
    page.waitForEvent("download"),
    page.locator(selector).click()
  ]);
  assert.equal(download.suggestedFilename(), filename);
  const stream = await download.createReadStream();
  const chunks = [];
  for await (const chunk of stream) chunks.push(chunk);
  assert.equal(page.url(), editor, "Export navigated away from the editor");
  return Buffer.concat(chunks);
}

async function main() {
  const root = new URL(process.argv[2]);
  assert.equal(root.protocol, "http:");
  assert.equal(root.hostname, "127.0.0.1");
  const engine = process.env.STUDIO_BROWSER || "chromium";
  const type = { chromium, firefox, webkit }[engine];
  assert.ok([chromium, firefox, webkit].includes(type), "Unsupported STUDIO_BROWSER");
  const browser = await type.launch(type === chromium ? {executablePath: process.env.CHROMIUM_PATH} : {});
  try {
    const page = await browser.newPage();
    page.setDefaultTimeout(60000);
    const ready = () => page.waitForFunction(() => {
      const preview = document.querySelector("#preview");
      return !preview.hidden && preview.complete && preview.naturalWidth === 960 &&
        preview.naturalHeight === 600 && document.querySelector("#dlJson").hasAttribute("href") &&
        document.querySelector("#dlPng").hasAttribute("href");
    });
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.route("**/*", route =>
      new URL(route.request().url()).origin === root.origin ? route.continue() : route.abort());
    await page.goto(root.href, {waitUntil:"domcontentloaded"});
    await ready();
    for (const width of [1280, 900, 800, 768, 420, 390, 360, 320]) {
      await page.setViewportSize({width, height: 800});
      await page.waitForFunction(w => innerWidth === w, width);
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
    assert.equal(await range.inputValue(), "1.12");
    assert.ok(await page.locator("#bottom").isDisabled());
    assert.equal(await page.locator("#v_temp").textContent(), "298.15 K");
    await range.evaluate(element => {
      for (let index = 0; index < 5; index++) {
        element.stepUp();
        element.dispatchEvent(new Event("input", {bubbles:true}));
      }
      assertPending();
      function assertPending() {
        if (document.querySelector(".dl[href], .dl[download]")) throw Error("Stale download");
      }
    });
    await ready();
    assert.notEqual(await download.getAttribute("href"), before);
    await page.locator("#resetBtn").click();
    await ready();
    assert.equal(await download.getAttribute("href"), before);
    await page.route("**/api/analyze?**", route => route.abort(), {times:1});
    await range.press("ArrowRight");
    await page.getByText("Preview unavailable.", {exact:false}).waitFor();
    assert.equal(await download.getAttribute("href"), null);
    assert.equal(await page.locator("#dlPng").getAttribute("href"), null);
    assert.equal(await page.locator(".dl[download]").count(), 0);
    await page.locator("#retryBtn").click();
    await ready();
    assert.equal(new URL(await download.getAttribute("href"), root).searchParams.get("top"), "1.13");
    await page.locator("#resetBtn").click();
    await ready();
    assert.equal(await download.getAttribute("href"), before);

    const select = page.locator("#preset");
    await select.selectOption("concentrator-cpv");
    await ready();
    assert.equal(await page.locator("#top").inputValue(), "1.88");
    assert.equal(await page.locator("#bottom").inputValue(), "0.67");
    assert.equal(await page.locator("#temp").inputValue(), "338.15");
    assert.equal(await page.locator("#conc").getAttribute("aria-valuetext"), "500 suns");
    await page.locator("#conc").press("ArrowRight");
    await ready();
    const cpv = JSON.parse(await exportFile(page, "#dlJson", "concentrator-cpv-analysis.json"));
    assert.equal(cpv.concentration_suns, 512.861);
    assert.deepEqual(cpv.bandgaps_ev, [1.88, 1.42, 0.67]);
    assert.equal(cpv.temperature_k, 338.15);
    await page.locator("#conc").press("ArrowLeft");
    await ready();
    assert.equal(await page.locator("#v_conc").textContent(), "500 suns");
    assert.equal(new URL(await download.getAttribute("href"), root).searchParams.has("conc"), false);

    await select.selectOption("martian-dust-array");
    await ready();
    assert.equal(await page.locator("#v_env").textContent(), "0.50");
    const preview = page.waitForResponse(response => {
      const url = new URL(response.url());
      return url.pathname === "/api/render.png" && url.searchParams.get("dust") === "0.51";
    });
    await page.locator("#env").press("ArrowRight");
    await ready();
    const rendered = await (await preview).body();
    const mars = JSON.parse(await exportFile(page, "#dlJson", "martian-dust-array-analysis.json"));
    assert.equal(mars.dust_tau, 0.51);
    assert.ok(Math.abs(mars.incident_irradiance_w_m2 - 401.56706) < 0.00001);
    const png = await exportFile(page, "#dlPng", "martian-dust-array.png");
    assert.equal(png.subarray(0, 8).toString("hex"), "89504e470d0a1a0a");
    assert.deepEqual(png, rendered, "Downloaded PNG differs from the selected preview");
    assert.deepEqual(errors, []);
    const schemes = await page.locator("select").evaluateAll(fields =>
      fields.map(field => getComputedStyle(field).colorScheme));
    assert.ok(schemes.length > 0, "Expected a native menu");
    assert.ok(schemes.every(s => s.split(" ").includes("dark")),
      "Use a dark native menu background with the light Studio text");
    console.log(engine + " passed at eight widths with slider, retry, JSON and PNG checks");
  } finally {
    await browser.close();
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
