const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs");
(async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  try {
    const p = await browser.newPage({ viewport: { width: 1280, height: 970 } });
    p.setDefaultTimeout(6500);
    const errors = [],
      writes = [];
    p.on("pageerror", (e) => errors.push(e.message));
    p.on("console", (m) => {
      if (m.type() === "error") errors.push(m.text());
    });
    p.on("request", (r) => {
      if (r.method() !== "GET") writes.push(r.url());
    });
    const click = (name) =>
      p.getByRole("button", { name, exact: true }).first().click();
    await p.goto("http://127.0.0.1:8764/");
    await click("Class pulse");
    await p.goto("http://127.0.0.1:8764/?view=pulse");
    await p.waitForSelector(".swarmGrid");
    assert.equal(await p.locator(".swarmGrid button").count(), 12);
    for (const width of [1280, 960, 768, 375, 320]) {
      await p.setViewportSize({ width, height: 970 });
      await p.waitForTimeout(420);
      const panel = p.locator(".right");
      assert(await p.evaluate(() => document.body.scrollWidth <= innerWidth));
      assert(
        await p
          .locator(".panel")
          .evaluate((el) => el.scrollWidth <= el.clientWidth + 1),
      );
      await panel.screenshot({ path: "work/agents" + width + ".png" });
    }
    await p.setViewportSize({ width: 1330, height: 990 });
    await p.locator(".swarmGrid button").nth(1).click();
    assert.match(await p.locator(".studentDetail").innerText(), /Leo/);
    const results = [];
    for (const m of ["New", "Experienced", "Mixed"]) {
      await p.selectOption('[aria-label="Class experience"]', m);
      const score = await p.locator(".scoreline strong").innerText();
      results.push(score);
    }
    console.log(results);
    assert.notEqual(results[0], results[1]);
    await p.locator(".studentDetail summary").first().click();
    assert.equal(await p.locator(".deduct").isVisible(), false);
    await p.locator(".studentDetail details details summary").click();
    assert.equal(await p.locator(".deduct").isVisible(), true);
    assert.equal(await p.locator(".deduct div").count(), 5);
    await p.locator(".studentDetail .time").click();
    await p.waitForFunction(
      () => document.querySelector("video").currentTime > 1,
    );
    await click("Pause");
    const dl = p.waitForEvent("download");
    await click("Save simulation");
    const s = fs.readFileSync(await (await dl).path(), "utf8");
    assert.match(s, /SIMULATION ONLY/);
    assert.equal((s.match(/\/5\n/g) || []).length, 12);
    await p.locator(".swarmVotes").screenshot({ path: "work/votes.png" });
    await click("Demo replies (12)");
    assert(
      (await p.locator(".panel").innerText()).includes("12 simulated replies"),
    );
    await click("Simulation");
    assert.equal(await p.locator(".swarmGrid button").count(), 12);
    assert.deepEqual(errors, []);
    assert.deepEqual(writes, []);
    console.log(
      "Simulation, layouts, rating export, playback and reply isolation passed",
    );
  } finally {
    await browser.close();
  }
})();
