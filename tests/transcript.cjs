const { chromium } = require("playwright");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const {
  passages,
  highlightPattern,
  searchPattern,
} = require("../ui/passages.ts");
const rows = [
  {
    text: "Introducing C++",
    t: 1,
    end: 3,
    gap: 0,
    question: false,
    verify: false,
  },
  {
    text: "with an example?",
    t: 3,
    end: 6,
    gap: 0,
    question: true,
    verify: true,
  },
  { text: "Another example.", t: 6, end: 8, gap: 0 },
];
const grouped = passages({
  segments: rows,
  terms: [{ term: "C++" }, { term: "ample" }],
});
assert.equal(grouped.length, 2);
assert.deepEqual(grouped[0].keywords, ["C++"]);
assert.ok(grouped[0].question);
assert.ok(highlightPattern(grouped[0].keywords).test("C++ today"));
assert.ok(searchPattern("C++  with").test(grouped[0].text));
(async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  try {
    const p = await browser.newPage();
    const errors = [];
    p.on("pageerror", (e) => errors.push(e.message));
    p.on("console", (m) => {
      if (m.type() === "error") errors.push(m.text());
    });
    p.setDefaultTimeout(4500);
    await p.goto("http://127.0.0.1:8764/?view=transcript");
    await p.waitForSelector(".passage.speaking");
    const panel = p.locator(".right");
    const button = (name) => p.getByRole("button", { name, exact: true });
    const search = p.getByRole("searchbox");
    for (const width of [1280, 960, 768, 375, 320]) {
      await p.setViewportSize({ width, height: 910 });
      await p.waitForTimeout(340);
      assert(await p.evaluate(() => document.body.scrollWidth <= innerWidth));
      assert(
        await panel.evaluate((el) => el.scrollWidth <= el.clientWidth + 2),
      );
      await panel.screenshot({ path: "work/transcript" + width + ".png" });
    }
    await p.setViewportSize({ width: 1280, height: 910 });
    await search.fill("substance are more");
    assert.equal(await p.locator(".passage").count(), 1);
    assert.match(await p.locator("mark").innerText(), /substance are more/);
    await button("Show timing").click();
    assert.match(await p.locator(".passage").innerText(), /words a minute/);
    await p.locator(".passage .time").click();
    await p.waitForFunction(
      () => document.querySelector("video").currentTime > 35,
    );
    await button("Pause").click();
    await search.fill("impossible[");
    await p.getByText("No matching passages").waitFor();
    await button("Clear filters").click();
    await button("Questions").click();
    assert.equal(await p.locator(".passage").count(), 3);
    await button("Key words").click();
    assert.ok((await p.locator(".spoken strong").count()) > 3);
    assert.equal(await button(/^Check wording/).count(), 0);
    assert.equal(await p.locator('[title="Edit passage"]').count(), 0);
    await button("Simplify my explanation").click();
    await p.waitForSelector(".rewrite");
    await p.locator(".right").screenshot({ path: "work/simplify.png" });
    await button("Grammar").click();
    await p.getByText(/No clear grammar/).waitFor();
    await button("Understanding").click();
    await p.getByText("9 of 12 answers were correct.").waitFor();
    await p.getByText("Sample replies only.", { exact: false }).waitFor();
    await button("Accuracy").click();
    await p.getByText(/No clear conflict/).waitFor();
    await button("Clarity").click();
    await p.waitForSelector(".rewrite");
    await p.setViewportSize({ width: 375, height: 900 });
    assert(await p.evaluate(() => document.body.scrollWidth <= innerWidth));
    await p.locator(".right").screenshot({ path: "work/simplify-mobile.png" });
    const notes = p.waitForEvent("download");
    await button("Save notes").click();
    assert.match(
      fs.readFileSync(await (await notes).path(), "utf8"),
      /Practice replies only/,
    );
    await p.setViewportSize({ width: 1280, height: 910 });
    await p
      .locator(".easeHead")
      .getByRole("button", { name: "Transcript" })
      .click();
    const exported = p.waitForEvent("download");
    await button("Save text").click();
    const txt = fs.readFileSync(await (await exported).path(), "utf8");
    assert.match(txt, /Welcome to the International Space Station/);
    assert.match(txt, /substance are more/);
    await button("Follow video").click();
    await p.locator("video").evaluate((v) => {
      v.currentTime = 82;
    });
    await p.waitForFunction(() =>
      document
        .querySelector(".passage.speaking")
        ?.innerText.includes("water strider"),
    );
    assert(
      await p
        .locator(".passage.speaking")
        .evaluate(
          (el) =>
            el.getBoundingClientRect().bottom <=
            el.parentElement.getBoundingClientRect().bottom + 1,
        ),
    );
    await p.locator(".passages").hover();
    await p.mouse.wheel(0, -300);
    await button("Follow video").waitFor();
    assert.deepEqual(errors, []);
    console.log(
      "Grouping, simplification, filters, seeking, scrolling, downloads and responsive checks passed",
    );
  } finally {
    await browser.close();
  }
})();
