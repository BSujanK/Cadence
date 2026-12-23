const assert = require("node:assert/strict"),
  { chromium } = require("playwright");
const base = "http://127.0.0.1:8937";
(async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  const errors = [];
  let p;
  try {
    for (const mobile of [false, true]) {
      p = await browser.newPage({
        viewport: { width: mobile ? 375 : 1300, height: 880 },
        isMobile: mobile,
        hasTouch: mobile,
        reducedMotion: mobile ? "reduce" : "no-preference",
      });
      p.setDefaultTimeout(8500);
      p.on("pageerror", (e) => errors.push(e.message));
      const act = async (l) => (mobile ? l.tap() : l.click());
      await p.goto(base + "/?view=pulse");
      const sel = p.locator("select[aria-label='Class experience']");
      await sel.waitFor();
      await p.waitForTimeout(550);
      assert(await sel.evaluate((s) => s.scrollWidth <= s.clientWidth + 1));
      await act(sel);
      const list = p.getByRole("listbox");
      await list.waitFor();
      await p.waitForTimeout(250);
      const bounds = await list.boundingBox();
      assert(
        bounds.x >= 0 &&
          bounds.y >= 0 &&
          bounds.x + bounds.width <= (mobile ? 375 : 1300) &&
          bounds.y + bounds.height <= 880,
      );
      await p.screenshot({
        path: "work/options-" + (mobile ? "phone" : "desktop") + ".jpg",
      });
      await act(list.getByRole("option", { name: "Knows the basics" }));
      assert.equal(await sel.inputValue(), "Experienced");
      await sel.focus();
      await p.keyboard.press("Space");
      await list.waitFor();
      await p.keyboard.press("Home");
      await p.keyboard.press("Enter");
      assert.equal(await sel.inputValue(), "New");
      await act(sel);
      await p.keyboard.press("Escape");
      assert.equal(await list.count(), 0);
      assert.equal(await sel.inputValue(), "New");
      if (!mobile) {
        const still = () =>
          p.evaluate(() => document.documentElement.dataset.still);
        assert.equal(await still(), "true");
        await p
          .getByRole("button", { name: "Enable animation", exact: true })
          .click();
        assert.equal(await still(), "false");
        await p
          .getByRole("button", { name: "Pause animation", exact: true })
          .click();
        assert.equal(await still(), "true");
        await p
          .getByRole("button", { name: "Enable animation", exact: true })
          .click();
        await p
          .getByRole("button", { name: "New lesson", exact: true })
          .click();
        await p.fill("[name=name]", "picker_" + Date.now());
        await p.fill("[name=pass]", crypto.randomUUID());
        await p.locator("dialog .primary").click();
        await p.getByLabel("I’ve saved this code somewhere safe.").check();
        await p.getByRole("button", { name: "Continue", exact: true }).click();
        await p.locator(".drop").waitFor();
        const subject = p.getByRole("combobox", { name: /^Subject/ });
        await subject.fill("Marine biology");
        assert.equal(await subject.inputValue(), "Marine biology");
        const region = p.getByRole("combobox", { name: /Where are you/ });
        await act(region);
        await list.waitFor();
        await p.keyboard.press("Escape");
        assert(await p.locator("dialog").isVisible());
        await act(region);
        await list.getByRole("option", { name: "Center 60%" }).click();
        assert.equal(await region.inputValue(), "center");
        await p.locator("summary").last().click();
        await p
          .getByPlaceholder("Can students use the idea in a new situation?")
          .fill("What changed?");
        const correct = p.locator("dialog select").last();
        await act(correct);
        await p.keyboard.press("End");
        await p.keyboard.press("Enter");
        assert.equal(await correct.inputValue(), "2");
      }
      await p.goto(base + "/checkin.html#preview");
      await act(p.locator("summary"));
      await act(p.locator("select"));
      await act(list.getByRole("option", { name: "microgravity" }));
      assert.equal(await p.locator("select").inputValue(), "microgravity");
      if (!mobile) {
        await p.goto(base);
        await p
          .getByRole("button", { name: "Class pulse", exact: true })
          .click();
        await p
          .getByRole("button", { name: "Demo replies (12)", exact: true })
          .click();
        await p.locator(".ratingSummary").waitFor();
        await p.locator(".ballPit").scrollIntoViewIfNeeded();
        await p.waitForFunction(
          () => document.querySelector(".ballPit canvas")?.width > 320,
        );
        await p.locator(".ballPit button").click();
        await p.waitForFunction(() => window.scrollY < 10);
      }
      await p.close();
    }
    assert.deepEqual(errors, []);
    console.log(
      "Custom listboxes, keyboard, touch, modal Escape, student terms and motion controls passed",
    );
  } catch (e) {
    console.log(e.message.slice(0, 580), errors);
    if (p && !p.isClosed())
      await p.screenshot({ path: "work/controls-failure.jpg" });
    process.exitCode = 1;
  } finally {
    await browser.close();
  }
})();
