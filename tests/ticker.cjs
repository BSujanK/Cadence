const assert = require("node:assert/strict");
const { chromium } = require("playwright");
const base = "http://127.0.0.1:8937";
(async () => {
  const browser = await chromium.launch({
    channel: "chrome",
    headless: true,
    args: ["--disable-features=OverlayScrollbar"],
  });
  try {
    for (const mobile of [false, true]) {
      const width = mobile ? 375 : 1270;
      const page = await browser.newPage({
        viewport: { width, height: 870 },
        isMobile: mobile,
        hasTouch: mobile,
        reducedMotion: mobile ? "reduce" : "no-preference",
      });
      page.setDefaultTimeout(7000);
      const errors = [];
      page.on("pageerror", (e) => errors.push(e.message));
      await page.route("**/api/session", (route) =>
        route.fulfill({ json: { name: "Taylor", subjects: ["Physics"] } }),
      );
      await page.route("**/api/lessons?*", (route) =>
        route.fulfill({ json: { items: [], more: false } }),
      );
      await page.route("**/api/live", (route) =>
        route.fulfill({ json: { active: false } }),
      );
      await page.goto(base);
      const tape = page.locator(".tape");
      await tape.waitFor();
      if (!mobile) {
        // Animation is off until the teacher turns it on, which leaves the
        // tape as a scrollable list.
        assert.equal(
          await tape.evaluate((el) => getComputedStyle(el).overflowX),
          "auto",
        );
        await page
          .getByRole("button", { name: "Enable animation", exact: true })
          .click();
      }
      await page.evaluate(() => document.fonts.ready);
      await tape.evaluate((el) => el.scrollIntoView({ block: "center" }));
      await page.waitForTimeout(600);
      const probe = () =>
        tape.evaluate((el) => ({
          height: el.offsetHeight,
          overflow: getComputedStyle(el).overflowX,
          bar: getComputedStyle(el).scrollbarWidth,
          x: new DOMMatrix(getComputedStyle(el.firstChild).transform).m41,
          rate: el.firstChild.getAnimations()[0].playbackRate,
        }));
      const rest = await probe();
      assert.equal(rest.bar, "none");
      if (!mobile) {
        assert.equal(rest.overflow, "clip");
        // Check the repeated copy near the end of the loop, where resetting
        // the transform on press could send a click to a different term.
        await tape.evaluate((el) => {
          const a = el.firstChild.getAnimations()[0];
          a.currentTime += a.effect.getTiming().duration * 0.77;
        });
        const rect = await tape.boundingBox();
        await page.mouse.move(
          rect.x + rect.width / 2,
          rect.y + rect.height / 2,
        );
        await page.waitForTimeout(430);
        const hovered = await probe();
        assert.equal(hovered.rate, 0);
        assert.equal(hovered.height, rest.height);
        assert.equal(hovered.overflow, rest.overflow);
        assert.equal(hovered.bar, "none");
        const first = tape.locator(".run").last().locator("button").first();
        const box = await first.boundingBox();
        assert(box.x > rect.x && box.x + box.width < rect.x + rect.width);
        await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
        await page.mouse.down();
        assert.equal((await probe()).x, hovered.x);
        await page.mouse.up();
        const { report } = await (
          await page.request.get(base + "/api/lesson/example")
        ).json();
        await page.waitForFunction(
          (t) => Math.abs(document.querySelector("video").currentTime - t) < 1,
          report.terms[0].t,
        );
        await page.mouse.move(1, 1);
        await page.locator("video").evaluate((v) => v.pause());
        await page.waitForFunction(
          () =>
            document.querySelector(".tape>div").getAnimations()[0]
              .playbackRate !== 0,
        );
      } else {
        assert.equal(rest.rate, 0);
        assert.equal(rest.overflow, "auto");
      }
      const words = tape.locator(".run").first().locator("button");
      await page.keyboard.press("Tab");
      await words.first().focus();
      for (let n = 1; n < (await words.count()); n++)
        await page.keyboard.press("Tab");
      assert(
        await words.last().evaluate((b) => {
          const tape = b.closest(".tape").getBoundingClientRect(),
            box = b.getBoundingClientRect();
          return (
            b.matches(":focus-visible") &&
            box.right <= tape.right + 1 &&
            box.left >= tape.left - 1
          );
        }),
      );
      const start = await page.locator(".pageEdge").evaluate(
        (edge) => Math.round(edge.getBoundingClientRect().top + scrollY),
      );
      for (const y of [0, start - 2, start + 3, 360, 160, start + 2, 0]) {
        await page.evaluate((y) => scrollTo(0, y), y);
        await page.waitForTimeout(450);
        assert(
          await page.evaluate(() => document.body.scrollWidth <= innerWidth),
        );
        const nav = await page.locator("header").evaluate((el) => {
          const strip = getComputedStyle(el, "::before");
          const bar = getComputedStyle(el.querySelector(".top"));
          return {
            blur: strip.backdropFilter,
            gap: el.getBoundingClientRect().top,
            stripTop: el.getBoundingClientRect().top + parseFloat(strip.top),
            stripBottom: parseFloat(strip.top) + parseFloat(strip.height),
            background: bar.backgroundColor,
            barBlur: bar.backdropFilter,
          };
        });
        const overlap = Math.min(nav.gap, Math.max(0, y - start));
        if (overlap) {
          assert.match(nav.blur, /blur/);
          assert.equal(nav.stripTop, nav.gap - overlap);
          assert.equal(nav.stripBottom, 0);
        } else {
          assert.equal(nav.blur, "none");
        }
        assert.match(nav.background, /^rgb\(/);
        assert.equal(nav.barBlur, "none");
        if (y === 160)
          await page.screenshot({
            path: "work/nav-" + width + ".jpg",
            clip: { x: 0, y: 0, width, height: 150 },
          });
      }
      if (mobile) {
        await page.locator("header .mobile").tap();
        await page.waitForTimeout(500);
        assert.equal(
          (await page.locator("nav.show").boundingBox()).height,
          870,
        );
      }
      await page.locator("nav [title=Lessons]").click();
      const empty = page.locator(".collection .empty");
      await empty.waitFor();
      assert(
        await empty.evaluate(
          (el) => parseFloat(getComputedStyle(el).borderRadius) > 0,
        ),
      );
      await page.waitForTimeout(420);
      await page.screenshot({
        path: "work/empty-" + width + ".jpg",
        clip: { x: 0, y: 0, width, height: 560 },
      });
      await empty.getByRole("button", { name: "New lesson" }).click();
      await page.locator("dialog .drop").waitFor();
      assert.equal(
        await page
          .locator("dialog .dialogTitle")
          .evaluate((el) => getComputedStyle(el, "::after").content),
        "none",
      );
      await page.waitForTimeout(500);
      await page
        .locator("dialog")
        .screenshot({ path: "work/form-" + width + ".jpg" });
      assert.deepEqual(errors, []);
      console.log(
        width,
        "ticker, keyboard, nav, empty state and upload form passed",
      );
      await page.close();
    }
  } finally {
    await browser.close();
  }
})();
