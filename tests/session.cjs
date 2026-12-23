const assert = require("node:assert/strict"),
  { chromium } = require("playwright");
const base = "http://127.0.0.1:8937";
const headers = { "X-Cadence": "studio" };
(async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  const errors = [];
  try {
    const p = await browser.newPage({ viewport: { width: 1300, height: 900 } });
    p.setDefaultTimeout(9000);
    p.on("pageerror", (e) => errors.push(e.message));
    const lessons = async () =>
      (
        await (
          await p.context().request.get(base + "/api/lessons", { headers })
        ).json()
      ).items;

    await p.goto(base + "/?view=pulse");
    const sel = p.locator("select[aria-label='Class experience']");
    await sel.waitFor();
    await sel.focus();
    await p.keyboard.press("Space");
    const list = p.getByRole("listbox");
    await list.waitFor();
    await p.keyboard.type("new t");
    assert.equal(await list.count(), 1, "space after a prefix keeps typing");
    assert.equal(
      await list.locator(".highlight").innerText(),
      "New to the topic",
    );
    await p.keyboard.press("Enter");
    assert.equal(await sel.inputValue(), "New");
    await sel.focus();
    await p.keyboard.press("Space");
    await list.waitFor();
    await p.keyboard.press("End");
    await p.waitForTimeout(800);
    await p.keyboard.press("Space");
    assert.equal(await list.count(), 0, "space with no prefix commits");
    assert.equal(await sel.inputValue(), "Experienced");

    await p.goto(base);
    await p.waitForSelector("video");
    await p.locator("button[title='Sign in']").click();
    await p.fill("[name=name]", "session_" + Date.now());
    await p.fill("[name=pass]", crypto.randomUUID());
    await p.locator("dialog .primary").click();
    await p.getByLabel("I’ve saved this code somewhere safe.").check();
    await p.getByRole("button", { name: "Continue", exact: true }).click();
    await p.locator("button[title='Account']").waitFor();

    await p.locator("button[title='New lesson']").click();
    await p.waitForSelector(".drop");
    await p.setInputFiles("input[type=file]", {
      name: "tiny.mp4",
      mimeType: "video/mp4",
      buffer: Buffer.alloc(40 * 1024),
    });
    assert.match(await p.locator(".drop small").innerText(), /^40 KB/);
    await p.setInputFiles(
      "input[type=file]",
      {
        name: "big.mp4",
        mimeType: "video/mp4",
        buffer: Buffer.alloc(20 * 1024 * 1024),
      },
      { timeout: 30000 },
    );
    await p.fill('[placeholder="Grade 9 · Section A"]', "QA");
    await p.check("dialog [type=checkbox]");
    const cdp = await p.context().newCDPSession(p);
    await cdp.send("Network.enable");
    await cdp.send("Network.emulateNetworkConditions", {
      offline: false,
      latency: 0,
      downloadThroughput: -1,
      uploadThroughput: 1024 * 1024,
    });
    const cancel = p.getByRole("button", { name: "Cancel upload" });
    for (const leave of ["button", "escape"]) {
      await p.getByRole("button", { name: "Analyze lesson" }).click();
      await p.waitForFunction(() =>
        /Uploading [1-9]\d?%/.test(
          document.querySelector("dialog .busy")?.textContent || "",
        ),
      );
      assert(await cancel.isEnabled());
      if (leave === "button") {
        await cancel.click();
        await cancel.waitFor({ state: "detached" });
        assert(
          await p.getByRole("button", { name: "Analyze lesson" }).isEnabled(),
          "form stays open and usable after Cancel upload",
        );
      } else {
        assert(await p.locator("dialog button[title=Close]").isEnabled());
        await p.keyboard.press("Escape");
        await p.locator("dialog").waitFor({ state: "detached" });
      }
      assert.equal((await lessons()).length, 0, leave + " aborted the upload");
    }
    await cdp.send("Network.emulateNetworkConditions", {
      offline: false,
      latency: 0,
      downloadThroughput: -1,
      uploadThroughput: -1,
    });

    await p.context().request.delete(base + "/api/session", { headers });
    await p.getByRole("button", { name: "Lessons", exact: true }).click();
    const dialog = p.locator("dialog[aria-label=Workspace]");
    await dialog.waitFor();
    assert.match(
      await dialog.innerText(),
      /Your session ended\. Sign in again\./,
    );
    assert.equal(await p.locator("button[title='Sign in']").count(), 1);
    await p.close();

    const m = await browser.newPage({ viewport: { width: 1300, height: 900 } });
    m.setDefaultTimeout(9000);
    m.on("pageerror", (e) => errors.push(e.message));
    const { report, profile, ...rest } = await (
      await m.request.get(base + "/api/lesson/example")
    ).json();
    const mine = { ...rest, report, profile, id: "mine" };
    await m.route("**/api/session", (r) =>
      r.fulfill({ json: { name: "Taylor", subjects: ["Physics"] } }),
    );
    await m.route("**/api/live", (r) => r.fulfill({ json: { active: false } }));
    await m.route("**/api/lessons?*", (r) =>
      r.fulfill({
        json: {
          more: false,
          items: [
            {
              id: "mine",
              created: 1,
              profile,
              stage: "Done",
              progress: 100,
              state: "ready",
              duration: report.duration,
              replies: 0,
              attempts: 0,
              correct: 0,
              clear: 0,
              visibility: null,
              rate: null,
              span: null,
            },
          ],
        },
      }),
    );
    await m.route("**/api/lesson/mine", (r) => r.fulfill({ json: mine }));
    await m.route("**/api/video/mine", (r) =>
      r.continue({ url: base + "/api/video/example" }),
    );
    await m.goto(base);
    const video = m.locator("video");
    await video.waitFor();
    await video.evaluate(
      (v) =>
        new Promise((done) => {
          v.onseeked = done;
          v.currentTime = 40;
        }),
    );
    const scrub = m.locator(".scrub input");
    await m.waitForFunction(
      () => Number(document.querySelector(".scrub input").value) > 39,
    );
    await m.getByRole("button", { name: "Lessons", exact: true }).click();
    await m.getByText("My lessons").first().waitFor();
    await m.getByRole("button", { name: "Studio", exact: true }).click();
    await video.waitFor();
    assert.equal(await video.evaluate((v) => v.currentTime), 0);
    assert.equal(await scrub.inputValue(), "0");
    assert.deepEqual(errors, []);
    console.log(
      "Typeahead, upload cancel, session expiry and scrubber reset passed",
    );
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exit(1);
});
