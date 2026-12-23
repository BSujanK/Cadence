const { chromium } = require("playwright"),
  assert = require("node:assert/strict"),
  path = require("node:path"),
  fs = require("node:fs");
const base = "http://127.0.0.1:8937";
(async () => {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  let p = await browser.newPage(),
    errors = [];
  p.on("pageerror", (e) => errors.push(e.message));
  p.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text().slice(0, 160));
  });
  p.setDefaultTimeout(9000);
  const click = async (label) =>
    p.getByRole("button", { name: label, exact: true }).first().click();
  const snap = async (f) => {
    await p.waitForTimeout(360);
    return await p.screenshot({ path: "work/" + f + ".jpg", quality: 87 });
  };
  const download = async (label, file) => {
    const result = p.waitForEvent("download");
    await click(label);
    await (await result).saveAs("work/" + file);
  };
  try {
    await p.goto(base);
    await p.waitForSelector("video");
    for (const width of [1440, 1280, 768, 375]) {
      await p.setViewportSize({ width, height: width === 375 ? 850 : 960 });
      await p.waitForTimeout(530);
      await snap("studio" + width);
      assert(await p.evaluate(() => document.body.scrollWidth <= innerWidth));
    }
    await p.emulateMedia({ reducedMotion: "reduce" });
    await click("Class pulse");
    await click("Transcript");
    await p.setViewportSize({ width: 1366, height: 910 });
    await p.fill("[type=search]", "molecules");
    await p.locator(".segment .time").first().click();
    await p.waitForTimeout(440);
    assert(await p.locator("video").evaluate((v) => v.currentTime > 34));
    await click("Pause");
    await click("Signals");
    await snap("signals");
    await click("Coach");
    await click("Hands");
    await snap("hands");
    await click("Rehearse");
    await download("Download script", "rehearsal.txt");
    await click("New lesson");
    await p.fill("[name=name]", "test_" + Date.now());
    await p.fill("[name=pass]", crypto.randomUUID());
    await p.locator("dialog .primary").click();
    await p.getByLabel("I’ve saved this code somewhere safe.").check();
    await click("Continue");
    await p.waitForSelector(".drop");
    await snap("upload");
    await p.setInputFiles("input[type=file]", "work/fixture.mp4");
    await p.fill('[placeholder="Grade 9 · Section A"]', "QA");
    await p.locator("dialog[open] summary").first().click();
    await p
      .locator("textarea")
      .first()
      .fill("surface tension = the pull along a liquid surface");
    await p
      .locator("textarea")
      .last()
      .fill("Surface tension makes small water droplets round.");
    await p.locator("dialog[open] summary").last().click();
    await p
      .getByPlaceholder("Can students use the idea in a new situation?")
      .fill("Which force acts here?");
    await p.getByPlaceholder("e.g. surface tension").fill("surface tension");
    for (let i = 0; i < 3; i++)
      await p
        .getByLabel("Answer " + "ABC"[i], { exact: true })
        .fill(["Surface tension", "Other", "Not sure"][i]);
    await p.check("[type=checkbox]");
    await click("Analyze lesson");
    await p.waitForSelector(".job");
    console.log("upload started");
    await p.waitForSelector("video", { timeout: 420000 });
    assert.equal(await p.locator("h1").textContent(), "fixture");
    await p.locator("[title=Useful]").first().click();
    await p.waitForSelector("[title=Useful][aria-pressed=true]");
    await click("Transcript");
    assert.equal(await p.locator('[title="Edit passage"]').count(), 0);
    await click("Simplify my explanation");
    await p.locator(".easeHead .text").last().waitFor();
    await p.waitForFunction(
      () => !document.querySelector(".easeHead .text:last-child")?.disabled,
      null,
      { timeout: 95000 },
    );
    await click("Understanding");
    await p.getByText("No one has answered the question yet.").waitFor();
    await p
      .locator(".easeHead")
      .getByRole("button", { name: "Transcript" })
      .click();
    await click("Class pulse");
    await p.waitForSelector(".swarmGrid");
    await click("Class replies (0)");
    await download("Check-in form", "ticket.html");
    const ticket = await browser.newPage();
    await ticket.goto(
      "file:///" + path.resolve("work/ticket.html").replaceAll("\\", "/"),
    );
    await ticket.selectOption("[name=clarity]", { index: 5 });
    await ticket.selectOption("[name=feeling]", "Interested");
    await ticket.selectOption("[name=term]", "surface tension");
    await ticket
      .locator('input[name=understood][value="surface tension"]')
      .check();
    await ticket.fill("[name=phrase]", "skin of the water");
    await ticket.fill(
      "[name=text]",
      "The examples helped me understand the idea clearly.",
    );
    await ticket.selectOption("[name=answer]", "1");
    const response = ticket.waitForEvent("download", { timeout: 6000 });
    await ticket.click("button");
    await (await response).saveAs("work/reply.json");
    await ticket.close();
    for (let i = 0; i < 2; i++) {
      await click("Import");
      await p.setInputFiles("input[type=file]", "work/reply.json");
      await click("Import replies");
      await p.waitForSelector("dialog", { state: "hidden", timeout: 30000 });
    }
    assert((await p.locator(".panel").innerText()).includes("1 reply"));
    await snap("pulse");
    await click("Transcript");
    await click("Simplify my explanation");
    await click("Understanding");
    await p.getByText("The one answer was incorrect.").waitFor();
    await p.getByText(/1 said they could explain it/).waitFor();

    await click("Export");
    await download("Teaching report", "review.txt");
    assert(
      fs.readFileSync("work/review.txt", "utf8").includes("skin of the water"),
    );
    await click("Close");
    await click("Progress");
    await snap("progress");
    await click("Lessons");
    await click("Remove lesson");
    await click("Confirm removal");
    await p.waitForSelector(".empty");
    await p.locator("[title=Account]").click();
    await click("Sign out");
    await p.waitForSelector(".sample");
    console.log("All teacher flows passed", errors);
    assert.deepEqual(errors, []);
  } catch (e) {
    console.error(
      e.message,
      errors,
      (await p.locator("body").innerText()).slice(-470),
    );
    await snap("failure");
    process.exitCode = 1;
  } finally {
    await browser.close();
  }
})();
