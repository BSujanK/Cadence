// Run with a dedicated CADENCE_HOME on 8937 and a local private network, with the
// server's CADENCE_DATABASE_URL and storage settings in the environment.
const { chromium } = require("playwright"),
  assert = require("node:assert/strict"),
  { execFileSync } = require("node:child_process");
const python = ".venv/Scripts/python.exe",
  base = "http://127.0.0.1:8937";
(async () => {
  const b = await chromium.launch({
    channel: "chrome",
    headless: true,
    args: ["--no-proxy-server"],
  });
  const p = await b.newPage({ viewport: { width: 1410, height: 950 } });
  let errors = [],
    uid;
  const click = (name) =>
    p.getByRole("button", { name, exact: true }).first().click();
  p.on("pageerror", (e) => errors.push(e.message));
  p.setDefaultTimeout(9000);
  const request = async (path, method = "GET", data) => {
    const result = await p.request.fetch(base + "/api/" + path, {
      method,
      data,
      headers: { "X-Cadence": "studio" },
    });
    assert(result.ok(), String(result.status()));
    return result.json();
  };
  try {
    const name = "qr_" + Date.now();
    await request("session", "POST", {
      create: true,
      name,
      password: crypto.randomUUID(),
    });
    uid = execFileSync(
      python,
      [
        "-c",
        `import os,sys,uuid
os.environ['CADENCE_HOME']=os.path.abspath('work/qa')
import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from service import data,main,storage
uid=str(uuid.uuid4())
with psycopg.connect(data.URL,row_factory=dict_row) as c:
 owner=c.execute('select * from cadence_local_user(%s)',(sys.argv[1],)).fetchone()
 c.execute("select set_config('cadence.tenant',%s,true)",(str(owner['tenant']),))
 play=f"{owner['tenant']}/{uid}/play.mp4"
 with open("assets/example.mp4","rb") as f:
  storage.backend(data.HOME).put(play,f)
 p=dict(course="Grade 9",subject="Physics",title="A drop of water",region="full",glossary="",question="Which force helps a water strider?",choices=["Surface tension","Gravity","Magnetism"],correct=0,familiar="",notes="private teacher notes",samples="",checkTerm="surface tension")
 c.execute("insert into lessons(id,tenant_id,owner_id,request,state,stage,profile,report,media) values(%s,%s,%s,%s,'ready','Ready',%s,%s,%s)",(uid,owner["tenant"],owner["id"],uid,Jsonb(p),Jsonb(main.demo()["report"]),Jsonb({"play":play})))
print(uid)`,
        name,
      ],
      { encoding: "utf8" },
    ).trim();
    await p.goto(base);
    await p
      .getByRole("heading", { name: "A drop of water", exact: true })
      .first()
      .waitFor();
    await click("QR check-in");
    await p.waitForTimeout(460);
    await p.screenshot({ path: "work/setupqr.jpg" });
    await p.locator("dialog select:enabled").click();
    await p.getByRole("listbox").waitFor();
    await p.keyboard.press("Escape");
    assert(await p.locator("dialog").isVisible());
    await click("Start check-in");
    const code = p.locator(".codeSquare svg");
    await code.waitFor();
    await p.waitForTimeout(460);
    await p.screenshot({ path: "work/qr.jpg" });
    await click("Larger code");
    await p.waitForTimeout(450);
    await p.locator(".codeSquare").screenshot({ path: "work/live-code.png" });
    const link = execFileSync(
      python,
      [
        "-c",
        "import cv2;print(cv2.QRCodeDetector().detectAndDecode(cv2.imread('work/live-code.png'))[0])",
      ],
      { encoding: "utf8" },
    ).trim();
    assert(link.startsWith("http://"), "QR did not decode");
    assert.equal(
      link,
      await p.getByText("Student page", { exact: true }).getAttribute("href"),
    );
    await click("Smaller code");
    await click("See replies");
    const s = await b.newPage({
      viewport: { width: 375, height: 815 },
      isMobile: true,
      hasTouch: true,
    });
    s.setDefaultTimeout(8000);
    s.on("pageerror", (e) => errors.push(e.message));
    await s.goto(link);
    await s.locator("form").waitFor();
    await s.screenshot({ path: "work/phone.jpg", fullPage: true });
    assert(
      await s.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
    );
    await s.check('[name=clarity][value="5"]');
    await s.check('[value="Interested"]');
    await s.check('[name=answer][value="0"]');
    await s.click("summary");
    await s.check('[name=understood][value="surface tension"]');
    await s.fill("textarea", "The water example made this clear.");
    await s.click("button");
    await s.locator("section").waitFor({ timeout: 30000 });
    await s.reload();
    await s.locator("section").waitFor();
    await p
      .getByText("Class replies (1)", { exact: true })
      .waitFor({ timeout: 20000 });
    const lesson = await request("lesson/" + uid);
    assert.equal(lesson.replies.length, 1);
    assert.equal(lesson.replies[0].answer, 0);
    assert.deepEqual(lesson.replies[0].understood, ["surface tension"]);
    await p.screenshot({ path: "work/live-summary.jpg" });
    await click("Live replies (1)");
    await click("End check-in");
    await p.getByText("Start check-in", { exact: true }).waitFor();
    assert.equal((await request("live")).active, false);
    await p.locator('dialog [title="Close"]').click();
    await click("Add manually");
    const fields = p.locator("dialog select");
    assert.equal(await fields.count(), 4);
    for (const sel of await fields.all()) {
      await sel.click();
      await p.getByRole("listbox").waitFor();
      await p.keyboard.press("End");
      await p.keyboard.press("Enter");
      assert(await sel.inputValue());
    }
    await p.locator('dialog [title="Close"]').click();
    const download = p.waitForEvent("download");
    await click("Check-in form");
    const local = require("node:path").resolve("work/offline-check-in.html");
    await (await download).saveAs(local);
    const offline = await b.newPage();
    await offline.goto(require("node:url").pathToFileURL(local).href);
    assert.equal(await offline.locator("select").count(), 4);
    for (const sel of await offline.locator("select").all()) {
      await sel.click();
      await offline.getByRole("listbox").waitFor();
      await offline.keyboard.press("End");
      await offline.keyboard.press("Enter");
      assert(await sel.inputValue());
    }
    await offline.close();
    assert.deepEqual(errors, []);
    console.log(
      "QR decoded, phone submitted, teacher auto-refreshed, duplicate prevented and room closed",
    );
  } catch (e) {
    await p.screenshot({ path: "work/qr-fail.jpg" });
    console.error(
      e.message.replace(/http:\/\/[^ ]+/g, "[link]").slice(0, 300),
      errors,
    );
    process.exitCode = 1;
  } finally {
    if (uid) {
      await request("lesson/" + uid + "/live", "DELETE");
      await request("lesson/" + uid, "DELETE");
    }
    await b.close();
  }
})();
