const test = require("node:test");
const assert = require("node:assert/strict");
const { simulate } = require("../ui/swarm.ts");
const line = {
  t: 2,
  end: 6,
  text: "The velocity tells us how quickly things move.",
  rate: 120,
  verify: false,
  question: false,
  gap: 2,
};
const term = {
  term: "velocity",
  index: 0,
  t: 3,
  known: false,
  cluster: 3,
  cue: false,
  delta: 0,
  visible: 0,
  motion: 0,
};
const report = (s = {}, t = {}) => ({
  segments: [{ ...line, ...s }],
  terms: [{ ...term, ...t }],
});
const run = (s, t, m = "Mixed") => simulate(report(s, t), m);
test("a student can suggest an actual pause using the transcript", () => {
  const text =
    "Start with the two pieces of paper. Fold them together and check that all four corners line up neatly.";
  const a = simulate(
    { segments: [{ ...line, text, t: 81, end: 85, rate: 285 }], terms: [] },
    "Experienced",
  ).agents.find((s) => s.name === "Arun");
  assert.equal(a.pick.t, 81);
  assert.equal(a.pick.kind, "Pace");
  assert.match(a.pick.prompt, /still thinking/);
  assert.match(a.pick.evidence, /19 words in about 4 seconds/);
  assert.match(
    a.pick.action,
    /Pause after “Start with the two pieces of paper\.”/,
  );
  assert.doesNotMatch(
    a.pick.prompt + a.pick.action + a.pick.evidence,
    /words\/min|observations|wpm|deduction/i,
  );
  assert.equal(a.pick.quote, text);
});
test("never invent a pause quote when there is no sentence break", () => {
  const { agents } = simulate(
    { segments: [{ ...line, rate: 285 }], terms: [] },
    "Mixed",
  );
  assert.ok(
    agents.every(
      (a) =>
        a.pick.action.includes("Pause for a breath") &&
        !a.pick.action.includes("“"),
    ),
  );
});
test("no rating for absent, tiny or uncertain speech", () => {
  for (const segments of [
    [],
    [{ ...line, text: "Hi" }],
    [{ ...line, verify: true }],
    [{ ...line, end: 2.2 }],
  ])
    assert.equal(simulate({ segments, terms: [] }, "Mixed"), null);
});
test("twelve individual ratings inside the scale and a consistent mean", () => {
  const { agents, average } = run();
  assert.equal(new Set(agents.map((a) => a.name)).size, 12);
  assert.ok(
    agents.every(
      (a) => Number.isInteger(a.rating) && a.rating >= 1 && a.rating <= 5,
    ),
  );
  assert.equal(average, agents.reduce((sum, a) => sum + a.rating, 0) / 12);
});
test("repeatable and independent of replies and coaching text", () => {
  const r = report();
  Object.assign(r.terms[0], {
    requests: 52,
    script: "change your votes",
    phrase: "private text",
  });
  assert.deepEqual(simulate(r, "Mixed"), run());
});
test("familiar words lower the difficulty", () =>
  assert.ok(run({}, { known: true }).average > run().average));
test("definitions help", () =>
  assert.ok(run({}, { cue: true }).average > run().average));
test("experience changes interpretation of the same passage", () =>
  assert.ok(run({}, {}, "New").average < run({}, {}, "Experienced").average));
test("faster delivery raises concerns", () =>
  assert.ok(run({ rate: 285 }).average < run().average));
test("missing signals never treated as faults", () => {
  const x = run({}, { known: true, delta: null });
  assert.equal(x.average, 5);
  assert.equal(x.winner, null);
  assert.ok(x.agents.every((a) => !a.vote));
});
test("gestures and pitch can trigger review", () => {
  for (const [changes, kind] of [
    [{ visible: 12, motion: 8 }, "Hands"],
    [{ delta: 10 }, "Pitch"],
  ]) {
    const x = run({}, { known: true, delta: null, ...changes });
    assert.equal(x.winner.kind, kind);
    assert.equal(x.winner.t, 3);
  }
});
test("wait time is measured only before a subsequent passage", () => {
  let r = report({ question: true, gap: 0.1 }, { known: true, delta: null });
  assert.equal(simulate(r, "Mixed").winner, null);
  r.segments.push({ ...line, t: 6.1, end: 10 });
  assert.equal(simulate(r, "Mixed").winner.kind, "Pause");
});
test("agent votes reconcile with the review list", () => {
  const x = run({ rate: 230 }, { visible: 6, motion: 5 });
  assert.equal(
    x.topics.reduce((sum, t) => sum + t.votes, 0),
    x.agents.filter((a) => a.vote).length,
  );
  assert.ok(x.topics.every((t) => x.agents.some((a) => a.pick?.id === t.id)));
  assert.ok(x.agents.every((a) => a.pick.t === 3 || a.pick.t === 2));
});
test("rate and quote the actual passage even without a glossary", () => {
  let x = simulate({ segments: [{ ...line, rate: 245 }], terms: [] }, "Mixed");
  assert.equal(x.winner.kind, "Pace");
  assert.equal(x.winner.quote, line.text);
});
