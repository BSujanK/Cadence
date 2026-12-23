import type { Report } from "./api";

export const mixes = ["New", "Mixed", "Experienced"] as const;
export type Mix = (typeof mixes)[number];
const kinds = ["Terms", "Pace", "Pause", "Pitch", "Hands"] as const;
type Kind = (typeof kinds)[number];
type Moment = {
  id: string;
  kind: Kind;
  t: number;
  title: string;
  evidence: string;
  prompt: string;
  action: string;
  quote: string;
  load: number;
};
type Persona = [
  name: string,
  focus: string,
  pace: number,
  capacity: number,
  wait: number,
  weights: number[],
];
// Read-only simulated learners. The last five preferences follow the order of kinds.
// Thresholds are scenario assumptions, not parameters learned from a student population.
const roster: Persona[] = [
  ["Mira", "Learning new words", 145, 1, 1.5, [1.5, 0.65, 0.4, 0.25, 0.2]],
  ["Leo", "Following the pace", 135, 3, 1.1, [0.6, 1.6, 0.4, 0.35, 0.3]],
  ["Zoya", "Following what you show", 165, 2, 0.9, [0.8, 0.5, 0.3, 0.4, 1.6]],
  ["Arun", "Time to think", 155, 2, 2.5, [0.6, 0.7, 1.7, 0.35, 0.25]],
  ["Eli", "Hearing key words", 175, 3, 1, [0.55, 0.5, 0.45, 1.6, 0.35]],
  ["Noa", "Worked examples", 160, 1, 2, [1.35, 0.45, 0.85, 0.35, 0.4]],
  ["Sara", "Taking notes", 130, 2, 1.7, [0.8, 1.45, 0.8, 0.35, 0.25]],
  ["Kai", "Demonstrations", 180, 3, 1.1, [0.55, 0.4, 0.3, 0.65, 1.45]],
  ["Ira", "Question time", 175, 3, 3, [0.5, 0.35, 1.8, 0.5, 0.4]],
  ["Amal", "Hearing key terms", 155, 1, 1.4, [1, 0.6, 0.35, 1.3, 0.25]],
  ["Rae", "Connecting ideas", 185, 2, 0.8, [1.15, 0.45, 0.3, 0.4, 0.55]],
  ["Dev", "Quick review", 205, 4, 0.65, [0.55, 0.65, 0.4, 0.65, 0.4]],
];
// Use a sentence boundary from the transcript. Never add words to a quotation.
function pauseHere(text: string) {
  const words = text.trim().split(/\s+/);
  const stop = words.findIndex(
    (word, i) =>
      i >= 2 &&
      i < words.length - 2 &&
      /[.!?]$/.test(word) &&
      !/^(Mr|Ms|Dr|Mrs|Prof|etc|[A-Z])\.$/i.test(word),
  );
  if (stop < 0)
    return "Say the first idea slowly. Pause for a breath, then explain the next one.";
  const quote = words.slice(stop < 12 ? 0 : stop - 5, stop + 1).join(" ");
  return (
    "Pause after “" + quote + "” Give the class a moment before you continue."
  );
}
const clip = (n: number) => Math.min(1, Math.max(0, n));
type Input = Pick<Report, "terms" | "segments">;
export function simulate(r: Input, mix: Mix) {
  const shift = mixes.indexOf(mix) - 1;
  const usable = r.segments.map(
    (s) =>
      !s.verify && s.end - s.t >= 1 && s.text.trim().split(/\s+/).length >= 4,
  );
  const first = usable.indexOf(true);
  if (first < 0) return null;
  const reviewed = usable.filter(Boolean).length;
  const terms = r.terms.filter((t) => usable[t.index]);
  // Round one. Each learner evaluates the lesson without seeing other votes.
  const independent = roster.map(
    ([name, focus, speed, room, wait, weights]) => {
      const pace = speed + shift * 15,
        capacity = Math.max(1, room + shift),
        pause = wait * (1 - shift * 0.2);
      const moments = new Map<string, Moment>();
      const counts = [0, 0, 0, 0, 0],
        totals = [0, 0, 0, 0, 0],
        peaks = [0, 0, 0, 0, 0];
      function observe(
        kind: Kind,
        index: number,
        t: number,
        raw: number,
        title: string,
        evidence: string,
        prompt: string,
        action: string,
        term = "",
      ) {
        const k = kinds.indexOf(kind);
        const load = clip(raw) * weights[k];
        counts[k]++;
        totals[k] += load;
        peaks[k] = Math.max(peaks[k], load);
        if (load <= 0) return;
        const id = JSON.stringify([kind, index, term]);
        moments.set(id, {
          kind,
          id,
          t,
          title,
          prompt,
          evidence,
          action,
          quote: r.segments[index].text,
          load,
        });
      }
      r.segments.forEach((s, i) => {
        if (!usable[i]) return;
        observe(
          "Pace",
          i,
          s.t,
          (s.rate - pace) / 95,
          "Slow down here",
          "You said " +
            s.text.trim().split(/\s+/).length +
            " words in about " +
            Number((s.end - s.t).toFixed(1)) +
            (Number((s.end - s.t).toFixed(1)) === 1 ? " second." : " seconds."),
          name === "Sara"
            ? "I was still writing when you moved on. Could you pause for a moment?"
            : name === "Arun"
              ? "I was still thinking about the first idea when you moved on. Could you pause there?"
              : "That went by quickly. Could you say it again, one idea at a time?",
          pauseHere(s.text),
        );
        if (s.question && i + 1 < r.segments.length)
          observe(
            "Pause",
            i,
            s.t,
            1 - s.gap / pause,
            "Give the class time to answer",
            s.gap < 0.1
              ? "Speech started again right after the question."
              : "The next words came about " +
                  Number(s.gap.toFixed(1)) +
                  " " +
                  (Number(s.gap.toFixed(1)) === 1 ? "second" : "seconds") +
                  " after the question.",
            "Could you give me a moment to think of an answer?",
            "If you want an answer, silently count to three before speaking again.",
          );
      });
      for (const x of terms) {
        const label = "“" + x.term + "”";
        const cluster = Math.max(1, x.cluster);
        const load = x.known
          ? 0
          : (x.cue ? 0.1 : 0.56) +
            Math.max(0, cluster - capacity) * 0.24 -
            shift * 0.18;
        observe(
          "Terms",
          x.index,
          x.t,
          load,
          "Explain " + label,
          (cluster > 1
            ? cluster +
              " words that may be new to the class came up close together. "
            : "") +
            (x.cue
              ? "There may already be an example here."
              : "We couldn’t find a clear example or definition here."),
          x.cue
            ? "Could you show me another example of " + label + "?"
            : "What does " + label + " mean here?",
          "Show a familiar example of " +
            label +
            ". Ask someone to describe it in their own words.",
          x.term,
        );
        if (x.delta !== null && (!x.known || Math.abs(x.delta) >= 7)) {
          const change = Math.abs(x.delta),
            big = change >= 7;
          observe(
            "Pitch",
            x.index,
            x.t,
            big ? 0.64 : change < 1.4 ? 0.42 : 0,
            "Make " + label + " easy to hear",
            big
              ? "Your voice sounded much " +
                  (x.delta > 0 ? "higher" : "lower") +
                  " on " +
                  label +
                  ". Other sounds can affect this estimate."
              : "Your voice stayed at about the same pitch as you said " +
                  label +
                  ".",
            big
              ? "Could you pause after " + label + " before you explain it?"
              : "Could you say " +
                  label +
                  " a little more clearly so I know it’s important?",
            "Listen again. Try saying " +
              label +
              " on its own, then pause before the example.",
            x.term,
          );
        }
        if (x.visible >= 4)
          observe(
            "Hands",
            x.index,
            x.t,
            x.motion >= 3 ? x.motion / x.visible : 0,
            "Hold your hand still for a moment",
            "There was a lot of movement as you said " +
              label +
              ". The camera may have moved too.",
            "Could you keep pointing while you say " +
              label +
              "? I need a moment to see what you mean.",
            "Point to the example and hold your hand there while you say " +
              label +
              ".",
            x.term,
          );
      }
      const totalWeight = weights.reduce((s, w) => s + w, 0);
      const breakdown = kinds.map((kind, i) => ({
        kind,
        count: counts[i],
        points: counts[i]
          ? (4 * (peaks[i] * 0.38 + (0.62 * totals[i]) / counts[i])) /
            totalWeight
          : 0,
      }));
      const rating = Math.max(
        1,
        Math.round(5 - breakdown.reduce((sum, b) => sum + b.points, 0)),
      );
      let pick: Moment | null = null;
      for (const m of moments.values())
        if (m.load >= 0.18 && (!pick || m.load > pick.load)) pick = m;
      return {
        name,
        focus,
        pace,
        capacity,
        pause,
        rating,
        pick,
        moments,
        breakdown,
      };
    },
  );
  // Round two. Agents share nominations, then re-evaluate the shortlist with a
  // small bonus for peer support. No agent's original rating is changed.
  const nominations = new Map<string, { moment: Moment; support: number }>();
  for (const { pick } of independent)
    if (pick) {
      const row = nominations.get(pick.id) ?? { moment: pick, support: 0 };
      row.support++;
      nominations.set(pick.id, row);
    }
  const agents = independent.map(({ moments, ...agent }) => {
    let vote: Moment | null = null,
      best = 0;
    for (const [id, { support }] of nominations) {
      const m = moments.get(id);
      if (!m || m.load < 0.18) continue;
      const score =
        m.load +
        (0.32 * (support - Number(agent.pick?.id === id))) /
          (roster.length - 1);
      if (score > best) {
        vote = m;
        best = score;
      }
    }
    return { ...agent, vote };
  });
  const topics = [...nominations.values()]
    .map(({ moment, support }) => ({
      ...moment,
      support,
      votes: agents.filter((a) => a.vote?.id === moment.id).length,
    }))
    .sort((a, b) => b.votes - a.votes || b.support - a.support || a.t - b.t);
  return {
    agents,
    topics,
    winner: topics[0] ?? null,
    average: agents.reduce((s, a) => s + a.rating, 0) / agents.length,
    reviewed,
    terms: terms.length,
  };
}
