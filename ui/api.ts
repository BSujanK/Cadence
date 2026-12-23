import picker from "./public/picker.js?raw";
import menus from "./public/picker.css?raw";
export type Profile = {
  title: string;
  subject: string;
  course: string;
  glossary: string;
  familiar: string;
  notes: string;
  samples: string;
  region: string;
  checkTerm?: string;
  question: string;
  choices: string[];
  correct: number;
};
export type Segment = {
  t: number;
  end: number;
  text: string;
  verify: boolean;
  gap: number;
  rate: number;
  question: boolean;
};
export type Term = {
  term: string;
  t: number;
  hint: string;
  note?: string;
  index: number;
  requests: number;
  source: string;
  count: number;
  known: boolean;
  cue: boolean;
  delta: number | null;
  visible: number;
  samples: number;
  exposure: number;
  cluster: number;
  motion: number;
  phrase: string;
  script: string;
};
export type Kind = "Voice" | "Gesture" | "Language" | "Practice";
export type Tip = {
  kind: Kind;
  kinds?: Kind[];
  t: number;
  title: string;
  action: string;
  why: string;
  id: string;
  term: string;
  top?: boolean;
};
export type Reply = {
  id: string;
  feeling: string;
  clarity: number;
  term: string;
  phrase: string;
  text: string;
  tone?: string;
  understood?: string[];
  answer: number | null;
};
export type Report = {
  duration: number;
  wordCount: number | null;
  rate: number | null;
  visibility: number | null;
  voice: {
    track: number[];
    median?: number;
    low?: number;
    high?: number;
    span?: number;
  };
  gestures: {
    motion: number[];
    visible: number[];
    events: { pose: string; t: number; end: number }[];
  };
  speech?: {
    model: string;
    checked: number;
    changes: number;
    partial?: boolean;
  };
  runtime: number;
  terms: Term[];
  segments: Segment[];
  questions: number;
  alerts: string[];
};
export type Lesson = {
  id: string;
  profile: Profile;
  report: Report;
  rev: number;
  cards: Tip[];
  replies: Reply[];
  votes: Record<string, number>;
};
export type Entry = {
  id: string;
  created: number;
  profile: Profile;
  stage: string;
  progress: number;
  state: string;
  duration: number;
  replies: number;
  attempts: number;
  correct: number;
  clear: number;
  visibility: number | null;
  rate: number | null;
  span: number | null;
};
export type Session = {
  name: string | null;
  subjects: string[];
  role?: "admin" | "teacher" | null;
  change?: boolean;
  consent?: string;
};
export type SignedIn = {
  name: string;
  role: "admin" | "teacher";
  change: boolean;
  recovery?: string;
};
export const blank: Profile = {
  title: "",
  course: "",
  subject: "Physics",
  region: "full",
  glossary: "",
  familiar: "",
  samples: "",
  notes: "",
  question: "",
  choices: [],
  correct: 0,
};
export const fmt = (t: number) =>
  [Math.floor(t / 60), Math.floor(t % 60)]
    .map((n) => String(n).padStart(2, "0"))
    .join(":");
// [server progress, share of the run finished]. Shares and the real-time
// factor of a whole pass were timed on the reference laptop.
const timeline = [
  [4, 0],
  [12, 0.071],
  [17, 0.085],
  [55, 0.811],
  [95, 1],
];
const realTimeFactor = 0.624;
export function timeLeft(duration: number, progress: number) {
  const next = timeline.findIndex(([at]) => at > progress);
  let done = next ? 1 : 0;
  if (next > 0) {
    const [a, from] = timeline[next - 1],
      [b, to] = timeline[next];
    done = from + ((to - from) * (progress - a)) / (b - a);
  }
  const minutes = Math.ceil((duration * realTimeFactor * (1 - done)) / 60);
  return minutes > 1 ? "about " + minutes + " minutes" : "about a minute";
}
export function mediaLength(file: File) {
  return new Promise<number>((resolve) => {
    const video = document.createElement("video");
    const url = URL.createObjectURL(file);
    const finish = () => {
      URL.revokeObjectURL(url);
      resolve(Number.isFinite(video.duration) ? video.duration : 0);
    };
    video.preload = "metadata";
    video.onloadedmetadata = finish;
    video.onerror = finish;
    video.src = url;
  });
}
export function pitchLevel(hz: number, usual: number) {
  const semitones = 12 * Math.log2(hz / usual);
  // The same 1.4 semitone margin the key-word notes use.
  return Math.abs(semitones) < 1.4
    ? "Your usual pitch"
    : semitones > 0
      ? "Higher than usual"
      : "Lower than usual";
}
export const pct = (n: number, total: number) =>
  total ? Math.round((100 * n) / total) + "%" : "—";
const unreachable =
  "Check that Cadence is running on this computer and try again.";
export class SessionEnded extends Error {
  constructor() {
    super("Your session ended. Sign in again.");
  }
}
export class Cancelled extends Error {}
let expired = () => {};
export const onExpired = (fn: () => void) => {
  expired = fn;
};
function settle<T>(
  status: number,
  data: any,
  route: string,
  method: string,
): T {
  if (status >= 200 && status < 300) return data;
  if (status === 401 && !(route.startsWith("session") && method === "POST")) {
    expired();
    throw new SessionEnded();
  }
  throw new Error(typeof data?.detail === "string" ? data.detail : unreachable);
}
export async function api<T>(
  route: string,
  method = "GET",
  body?: unknown,
  key?: string,
): Promise<T> {
  const files = body instanceof FormData;
  let res: Response;
  try {
    res = await fetch("/api/" + route, {
      method,
      headers: {
        "X-Cadence": "studio",
        ...(!files ? { "Content-Type": "application/json" } : {}),
        ...(key ? { "Idempotency-Key": key } : {}),
      },
      body: files ? body : JSON.stringify(body),
    });
  } catch {
    throw new Error(unreachable);
  }
  return settle(res.status, await res.json().catch(() => ({})), route, method);
}
export async function upload<T>(
  route: string,
  body: FormData,
  key: string,
  progress: (percent: number) => void,
  signal: AbortSignal,
): Promise<T> {
  const space = await api<{ ok: boolean; detail: string | null }>(
    "upload/space?size=" + (body.get("recording") as File).size,
  );
  if (!space.ok) throw new Error(space.detail ?? unreachable);
  if (signal.aborted) throw new Cancelled();
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/" + route);
    xhr.setRequestHeader("X-Cadence", "studio");
    xhr.setRequestHeader("Idempotency-Key", key);
    xhr.responseType = "json";
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) progress(Math.floor((100 * e.loaded) / e.total));
    };
    xhr.onload = () => {
      try {
        resolve(settle(xhr.status, xhr.response ?? {}, route, "POST"));
      } catch (e) {
        reject(e);
      }
    };
    xhr.onerror = () => reject(new Error(unreachable));
    xhr.onabort = () => reject(new Cancelled());
    signal.addEventListener("abort", () => xhr.abort(), { once: true });
    xhr.send(body);
  });
}
export function save(name: string, content: string, type = "text/plain") {
  const el = document.createElement("a");
  const url = URL.createObjectURL(new Blob([content], { type }));
  el.href = url;
  el.download = name;
  el.click();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}
export const feelings = ["Interested", "Neutral", "Unsure", "Frustrated"];
export function revision(d: Lesson) {
  return JSON.stringify([
    d.id,
    d.profile.question,
    d.profile.choices,
    ...(d.profile.checkTerm ? [d.profile.checkTerm] : []),
  ]);
}
const escape = (s: string) =>
  s
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
export function ticket(d: Lesson) {
  const p = d.profile;
  const options = (a: string[]) =>
    a.map((t) => "<option>" + escape(t) + "</option>").join("");
  save(
    "Cadence check-in.html",
    `<!doctype html><html lang="en"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="Content-Security-Policy" content="default-src 'none';style-src 'unsafe-inline';script-src 'unsafe-inline';form-action 'none'"><title>Lesson check-in</title>
 <style>body{font:17px/1.5 system-ui;max-width:560px;margin:30px auto;padding:22px;color:#232437}label,input,select,textarea,button{display:block;width:100%;margin:8px 0 20px;box-sizing:border-box}input,textarea,select,button{padding:12px;font:inherit;border:1px solid #abaebe;border-radius:12px}button{color:white;background:#c93636;cursor:pointer}strong{color:#17151d;background:#ffcd24;border:2px solid;padding:6px 10px;border-radius:25px}html{background:#191620}body{margin:16px auto;background:#fff8e6;border-radius:20px;font-family:system-ui;color:#17151d}h1{font-weight:900;letter-spacing:-.045em;line-height:1.1}select,input,textarea,button{border:2px solid #17151d;box-shadow:3px 3px #17151d}button{background:#2344dc;border-radius:40px;font-weight:bold}button:active{transform:translateY(3px)}${menus}</style><script>${picker}</script>
 <strong>CADENCE · CHECK-IN</strong><h1>${escape(p.title)}</h1><p>Leave out your name. When you finish, save your reply and send the file privately to your teacher. The way you send it may show your name. We may guess how your comment sounds.</p>
 <form><label>How clear was this?<select required name="clarity"><option value="">Choose a rating</option>${options(["1 · Lost", "2 · Difficult", "3 · Partly clear", "4 · Clear", "5 · Very clear"])}</select></label>
 <label>How did you feel?<select required name="feeling"><option value="">Choose a feeling</option>${options(feelings)}</select></label>
 ${d.report.terms.length ? `<fieldset><legend>Which words could you explain to a friend? (Optional)</legend>${d.report.terms.map((t) => `<label style="display:flex;gap:8px;margin:4px"><input style="width:auto;margin:0" type="checkbox" name="understood" value="${escape(t.term)}">${escape(t.term)}</label>`).join("")}</fieldset>` : ""}
 <label>Which word would you like your teacher to explain again?<select name="term"><option value="">No particular term</option>${options(d.report.terms.map((t) => t.term))}</select></label>
 <label>How would you explain it in your own words?<input name="phrase" maxlength="180"></label>
 <label>What made this lesson easier or harder to follow?<textarea name="text" maxlength="500"></textarea></label>
 ${p.question ? "<label>" + escape(p.question) + '<select name="answer"><option value="">Skip</option>' + p.choices.map((v, i) => '<option value="' + i + '">' + escape(v) + "</option>").join("") + "</select></label>" : ""}
 <button>Save response</button></form><output></output><script>
 const id=crypto.randomUUID()
 document.querySelector('form').onsubmit=e=>{e.preventDefault();let r=Object.fromEntries(new FormData(e.target))
 r.understood=new FormData(e.target).getAll("understood");r.id=id;r.clarity=parseInt(r.clarity);r.answer=r.answer?Number(r.answer):null
 const a=document.createElement('a')
 a.download='reply-'+id.slice(0,8)+'.json';a.href=URL.createObjectURL(new Blob([JSON.stringify({version:"${encodeURIComponent(revision(d))}",reply:r})],{type:'application/json'}));a.click();document.querySelector('output').textContent='Send the file you just saved to your teacher. Its name starts with reply- and ends in .json.'}
 </script></html>`,
    "text/html",
  );
}
export const wording = (phrase: string) =>
  "Student wording (unfiltered): “" + phrase + "”";
export function rehearsal(d: Lesson) {
  const picks = d.cards
    .filter((c) => (c.kinds ?? [c.kind]).includes("Language"))
    .slice(0, 5);
  return d.report.segments
    .flatMap((line, i) => {
      const cue = d.report.terms
        .filter((t) => t.index === i && picks.some((c) => c.term === t.term))
        .map(
          (t) =>
            (t.phrase ? "[" + wording(t.phrase) + "]\n" : "") +
            "[Pause · show one example] " +
            t.script +
            " Where else could you use this idea?",
        );
      return [line.text, ...cue];
    })
    .join("\n\n");
}
export function summary(d: Lesson) {
  const { profile: p, report: r, replies } = d;
  const answers = replies.filter((a) => a.answer !== null);
  return [
    p.title,
    p.subject + " · " + p.course + " · " + fmt(r.duration),
    d.id === "example"
      ? "NASA Johnson · STEMonstrations excerpt. Simulated class responses."
      : "Private teaching notes",
    ...r.alerts,
    "Hands visible for " +
      (r.visibility === null ? "unavailable" : r.visibility + "%") +
      " · Speaking pace " +
      (r.rate === null ? "unavailable" : r.rate + " words a minute"),
    "Rated the lesson clear (4 or 5 out of 5) · " +
      replies.filter((a) => a.clarity >= 4).length +
      "/" +
      replies.length,
    "Correct answers out of those who tried · " +
      answers.filter((a) => a.answer === p.correct).length +
      "/" +
      answers.length,
    ...feelings.map(
      (f) => f + ": " + replies.filter((a) => a.feeling === f).length,
    ),
    "WHAT TO TRY NEXT TIME",
    ...d.cards.map((c) =>
      [
        fmt(c.t) +
          " · " +
          c.kind +
          " · " +
          c.title +
          (d.votes[c.id] === 1 ? " · Useful" : ""),
        c.why,
        c.action,
      ].join("\n"),
    ),
    "TERMS",
    ...r.terms.map(
      (t) =>
        fmt(t.t) +
        " " +
        t.term +
        " · " +
        t.count +
        (t.count === 1 ? " mention · " : " mentions · ") +
        t.requests +
        (t.requests === 1
          ? " request to explain it again\n"
          : " requests to explain it again\n") +
        (t.phrase ? wording(t.phrase) + "\n" : "") +
        t.script,
    ),
    "TRANSCRIPT",
    ...r.segments.map((s) => fmt(s.t) + " " + s.text),
    "Other voices or hands in the video can affect these results. To check what students remember, ask them to use the idea in a new example later.",
  ].join("\n\n");
}
