import { useState, useEffect, useRef, type ReactNode } from "react";
import { createRoot } from "react-dom/client";
import { MotionConfig, motion, AnimatePresence } from "motion/react";
import {
  AudioLines,
  Hand,
  BookOpen,
  MessagesSquare,
  ThumbsUp,
  ThumbsDown,
  ArrowUpRight,
  Play,
  Plus,
  PanelsTopLeft,
  Library,
  ChartSpline,
  LogIn,
  ChevronDown,
  ChevronRight,
  Download,
  SlidersHorizontal,
  Clock3,
  LockKeyhole,
  Check,
  FilePenLine,
  Captions as CaptionsIcon,
  Trash2,
  RotateCcw,
  TriangleAlert,
  MonitorPlay,
  LogOut,
  Upload,
  LoaderCircle,
  Menu,
  Search,
  ArrowRight,
  X,
  KeyRound,
  Users,
  ScrollText,
} from "lucide-react";
import {
  api,
  upload,
  onExpired,
  SessionEnded,
  Cancelled,
  wording,
  fmt,
  summary,
  save,
  rehearsal,
  revision,
  ticket,
  feelings,
  pct,
  timeLeft,
  pitchLevel,
  type Lesson,
  type Profile,
  type Tip,
  type Session,
  type SignedIn,
  type Entry,
  type Setup,
  type Kind,
  type Reply,
} from "./api";
import { LessonForm, FeedbackForm, Login, Modal, Pending } from "./forms";
import {
  PasswordForm,
  RecoveryCode,
  Members,
  DeleteForm,
  Retention,
  WorkspaceSettings,
  AuditLog,
} from "./account";
import { Player } from "./Player";
import { Transcript } from "./Transcript";

import { SwarmPanel } from "./SwarmPanel";
import {
  PopTitle,
  Burst,
  Eyes,
  MotionSwitch,
  Tape,
  Footer,
  isStill,
} from "./Playful";
import "@astryxdesign/core/astryx.css";
import {
  QrCode,
  Radio,
  FileText,
  AudioWaveform,
  NotebookPen,
} from "lucide-react";
import { Live, useRoom } from "./Live";
import { lazy, Suspense } from "react";
const SignalWave = lazy(() =>
  import("./SignalWave").then((m) => ({ default: m.SignalWave })),
);
import "./style.css";
import "./studio.css";

const categories = {
  Voice: AudioLines,
  Gesture: Hand,
  Language: BookOpen,
  Practice: MessagesSquare,
};
const names = {
  Voice: "Voice",
  Gesture: "Hands",
  Language: "Vocabulary",
  Practice: "Practice",
};
const tabs = ["Coach", "Signals", "Transcript", "Class pulse"] as const;
type Tab = (typeof tabs)[number];
type Page = "Studio" | "Lessons" | "Progress";
type Dialog =
  | "New lesson"
  | "Add recording"
  | "Class settings"
  | "Workspace"
  | "Add response"
  | "Rehearsal script"
  | "Remove lesson"
  | "Clear responses"
  | "Import responses"
  | "Account"
  | "Change password"
  | "Recovery code"
  | "Members"
  | "Delete account"
  | "Workspace settings"
  | "Activity"
  | "Delete workspace"
  | "Class check-in"
  | "Export lesson";
const disconnected =
  "We can’t reach Cadence right now. We’ll keep trying. Check that it’s still running on this computer.";
function Strand() {
  return (
    <svg className="strand" viewBox="0 0 300 190" fill="none" aria-hidden>
      {Array.from({ length: 25 }, (_, i) => (
        <path
          key={i}
          d={
            "M-10 " +
            (115 + i * 3) +
            " C 90 " +
            (110 - i * 5) +
            " 110 " +
            (210 - i * 2) +
            " 184 " +
            (95 - i * 3) +
            " S 265 " +
            (35 + 5 * i) +
            " 320 " +
            (35 + i * 4)
          }
          stroke="currentColor"
          strokeWidth=".95"
        />
      ))}
    </svg>
  );
}
function Meter({
  label,
  value,
  sub,
}: {
  label: string;
  value: string;
  sub: string;
}) {
  return (
    <div>
      <small>{label}</small>
      <b>{value}</b>
      <small>{sub}</small>
    </div>
  );
}
function App() {
  const [quiet, reduce] = useState(isStill);
  const [session, account] = useState<Session>({ name: null, subjects: [] }),
    [entries, setEntries] = useState<Entry[]>([]),
    [more, setMore] = useState(false);
  const [doc, setDoc] = useState<Lesson>(),
    [tab, setTab] = useState<Tab>("Coach"),
    [page, setPage] = useState<Page>("Studio"),
    [filter, choose] = useState<Kind | "All">("All");
  const [dialog, modal] = useState<Dialog>(),
    [busy, setBusy] = useState(false),
    [err, error] = useState(""),
    [toast, say] = useState(""),
    [time, tick] = useState(0),
    [sent, setSent] = useState<number | null>(null);
  const [pending, wait] = useState(""),
    [target, select] = useState(""),
    [focus, highlight] = useState(""),
    [query, search] = useState(""),
    [menu, toggle] = useState(false);
  const [intent, want] = useState<Dialog | Page>();
  const [setup, setSetup] = useState<Setup>();
  const [openReplies, preferReplies] = useState(false);
  const [code, showCode] = useState({ code: "", rotated: false });
  const [allTips, showAllTips] = useState(false);
  const [alerts, setAlerts] = useState(() => window.Notification?.permission);
  const working = useRef(new Set<string>());
  const player = useRef<HTMLVideoElement>(null),
    action = useRef(false),
    sending = useRef<AbortController | null>(null),
    requestId = useRef(""),
    identity = useRef(0);
  const headerRef = useRef<HTMLElement>(null);
  const edgeRef = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    const header = headerRef.current!;
    // The marker sits one nav gap above the page. Every pixel leaving
    // the viewport corresponds to one pixel of content above the bar.
    const observer = new IntersectionObserver(
      ([entry]) => {
        const { top, height } = entry.boundingClientRect;
        const overlap = Math.min(1, Math.max(0, -top / height));
        header.toggleAttribute("data-overlap", overlap > 0);
        header.style.setProperty("--nav-overlap", String(overlap));
      },
      { threshold: Array.from({ length: 9 }, (_, i) => i / 8) },
    );
    observer.observe(edgeRef.current!);
    return () => {
      observer.disconnect();
      header.removeAttribute("data-overlap");
      header.style.removeProperty("--nav-overlap");
    };
  }, [page]);
  useEffect(() => {
    tick(0);
  }, [page, doc?.id]);
  useEffect(() => {
    headerRef.current!.classList.toggle("openNav", menu);
  }, [menu]);
  const { room, setRoom, lost } = useRoom(session.name, doc, setDoc);
  const notify = (s: string) => {
    say(s);
    setTimeout(() => say((v) => (v === s ? "" : v)), 4200);
  };
  useEffect(() => {
    onExpired(() => {
      identity.current++;
      account((s) => ({ ...s, name: null }));
      setEntries([]);
      setMore(false);
      wait("");
      want(undefined);
      setPage("Studio");
      open("Workspace");
      error(new SessionEnded().message);
      api<Lesson>("lesson/example")
        .then(setDoc)
        .catch((e) => error(e.message));
    });
  }, []);
  function open(next?: Dialog) {
    error("");
    modal(next);
    if (next) {
      toggle(false);
      player.current?.pause();
    }
    if (next === "New lesson" || next === "Add recording")
      requestId.current = crypto.randomUUID();
  }
  function needs(next: Page | Dialog) {
    if (!session.name) {
      want(next);
      open("Workspace");
      return;
    }
    route(next);
  }
  function route(next: Page | Dialog) {
    toggle(false);
    if (next === "Studio" || next === "Lessons" || next === "Progress") {
      setPage(next);
      wait("");
      open();
      search("");
      window.scrollTo(0, 0);
    } else open(next);
  }
  async function task(fn: () => Promise<void>) {
    if (action.current) return;
    try {
      action.current = true;
      setBusy(true);
      error("");
      await fn();
    } catch (e) {
      error(e instanceof Error ? e.message : "Try again.");
    } finally {
      action.current = false;
      setBusy(false);
    }
  }
  async function list(offset = 0) {
    const id = identity.current;
    const batch = await api<{ items: Entry[]; more: boolean }>(
      "lessons?offset=" + offset,
    );
    if (id !== identity.current) return;
    setEntries((old) =>
      offset
        ? [
            ...old,
            ...batch.items.filter((x) => !old.some((a) => a.id === x.id)),
          ]
        : batch.items,
    );
    setMore(batch.more);
    return batch.items;
  }
  async function view(id: string) {
    const stamp = identity.current;
    const next = await api<Lesson>("lesson/" + id);
    if (stamp !== identity.current) return;
    setDoc(next);
    tick(0);
    setTab("Coach");
    choose("All");
    highlight("");
    showAllTips(false);
    route("Studio");
  }
  useEffect(() => {
    task(async () => {
      const s = await api<Session>("session");
      account(s);
      const data = s.name && !s.change ? await list() : [];
      await view(data?.find((x) => x.state === "ready")?.id || "example");
      if (s.change) return open("Change password");
      const initial = new URLSearchParams(location.search).get("view");
      if (initial === "checkin") open("Class check-in");
      if (initial === "pulse") setTab("Class pulse");
      if (initial === "transcript" || initial === "simplify")
        setTab("Transcript");
    });
  }, []);
  useEffect(() => {
    const state = entries.find((x) => x.id === pending)?.state,
      waiting = pending && state !== "failed" && state !== "planned";
    if (
      !session.name ||
      (!waiting &&
        !entries.some((x) => ["queued", "running"].includes(x.state)))
    )
      return;
    let ignore = false,
      failingSince = 0,
      retryIn = 2000;
    const poll = async () => {
      try {
        const rows = await list();
        error((shown) => (shown === disconnected ? "" : shown));
        if (ignore) return;
        const row = rows?.find((x) => x.id === pending);
        if (row?.state === "ready") await view(row.id);
      } catch (e) {
        if (ignore || e instanceof SessionEnded) return;
        failingSince ||= Date.now();
        if (Date.now() - failingSince >= 30000) error(disconnected);
        timer = window.setTimeout(poll, retryIn);
        retryIn = Math.min(retryIn * 2, 16000);
      }
    };
    let timer = window.setTimeout(poll, 1800);
    return () => {
      ignore = true;
      clearTimeout(timer);
    };
  }, [entries, pending, session.name]);
  const chosen = entries.find((x) => x.id === pending),
    needsRecording =
      chosen?.state === "planned" ||
      (chosen?.state === "failed" && !chosen.retryable);
  useEffect(() => {
    if (!needsRecording) return;
    let ignore = false;
    api<Setup>("lesson/" + pending + "/setup")
      .then((x) => {
        if (!ignore) setSetup(x);
      })
      .catch((e) => {
        if (!ignore && !(e instanceof SessionEnded)) error(e.message);
      });
    return () => {
      ignore = true;
    };
  }, [pending, needsRecording, room.active ? room.sent : -1]);
  const processing =
    entries.find((x) => x.state === "running") ??
    entries.find((x) => x.state === "queued");
  useEffect(() => {
    if (!processing) return;
    const title = document.title;
    document.title = processing.progress + "% · " + title;
    return () => {
      document.title = title;
    };
  }, [processing?.id, processing?.progress]);
  useEffect(() => {
    for (const x of entries) {
      if (x.state === "queued" || x.state === "running")
        working.current.add(x.id);
      else if (working.current.delete(x.id) && x.state === "ready") {
        if (window.Notification?.permission === "granted")
          new Notification("Your lesson is ready", { body: x.profile.title });
      }
    }
  }, [entries]);
  const d = doc!,
    r = d?.report,
    p = d?.profile,
    demo = d?.id === "example";
  function jump(t: number, play = true) {
    const v = player.current;
    if (!v) return;
    v.currentTime = Math.min(Math.max(0, t), r.duration);
    tick(v.currentTime);
    if (play) {
      v.play().catch(() => notify("Use the video play button to resume."));
      if (innerWidth < 940)
        v.scrollIntoView({ block: "center", behavior: "auto" });
    }
  }
  function switchTab(t: Tab) {
    preferReplies(false);
    setTab(t);
    search("");
  }
  async function change(suffix: string, method: string, body?: unknown) {
    const updated = await api<Lesson>("lesson/" + d.id + suffix, method, body);
    setDoc(updated);
    open();
    await list();
  }
  function login(name: string, password: string, create: boolean) {
    task(async () =>
      enter(
        await api<SignedIn>("session", "POST", { name, password, create }),
        false,
      ),
    );
  }
  function recover(name: string, code: string, password: string) {
    task(async () =>
      enter(
        await api<SignedIn>("session/recover", "POST", {
          name,
          code,
          password,
        }),
        true,
      ),
    );
  }
  async function enter({ recovery, ...s }: SignedIn, rotated: boolean) {
    identity.current++;
    account({ ...session, ...s });
    if (s.change) return open("Change password");
    const items = await list();
    if (recovery) {
      showCode({ code: recovery, rotated });
      open("Recovery code");
    } else await arrive(items);
  }
  function exported(kind: "report" | "script" | "captions" | "notes") {
    if (!demo)
      api("lesson/" + d.id + "/export", "POST", { kind }).catch((e) =>
        error(e.message),
      );
  }
  async function signedOut() {
    identity.current++;
    account({ ...session, name: null, role: null, change: false });
    setEntries([]);
    open();
    await view("example");
  }
  async function arrive(items?: Entry[]) {
    if (intent) {
      route(intent);
      want(undefined);
    } else await view(items?.find((x) => x.state === "ready")?.id || "example");
  }
  function submit(profile: Profile, file?: File) {
    task(async () => {
      if (file) {
        const f = new FormData();
        f.set("profile", JSON.stringify(profile));
        f.set("recording", file);
        f.set("consent", "yes");
        const controller = new AbortController();
        sending.current = controller;
        setSent(0);
        let x: { id: string };
        try {
          x = await upload<{ id: string }>(
            dialog === "Add recording"
              ? "lesson/" + pending + "/recording"
              : "upload",
            f,
            requestId.current,
            setSent,
            controller.signal,
          );
        } catch (e) {
          if (e instanceof Cancelled) return;
          throw e;
        } finally {
          sending.current = null;
          setSent(null);
        }
        route("Studio");
        wait(x.id);
        await list();
      } else {
        await change("", "PATCH", { profile, rev: d.rev });
        choose("All");
        notify("Updated teaching notes");
      }
    });
  }
  function planCheckin(profile: Profile) {
    task(async () => {
      const x = await api<{ id: string }>(
        "checkins",
        "POST",
        profile,
        requestId.current,
      );
      route("Studio");
      wait(x.id);
      await list();
    });
  }
  const stamp = (t: number) => (
    <button className="time" onClick={() => jump(t)}>
      <Play size={11} fill="currentColor" />
      {fmt(t)}
    </button>
  );
  const vote = (item: Tip, n: number) =>
    task(async () => {
      if (demo) {
        const v = d.votes[item.id] === n ? 0 : n;
        setDoc({ ...d, votes: { ...d.votes, [item.id]: v } });
        notify("Sample preference · saved for this preview only");
        return;
      }
      await change("/vote", "PUT", {
        item: item.id,
        value: d.votes[item.id] === n ? 0 : n,
      });
      notify("Recommendations updated");
    });
  function shareButton() {
    return (
      <button
        className={"liveAction" + (room.active ? " activeRoom" : "")}
        onClick={() => open("Class check-in")}
      >
        {room.active ? <Radio /> : <QrCode />}
        {room.active
          ? lost
            ? "Reconnecting"
            : "Live replies (" + room.sent + ")"
          : "QR check-in"}
      </button>
    );
  }
  function coaching() {
    const tips = rCards();
    function rCards() {
      return d.cards.filter(
        (c) => filter === "All" || (c.kinds ?? [c.kind]).includes(filter),
      );
    }
    const first = d.cards.filter((c, i) => c.top ?? i < 5);
    const shown = filter === "All" && !allTips ? first : tips;
    return (
      <>
        <div className="between sectionTitle">
          <h2>
            Coaching notes <small>{tips.length}</small>
          </h2>
          <button className="text" onClick={() => open("Rehearsal script")}>
            Rehearse <ArrowUpRight />
          </button>
        </div>
        <div className="filters">
          {(["All", ...Object.keys(names)] as (Kind | "All")[]).map((k) => (
            <button
              key={k}
              aria-pressed={filter === k}
              className={(filter === k ? "chosen " : "") + k}
              onClick={() => {
                choose(k);
                highlight("");
              }}
            >
              {k !== "All" && <i />}
              {k === "All" ? k : names[k]}
            </button>
          ))}
        </div>
        <motion.div
          className="tips"
          key={filter}
          initial={{ opacity: 0, y: 5 }}
          animate={{ opacity: 1, y: 0 }}
        >
          {shown.map((c, i) => {
            const Icon = categories[c.kind];
            const isOpen = focus ? focus === c.id : i === 0;
            const student =
              c.kind === "Language"
                ? r.terms.find((t) => t.term === c.term)?.phrase
                : "";
            return (
              <article
                key={c.id}
                className={"tip " + c.kind + (isOpen ? " expanded" : "")}
              >
                <div className="between">
                  <div className="tag">
                    <Icon />
                    {names[c.kind]}
                  </div>
                  {stamp(c.t)}
                </div>
                <button
                  className="tipTitle"
                  aria-expanded={isOpen}
                  onClick={() => highlight(isOpen ? "closed" : c.id)}
                >
                  {c.title}
                  {isOpen ? <ChevronDown /> : <ChevronRight />}
                </button>
                <AnimatePresence initial={false}>
                  {isOpen && (
                    <motion.div
                      initial={{ y: -4, opacity: 0 }}
                      animate={{ y: 0, opacity: 1 }}
                      exit={{ opacity: 0 }}
                      transition={{ duration: 0.22 }}
                    >
                      <p>{c.why}</p>
                      {student && <small>{wording(student)}</small>}
                      <div className="try">
                        <b>Try this</b>
                        {c.action}
                      </div>
                      {c.term && (
                        <button
                          className="inspect"
                          onClick={() => {
                            setTab("Signals");
                            setTimeout(
                              () =>
                                document
                                  .getElementById("term-" + c.term)
                                  ?.scrollIntoView({ block: "center" }),
                              180,
                            );
                          }}
                        >
                          See where you used this word <ArrowRight />
                        </button>
                      )}
                      <div className="votes">
                        <small>Was this useful?</small>
                        {[1, -1].map((n) => {
                          const I = n === 1 ? ThumbsUp : ThumbsDown;
                          return (
                            <button
                              key={n}
                              title={n === 1 ? "Useful" : "Less useful"}
                              aria-label={n === 1 ? "Useful" : "Less useful"}
                              disabled={busy}
                              aria-pressed={d.votes[c.id] === n}
                              onClick={() => vote(c, n)}
                            >
                              <I />
                            </button>
                          );
                        })}
                      </div>
                    </motion.div>
                  )}
                </AnimatePresence>
              </article>
            );
          })}
          {filter === "All" && tips.length > first.length && (
            <button className="lineBtn" onClick={() => showAllTips(!allTips)}>
              {allTips ? "Show fewer" : "Show all " + tips.length}
            </button>
          )}
          {!tips.length && (
            <div className="box">
              <h3>Nothing to show here yet</h3>
              <p>
                Choose All to see your other notes, or add the words you teach
                in Class settings. If we couldn’t check something, we don’t
                count it against you.
              </p>
            </div>
          )}
        </motion.div>
      </>
    );
  }
  function signals() {
    const a = r.voice,
      voiced = a.track.filter((v) => v > 0),
      g = r.gestures;
    return (
      <div className="stack">
        <section className="box Voice">
          <h3>
            <AudioLines />
            Voice & pacing
          </h3>
          {r.rate ? (
            <p>
              You spoke about <b>{r.rate} words a minute</b> on average,
              including pauses. Listen to the fastest part and check if there’s
              time to take notes.
            </p>
          ) : (
            <p>
              Speaking pace is unavailable because no speech was found in this
              lesson.
            </p>
          )}
          {a.median ? (
            <>
              <p>
                Listen for the words you want students to remember. Do they
                stand out from the rest of the sentence?
              </p>
              <details>
                <summary>
                  How your voice changed <ChevronDown />
                </summary>
                <p>
                  Pitch is how high or low your voice sounds. We compare each
                  moment with your usual pitch. No mix is the goal. Music and
                  other speakers can affect this.
                </p>
                <div className="metrics">
                  {[
                    "Higher than usual",
                    "Your usual pitch",
                    "Lower than usual",
                  ].map((level) => (
                    <Meter
                      key={level}
                      label={level}
                      value={pct(
                        voiced.filter((v) => pitchLevel(v, a.median!) === level)
                          .length,
                        voiced.length,
                      )}
                      sub="of your speaking"
                    />
                  ))}
                </div>
              </details>
            </>
          ) : (
            <p>
              There wasn’t enough clear speech to tell how your pitch changed.
            </p>
          )}
          {r.segments.length > 0 && (
            <small>
              {r.questions
                ? "The transcript includes " +
                  r.questions +
                  (r.questions === 1 ? " question." : " questions.")
                : "We didn’t find a question in the transcript."}
            </small>
          )}
        </section>
        <section className="box Gesture">
          <h3>
            <Hand />
            Hand gestures
          </h3>
          <p>
            {r.visibility !== null
              ? "A hand was visible for about " +
                r.visibility +
                "% of the video. Replay a demonstration. Can students see what you’re pointing to?"
              : p.region === "off"
                ? "You turned off hand tracking for this lesson."
                : "We couldn’t check hand movements in this video."}
          </p>
          {g.events.slice(0, 15).map((x) => (
            <div key={x.t} className="segment">
              {stamp(x.t)} {x.pose} · {(x.end - x.t).toFixed(1)} seconds
            </div>
          ))}
          {r.visibility !== null && (
            <>
              {!g.events.length && (
                <p>
                  We didn’t recognize a gesture held long enough to name. You
                  can still use the purple line to find when hands were visible.
                </p>
              )}
              <details>
                <summary>
                  How we checked <ChevronDown />
                </summary>
                <p>
                  We checked five times a second. A hand appeared in{" "}
                  {g.visible.filter(Boolean).length} of {g.visible.length}{" "}
                  checks. We counted {g.motion.filter((v) => v > 0.38).length}{" "}
                  larger movements. Camera movement and other people can affect
                  the count.
                </p>
                <p>
                  We only name a gesture if we recognize it at least three times
                  close together.
                </p>
              </details>
            </>
          )}
        </section>
        <div className="between">
          <h2>Key words</h2>
          {!demo && (
            <button className="text" onClick={() => open("Class settings")}>
              Edit glossary
            </button>
          )}
        </div>
        {!r.terms.length && (
          <p>
            We found no matching terms. Add course vocabulary to check the
            transcript.
          </p>
        )}
        {r.terms.map((t) => (
          <section className="box Language" id={"term-" + t.term} key={t.term}>
            <div className="between">
              <h3>{t.term}</h3>
              {stamp(t.t)}
            </div>
            <small>
              {t.source === "Course"
                ? "Your glossary"
                : t.source === "Subject"
                  ? "Subject glossary"
                  : "Suggested word"}{" "}
              · Used {t.count === 1 ? "once" : t.count + " times"}
              {t.requests > 0
                ? " · " +
                  t.requests +
                  (t.requests === 1 ? " request" : " requests") +
                  " to explain it again"
                : ""}
            </small>
            <p>“{r.segments[t.index].text}”</p>
            <p>
              {t.known
                ? "You marked this as a word the class knows."
                : "This word may be new to the class."}{" "}
              {t.exposure > 0 &&
                "It appears " +
                  t.exposure +
                  (t.exposure === 1 ? " time" : " times") +
                  " in the student examples you added. "}
              {t.cue
                ? "You may have explained it around this point."
                : "We couldn’t find a definition here. Try giving an example."}
            </p>
            {t.note && (
              <p>
                <b>Related course note</b> · {t.note}
              </p>
            )}
            {t.phrase && <small>{wording(t.phrase)}</small>}
            <div className="try">{t.script}</div>
            <small>
              {t.delta === null
                ? "We couldn’t compare your pitch here."
                : Math.abs(t.delta) < 1.4
                  ? "Your pitch stayed about the same."
                  : "Your voice sounded " +
                    (t.delta > 0 ? "higher" : "lower") +
                    " on this word."}{" "}
              {t.samples > 0 &&
                (t.visible
                  ? "A hand was visible around this point."
                  : "We didn’t see a hand at this point.")}
            </small>
          </section>
        ))}
      </div>
    );
  }
  function pulse() {
    const a = d.replies,
      n = a.length,
      clear = a.filter((x) => x.clarity >= 4).length,
      answers = a.filter((x) => x.answer !== null),
      right = answers.filter((x) => x.answer === p.correct).length;
    const mismatch = answers.filter(
      (x) => x.answer !== p.correct && x.clarity >= 4,
    ).length;
    return (
      <div className="stack">
        <div className="between">
          <h2>Class pulse</h2>
          <small>
            {n} {demo ? "simulated " : ""}
            {n === 1 ? "reply" : "replies"}
          </small>
        </div>
        <div className="qrPrompt">
          {shareButton()}
          <small>
            {room.active
              ? room.uid === d.id
                ? "New replies appear here automatically."
                : "A different lesson is collecting replies."
              : demo
                ? "Try the student form."
                : "Collect replies on the same Wi-Fi."}
          </small>
        </div>
        <section className="feedbackReport">
          {n ? (
            <>
              <h3>How clear {demo ? "sample " : ""}students said it was</h3>
              <div className="ratingSummary">
                <div className="ratingAverage">
                  <strong>
                    {(a.reduce((sum, x) => sum + x.clarity, 0) / n).toFixed(1)}
                  </strong>
                  <small>out of 5</small>
                </div>
                <div className="ratingBars" aria-label="Clarity ratings">
                  {[5, 4, 3, 2, 1].map((k) => {
                    const count = a.filter((x) => x.clarity === k).length;
                    return (
                      <div key={k} className="bar">
                        <span>{k}</span>
                        <div>
                          <motion.i
                            style={{ transformOrigin: "left" }}
                            initial={{ scaleX: 0 }}
                            animate={{ scaleX: count / n }}
                          />
                        </div>
                        <b>{count}</b>
                      </div>
                    );
                  })}
                </div>
              </div>
              <p>
                {n === 1
                  ? clear
                    ? "The first rating was clear or very clear."
                    : "The first rating was below 4 out of 5."
                  : clear +
                    " of " +
                    n +
                    " responses rated the lesson clear or very clear."}
              </p>
              {!!mismatch && (
                <p className="mismatch">
                  {mismatch === 1
                    ? "One person said the lesson was clear but missed the question."
                    : mismatch +
                      " people said the lesson was clear but missed the question."}{" "}
                  Try the same idea with a different example.
                </p>
              )}
            </>
          ) : (
            <p>
              {room.active && room.uid === d.id
                ? "Waiting for your first reply."
                : "No replies yet. Start a QR check-in or use the offline form below."}
            </p>
          )}
          <h3>How students felt</h3>
          {feelings.map((f) => (
            <div className="bar" key={f}>
              <span>{f}</span>
              <div>
                <motion.i
                  style={{ transformOrigin: "left" }}
                  initial={{ scaleX: 0 }}
                  animate={{
                    scaleX: n ? a.filter((r) => r.feeling === f).length / n : 0,
                  }}
                />
              </div>
              <b>{a.filter((r) => r.feeling === f).length}</b>
            </div>
          ))}
        </section>
        <div className="box">
          <div className="between">
            <h3>Learning check</h3>
            {!!answers.length && <b>{pct(right, answers.length)} correct</b>}
          </div>
          {p.question && (
            <small>
              {answers.length
                ? answers.length === 1
                  ? right
                    ? "The one answer was correct."
                    : "The one answer was incorrect."
                  : right + " of " + answers.length + " answers were correct."
                : "No answers yet."}{" "}
              {n > answers.length ? n - answers.length + " skipped." : ""}
            </small>
          )}
          <p>
            {p.question ||
              "Add a question in class settings before collecting replies."}
          </p>
          {p.question &&
            p.choices.map((o, i) => (
              <div key={i} className="between answer">
                <span>
                  {o} {p.correct === i && <Check />}
                </span>
                {answers.filter((a) => a.answer === i).length}
              </div>
            ))}
          {!demo && (
            <>
              <div className="wrap">
                <button className="primary" onClick={() => ticket(d)}>
                  <Download />
                  Check-in form
                </button>
                <button
                  className="lineBtn"
                  onClick={() => open("Import responses")}
                >
                  <Upload />
                  Import
                </button>
                <button
                  className="lineBtn"
                  onClick={() => open("Add response")}
                >
                  Add manually
                </button>
              </div>
              <small>
                For offline feedback, share the form. Ask students to return the
                file they save. You can import all the files together. We skip
                copies of the same reply, but a student can submit more than
                once.
              </small>
            </>
          )}
        </div>
        <h3>In their own words</h3>
        <p className="small">
          Students chose the feelings above. We guess the tone of written
          comments and can get it wrong. Read the comment before drawing
          conclusions.
        </p>
        {a
          .filter((x) => x.text || x.phrase || x.term || x.understood?.length)
          .map((x) => (
            <div className="box" key={x.id}>
              <b>{x.term || "General feedback"}</b>
              {!!x.understood?.length && (
                <p>
                  Can explain in their own words · {x.understood.join(", ")}
                </p>
              )}
              {x.phrase && <p>{wording(x.phrase)}</p>}
              {x.text && (
                <>
                  <p>{x.text}</p>
                  <small>
                    {x.tone === "Uncertain"
                      ? "We couldn’t tell the tone of this comment."
                      : "Possible tone · " + x.tone}
                  </small>
                </>
              )}
            </div>
          ))}
        {!demo && n > 0 && (
          <button className="danger" onClick={() => open("Clear responses")}>
            Clear responses
          </button>
        )}
      </div>
    );
  }
  function checkInFirst(job: Entry) {
    const replies = setup?.id === job.id ? setup.replies : [];
    return (
      <section className="box job stack">
        <small>Check-in first · {job.profile.course}</small>
        <h1>{job.profile.title}</h1>
        <h3 role="status">
          {job.replies
            ? job.replies + (job.replies === 1 ? " reply" : " replies")
            : "No replies yet"}
        </h3>
        <p>
          Run a check-in with your class now. When you add the recording, we’ll
          analyze it and keep these replies with it.
        </p>
        {!room.active && setup?.id === job.id && shareButton()}
        <button className="primary" onClick={() => open("Add recording")}>
          <Plus />
          Add the recording
        </button>
        {replies.length > 0 && (
          <ul className="planReplies">
            {replies.map((a) => (
              <li key={a.id}>
                <b>
                  Clarity {a.clarity} of 5 · said “{a.feeling}”
                </b>
                {a.term && <span>Asked about: {a.term}</span>}
                {a.answer !== null && (
                  <span>Answered: {job.profile.choices[a.answer]}</span>
                )}
                {a.text && <span>{a.text}</span>}
              </li>
            ))}
          </ul>
        )}
        <button className="lineBtn" onClick={() => route("Lessons")}>
          View lessons
        </button>
      </section>
    );
  }
  function studio() {
    if (pending) {
      const job = entries.find((e) => e.id === pending);
      if (job?.state === "planned") return checkInFirst(job);
      const length = job?.duration ?? 0;
      return (
        <section className="box job stack">
          <Strand />
          <small>Working on this computer</small>
          <h1>{job?.profile.title || "Preparing your lesson"}</h1>
          <h3 role="status">{job?.stage || "Checking queue"}</h3>
          {job?.state === "failed" ? (
            job.retryable ? (
              <button className="primary" onClick={() => retry(job.id)}>
                Retry
              </button>
            ) : (
              <button
                className="primary"
                disabled={setup?.id !== job.id}
                onClick={() => open("Add recording")}
              >
                Choose another recording
              </button>
            )
          ) : (
            <>
              <progress value={job?.progress || 0} max={100} />
              {job && length > 0 && (
                <p>
                  {job.state === "queued"
                    ? "Waiting for its turn. It should take " +
                      timeLeft(length, 0) +
                      " once it starts."
                    : "We think there’s " +
                      timeLeft(length, job.progress) +
                      " left. Your computer may be faster or slower."}
                </p>
              )}
              <p>
                Keep Cadence running. You can look at other lessons while you
                wait.
              </p>
              {alerts === "default" && (
                <button
                  className="lineBtn"
                  onClick={() =>
                    Notification.requestPermission().then(setAlerts)
                  }
                >
                  Notify me when it’s ready
                </button>
              )}
              {alerts === "granted" && (
                <small>
                  We’ll send a notification when it’s ready. Keep this tab open.
                </small>
              )}
            </>
          )}
          <button className="lineBtn" onClick={() => route("Lessons")}>
            View lessons
          </button>
        </section>
      );
    }
    if (!d)
      return (
        <div className="job">
          <LoaderCircle className="spin" /> Opening studio…
        </div>
      );
    return (
      <>
        <div className="intro between">
          <div className="soundArt">
            <Suspense fallback={null}>
              <SignalWave />
            </Suspense>
            <Burst />
          </div>
          <div className="headingText">
            <div className="meta">
              {demo && <span className="sample">Sample</span>}
              {p.subject}
              <i />
              {p.course}
              <i />
              <Clock3 />
              {fmt(r.duration)}
            </div>
            <PopTitle title={p.title} />
          </div>
          <div className="wrap lessonTools">
            {!demo && (
              <button
                title="Class settings"
                className="lineBtn"
                onClick={() => open("Class settings")}
              >
                <SlidersHorizontal />
                Class settings
              </button>
            )}
            <button className="lineBtn" onClick={() => open("Export lesson")}>
              <Download />
              Export
            </button>
            {shareButton()}
          </div>
        </div>
        {r.alerts.map((a) => (
          <p key={a} className="warning">
            <TriangleAlert />
            {a}
          </p>
        ))}
        <div className="workspace">
          <div className="left">
            <Player
              d={d}
              seek={(t) => jump(t, false)}
              player={player}
              time={time}
              setTime={tick}
              key={d.id}
            />
            <div className="snapshot">
              {(
                [
                  ["Voice", r.rate ?? "—", "Words a minute"],
                  [
                    "Gesture",
                    r.visibility !== null ? r.visibility + "%" : "—",
                    "Hands visible",
                  ],
                  ["Language", r.terms.length, "Key terms"],
                ] as [Kind, string | number, string][]
              ).map(([k, v, n]) => {
                const Icon = categories[k];
                return (
                  <button
                    key={k}
                    className={k}
                    onClick={() => {
                      switchTab("Signals");
                      setTimeout(
                        () =>
                          document
                            .querySelector(".panel ." + k)
                            ?.scrollIntoView({ block: "center" }),
                        160,
                      );
                    }}
                  >
                    <Icon />
                    <div>
                      <b>{v}</b>
                      <small>{n}</small>
                    </div>
                  </button>
                );
              })}
            </div>
            <Tape terms={r.terms} jump={jump} />
            <div className="caption">
              {demo ? (
                <>
                  <a
                    href="https://plus.nasa.gov/video/stemonstrations-surface-tension/"
                    target="_blank"
                    rel="noreferrer"
                  >
                    NASA Johnson · STEMonstrations ↗
                  </a>{" "}
                  &nbsp; Excerpt with simulated student replies.
                </>
              ) : (
                <>
                  <LockKeyhole />
                  Stored on this computer · Other voices can affect the results.
                </>
              )}
            </div>
            <a
              className="small paperLink"
              href="/research"
              target="_blank"
              rel="noreferrer"
            >
              Research & methods ↗
            </a>
          </div>
          <div className="right">
            <div className="tabs">
              {tabs.map((t) => (
                <button
                  key={t}
                  aria-pressed={t === tab}
                  onClick={() => switchTab(t)}
                >
                  {t === "Coach" ? (
                    <NotebookPen />
                  ) : t === "Signals" ? (
                    <AudioWaveform />
                  ) : t === "Transcript" ? (
                    <FileText />
                  ) : (
                    <MessagesSquare />
                  )}
                  {t}
                  {tab === t && (
                    <motion.span
                      layoutId="current"
                      transition={{
                        type: "spring",
                        stiffness: 380,
                        damping: 33,
                      }}
                    />
                  )}
                </button>
              ))}
            </div>
            <motion.section
              className={tab === "Transcript" ? "panel readingPanel" : "panel"}
              key={tab}
              initial={{ opacity: 0, y: 7 }}
              animate={{ opacity: 1, y: 0 }}
            >
              {tab === "Coach" ? (
                coaching()
              ) : tab === "Signals" ? (
                signals()
              ) : tab === "Transcript" ? (
                <Transcript
                  key={d.id}
                  lesson={d}
                  time={time}
                  jump={jump}
                  correct={
                    demo
                      ? undefined
                      : (items) =>
                          change("/transcript", "PATCH", { rev: d.rev, items })
                  }
                  settings={() => open("Class settings")}
                  pulse={() => {
                    switchTab("Class pulse");
                    preferReplies(true);
                  }}
                  exported={() => exported("notes")}
                />
              ) : (
                <SwarmPanel
                  key={d.id + String(openReplies)}
                  report={r}
                  title={p.title}
                  demo={demo}
                  initialReplies={openReplies}
                  replies={d.replies.length}
                  stamp={stamp}
                >
                  {pulse()}
                </SwarmPanel>
              )}
            </motion.section>
          </div>
        </div>
      </>
    );
  }
  function retry(id: string) {
    task(async () => {
      await api("lesson/" + id + "/retry", "POST");
      await list();
      route("Studio");
      wait(id);
    });
  }
  useEffect(() => {
    if (!session.name || page === "Studio") return;
    list().catch((e) => {
      if (!(e instanceof SessionEnded))
        error("Could not refresh the lesson list. Please try again.");
    });
  }, [page, session.name, room.active ? room.sent : -1]);
  useEffect(() => {
    if (!query || !more || page === "Studio") return;
    list(entries.length).catch((e) => {
      if (!(e instanceof SessionEnded))
        error("Could not load all lessons. Please try again.");
    });
  }, [query, more, entries.length]);
  function library() {
    const progress = page === "Progress";
    const rows = entries.filter(
      (x) =>
        (!progress || x.state === "ready") &&
        (x.profile.title + " " + x.profile.course + " " + x.profile.subject)
          .toLowerCase()
          .includes(query.toLowerCase()),
    );
    return (
      <>
        <div className="intro between">
          <div className="soundArt">
            <Suspense fallback={null}>
              <SignalWave />
            </Suspense>
            <Burst />
          </div>
          <div className="headingText">
            <div className="meta">{session.name} · This device</div>
            <PopTitle title={progress ? "Teaching progress" : "My lessons"} />
          </div>
          <label className="search">
            <Search />
            <input
              type="search"
              placeholder="Search class or title"
              aria-label="Find a lesson"
              value={query}
              onChange={(e) => search(e.target.value)}
            />
          </label>
        </div>
        {progress && (
          <p>
            Compare lessons on the same topic with similar questions. “Clear”
            means students chose 4 or 5 out of 5. “Correct” leaves out skipped
            questions.
          </p>
        )}
        <div className="box collection">
          {rows.map((x) => (
            <div className="lesson between" key={x.id}>
              <button
                className="name"
                onClick={() =>
                  x.state === "ready"
                    ? task(() => view(x.id))
                    : (route("Studio"), wait(x.id))
                }
              >
                <MonitorPlay />
                <span>
                  <b>{x.profile.title}</b>
                  <small>
                    {x.profile.course} · {x.profile.subject} ·{" "}
                    {new Date(x.created * 1000).toLocaleDateString()}
                  </small>
                </span>
              </button>
              {progress ? (
                <div className="wrap">
                  <Meter
                    label="Pace"
                    value={x.rate ? String(x.rate) : "unavailable"}
                    sub="Words per min"
                  />
                  <Meter
                    label="Hands"
                    value={x.visibility === null ? "—" : x.visibility + "%"}
                    sub="Visible"
                  />
                  <Meter
                    label="Clear"
                    value={pct(x.clear, x.replies)}
                    sub={x.clear + " / " + x.replies + " replies"}
                  />
                  <Meter
                    label="Correct"
                    value={pct(x.correct, x.attempts)}
                    sub={x.correct + " / " + x.attempts + " attempts"}
                  />
                </div>
              ) : (
                <div className="wrap">
                  {x.state === "failed" ? (
                    <>
                      <small>{x.stage}</small>
                      {x.retryable && (
                        <button onClick={() => retry(x.id)}>
                          <RotateCcw />
                          Retry
                        </button>
                      )}
                    </>
                  ) : (
                    <small>
                      {x.state === "ready"
                        ? fmt(x.duration) + " · " + x.replies + " replies"
                        : x.state === "planned"
                          ? x.stage + " · " + x.replies + " replies"
                          : x.stage + " · " + x.progress + "%"}
                    </small>
                  )}
                  <button
                    title="Remove lesson"
                    aria-label="Remove lesson"
                    onClick={() => {
                      select(x.id);
                      open("Remove lesson");
                    }}
                  >
                    <Trash2 />
                  </button>
                </div>
              )}
            </div>
          ))}
          {!rows.length && (
            <div className="empty">
              <h2>
                {query
                  ? more
                    ? "Searching your lessons…"
                    : "No matching lessons"
                  : "Your recordings will appear here"}
              </h2>
              <p>Analyze an English lesson to start comparing your teaching.</p>
              <button className="primary" onClick={() => open("New lesson")}>
                New lesson <ArrowRight />
              </button>
            </div>
          )}
          {more && (
            <button
              onClick={() =>
                task(async () => {
                  await list(entries.length);
                })
              }
            >
              More lessons
            </button>
          )}
        </div>
        <button className="text" onClick={() => task(() => view("example"))}>
          Open sample lesson <ArrowUpRight />
        </button>
      </>
    );
  }
  function popup(): ReactNode {
    switch (dialog) {
      case "Class check-in":
        return (
          <Live
            doc={pending && setup?.id === pending ? setup : d}
            room={room}
            setRoom={setRoom}
            lost={lost}
            add={() => needs("New lesson")}
            view={(uid) =>
              task(async () => {
                if (entries.find((x) => x.id === uid)?.state === "planned") {
                  route("Studio");
                  wait(uid);
                  open();
                  return;
                }
                await view(uid);
                setTab("Class pulse");
                preferReplies(true);
                window.setTimeout(
                  () =>
                    document
                      .querySelector(".right")
                      ?.scrollIntoView({ block: "nearest" }),
                  50,
                );
              })
            }
          />
        );
      case "Workspace":
        return <Login submit={login} recover={recover} />;
      case "Recovery code":
        return (
          <RecoveryCode
            name={session.name ?? ""}
            {...code}
            done={() =>
              task(async () => {
                showCode({ code: "", rotated: false });
                open();
                await arrive(await list());
              })
            }
          />
        );
      case "Account":
        return (
          <div className="stack">
            <h3 className="accountName">
              {session.name}
              <small>
                {session.role === "admin" ? "Workspace admin" : "Teacher"}
              </small>
            </h3>
            <p>
              We sign you out after 12 hours. Your recordings stay on this
              computer until you remove them in Lessons or they reach the
              workspace’s retention period. That won’t delete downloads or
              backups.
              {session.role === "teacher" &&
                " Your lessons are private to you: your workspace admin can’t open them."}
            </p>
            <button className="lineBtn" onClick={() => open("Change password")}>
              <KeyRound />
              Change password
            </button>
            {session.role === "admin" ? (
              <>
                <button className="lineBtn" onClick={() => open("Members")}>
                  <Users />
                  Members
                </button>
                <button
                  className="lineBtn"
                  onClick={() => open("Workspace settings")}
                >
                  <SlidersHorizontal />
                  Workspace settings
                </button>
                <button className="lineBtn" onClick={() => open("Activity")}>
                  <ScrollText />
                  Activity
                </button>
              </>
            ) : (
              <Retention run={task} />
            )}
            <button
              className="lineBtn"
              onClick={() =>
                task(async () => {
                  await api("session", "DELETE");
                  await signedOut();
                })
              }
            >
              <LogOut />
              Sign out
            </button>
            {session.role === "admin" ? (
              <button
                className="danger text"
                onClick={() => open("Delete workspace")}
              >
                <Trash2 />
                Delete the workspace and all its data
              </button>
            ) : (
              <button
                className="danger text"
                onClick={() => open("Delete account")}
              >
                <Trash2 />
                Delete my account and all my data
              </button>
            )}
          </div>
        );
      case "Delete account":
      case "Delete workspace":
        return (
          <DeleteForm
            workspace={dialog === "Delete workspace"}
            submit={(password) =>
              task(async () => {
                await api(
                  dialog === "Delete workspace" ? "workspace" : "account",
                  "DELETE",
                  { password },
                );
                await signedOut();
                notify("We’re deleting your data now.");
              })
            }
          />
        );
      case "Change password":
        return (
          <PasswordForm
            temporary={session.change}
            leave={() =>
              task(async () => {
                await api("session", "DELETE");
                await signedOut();
              })
            }
            submit={(current, password) =>
              task(async () => {
                const { recovery } = await api<{ recovery?: string }>(
                  "account/password",
                  "POST",
                  { current, password },
                );
                const first = session.change;
                account({ ...session, change: false });
                if (recovery) {
                  showCode({ code: recovery, rotated: false });
                  return open("Recovery code");
                }
                open();
                if (first) await arrive(await list());
                notify("Password changed. We signed you out everywhere else.");
              })
            }
          />
        );
      case "Members":
        return <Members me={session.name ?? ""} run={task} />;
      case "Activity":
        return <AuditLog run={task} />;
      case "Workspace settings":
        return (
          <WorkspaceSettings
            run={task}
            saved={(days) => {
              open();
              notify("Saved. We keep each lesson for " + days + " days.");
            }}
          />
        );
      case "New lesson":
      case "Add recording":
      case "Class settings":
        return (
          <LessonForm
            d={dialog === "Class settings" ? d : undefined}
            start={dialog === "Add recording" ? setup : undefined}
            entries={entries}
            session={session}
            submit={submit}
            plan={planCheckin}
          />
        );
      case "Add response":
        return (
          <FeedbackForm
            d={d}
            submit={(f) =>
              task(async () => {
                await change("/responses", "POST", {
                  rev: d.rev,
                  items: [
                    {
                      ...Object.fromEntries(f),
                      understood: f.getAll("understood"),
                      id: crypto.randomUUID(),
                      clarity: Number(f.get("clarity")),
                      answer: f.get("answer") ? Number(f.get("answer")) : null,
                    },
                  ],
                });
              })
            }
          />
        );
      case "Clear responses":
      case "Remove lesson":
        return (
          <div className="stack">
            <p>
              {dialog === "Clear responses"
                ? "Permanently remove all responses from this lesson?"
                : "Remove the video, analysis, feedback and saved preferences? This will also cancel a running analysis."}
            </p>
            <button
              className="danger lineBtn"
              onClick={() =>
                task(async () => {
                  if (dialog === "Clear responses")
                    return change("/responses", "DELETE");
                  await api("lesson/" + target, "DELETE");
                  open();
                  if (target === d?.id)
                    setDoc(await api<Lesson>("lesson/example"));
                  await list();
                })
              }
            >
              Confirm removal
            </button>
          </div>
        );
      case "Rehearsal script":
        return (
          <form
            onSubmit={(e) => {
              e.preventDefault();
              save(
                "Cadence rehearsal.txt",
                String(new FormData(e.currentTarget).get("draft")),
              );
              exported("script");
              open();
            }}
          >
            <p>
              This script adds up to five places to pause and explain a word.
              Check the examples and definitions. Your edits appear only in the
              downloaded script.
            </p>
            <textarea
              aria-label="Rehearsal draft"
              name="draft"
              rows={15}
              defaultValue={rehearsal(d)}
              required
            />
            <button className="primary">
              <Download />
              Download script
            </button>
          </form>
        );
      case "Export lesson":
        return (
          <div className="stack">
            <p>
              Reports include the transcript and student wording. Keep these
              files private.
            </p>
            <button
              className="lineBtn"
              onClick={() => {
                save("Cadence review.txt", summary(d));
                exported("report");
              }}
            >
              <Download />
              Teaching report
            </button>
            <button
              className="lineBtn"
              onClick={() => open("Rehearsal script")}
            >
              <FilePenLine />
              Editable rehearsal script
            </button>
            <button
              className="lineBtn"
              onClick={() => {
                exported("captions");
                save(
                  "Cadence captions.vtt",
                  "WEBVTT\n\n" +
                    r.segments
                      .map(
                        (s) =>
                          [s.t, s.end]
                            .map((t) =>
                              new Date(t * 1000).toISOString().slice(11, 23),
                            )
                            .join(" --> ") +
                          "\n" +
                          s.text.replaceAll("<", "&lt;").replaceAll("-->", "→"),
                      )
                      .join("\n\n"),
                  "text/vtt",
                );
              }}
            >
              <CaptionsIcon />
              Caption file
            </button>
          </div>
        );
      case "Import responses":
        return (
          <form
            onSubmit={(e) => {
              e.preventDefault();
              const files = new FormData(e.currentTarget).getAll(
                "files",
              ) as File[];
              task(async () => {
                if (files.length > 250) throw Error("Select up to 250 files.");
                const items: Reply[] = [];
                for (const f of files) {
                  if (f.size > 16000)
                    throw Error(
                      "This file is too large for a reply. Choose the file the student saved from the check-in form.",
                    );
                  let a;
                  let version;
                  try {
                    a = JSON.parse(await f.text());
                    version = decodeURIComponent(a.version);
                    if (!a.reply) throw Error();
                  } catch {
                    throw Error(
                      "We couldn’t read this reply. Choose the .json file the student saved from the check-in form.",
                    );
                  }
                  if (version !== revision(d))
                    throw Error(
                      "This reply belongs to a different lesson or question.",
                    );
                  items.push(a.reply);
                }
                await change("/responses", "POST", { rev: d.rev, items });
              });
            }}
          >
            <p>
              Choose the reply files students sent back for this lesson. Their
              names end in .json. We skip copies of the same reply.
            </p>
            <input required type="file" multiple accept=".json" name="files" />
            <button className="primary">Import replies</button>
          </form>
        );
    }
  }
  return (
    <MotionConfig
      reducedMotion={quiet ? "always" : "user"}
      transition={quiet ? { duration: 0 } : undefined}
    >
      <header
        ref={headerRef}
        onKeyDown={(e) => {
          if (e.key === "Escape") toggle(false);
        }}
      >
        <div className="top between">
          <button className="brand" onClick={() => route("Studio")}>
            <span className="brandFace">
              <Eyes />
            </span>
            Cadence
          </button>
          <nav className={menu ? "show" : ""}>
            {(
              [
                ["Studio", PanelsTopLeft],
                ["Lessons", Library],
                ["Progress", ChartSpline],
              ] as const
            ).map(([n, I]) => (
              <button
                key={n}
                title={n}
                aria-current={page === n ? "page" : undefined}
                onClick={() => (n === "Studio" ? route(n) : needs(n))}
              >
                <I />
                {n}
              </button>
            ))}
          </nav>
          <div className="wrap">
            <a
              className="research"
              title="Research"
              href="/research"
              target="_blank"
              rel="noreferrer"
            >
              Research <ArrowUpRight />
            </a>
            <button
              className="primary"
              title="New lesson"
              onClick={() => needs("New lesson")}
            >
              <Plus />
              New lesson
            </button>
            <button
              className="avatar"
              title={session.name ? "Account" : "Sign in"}
              aria-label={session.name ? "Account, " + session.name : "Sign in"}
              onClick={() => {
                want(undefined);
                open(session.name ? "Account" : "Workspace");
              }}
            >
              {session.name ? (
                <span>{session.name[0].toUpperCase()}</span>
              ) : (
                <LogIn />
              )}
              <b>{session.name || "Sign in"}</b>
            </button>
            <MotionSwitch changed={reduce} />
            <button
              aria-expanded={menu}
              className="mobile"
              title="Menu"
              aria-label="Menu"
              onClick={() => toggle(!menu)}
            >
              {menu ? <X /> : <Menu />}
            </button>
          </div>
        </div>
      </header>
      <main
        key={page}
        className={page === "Studio" ? "studioPage" : "libraryPage"}
      >
        <span ref={edgeRef} className="pageEdge" aria-hidden="true" />
        {room.active && (page !== "Studio" || pending) && (
          <div className="liveBar">{shareButton()}</div>
        )}
        {err && !dialog && (
          <p className="warning" role="alert">
            {err}
          </p>
        )}
        {page === "Studio" ? studio() : library()}
      </main>
      <Footer />
      {!dialog && toast && (
        <div className="notice" role="status">
          {toast}
        </div>
      )}
      {dialog && (
        <Modal
          key={dialog}
          busy={busy}
          locked={
            dialog === "Recovery code" ||
            (dialog === "Change password" && !!session.change)
          }
          title={dialog}
          close={() => open()}
          cancel={
            sent === null
              ? undefined
              : () => {
                  sending.current?.abort();
                  open();
                }
          }
        >
          <fieldset disabled={busy}>{popup()}</fieldset>
          {busy && (
            <Pending percent={sent} cancel={() => sending.current?.abort()} />
          )}
          {err && (
            <p className="warning" role="alert">
              {err}
            </p>
          )}
        </Modal>
      )}
    </MotionConfig>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
