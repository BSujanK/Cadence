import { useEffect, useRef, useState } from "react";
import {
  ArrowLeft,
  Download,
  Play,
  Sparkles,
  ArrowRight,
  BookOpen,
  MessagesSquare,
  Info,
} from "lucide-react";
import { api, fmt, save, type Lesson } from "./api";
import "./simplify.css";

const categories = [
  "All",
  "Words",
  "Clarity",
  "Grammar",
  "Accuracy",
  "Understanding",
] as const;
type Category = (typeof categories)[number];
type Suggestion = {
  index: number;
  t: number;
  text: string;
  draft: string;
  source: string | null;
  reference: string | null;
  corrected: string | null;
  conflict?: number | null;
  flag?: string;
  dismissed?: boolean;
  reasons: Partial<Record<Category, string>>;
};
type Evidence = {
  term: string;
  requests: number;
  confident: number;
  answered: number;
  correct: number;
  linked: boolean;
};
type Results = {
  next: number;
  total: number;
  uncertain: number;
  items: Suggestion[];
  evidence: Evidence[];
};
const empty: Results = {
  next: 0,
  total: 0,
  uncertain: 0,
  items: [],
  evidence: [],
};
function finding(e: Evidence) {
  if (e.answered === 1)
    return e.correct
      ? "The one answer was correct."
      : "The one answer was incorrect.";
  return e.answered
    ? e.correct + " of " + e.answered + " answers were correct."
    : e.linked
      ? "No one has answered the question yet."
      : "No question tested this word.";
}
function detail(e: Evidence) {
  return [
    e.confident ? e.confident + " said they could explain it." : "",
    e.requests ? e.requests + " asked for another explanation." : "",
  ]
    .filter(Boolean)
    .join(" ");
}
// What is left of a suggestion once the teacher has ruled out its conflict.
function settled(x: Suggestion): Suggestion {
  if (!x.dismissed) return x;
  const { Accuracy, ...reasons } = x.reasons;
  return { ...x, reasons, conflict: null, reference: null };
}
function reference(x: Suggestion) {
  if (!x.reasons.Accuracy) return x.source ?? "";
  const source = (x.source ?? "the reference")
    .replace(/^Your/, "your")
    .replace(/^Subject/, "the subject");
  return "Compare with " + source;
}
const tips: Record<Category, string> = {
  All: "Choose a time to hear the original. Try saying the new version aloud.",
  Words:
    "Keep the subject terms. Explain new words and replace formal phrases with everyday language.",
  Clarity: "These sentences may be hard to follow. Try one idea at a time.",
  Grammar:
    "These are possible slips in spoken English. The transcript can also mishear words.",
  Accuracy:
    "We compare what you said with your course notes and glossary definitions. We can miss mistakes or misunderstand the context.",
  Understanding:
    "A right answer is one clue. Ask students to use the word in a different example before moving on.",
};
export function Simplify({
  lesson,
  jump,
  back,
  settings,
  pulse,
  exported,
}: {
  lesson: Lesson;
  jump: (time: number) => void;
  back: () => void;
  settings: () => void;
  pulse: () => void;
  exported: () => void;
}) {
  const [tab, pick] = useState<Category>("All");
  const [data, set] = useState<Results>(empty);
  const [error, fail] = useState(false);
  const [tryAgain, retry] = useState(0);
  const demo = lesson.id === "example";
  const [loading, wait] = useState(true);
  const loaded = useRef("");
  useEffect(() => {
    let stop = false;
    const key = lesson.id + ":" + tryAgain;
    const reset = loaded.current !== key;
    async function read() {
      fail(false);
      if (reset) {
        wait(true);
        set(empty);
      }
      const items: Suggestion[] = [];
      let cursor = 0;
      try {
        do {
          const batch = await api<Results>(
            "lesson/" +
              lesson.id +
              "/simplify?rev=" +
              lesson.rev +
              "&start=" +
              cursor,
          );
          if (stop) return;
          items.push(...batch.items);
          set((prev) => ({
            ...batch,
            items: reset ? prev.items.concat(batch.items) : prev.items,
          }));
          if (batch.next >= batch.total) break;
          if (batch.next <= cursor) throw Error();
          cursor = batch.next;
        } while (!stop);
        if (!stop) {
          set((prev) => ({ ...prev, items }));
          loaded.current = key;
        }
      } catch {
        if (!stop) fail(true);
      } finally {
        if (!stop) wait(false);
      }
    }
    void read();
    return () => {
      stop = true;
    };
  }, [lesson.id, lesson.rev, tryAgain]);
  const [refused, refuse] = useState(false);
  async function mark(flag: string, dismissed: boolean) {
    refuse(false);
    try {
      await api(
        "lesson/" + lesson.id + "/dismissed/" + flag,
        dismissed ? "PUT" : "DELETE",
      );
      set((prev) => ({
        ...prev,
        items: prev.items.map((x) =>
          x.flag === flag ? { ...x, dismissed } : x,
        ),
      }));
    } catch {
      refuse(true);
    }
  }
  const shown = data.items.filter((x) => tab === "All" || x.reasons[tab]);
  const sorted = [...data.evidence].sort(
    (a, b) => Number(b.linked) - Number(a.linked) || b.requests - a.requests,
  );
  const exportText = () => {
    exported();
    save(
      "Cadence - simpler explanations.txt",
      [
        lesson.profile.title,
        "Ideas for your next lesson · Suggestions can contain mistakes.",
        ...data.items
          .map(settled)
          .filter((x) => Object.keys(x.reasons).length)
          .map((x) =>
            [
              fmt(x.t) + " · From the transcript",
              x.text,
              ...Object.values(x.reasons),
              x.corrected ? "Possible grammar correction · " + x.corrected : "",
              x.reference ? reference(x) + ": " + x.reference : "",
              ...(x.draft === x.text ? [] : ["Try saying", x.draft]),
            ]
              .filter(Boolean)
              .join("\n"),
          ),
        demo
          ? "Practice replies only · No students took part"
          : "Student replies",
        ...sorted.map((e) => [e.term, finding(e), detail(e)].join(" ")),
        "One answer cannot show that a student has mastered a term.",
      ].join("\n\n"),
    );
  };
  return (
    <div className="easier">
      <div className="easeHead">
        <div className="between">
          <button className="text" onClick={back}>
            <ArrowLeft />
            Transcript
          </button>
          <button
            className="text"
            disabled={loading || error}
            onClick={exportText}
          >
            <Download />
            Save notes
          </button>
        </div>
        <h2>
          <Sparkles />
          Simplify my explanation
        </h2>
        <div
          role="group"
          aria-label="Teaching suggestions"
          className="easeTabs"
        >
          {categories.map((key) => (
            <button
              key={key}
              aria-pressed={tab === key}
              onClick={() => pick(key)}
            >
              {key}
            </button>
          ))}
        </div>
      </div>
      <div key={tab} className="easeBody">
        <p className="easeHint">{tips[tab]}</p>
        {loading && (
          <div className="easeProgress" role="status">
            {data.total
              ? "Read " + data.next + " of " + data.total + " passages"
              : "Looking for simpler ways to explain this lesson…"}
            <progress
              value={data.total ? data.next : undefined}
              max={data.total || 1}
            />
          </div>
        )}
        {error && (
          <p role="alert">
            We couldn’t finish the analysis. Reopen the lesson if it changed.{" "}
            <button className="lineBtn" onClick={() => retry((n) => n + 1)}>
              Try again
            </button>
          </p>
        )}
        {tab === "Understanding" ? (
          <>
            <div className="learnBanner">
              <MessagesSquare />
              {demo
                ? "Sample replies only. No students took part."
                : lesson.replies.length
                  ? lesson.replies.length +
                    (lesson.replies.length === 1
                      ? " class reply. "
                      : " class replies. ") +
                    "Practice ratings are excluded."
                  : "No replies yet. Share the check-in form in Class pulse to hear from students."}
            </div>
            {sorted.some((t) => t.linked) && lesson.profile.question && (
              <p className="testPrompt">
                <b>Class question</b>
                <br />
                {lesson.profile.question}
              </p>
            )}
            {sorted.map((e) => (
              <div className="termReply" key={e.term}>
                <b>{e.term}</b>
                <p>{finding(e)}</p>
                {detail(e) && <small>{detail(e)}</small>}
              </div>
            ))}
            {!loading && !sorted.length && (
              <p>Add the words you teach in Class settings.</p>
            )}
            {!demo && (
              <>
                <p className="easeHint">
                  In Class settings, tell us which term the question tests.
                  Students can also say which words they feel ready to explain.
                </p>
                <div className="wrap">
                  <button className="lineBtn" onClick={settings}>
                    Class settings
                  </button>
                  <button className="lineBtn" onClick={pulse}>
                    Class replies <ArrowRight />
                  </button>
                </div>
              </>
            )}
          </>
        ) : (
          <>
            {refused && (
              <p role="alert">We couldn’t save that. Please try again.</p>
            )}
            {shown.map((found) => {
              const x = settled(found);
              const undo = found.dismissed && (
                <p className="ruledOut" role="status">
                  Marked as not a conflict.{" "}
                  <button
                    type="button"
                    className="text"
                    onClick={() => mark(found.flag!, false)}
                  >
                    Undo
                  </button>
                </p>
              );
              if (!Object.keys(x.reasons).length)
                return (
                  <article className="rewrite" key={x.index}>
                    <p className="was">{x.text}</p>
                    {undo}
                  </article>
                );
              return (
                <article className="rewrite" key={x.index}>
                  <div className="between">
                    <div className="rewriteTags">
                      {Object.keys(x.reasons).map((k) => (
                        <b key={k}>{k}</b>
                      ))}
                    </div>
                    <button className="time" onClick={() => jump(x.t)}>
                      <Play fill="currentColor" />
                      {fmt(x.t)}
                    </button>
                  </div>
                  <small>From the transcript</small>
                  <p className="was">{x.text}</p>
                  {Object.entries(x.reasons).map(([k, why]) => (
                    <p className="rationale" key={k}>
                      {why}
                    </p>
                  ))}
                  {!!x.conflict && (
                    <>
                      <button
                        type="button"
                        className="strength"
                        popoverTarget={"conflict-" + x.index}
                      >
                        {x.conflict >= 0.96 ? "Strong" : "Possible"} conflict
                        <Info />
                      </button>
                      <div
                        id={"conflict-" + x.index}
                        className="strengthTip"
                        popover="auto"
                      >
                        We flag a statement only when our model scores the
                        conflict at 92 out of 100 or higher. 96 or higher shows
                        as strong, and 92 to 95 as possible. The score can be
                        wrong, so compare both statements yourself.
                      </div>
                      {x.flag && (
                        <button
                          type="button"
                          className="notConflict"
                          onClick={() => mark(x.flag!, true)}
                        >
                          Not a conflict
                        </button>
                      )}
                    </>
                  )}
                  {undo}
                  {x.corrected && x.draft !== x.corrected && (
                    <p>
                      <b>Possible correction</b>
                      <br />
                      {x.corrected}
                    </p>
                  )}
                  {x.reference && x.reference !== x.draft && (
                    <div className="sourceNote">
                      <b>
                        <BookOpen />
                        {reference(x)}
                      </b>
                      {x.reference}
                    </div>
                  )}
                  {!(
                    x.draft === x.text &&
                    Object.keys(x.reasons).join() === "Accuracy"
                  ) && (
                    <div className="draft">
                      <b>Try saying</b>
                      <p>{x.draft}</p>
                    </div>
                  )}
                </article>
              );
            })}
            {!loading && !error && !shown.length && (
              <p className="emptyTips">
                {tab === "Accuracy"
                  ? "No clear conflict found. Statements without a matching reference may still be wrong."
                  : tab === "Grammar"
                    ? "No clear grammar changes to suggest. Some spoken sentences may be incomplete."
                    : "No suggestions in this view."}
              </p>
            )}
            {!demo && tab === "Accuracy" && (
              <button className="lineBtn" onClick={settings}>
                Add course notes
              </button>
            )}
            {tab === "All" && (
              <button
                className="classLink"
                onClick={() => pick("Understanding")}
              >
                Did the class understand the words? <ArrowRight />
              </button>
            )}
            {data.uncertain > 0 && (
              <p className="easeHint">
                We skipped accuracy checks for {data.uncertain}{" "}
                {data.uncertain === 1 ? "passage" : "passages"} where the audio
                was uncertain, and grammar checks for the unclear parts.
              </p>
            )}
            <p className="easeHint">
              These are practice ideas. Your transcript and captions stay
              unchanged.
            </p>
          </>
        )}
      </div>
    </div>
  );
}
