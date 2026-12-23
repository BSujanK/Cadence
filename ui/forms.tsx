import { useEffect, useRef, useState, type ReactNode } from "react";
import {
  CloudUpload,
  X,
  FileVideo,
  ChevronDown,
  LockKeyhole,
  LoaderCircle,
} from "lucide-react";
import {
  type Profile,
  type Session,
  type Entry,
  type Lesson,
  feelings,
  blank,
} from "./api";
export function Modal({
  title,
  children,
  close,
  busy,
  cancel,
  locked,
}: {
  title: string;
  children: ReactNode;
  close: () => void;
  busy: boolean;
  cancel?: () => void;
  locked?: boolean;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  const leave = locked ? undefined : busy ? cancel : close;
  useEffect(() => {
    const d = ref.current!;
    d.showModal();
    return () => d.close();
  }, []);
  return (
    <dialog
      aria-label={title}
      ref={ref}
      onCancel={(e) => {
        e.preventDefault();
        leave?.();
      }}
    >
      <div className="between dialogTitle">
        <h2>{title}</h2>
        <button
          type="button"
          title="Close"
          aria-label="Close"
          disabled={!leave}
          onClick={leave}
        >
          <X />
        </button>
      </div>
      {children}
    </dialog>
  );
}
export function Login({
  submit,
  recover,
}: {
  submit: (name: string, password: string, create: boolean) => void;
  recover: (name: string, code: string, password: string) => void;
}) {
  const [mode, set] = useState<"create" | "sign in" | "reset">("create");
  const create = mode === "create";
  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        const f = new FormData(e.currentTarget);
        const name = String(f.get("name")),
          password = String(f.get("pass"));
        if (mode === "reset") recover(name, String(f.get("code")), password);
        else submit(name, password, create);
      }}
    >
      <div className="strip">
        <button
          type="button"
          className={create ? "on" : ""}
          onClick={() => set("create")}
        >
          Create workspace
        </button>
        <button
          type="button"
          className={!create ? "on" : ""}
          onClick={() => set("sign in")}
        >
          Sign in
        </button>
      </div>
      <p>
        {mode === "create"
          ? "Your lessons stay on this computer. When you create the workspace we give you a recovery code. Keep it safe: it’s how you reset a forgotten password."
          : mode === "reset"
            ? "Enter the recovery code we gave you and choose a new password. Without the code we can’t reset it, but a teacher can ask their workspace admin for a new account."
            : "Your lessons stay on this computer."}
      </p>
      <label>
        Username
        <input
          autoComplete="username"
          placeholder="e.g. morgan"
          name="name"
          pattern="[a-zA-Z0-9_.\-]{2,40}"
          minLength={2}
          maxLength={40}
          required
        />
      </label>
      {mode === "reset" && (
        <label>
          Recovery code
          <input
            name="code"
            autoComplete="off"
            spellCheck={false}
            placeholder="XXXX-XXXX-XXXX-XXXX-XXXX"
            maxLength={64}
            required
          />
        </label>
      )}
      <label>
        {mode === "reset" ? "New password" : "Password"}
        <input
          type="password"
          name="pass"
          minLength={12}
          maxLength={128}
          placeholder="12 characters or more"
          autoComplete={
            mode === "sign in" ? "current-password" : "new-password"
          }
          required
        />
      </label>
      <button className="primary">
        <LockKeyhole />
        {create
          ? "Create workspace"
          : mode === "reset"
            ? "Reset password"
            : "Sign in"}
      </button>
      {!create && (
        <button
          type="button"
          className="text"
          onClick={() => set(mode === "reset" ? "sign in" : "reset")}
        >
          {mode === "reset" ? "Back to sign in" : "Forgot your password?"}
        </button>
      )}
    </form>
  );
}
export function LessonForm({
  d,
  session,
  entries,
  submit,
}: {
  d?: Lesson;
  session: Session;
  entries: Entry[];
  submit: (p: Profile, file?: File) => void;
}) {
  const [p, set] = useState<Profile>(d?.profile || blank),
    [file, select] = useState<File>(),
    [drag, over] = useState(false),
    [error, show] = useState("");
  const change = (k: keyof Profile, v: string | number | string[]) =>
    set((old) => ({ ...old, [k]: v }));
  function pick(f?: File) {
    if (!f) return;
    select(f);
    show("");
    if (!p.title) change("title", f.name.replace(/\.[^.]+$/, "").slice(0, 120));
  }
  const field = (
    k:
      | "title"
      | "course"
      | "glossary"
      | "familiar"
      | "notes"
      | "samples"
      | "checkTerm"
      | "question",
    label: string,
    hint: string,
    max: number,
    long = false,
  ) => (
    <label>
      {label}
      {long ? (
        <textarea
          value={p[k] ?? ""}
          onChange={(e) => change(k, e.target.value)}
          maxLength={max}
          placeholder={hint}
        />
      ) : (
        <input
          required={["course", "title"].includes(k)}
          maxLength={max}
          value={p[k] ?? ""}
          onChange={(e) => change(k, e.target.value)}
          placeholder={hint}
        />
      )}
    </label>
  );
  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        if (!d && !file) return show("Choose a recording first.");
        if (file && file.size > 2147483648)
          return show("Choose a video below 2 GB.");
        if (
          p.question &&
          new Set(p.choices.map((c) => c.trim().toLowerCase()).filter(Boolean))
            .size !== 3
        )
          return show("Enter three different answers.");
        submit(
          {
            ...p,
            checkTerm: p.question ? (p.checkTerm || "").trim() : "",
            choices: p.question ? p.choices : [],
            correct: p.question ? p.correct : 0,
          },
          file,
        );
      }}
    >
      {!d && (
        <>
          <label
            className={"drop " + (drag ? "drag" : "")}
            onDragOver={(e) => {
              e.preventDefault();
              over(true);
            }}
            onDragLeave={() => over(false)}
            onDrop={(e) => {
              e.preventDefault();
              over(false);
              pick(e.dataTransfer.files[0]);
            }}
          >
            {file ? <FileVideo /> : <CloudUpload />}
            <b>{file?.name || "Drop a lesson here or browse"}</b>
            <small>
              {file
                ? (file.size < 1048576
                    ? Math.round(file.size / 1024) + " KB"
                    : (file.size / 1048576).toFixed(1) + " MB") +
                  " · Change recording"
                : "MP4, WebM or MOV · 90 min · 2 GB · English"}
            </small>
            <input
              aria-label="Select recording"
              type="file"
              accept=".mp4,.mov,.webm"
              onChange={(e) => pick(e.target.files?.[0])}
            />
          </label>
          {entries.length > 0 && (
            <label>
              Reuse a class profile
              <select
                defaultValue=""
                onChange={(e) => {
                  const entry = entries.find((x) => x.id === e.target.value);
                  if (entry)
                    set({
                      ...entry.profile,
                      title: p.title,
                      question: "",
                      checkTerm: "",
                      choices: [],
                      correct: 0,
                    });
                }}
              >
                <option value="">Start fresh</option>
                {entries.map((x) => (
                  <option key={x.id} value={x.id}>
                    {x.profile.course} · {x.profile.title}
                  </option>
                ))}
              </select>
            </label>
          )}
        </>
      )}
      {field("title", "Lesson title", "What did you teach?", 120)}
      <div className="cols">
        <label>
          Subject
          <select
            value={p.subject}
            onChange={(e) => change("subject", e.target.value)}
          >
            {session.subjects.map((s) => (
              <option key={s}>{s}</option>
            ))}
          </select>
        </label>
        {field("course", "Class or course", "Grade 9 · Section A", 80)}
      </div>
      {!d && (
        <label>
          Where are you in the video?
          <select
            value={p.region}
            onChange={(e) => change("region", e.target.value)}
          >
            <option value="full">Entire frame</option>
            <option value="left">Left 60%</option>
            <option value="center">Center 60%</option>
            <option value="right">Right 60%</option>
            <option value="off">Slides only · skip gestures</option>
          </select>
          <small>
            We’ll look for hands in this area only. We hear everyone in the
            recording.
          </small>
        </label>
      )}
      <details open={!!d}>
        <summary>
          Class vocabulary & materials <ChevronDown />
        </summary>
        <div className="stack">
          {field(
            "glossary",
            "Words and meanings · one per line",
            "velocity = speed in a particular direction",
            8000,
            true,
          )}
          {field(
            "familiar",
            "Words your class already knows",
            "speed, time, distance",
            3000,
          )}
          {field(
            "samples",
            "Examples of how students say it",
            "Paste student questions or phrases. Leave out names.",
            12000,
            true,
          )}
          {field(
            "notes",
            "Your teaching notes",
            "Add one example or explanation per line. We’ll look through the first 64 for ideas that match your lesson.",
            16000,
            true,
          )}
        </div>
      </details>
      <details open={!!p.question}>
        <summary>
          Learning check <ChevronDown />
        </summary>
        {d?.replies.length ? (
          <p>Clear the replies before changing your question.</p>
        ) : (
          <div className="stack">
            {field(
              "question",
              "A question to check understanding",
              "Can students use the idea in a new situation?",
              400,
            )}
            {p.question && (
              <>
                {field(
                  "checkTerm",
                  "Which term does this question test? (Optional)",
                  "e.g. surface tension",
                  90,
                )}
                {[0, 1, 2].map((i) => (
                  <label key={i}>
                    Answer {"ABC"[i]}
                    <input
                      required
                      value={p.choices[i] || ""}
                      maxLength={180}
                      onChange={(e) =>
                        change(
                          "choices",
                          [0, 1, 2].map((j) =>
                            j === i ? e.target.value : p.choices[j] || "",
                          ),
                        )
                      }
                    />
                  </label>
                ))}
                <label>
                  Correct answer
                  <select
                    value={p.correct}
                    onChange={(e) => change("correct", +e.target.value)}
                  >
                    {[0, 1, 2].map((i) => (
                      <option key={i} value={i}>
                        {"ABC"[i]}
                      </option>
                    ))}
                  </select>
                </label>
              </>
            )}
          </div>
        )}
      </details>
      {!d && (
        <label className="check">
          <input type="checkbox" required />I have permission to process this
          recording and class data on this computer.
        </label>
      )}
      {error && <p role="alert">{error}</p>}
      <button className="primary">
        {d ? "Save and refresh coaching" : "Analyze lesson"}
      </button>
    </form>
  );
}
export function FeedbackForm({
  d,
  submit,
}: {
  d: Lesson;
  submit: (f: FormData) => void;
}) {
  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        submit(new FormData(e.currentTarget));
      }}
    >
      <p>
        Enter a reply a student chose to share. Leave out names and other
        details that could identify them.
      </p>
      <label>
        Clarity rating
        <select name="clarity" required defaultValue="">
          <option value="">Choose one</option>
          {["Lost", "Difficult", "Partly clear", "Clear", "Very clear"].map(
            (x, i) => (
              <option key={x} value={i + 1}>
                {i + 1} · {x}
              </option>
            ),
          )}
        </select>
      </label>
      <label>
        Feeling
        <select name="feeling" required defaultValue="">
          <option value="">Choose one</option>
          {feelings.map((x) => (
            <option key={x}>{x}</option>
          ))}
        </select>
      </label>
      {d.report.terms.length > 0 && (
        <details>
          <summary>Words the student said they could explain</summary>
          {d.report.terms.map((t) => (
            <label className="check" key={t.term}>
              <input type="checkbox" name="understood" value={t.term} />
              {t.term}
            </label>
          ))}
        </details>
      )}
      <label>
        Which word needs another explanation?
        <select name="term">
          <option value="">None</option>
          {d.report.terms.map((t) => (
            <option key={t.term}>{t.term}</option>
          ))}
        </select>
      </label>
      <label>
        How did the student say it?
        <input name="phrase" maxLength={180} />
      </label>
      <label>
        Feedback
        <textarea name="text" maxLength={500} />
      </label>
      {d.profile.question && (
        <label>
          {d.profile.question}
          <select name="answer">
            <option value="">Skipped</option>
            {d.profile.choices.map((a, i) => (
              <option key={i} value={i}>
                {a}
              </option>
            ))}
          </select>
        </label>
      )}
      <button className="primary">Add response</button>
    </form>
  );
}
export function Pending({
  percent,
  cancel,
}: {
  percent?: number | null;
  cancel?: () => void;
}) {
  const sending = percent != null && percent < 100;
  return (
    <div className="busy" role="status">
      <LoaderCircle className="spin" />{" "}
      {sending ? "Uploading " + percent + "%" : "Saving on this device…"}
      {percent != null && (
        <button type="button" className="lineBtn" onClick={cancel}>
          Cancel upload
        </button>
      )}
    </div>
  );
}
