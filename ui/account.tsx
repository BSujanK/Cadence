import { useEffect, useState } from "react";
import {
  KeyRound,
  Copy,
  Download,
  UserPlus,
  UserMinus,
  Trash2,
  CalendarClock,
} from "lucide-react";
import { api, save } from "./api";
import "./account.css";

type Run = (fn: () => Promise<void>) => void;
export function PasswordForm({
  submit,
  temporary,
  leave,
}: {
  submit: (current: string, password: string) => void;
  temporary?: boolean;
  leave: () => void;
}) {
  const [error, show] = useState("");
  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        const f = new FormData(e.currentTarget);
        const next = String(f.get("next"));
        if (next !== String(f.get("again")))
          return show("The new passwords don’t match.");
        show("");
        submit(String(f.get("current")), next);
      }}
    >
      <p>
        {temporary
          ? "Your workspace admin gave you a temporary password. Choose your own to continue."
          : "When you change it, we sign you out on every other browser."}
      </p>
      <label>
        {temporary ? "Temporary password" : "Current password"}
        <input
          type="password"
          name="current"
          autoComplete="current-password"
          maxLength={128}
          required
        />
      </label>
      <label>
        New password
        <input
          type="password"
          name="next"
          autoComplete="new-password"
          placeholder="12 characters or more"
          minLength={12}
          maxLength={128}
          required
        />
      </label>
      <label>
        New password again
        <input
          type="password"
          name="again"
          autoComplete="new-password"
          minLength={12}
          maxLength={128}
          required
        />
      </label>
      {error && <p role="alert">{error}</p>}
      <button className="primary">
        <KeyRound />
        Change password
      </button>
      {temporary && (
        <button type="button" className="text" onClick={leave}>
          Sign out instead
        </button>
      )}
    </form>
  );
}
export function RecoveryCode({
  name,
  code,
  rotated,
  done,
}: {
  name: string;
  code: string;
  rotated: boolean;
  done: () => void;
}) {
  const [saved, keep] = useState(false),
    [copied, mark] = useState("");
  return (
    <div className="stack">
      <p>
        {rotated
          ? "We reset your password. Your old recovery code no longer works, so here’s a new one. "
          : "If you forget your password, this code lets you choose a new one. "}
        We show it only now and can’t look it up later.
      </p>
      <output className="recoveryCode" aria-label="Recovery code">
        {code}
      </output>
      <div className="wrap codeTools">
        <button
          type="button"
          className="lineBtn"
          onClick={() =>
            navigator.clipboard
              .writeText(code)
              .then(() => mark("Copied"))
              .catch(() => mark("Select the code and copy it"))
          }
        >
          <Copy />
          {copied || "Copy"}
        </button>
        <button
          type="button"
          className="lineBtn"
          onClick={() =>
            save(
              "Cadence recovery code.txt",
              `Cadence recovery code for ${name}\n\n${code}\n\nOn the sign-in screen, choose “Forgot your password?” and enter this code. It works once. We give you a new one when you use it.\n`,
            )
          }
        >
          <Download />
          Download
        </button>
      </div>
      <label className="check">
        <input
          type="checkbox"
          checked={saved}
          onChange={(e) => keep(e.target.checked)}
        />
        I’ve saved this code somewhere safe.
      </label>
      <button
        type="button"
        className="primary saveCode"
        disabled={!saved}
        onClick={done}
      >
        Continue
      </button>
    </div>
  );
}
type Member = {
  id: string;
  name: string;
  role: "admin" | "teacher";
  pending: boolean;
};
export function Members({ me, run }: { me: string; run: Run }) {
  const [items, setItems] = useState<Member[]>([]),
    [more, setMore] = useState(false),
    [pick, choose] = useState<{ id: string; kind: "remove" | "reset" }>();
  async function load(offset = 0) {
    const batch = await api<{ items: Member[]; more: boolean }>(
      "members?offset=" + offset,
    );
    setItems((old) => (offset ? [...old, ...batch.items] : batch.items));
    setMore(batch.more);
  }
  useEffect(() => {
    run(() => load());
  }, []);
  return (
    <div className="stack">
      <p>
        Each teacher signs in with their own username and sees only their own
        lessons. As admin you can’t open their lessons, recordings or reports,
        and they can’t open yours.
      </p>
      <ul className="members">
        {items.map((m) => (
          <li key={m.id}>
            <span>
              <b>{m.name}</b>
              <small>
                {m.role === "admin"
                  ? "Admin" + (m.name === me ? " · you" : "")
                  : m.pending
                    ? "Teacher · hasn’t chosen a password yet"
                    : "Teacher"}
              </small>
            </span>
            {m.name !== me && pick?.id !== m.id && (
              <div className="wrap">
                {m.role === "teacher" && (
                  <button
                    className="lineBtn"
                    onClick={() => choose({ id: m.id, kind: "reset" })}
                  >
                    <KeyRound />
                    Reset password
                  </button>
                )}
                <button
                  className="lineBtn"
                  onClick={() => choose({ id: m.id, kind: "remove" })}
                >
                  <UserMinus />
                  Remove
                </button>
              </div>
            )}
            {pick?.id === m.id && (
              <form
                className="memberAction"
                onSubmit={(e) => {
                  e.preventDefault();
                  const f = new FormData(e.currentTarget);
                  const password = String(f.get("password"));
                  run(async () => {
                    if (pick.kind === "remove")
                      await api("members/" + m.id, "DELETE", { password });
                    else
                      await api("members/" + m.id + "/password", "POST", {
                        password,
                        temporary: String(f.get("temporary")),
                      });
                    choose(undefined);
                    await load();
                  });
                }}
              >
                {pick.kind === "remove" ? (
                  <p>
                    We delete {m.name}’s account and every lesson they added,
                    and sign them out now. You can’t undo this.
                  </p>
                ) : (
                  <>
                    <p>
                      We sign {m.name} out everywhere. They choose their own
                      password the next time they sign in. Their lessons stay.
                    </p>
                    <label>
                      New temporary password
                      <input
                        name="temporary"
                        autoComplete="off"
                        spellCheck={false}
                        placeholder="12 characters or more"
                        minLength={12}
                        maxLength={128}
                        required
                      />
                    </label>
                  </>
                )}
                <label>
                  Your password
                  <input
                    type="password"
                    name="password"
                    autoComplete="current-password"
                    maxLength={128}
                    required
                  />
                </label>
                <div className="wrap">
                  {pick.kind === "remove" ? (
                    <button className="danger lineBtn">
                      <Trash2 />
                      Delete {m.name} and their lessons
                    </button>
                  ) : (
                    <button className="primary">
                      <KeyRound />
                      Set temporary password
                    </button>
                  )}
                  <button
                    type="button"
                    className="text"
                    onClick={() => choose(undefined)}
                  >
                    Cancel
                  </button>
                </div>
              </form>
            )}
          </li>
        ))}
      </ul>
      {more && (
        <button className="text" onClick={() => run(() => load(items.length))}>
          More members
        </button>
      )}
      <form
        className="addMember"
        onSubmit={(e) => {
          e.preventDefault();
          const form = e.currentTarget;
          const f = new FormData(form);
          run(async () => {
            await api("members", "POST", {
              name: String(f.get("name")),
              password: String(f.get("password")),
            });
            form.reset();
            await load();
          });
        }}
      >
        <h3>Add a teacher</h3>
        <div className="cols">
          <label>
            Username
            <input
              name="name"
              autoComplete="off"
              pattern="[a-zA-Z0-9_.\-]{2,40}"
              minLength={2}
              maxLength={40}
              required
            />
          </label>
          <label>
            Temporary password
            <input
              name="password"
              autoComplete="off"
              spellCheck={false}
              placeholder="12 characters or more"
              minLength={12}
              maxLength={128}
              required
            />
          </label>
        </div>
        <p>
          Give them both in person. They choose their own password the first
          time they sign in.
        </p>
        <button className="primary">
          <UserPlus />
          Add teacher
        </button>
      </form>
    </div>
  );
}
export function DeleteForm({
  workspace,
  submit,
}: {
  workspace: boolean;
  submit: (password: string) => void;
}) {
  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        submit(String(new FormData(e.currentTarget).get("password")));
      }}
    >
      <p>
        {workspace
          ? "We delete every member’s account and every lesson in this workspace, with its recording, report, transcript and class responses. Everyone is signed out now and we remove the files in the background."
          : "We delete your account and every lesson you added, with its recording, report, transcript and class responses. You’re signed out now and we remove the files in the background."}{" "}
        Files you downloaded stay where you saved them. You can’t undo this.
      </p>
      <label>
        Your password
        <input
          type="password"
          name="password"
          autoComplete="current-password"
          maxLength={128}
          required
        />
      </label>
      <button className="danger lineBtn">
        <Trash2 />
        {workspace ? "Delete the workspace" : "Delete my account and lessons"}
      </button>
    </form>
  );
}
type Workspace = {
  name: string;
  retention_days: number;
  raw_retention_hours: number;
};
export function Retention({ run }: { run: Run }) {
  const [w, set] = useState<Workspace>();
  useEffect(() => {
    run(async () => set(await api<Workspace>("workspace")));
  }, []);
  return w ? (
    <p>
      We delete each lesson {w.retention_days} days after you upload it. Your
      workspace admin sets this.
    </p>
  ) : null;
}
export function WorkspaceSettings({
  run,
  saved,
}: {
  run: Run;
  saved: (days: number) => void;
}) {
  const [w, set] = useState<Workspace>(),
    [days, choose] = useState(0);
  useEffect(() => {
    run(async () => set(await api<Workspace>("workspace")));
  }, []);
  if (!w) return null;
  const shorter = days > 0 && days < w.retention_days;
  return (
    <form
      onSubmit={(e) => {
        e.preventDefault();
        const f = new FormData(e.currentTarget);
        const chosen = Number(f.get("days"));
        run(async () => {
          set(
            await api<Workspace>("workspace", "PATCH", {
              retention_days: chosen,
              ...(shorter && { password: String(f.get("password")) }),
            }),
          );
          choose(0);
          saved(chosen);
        });
      }}
    >
      <h3>{w.name}</h3>
      <label>
        Keep each lesson for
        <span className="days">
          <input
            type="number"
            name="days"
            inputMode="numeric"
            min={30}
            max={730}
            step={1}
            defaultValue={w.retention_days}
            onChange={(e) => choose(Number(e.target.value))}
            required
          />
          days
        </span>
        <small>
          Between 30 and 730. When a lesson reaches this age we delete it with
          its recording, report and class responses, for every member. If you
          lower the number, we delete lessons that are already older straight
          away.
        </small>
      </label>
      {shorter && (
        <label>
          Your password
          <input
            type="password"
            name="password"
            autoComplete="current-password"
            maxLength={128}
            required
          />
          <small>
            A shorter period deletes lessons, so we ask for your password.
          </small>
        </label>
      )}
      <p>
        We delete the original upload {w.raw_retention_hours} hours after the
        analysis finishes. The playback copy stays until the lesson is deleted.
      </p>
      <button className="primary">
        <CalendarClock />
        Save
      </button>
    </form>
  );
}
type AuditEntry = {
  id: number;
  at: number;
  action: string;
  actor: string | null;
  target: string | null;
  detail: Record<string, string | number>;
};
const describedByName = {
  member_created: true,
  member_removed: true,
  account_deleted: true,
  member_reset: true,
};
const exports: Record<string, string> = {
  report: "teaching report",
  script: "rehearsal script",
  captions: "caption file",
  notes: "set of simpler explanations",
};
function describe(e: AuditEntry) {
  const d = e.detail;
  switch (e.action) {
    case "sign_in":
      return "Signed in";
    case "sign_out":
      return "Signed out";
    case "password_changed":
      return "Changed their password";
    case "recovery_used":
      return "Reset their password with a recovery code";
    case "member_created":
      return "Added " + d.name;
    case "member_removed":
      return "Removed " + d.name + " and their lessons";
    case "account_deleted":
      return "Deleted their account (" + d.name + ") and lessons";
    case "upload":
      return "Uploaded a lesson";
    case "lesson_viewed":
      return "Opened a lesson";
    case "export":
      return "Downloaded a " + (exports[d.kind] ?? "file");
    case "lesson_deleted":
      return d.reason === "retention"
        ? "Lesson deleted after the retention period"
        : "Deleted a lesson";
    case "retention_changed":
      return (
        "Changed lesson retention from " + d.before + " to " + d.after + " days"
      );
    case "checkin_started":
      return "Started a class check-in";
    case "checkin_stopped":
      return "Ended a class check-in";
    case "member_reset":
      return "Gave " + d.name + " a temporary password";
    case "checkin_planned":
      return "Planned a check-in before recording";
    case "transcript_edited":
      return (
        "Corrected " +
        d.lines +
        (d.lines === 1 ? " transcript line" : " transcript lines")
      );
    case "flag_dismissed":
      return "Dismissed a possible mistake";
    case "flag_restored":
      return "Brought back a dismissed possible mistake";
    case "notes_imported":
      return "Imported lesson notes from a " + d.kind + " file";
    default:
      return e.action;
  }
}
export function AuditLog({ run }: { run: Run }) {
  const [items, setItems] = useState<AuditEntry[]>([]),
    [next, setNext] = useState<number | null>(null);
  async function load(before?: number) {
    const page = await api<{ items: AuditEntry[]; next: number | null }>(
      "audit" + (before ? "?before=" + before : ""),
    );
    setItems((old) => (before ? [...old, ...page.items] : page.items));
    setNext(page.next);
  }
  useEffect(() => {
    run(() => load());
  }, []);
  return (
    <div className="stack">
      <p>
        Who did what in this workspace, newest first. We record sign-ins,
        account changes and lesson activity, never what a lesson contains.
        Nobody can edit or remove these entries.
      </p>
      <div className="auditLog">
        <table>
          <thead>
            <tr>
              <th scope="col">When</th>
              <th scope="col">Who</th>
              <th scope="col">What</th>
            </tr>
          </thead>
          <tbody>
            {items.map((e) => (
              <tr key={e.id}>
                <td>
                  <time dateTime={new Date(e.at * 1000).toISOString()}>
                    {new Date(e.at * 1000).toLocaleString(undefined, {
                      dateStyle: "medium",
                      timeStyle: "short",
                    })}
                  </time>
                </td>
                <td>{e.actor ?? "Cadence"}</td>
                <td>
                  {describe(e)}
                  {e.target && !(e.action in describedByName) && (
                    <small>Lesson {e.target.slice(0, 8)}</small>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {next && (
        <button className="lineBtn" onClick={() => run(() => load(next))}>
          Show older entries
        </button>
      )}
    </div>
  );
}
