import { useState } from "react";
import { KeyRound, Copy, Download } from "lucide-react";
import { save } from "./api";
import "./account.css";

export function PasswordForm({
  submit,
}: {
  submit: (current: string, password: string) => void;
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
      <p>When you change it, we sign you out on every other browser.</p>
      <label>
        Current password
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
