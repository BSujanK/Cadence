import { useState } from "react";
import { KeyRound } from "lucide-react";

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
