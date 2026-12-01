"use client";

import { FormEvent, useState } from "react";
import { login, type Session } from "@/lib/api";

const DEMO_ACCOUNTS = [
  { username: "dr.mehta", password: "doctor", role: "doctor" },
  { username: "nurse.priya", password: "nurse", role: "nurse" },
  { username: "billing.ravi", password: "billing_executive", role: "billing_executive" },
  { username: "tech.anand", password: "technician", role: "technician" },
  { username: "admin.sys", password: "admin", role: "admin" },
];

export default function Login({ onLogin }: { onLogin: (s: Session) => void }) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      onLogin(await login(username, password));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Login failed");
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="login-page">
      <form className="login-card" onSubmit={submit}>
        <div className="brand">
          <span className="logo" aria-hidden>✚</span>
          <div>
            <h1>MediBot</h1>
            <p className="muted">MediAssist Health Network · internal assistant</p>
          </div>
        </div>

        <label htmlFor="username">Username</label>
        <input id="username" autoComplete="username" value={username}
               onChange={(e) => setUsername(e.target.value)} required />

        <label htmlFor="password">Password</label>
        <input id="password" type="password" autoComplete="current-password" value={password}
               onChange={(e) => setPassword(e.target.value)} required />

        {error && <p className="error" role="alert">{error}</p>}
        <button type="submit" disabled={busy}>{busy ? "Signing in…" : "Sign in"}</button>

        <div className="demo">
          <p className="muted">Demo accounts (click to fill):</p>
          <ul>
            {DEMO_ACCOUNTS.map((a) => (
              <li key={a.username}>
                <button type="button" className="link"
                        onClick={() => { setUsername(a.username); setPassword(a.password); }}>
                  {a.username} / {a.password}
                </button>
                <span className={`role-chip role-${a.role}`}>{a.role}</span>
              </li>
            ))}
          </ul>
        </div>
      </form>
    </main>
  );
}
