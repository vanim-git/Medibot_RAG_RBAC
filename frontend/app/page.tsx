"use client";

import { useEffect, useState } from "react";
import Chat from "@/components/Chat";
import Login from "@/components/Login";
import type { Session } from "@/lib/api";

const STORAGE_KEY = "medibot.session";

export default function Home() {
  const [session, setSession] = useState<Session | null>(null);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    const raw = sessionStorage.getItem(STORAGE_KEY);
    if (raw) setSession(JSON.parse(raw));
    setReady(true);
  }, []);

  const onLogin = (s: Session) => {
    sessionStorage.setItem(STORAGE_KEY, JSON.stringify(s));
    setSession(s);
  };
  const onLogout = () => {
    sessionStorage.removeItem(STORAGE_KEY);
    setSession(null);
  };

  if (!ready) return null;
  return session ? <Chat session={session} onLogout={onLogout} /> : <Login onLogin={onLogin} />;
}
