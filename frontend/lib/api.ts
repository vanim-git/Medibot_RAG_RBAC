export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export type Session = {
  token: string;
  username: string;
  name: string;
  role: string;
  collections: string[];
  sql_access: boolean;
};

export type Source = {
  source_document: string;
  section_title: string;
  collection: string;
  chunk_type?: string | null;
  rerank_score?: number | null;
  pages?: number[];
};

export type ChatResponse = {
  answer: string;
  sources: Source[];
  retrieval_type: "hybrid_rag" | "sql_rag";
  role: string;
  accessible_collections: string[];
  rbac_blocked: boolean;
  blocked_collections: string[];
  sql?: string | null;
};

async function parse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body?.detail) detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {}
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export async function login(username: string, password: string): Promise<Session> {
  const res = await fetch(`${API_URL}/login`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ username, password }),
  });
  return parse<Session>(res);
}

export async function chat(session: Session, question: string): Promise<ChatResponse> {
  const res = await fetch(`${API_URL}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${session.token}` },
    body: JSON.stringify({ question, role: session.role }),
  });
  return parse<ChatResponse>(res);
}
