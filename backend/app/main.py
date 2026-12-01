"""MediBot FastAPI backend.

Run:  cd backend && .venv/bin/uvicorn app.main:app --reload --port 8000
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .auth import authenticate, current_user, issue_token
from .config import CORS_ORIGINS, QDRANT_COLLECTION, ROLE_COLLECTIONS, ROLES, SQL_ROLES
from .llm import LLMUnavailableError
from .rag import answer_question, describe_collections

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("medibot.api")


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Warm the models so the first /chat call is not slow.
    from .reranker import _model
    from .vectorstore import dense_model, get_client, sparse_model
    dense_model(), sparse_model(), _model()
    client = get_client()
    if not client.collection_exists(QDRANT_COLLECTION):
        log.warning("Qdrant collection '%s' missing - run `python -m scripts.ingest` first", QDRANT_COLLECTION)
    yield


app = FastAPI(title="MediBot API", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS, allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])


@app.exception_handler(LLMUnavailableError)
async def llm_unavailable(_, exc: LLMUnavailableError):
    log.error("LLM unavailable: %s", exc)
    return JSONResponse(status_code=503, content={"detail": f"Language model unavailable: {exc}"})


class LoginRequest(BaseModel):
    username: str
    password: str


class LoginResponse(BaseModel):
    token: str
    username: str
    name: str
    role: str
    collections: list[str]
    sql_access: bool


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    role: str | None = Field(default=None, description="Optional; must match the role in the session token")


class Source(BaseModel):
    source_document: str
    section_title: str
    collection: str
    chunk_type: str | None = None
    rerank_score: float | None = None
    pages: list[int] = []


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
    retrieval_type: str  # "hybrid_rag" | "sql_rag"
    role: str
    accessible_collections: list[str]
    rbac_blocked: bool = False
    blocked_collections: list[str] = []
    sql: str | None = None
    route_method: str | None = None


@app.get("/health")
def health():
    from .vectorstore import get_client
    client = get_client()
    exists = client.collection_exists(QDRANT_COLLECTION)
    count = client.count(QDRANT_COLLECTION).count if exists else 0
    return {"status": "ok" if exists else "degraded", "vector_store": {"collection": QDRANT_COLLECTION,
                                                                     "indexed_chunks": count}}


@app.post("/login", response_model=LoginResponse)
def login(body: LoginRequest):
    user = authenticate(body.username, body.password)
    if not user:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid username or password")
    return LoginResponse(token=issue_token(user), username=user["username"], name=user["name"], role=user["role"],
                         collections=ROLE_COLLECTIONS[user["role"]], sql_access=user["role"] in SQL_ROLES)


@app.get("/collections/{role}")
def collections(role: str):
    if role not in ROLES:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Unknown role '{role}'")
    return {"role": role, "collections": ROLE_COLLECTIONS[role], "details": describe_collections(role),
            "sql_access": role in SQL_ROLES}


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(body: ChatRequest, user: dict = Depends(current_user)):
    role = user["role"]  # authoritative role comes from the signed token
    if body.role and body.role != role:
        raise HTTPException(status.HTTP_403_FORBIDDEN,
                            f"Role mismatch: session is '{role}', request claimed '{body.role}'")
    log.info("chat user=%s role=%s q=%r", user["sub"], role, body.question)
    return answer_question(body.question.strip(), role)
