"""Central configuration: paths, model names, and the RBAC access matrix."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_DIR = BACKEND_DIR.parent
load_dotenv(BACKEND_DIR / ".env")

# ---------------------------------------------------------------- paths
DATA_DIR = Path(os.getenv("MEDIBOT_DATA_DIR", PROJECT_DIR / "data"))
DB_PATH = Path(os.getenv("MEDIBOT_DB_PATH", DATA_DIR / "db" / "mediassist.db"))
QDRANT_PATH = Path(os.getenv("QDRANT_PATH", BACKEND_DIR / "qdrant_storage"))
QDRANT_URL = os.getenv("QDRANT_URL")  # if set, use a Qdrant server instead of embedded mode
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "mediassist_docs")

# ---------------------------------------------------------------- models
DENSE_MODEL = os.getenv("DENSE_MODEL", "BAAI/bge-small-en-v1.5")  # 384-d, fastembed (ONNX)
SPARSE_MODEL = os.getenv("SPARSE_MODEL", "Qdrant/bm25")  # BM25 sparse vectors, fastembed
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
CHUNK_TOKENIZER = os.getenv("CHUNK_TOKENIZER", "sentence-transformers/all-MiniLM-L6-v2")
CHUNK_MAX_TOKENS = int(os.getenv("CHUNK_MAX_TOKENS", "400"))

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
ROUTER_MODEL = os.getenv("ROUTER_MODEL", "llama-3.1-8b-instant")

# ---------------------------------------------------------------- retrieval
CANDIDATE_K = int(os.getenv("CANDIDATE_K", "10"))  # broad hybrid candidate set
PREFETCH_K = int(os.getenv("PREFETCH_K", "20"))  # per-branch (dense / sparse) prefetch
RERANK_TOP_N = int(os.getenv("RERANK_TOP_N", "3"))  # only these reach the LLM

# ---------------------------------------------------------------- auth
SECRET_KEY = os.getenv("MEDIBOT_SECRET_KEY", "dev-only-change-me")
TOKEN_MAX_AGE_SECONDS = int(os.getenv("TOKEN_MAX_AGE_SECONDS", str(8 * 3600)))
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",")

# ---------------------------------------------------------------- RBAC
ROLES = ["doctor", "nurse", "billing_executive", "technician", "admin"]
COLLECTIONS = ["general", "clinical", "nursing", "billing", "equipment"]

# collection -> roles permitted to retrieve it (stored on every chunk as `access_roles`)
COLLECTION_ACCESS: dict[str, list[str]] = {
    "general": ["doctor", "nurse", "billing_executive", "technician", "admin"],
    "clinical": ["doctor", "admin"],
    "nursing": ["nurse", "doctor", "admin"],
    "billing": ["billing_executive", "admin"],
    "equipment": ["technician", "admin"],
}

# role -> collections (derived, single source of truth is COLLECTION_ACCESS)
ROLE_COLLECTIONS: dict[str, list[str]] = {
    role: [c for c in COLLECTIONS if role in COLLECTION_ACCESS[c]] for role in ROLES
}

SQL_ROLES = {"billing_executive", "admin"}

COLLECTION_LABELS = {
    "general": "general (HR, leave, conduct, FAQs)",
    "clinical": "clinical (treatment protocols, drug formulary, diagnostics)",
    "nursing": "nursing (ICU procedures, infection control)",
    "billing": "billing (insurance codes, claim procedures)",
    "equipment": "equipment (manuals, calibration, maintenance)",
}
