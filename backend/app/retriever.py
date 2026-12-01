"""RBAC-filtered hybrid retrieval (dense + BM25) executed as ONE Qdrant query.

Qdrant's Query API runs the dense and sparse searches as server-side `prefetch`
branches and fuses them with Reciprocal Rank Fusion (RRF) inside the same request.
The `access_roles` filter is attached to every prefetch branch, so chunks the role is
not entitled to are never scored, never fused and never returned to the application.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from qdrant_client import models

from .config import CANDIDATE_K, PREFETCH_K, QDRANT_COLLECTION, ROLE_COLLECTIONS
from .vectorstore import DENSE_NAME, SPARSE_NAME, embed_dense_query, embed_sparse_query, get_client


@dataclass
class Chunk:
    id: str
    text: str
    source_document: str
    collection: str
    section_title: str
    chunk_type: str
    access_roles: list[str]
    retrieval_score: float
    retrieval_rank: int
    rerank_score: float | None = None
    pages: list[int] = field(default_factory=list)

    def source(self) -> dict:
        return {"source_document": self.source_document, "section_title": self.section_title,
                "collection": self.collection}


class UnknownRoleError(ValueError):
    pass


def rbac_filter(role: str) -> models.Filter:
    """Vector-store-level RBAC filter. Unknown roles get no filter → hard failure, never 'match all'."""
    if role not in ROLE_COLLECTIONS:
        raise UnknownRoleError(f"Unknown role: {role!r}")
    return models.Filter(must=[models.FieldCondition(key="access_roles", match=models.MatchValue(value=role))])


def _to_chunks(points) -> list[Chunk]:
    out = []
    for rank, p in enumerate(points, start=1):
        pl = p.payload or {}
        out.append(Chunk(
            id=str(p.id), text=pl.get("text", ""), source_document=pl.get("source_document", ""),
            collection=pl.get("collection", ""), section_title=pl.get("section_title", ""),
            chunk_type=pl.get("chunk_type", "text"), access_roles=pl.get("access_roles", []),
            retrieval_score=float(p.score), retrieval_rank=rank, pages=pl.get("pages", []),
        ))
    return out


def _assert_permitted(chunks: list[Chunk], role: str) -> list[Chunk]:
    """Defence in depth: the Qdrant filter already guarantees this; fail closed if it ever didn't."""
    allowed = set(ROLE_COLLECTIONS[role])
    return [c for c in chunks if role in c.access_roles and c.collection in allowed]


def hybrid_search(query: str, role: str, limit: int = CANDIDATE_K, prefetch_k: int = PREFETCH_K) -> list[Chunk]:
    flt = rbac_filter(role)
    result = get_client().query_points(
        collection_name=QDRANT_COLLECTION,
        prefetch=[
            models.Prefetch(query=embed_dense_query(query), using=DENSE_NAME, filter=flt, limit=prefetch_k),
            models.Prefetch(query=embed_sparse_query(query), using=SPARSE_NAME, filter=flt, limit=prefetch_k),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        query_filter=flt,
        limit=limit,
        with_payload=True,
    )
    return _assert_permitted(_to_chunks(result.points), role)


def dense_search(query: str, role: str, limit: int = CANDIDATE_K) -> list[Chunk]:
    """Dense-only baseline (used for the hybrid-vs-dense evaluation)."""
    result = get_client().query_points(
        collection_name=QDRANT_COLLECTION, query=embed_dense_query(query), using=DENSE_NAME,
        query_filter=rbac_filter(role), limit=limit, with_payload=True,
    )
    return _assert_permitted(_to_chunks(result.points), role)


def sparse_search(query: str, role: str, limit: int = CANDIDATE_K) -> list[Chunk]:
    """BM25-only baseline (evaluation only)."""
    result = get_client().query_points(
        collection_name=QDRANT_COLLECTION, query=embed_sparse_query(query), using=SPARSE_NAME,
        query_filter=rbac_filter(role), limit=limit, with_payload=True,
    )
    return _assert_permitted(_to_chunks(result.points), role)
