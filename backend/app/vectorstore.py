"""Qdrant client + embedding models (dense and BM25 sparse), shared by ingestion and retrieval."""
from __future__ import annotations

from functools import lru_cache

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models

from .config import DENSE_MODEL, QDRANT_API_KEY, QDRANT_COLLECTION, QDRANT_PATH, QDRANT_URL, SPARSE_MODEL

DENSE_NAME = "dense"
SPARSE_NAME = "bm25"


@lru_cache(maxsize=1)
def get_client() -> QdrantClient:
    if QDRANT_URL:
        return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    QDRANT_PATH.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(QDRANT_PATH))  # embedded, on-disk


@lru_cache(maxsize=1)
def dense_model() -> TextEmbedding:
    return TextEmbedding(DENSE_MODEL)


@lru_cache(maxsize=1)
def sparse_model() -> SparseTextEmbedding:
    return SparseTextEmbedding(SPARSE_MODEL)


def close_client() -> None:
    if get_client.cache_info().currsize:
        get_client().close()
        get_client.cache_clear()


def embed_dense(texts: list[str]) -> list[list[float]]:
    return [v.tolist() for v in dense_model().embed(texts)]


def embed_dense_query(text: str) -> list[float]:
    return next(iter(dense_model().query_embed(text))).tolist()


def embed_sparse(texts: list[str]) -> list[models.SparseVector]:
    return [models.SparseVector(indices=v.indices.tolist(), values=v.values.tolist())
            for v in sparse_model().embed(texts)]


def embed_sparse_query(text: str) -> models.SparseVector:
    v = next(iter(sparse_model().query_embed(text)))
    return models.SparseVector(indices=v.indices.tolist(), values=v.values.tolist())


def recreate_collection(client: QdrantClient) -> None:
    dim = len(embed_dense(["dimension probe"])[0])
    if client.collection_exists(QDRANT_COLLECTION):
        client.delete_collection(QDRANT_COLLECTION)
    client.create_collection(
        collection_name=QDRANT_COLLECTION,
        vectors_config={DENSE_NAME: models.VectorParams(size=dim, distance=models.Distance.COSINE)},
        # IDF modifier turns the stored term-frequency sparse vectors into true BM25 scoring
        sparse_vectors_config={SPARSE_NAME: models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    if QDRANT_URL:  # payload indexes only matter on a Qdrant server (embedded mode scans payloads)
        for field in ("access_roles", "collection", "chunk_type", "source_document"):
            client.create_payload_index(QDRANT_COLLECTION, field, models.PayloadSchemaType.KEYWORD)
