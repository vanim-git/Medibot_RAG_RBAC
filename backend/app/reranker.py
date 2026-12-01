"""Cross-encoder reranking: scores (query, chunk) pairs jointly and keeps the top-N."""
from __future__ import annotations

import logging
from functools import lru_cache

from sentence_transformers import CrossEncoder

from .config import RERANK_MODEL, RERANK_TOP_N
from .retriever import Chunk

log = logging.getLogger("medibot.rerank")


@lru_cache(maxsize=1)
def _model() -> CrossEncoder:
    return CrossEncoder(RERANK_MODEL, max_length=512)


def rerank(query: str, chunks: list[Chunk], top_n: int = RERANK_TOP_N) -> list[Chunk]:
    if not chunks:
        return []
    scores = _model().predict([(query, c.text) for c in chunks])
    for c, s in zip(chunks, scores):
        c.rerank_score = float(s)
    ranked = sorted(chunks, key=lambda c: c.rerank_score, reverse=True)

    log.info("Rerank for %r", query)
    for new_rank, c in enumerate(ranked, start=1):
        marker = "KEEP" if new_rank <= top_n else "drop"
        log.info("  [%s] hybrid#%-2d -> rerank#%-2d score=%7.3f  %s / %s",
                 marker, c.retrieval_rank, new_rank, c.rerank_score, c.source_document, c.section_title[:60])
    return ranked[:top_n]
