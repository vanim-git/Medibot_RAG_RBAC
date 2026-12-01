"""Standalone ingestion: parse all documents, chunk, embed (dense + BM25) and index into Qdrant.

Run once before starting the API (first run downloads Docling layout/table models):
    cd backend && .venv/bin/python -m scripts.ingest
"""
from __future__ import annotations

import json
import logging
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import BACKEND_DIR  # noqa: E402
from app.ingestion import ingest  # noqa: E402


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    records = ingest()

    by_doc = Counter(r["source_document"] for r in records)
    by_type = Counter(r["chunk_type"] for r in records)
    print("\n=== Ingestion summary ===")
    for doc, n in sorted(by_doc.items()):
        print(f"  {doc:<32} {n:>4} chunks")
    print(f"  chunk types: {dict(by_type)}")
    print(f"  total: {len(records)} chunks")

    # Keep a human-inspectable dump of every chunk (text + metadata) for review.
    out = BACKEND_DIR / "chunks_preview.jsonl"
    with out.open("w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  chunk dump written to {out}")


if __name__ == "__main__":
    from app.vectorstore import close_client
    try:
        main()
    finally:
        close_client()
