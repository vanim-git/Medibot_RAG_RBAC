"""Document ingestion: Docling structural parsing -> HybridChunker -> metadata -> Qdrant.

HybridChunker first splits along the document hierarchy (section -> subsection ->
paragraph/table/list/code item), then applies a token-aware second pass that splits
oversized chunks and merges undersized sibling chunks under the same heading.
`chunker.contextualize()` prefixes each chunk with its heading path, and that
contextualised text is what gets embedded (dense + BM25).
"""
from __future__ import annotations

import logging
import uuid
from collections import Counter
from pathlib import Path

from docling.chunking import HybridChunker
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from docling_core.types.doc.labels import DocItemLabel
from qdrant_client import models
from transformers import AutoTokenizer

from .config import CHUNK_MAX_TOKENS, CHUNK_TOKENIZER, COLLECTION_ACCESS, COLLECTIONS, DATA_DIR, QDRANT_COLLECTION
from .vectorstore import DENSE_NAME, SPARSE_NAME, embed_dense, embed_sparse, get_client, recreate_collection

log = logging.getLogger("medibot.ingest")

SUPPORTED_SUFFIXES = {".pdf", ".md"}
HEADING_LABELS = {DocItemLabel.SECTION_HEADER, DocItemLabel.TITLE}


def build_converter() -> DocumentConverter:
    # The PDFs are digitally generated, so OCR is unnecessary; table-structure recognition stays on.
    pdf_opts = PdfPipelineOptions(do_ocr=False, do_table_structure=True)
    pdf_opts.table_structure_options.do_cell_matching = True
    return DocumentConverter(
        allowed_formats=[InputFormat.PDF, InputFormat.MD],
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_opts)},
    )


def build_chunker() -> HybridChunker:
    tokenizer = HuggingFaceTokenizer(
        tokenizer=AutoTokenizer.from_pretrained(CHUNK_TOKENIZER),
        max_tokens=CHUNK_MAX_TOKENS,
    )
    return HybridChunker(tokenizer=tokenizer, merge_peers=True)


def _max_font_size(textpage, bbox) -> float:
    """Largest font size of the glyphs inside a (bottom-left origin) bbox on a pdfium text page."""
    import pypdfium2.raw as pdfium_raw

    lo_y, hi_y = min(bbox.t, bbox.b), max(bbox.t, bbox.b)
    best = 0.0
    for i in range(textpage.count_chars()):
        left, bottom, right, top = textpage.get_charbox(i)
        cx, cy = (left + right) / 2, (bottom + top) / 2
        if bbox.l - 1 <= cx <= bbox.r + 1 and lo_y - 1 <= cy <= hi_y + 1:
            best = max(best, pdfium_raw.FPDFText_GetFontSize(textpage.raw, i))
    return round(best, 1)


def restore_heading_levels(dl_doc, pdf_path: Path) -> None:
    """Docling's PDF layout model emits every section header at level 1, which flattens the hierarchy
    (e.g. four different 'Fault codes' subsections lose their parent device). We recover the true
    section -> subsection -> callout levels from the heading font sizes in the PDF itself, ranking the
    distinct sizes per document (largest = level 1). Markdown input already has real levels.
    """
    import pypdfium2 as pdfium
    from docling_core.types.doc import CoordOrigin, SectionHeaderItem

    headers = [it for it, _ in dl_doc.iterate_items() if isinstance(it, SectionHeaderItem) and it.prov]
    if not headers:
        return
    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        textpages: dict[int, tuple] = {}
        sizes: dict[int, float] = {}
        for idx, item in enumerate(headers):
            prov = item.prov[0]
            if prov.page_no not in textpages:
                page = pdf[prov.page_no - 1]
                textpages[prov.page_no] = (page, page.get_textpage())
            page, tp = textpages[prov.page_no]
            bbox = prov.bbox
            if bbox.coord_origin != CoordOrigin.BOTTOMLEFT:
                bbox = bbox.to_bottom_left_origin(page.get_height())
            sizes[idx] = _max_font_size(tp, bbox)
    finally:
        pdf.close()
    ranked = sorted({s for s in sizes.values() if s > 0}, reverse=True)
    level_of = {s: rank + 1 for rank, s in enumerate(ranked)}
    for idx, item in enumerate(headers):
        if sizes[idx] in level_of:
            item.level = level_of[sizes[idx]]


def classify_chunk(doc_items) -> str:
    """Map Docling item labels to the required chunk_type: text | table | heading | code."""
    labels = {item.label for item in doc_items}
    if DocItemLabel.TABLE in labels:
        return "table"
    if DocItemLabel.CODE in labels:
        return "code"
    if labels and labels <= HEADING_LABELS:
        return "heading"
    return "text"


def page_numbers(doc_items) -> list[int]:
    pages = {prov.page_no for item in doc_items for prov in (getattr(item, "prov", None) or [])}
    return sorted(pages)


def discover_documents(data_dir: Path = DATA_DIR) -> list[tuple[Path, str]]:
    docs = []
    for collection in COLLECTIONS:
        folder = data_dir / collection
        for path in sorted(folder.glob("*")):
            if path.suffix.lower() in SUPPORTED_SUFFIXES:
                docs.append((path, collection))
    return docs


def chunk_document(path: Path, collection: str, converter: DocumentConverter, chunker: HybridChunker) -> list[dict]:
    dl_doc = converter.convert(path).document
    if path.suffix.lower() == ".pdf":
        restore_heading_levels(dl_doc, path)
    doc_title = path.stem.replace("_", " ").title()
    records = []
    for idx, chunk in enumerate(chunker.chunk(dl_doc=dl_doc)):
        headings = list(chunk.meta.headings or [])
        contextual_text = chunker.contextualize(chunk=chunk)  # heading path + chunk body
        if not contextual_text.strip():
            continue
        records.append({
            # ---- required metadata schema
            "source_document": path.name,
            "collection": collection,
            "access_roles": COLLECTION_ACCESS[collection],
            "section_title": headings[-1] if headings else doc_title,
            "chunk_type": classify_chunk(chunk.meta.doc_items),
            # ---- extra context
            "heading_path": headings,
            "pages": page_numbers(chunk.meta.doc_items),
            "chunk_index": idx,
            "text": contextual_text,
        })
    return records


def ingest(data_dir: Path = DATA_DIR, batch_size: int = 32) -> list[dict]:
    converter, chunker = build_converter(), build_chunker()
    all_records: list[dict] = []
    for path, collection in discover_documents(data_dir):
        log.info("Parsing %s (%s)", path.name, collection)
        recs = chunk_document(path, collection, converter, chunker)
        types = Counter(r["chunk_type"] for r in recs)
        log.info("  -> %d chunks %s", len(recs), dict(types))
        all_records.extend(recs)

    client = get_client()
    recreate_collection(client)
    for start in range(0, len(all_records), batch_size):
        batch = all_records[start:start + batch_size]
        texts = [r["text"] for r in batch]
        dense, sparse = embed_dense(texts), embed_sparse(texts)
        points = [
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{r['source_document']}#{r['chunk_index']}")),
                vector={DENSE_NAME: d, SPARSE_NAME: s},  # both vectors stored at index time
                payload=r,
            )
            for r, d, s in zip(batch, dense, sparse)
        ]
        client.upsert(QDRANT_COLLECTION, points=points)
    log.info("Indexed %d chunks into Qdrant collection '%s'", len(all_records), QDRANT_COLLECTION)
    return all_records
