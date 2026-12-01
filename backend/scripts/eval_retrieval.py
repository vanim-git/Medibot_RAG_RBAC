"""Retrieval-quality evaluation: dense-only vs BM25-only vs hybrid (RRF) vs hybrid + cross-encoder rerank.

A retrieved chunk counts as relevant when it comes from the expected document AND contains
the expected exact term (drug name, ICD code, fault code, size...). Metrics: Hit@1, Hit@3,
MRR@10. No LLM key needed.

    cd backend && .venv/bin/python -m scripts.eval_retrieval [--verbose]
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.reranker import rerank  # noqa: E402
from app.retriever import dense_search, hybrid_search, sparse_search  # noqa: E402

# (query, expected source_document, term that must appear in the relevant chunk)
EVAL_SET: list[tuple[str, str, str]] = [
    ("What is the correct IV cannula size for a paediatric patient under 5kg?", "icu_nursing_procedures.pdf", "24G"),
    ("What does fault code F-09 on the RadiPro MX-150 mean?", "equipment_manual.pdf", "F-09"),
    ("Infusion pump F-03 error troubleshooting", "equipment_manual.pdf", "F-03"),
    ("Package rate and pre-auth requirement for ICD-10 I21.4", "billing_codes.pdf", "I21.4"),
    ("Package rate for N17.9 acute kidney injury", "billing_codes.pdf", "N17.9"),
    ("E11.2 billing package", "billing_codes.pdf", "E11.2"),
    ("Standard dose of Piperacillin-Tazobactam", "drug_formulary.pdf", "Piperacillin"),
    ("Meropenem dose and tier", "drug_formulary.pdf", "Meropenem"),
    ("Vancomycin dosing in renal impairment", "drug_formulary.pdf", "Vancomycin"),
    ("Critical value for potassium", "diagnostic_reference.pdf", "Potassium"),
    ("Troponin I threshold", "diagnostic_reference.pdf", "Troponin"),
    ("First-line drug and dose for type 2 diabetes E11", "treatment_protocols.pdf", "Metformin"),
    ("How many days of casual leave do employees get?", "leave_policy.pdf", "Casual Leave"),
    ("What is the PF contribution rate?", "general_faqs.pdf", "12%"),
    ("When is an N95 respirator required?", "infection_control.pdf", "N95"),
    ("Five moments of hand hygiene", "infection_control.pdf", "hand hygiene"),
    ("Emergency admission pre-authorisation deadline", "claim_submission_guide.md", "6 hours"),
    ("BM-500 patient monitor calibration", "equipment_manual.pdf", "BM-500"),
    # ---- paraphrased / conceptual queries (little lexical overlap; dense search's strength)
    ("I accidentally pricked myself with a used syringe, what should I do first?", "infection_control.pdf",
     "Needlestick"),
    ("Which colour bin do blood-soaked dressings go into?", "infection_control.pdf", "Yellow"),
    ("How do I safely report unethical behaviour without getting punished?", "code_of_conduct.pdf",
     "Whistleblower"),
    ("Can I take unpaid time off once my paid days are used up?", "leave_policy.pdf", "Leave Without Pay"),
    ("How long must I wait before resigning takes effect?", "general_faqs.pdf", "notice period"),
    ("My insurer turned down a claim, how do I respond?", "claim_submission_guide.md", "Rejection"),
]

ROLE = "admin"  # evaluate over the full corpus; RBAC is tested separately


def is_relevant(chunk, doc: str, term: str) -> bool:
    return chunk.source_document == doc and term.lower() in chunk.text.lower()


def first_hit_rank(chunks, doc, term) -> int | None:
    for i, c in enumerate(chunks, start=1):
        if is_relevant(c, doc, term):
            return i
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verbose", action="store_true", help="log reranker scores per query")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(message)s")

    systems = {
        "dense-only": lambda q: dense_search(q, ROLE, limit=10),
        "bm25-only": lambda q: sparse_search(q, ROLE, limit=10),
        "hybrid (RRF)": lambda q: hybrid_search(q, ROLE, limit=10),
        "hybrid + rerank": lambda q: rerank(q, hybrid_search(q, ROLE, limit=10), top_n=10),
    }
    ranks: dict[str, list[int | None]] = {name: [] for name in systems}

    print(f"{'query':<62} " + " ".join(f"{n:>16}" for n in systems))
    for q, doc, term in EVAL_SET:
        row = []
        for name, fn in systems.items():
            r = first_hit_rank(fn(q), doc, term)
            ranks[name].append(r)
            row.append(f"{(r if r else '-'):>16}")
        print(f"{q[:60]:<62} " + " ".join(row))

    print("\n(rank of first relevant chunk; '-' = not in top-10)\n")
    print(f"{'system':<18}{'Hit@1':>8}{'Hit@3':>8}{'MRR@10':>9}")
    n = len(EVAL_SET)
    for name, rs in ranks.items():
        h1 = sum(1 for r in rs if r == 1) / n
        h3 = sum(1 for r in rs if r and r <= 3) / n
        mrr = sum(1 / r for r in rs if r) / n
        print(f"{name:<18}{h1:>8.2f}{h3:>8.2f}{mrr:>9.3f}")


if __name__ == "__main__":
    from app.vectorstore import close_client
    try:
        main()
    finally:
        close_client()
