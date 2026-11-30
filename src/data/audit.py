"""Audit pre-train splits for Unicode NFC, doc_id leakage, and duplicate leaks."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import unicodedata

from src.data.clean import DocumentRecord, paragraph_hash, split_paragraphs
from src.data.dedup import NearDedupConfig, find_cross_split_near_duplicates
from src.data.prepare_pretrain import load_jsonl_documents


@dataclass
class AuditReport:
    """Structured result of pre-train dataset integrity checks."""

    passed: bool
    split_doc_counts: dict[str, int]
    non_nfc_docs: int
    doc_id_overlaps: dict[str, int]
    cross_split_paragraph_hash_overlaps: dict[str, int]
    intra_split_duplicate_paragraphs: dict[str, int]
    cross_split_near_duplicates: int

    def to_dict(self) -> dict:
        return asdict(self)


def audit_pretrain_splits(
    data_dir: Path,
    check_near_dedup: bool = False,
    lsh_threshold: float = 0.80,
) -> AuditReport:
    """Verify NFC normalization and zero data leakage across train/val/test."""
    split_names = ("train", "val", "test")
    split_docs: dict[str, list[DocumentRecord]] = {}
    doc_ids_by_split: dict[str, set[str]] = {}
    para_hashes_by_split: dict[str, set[str]] = {}
    intra_dups: dict[str, int] = {}
    non_nfc_docs = 0

    for name in split_names:
        path = data_dir / f"{name}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"Missing split file: {path}")

        docs = list(load_jsonl_documents([path]))
        split_docs[name] = docs
        doc_ids_by_split[name] = {d.doc_id for d in docs}

        seen_hashes: set[str] = set()
        dup_count = 0
        for doc in docs:
            if not unicodedata.is_normalized("NFC", doc.text):
                non_nfc_docs += 1
            for para in split_paragraphs(doc.text):
                h = paragraph_hash(para)
                if h in seen_hashes:
                    dup_count += 1
                seen_hashes.add(h)

        para_hashes_by_split[name] = seen_hashes
        intra_dups[name] = dup_count

    pairs = (("train", "val"), ("train", "test"), ("val", "test"))
    doc_id_overlaps = {
        f"{a}_{b}": len(doc_ids_by_split[a] & doc_ids_by_split[b])
        for a, b in pairs
    }
    para_hash_overlaps = {
        f"{a}_{b}": len(para_hashes_by_split[a] & para_hashes_by_split[b])
        for a, b in pairs
    }

    near_dups = 0
    if check_near_dedup:
        near_dups = len(
            find_cross_split_near_duplicates(
                split_docs,
                NearDedupConfig(threshold=lsh_threshold),
            )
        )

    passed = (
        non_nfc_docs == 0
        and all(v == 0 for v in doc_id_overlaps.values())
        and all(v == 0 for v in para_hash_overlaps.values())
        and all(v == 0 for v in intra_dups.values())
        and near_dups == 0
    )

    return AuditReport(
        passed=passed,
        split_doc_counts={name: len(split_docs[name]) for name in split_names},
        non_nfc_docs=non_nfc_docs,
        doc_id_overlaps=doc_id_overlaps,
        cross_split_paragraph_hash_overlaps=para_hash_overlaps,
        intra_split_duplicate_paragraphs=intra_dups,
        cross_split_near_duplicates=near_dups,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit processed pre-train splits.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--check-near-dedup", action="store_true")
    parser.add_argument("--lsh-threshold", type=float, default=0.80)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report = audit_pretrain_splits(
        data_dir=args.data_dir,
        check_near_dedup=args.check_near_dedup,
        lsh_threshold=args.lsh_threshold,
    )
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
