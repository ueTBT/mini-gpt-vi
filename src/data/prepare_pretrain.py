"""End-to-end Week 1 pre-train corpus preparation CLI."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from typing import Iterable, Sequence

from src.data.clean import CleanConfig, DocumentRecord, clean_corpus
from src.data.dedup import NearDedupConfig, deduplicate_near_duplicates
from src.data.split import stratified_doc_split


def load_jsonl_documents(paths: Sequence[Path]) -> Iterable[DocumentRecord]:
    """Stream DocumentRecord objects from one or more UTF-8 JSONL files."""
    for path in paths:
        with path.open("r", encoding="utf-8") as f:
            for line_num, raw_line in enumerate(f, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                row = json.loads(line)
                doc_id = str(row.get("doc_id") or row.get("id") or f"{path.stem}:{line_num}")
                yield DocumentRecord(
                    doc_id=doc_id,
                    text=row.get("text", ""),
                    source=str(row.get("source") or path.stem),
                    title=str(row.get("title") or ""),
                    url=str(row.get("url") or ""),
                )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_pretrain_corpus(
    input_paths: Sequence[Path],
    output_dir: Path,
    clean_config: CleanConfig | None = None,
    near_dedup_config: NearDedupConfig | None = None,
    enable_near_dedup: bool = True,
    train_ratio: float = 0.90,
    val_ratio: float = 0.05,
    test_ratio: float = 0.05,
    seed: int = 42,
) -> dict:
    """Clean, deduplicate, split 90/5/5 by doc_id, and write JSONL splits + stats.json."""
    cfg = clean_config or CleanConfig()
    nd_cfg = near_dedup_config or NearDedupConfig(seed=seed)

    cleaned_docs, clean_stats = clean_corpus(load_jsonl_documents(input_paths), cfg)
    print(
        f"[prepare_pretrain] Cleaned: raw={clean_stats.raw_docs:,}, kept={clean_stats.kept_docs:,}, "
        f"exact_dedup_paras={clean_stats.exact_dedup_paragraphs:,}",
        flush=True,
    )

    near_dedup_dropped = 0
    if enable_near_dedup and cleaned_docs:
        cleaned_docs, near_dedup_dropped = deduplicate_near_duplicates(cleaned_docs, nd_cfg)
        print(
            f"[prepare_pretrain] Near-dedup finished: dropped={near_dedup_dropped:,}, "
            f"remaining={len(cleaned_docs):,}",
            flush=True,
        )

    splits = stratified_doc_split(
        cleaned_docs,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    split_summary: dict[str, dict] = {}
    for split_name in ("train", "val", "test"):
        split_path = output_dir / f"{split_name}.jsonl"
        docs = splits[split_name]
        nfc_chars = 0
        with split_path.open("w", encoding="utf-8", newline="\n") as f:
            for doc in docs:
                nfc_chars += len(doc.text)
                f.write(json.dumps(doc.to_dict(), ensure_ascii=False) + "\n")

        split_summary[split_name] = {
            "file": split_path.name,
            "num_docs": len(docs),
            "num_nfc_chars": nfc_chars,
            "sha256": _sha256_file(split_path),
        }

    stats = {
        "inputs": [str(p) for p in input_paths],
        "seed": seed,
        "ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "clean_config": asdict(cfg),
        "enable_near_dedup": enable_near_dedup,
        "near_dedup_config": asdict(nd_cfg) if enable_near_dedup else None,
        "clean_stats": clean_stats.to_dict(),
        "near_dedup_dropped_docs": near_dedup_dropped,
        "final_docs": len(cleaned_docs),
        "splits": split_summary,
    }
    (output_dir / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    checksum_lines = [
        f"{_sha256_file(output_dir / name)}  {name}"
        for name in ("train.jsonl", "val.jsonl", "test.jsonl", "stats.json")
        if (output_dir / name).exists()
    ]
    (output_dir / "CHECKSUMS.sha256").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    return stats


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare cleaned, leak-free pre-train splits.")
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="Input JSONL file(s).")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/pretrain"))
    parser.add_argument("--min-paragraph-chars", type=int, default=40)
    parser.add_argument("--min-doc-chars", type=int, default=200)
    parser.add_argument("--min-alpha-ratio", type=float, default=0.60)
    parser.add_argument("--min-vi-diacritic-ratio", type=float, default=0.03)
    parser.add_argument("--no-near-dedup", action="store_true")
    parser.add_argument("--lsh-threshold", type=float, default=0.80)
    parser.add_argument("--train-ratio", type=float, default=0.90)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--test-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    stats = prepare_pretrain_corpus(
        input_paths=args.input,
        output_dir=args.output_dir,
        clean_config=CleanConfig(
            min_paragraph_chars=args.min_paragraph_chars,
            min_doc_chars=args.min_doc_chars,
            min_alpha_ratio=args.min_alpha_ratio,
            min_vi_diacritic_ratio=args.min_vi_diacritic_ratio,
        ),
        near_dedup_config=NearDedupConfig(threshold=args.lsh_threshold, seed=args.seed),
        enable_near_dedup=not args.no_near_dedup,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    print(json.dumps(stats["splits"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
