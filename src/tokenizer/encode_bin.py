"""Encode train/val/test JSONL splits into little-endian uint16 .bin shards + meta.json."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from src.data.clean import normalize_nfc
from src.tokenizer.bpe import EOS_TOKEN_ID, SPECIAL_TOKEN_IDS, load_bpe_tokenizer

_UINT16_MAX = 65535


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def encode_split_to_bin(
    jsonl_path: Path,
    bin_path: Path,
    tokenizer_path: Path,
    batch_size: int = 1000,
) -> dict:
    """Stream-encode a JSONL split to little-endian uint16 .bin with EOS after each doc."""
    tokenizer = load_bpe_tokenizer(tokenizer_path)
    vocab_size = tokenizer.get_vocab_size()
    if vocab_size - 1 > _UINT16_MAX:
        raise ValueError(f"vocab_size {vocab_size} exceeds uint16 capacity ({_UINT16_MAX + 1})")

    bin_path.parent.mkdir(parents=True, exist_ok=True)
    doc_offsets: list[int] = []
    total_tokens = 0
    total_nfc_chars = 0
    num_docs = 0

    def flush_batch(texts: list[str], out_f) -> None:
        nonlocal total_tokens, num_docs
        if not texts:
            return
        encodings = tokenizer.encode_batch(texts)
        buf: list[int] = []
        for enc in encodings:
            doc_offsets.append(total_tokens)
            ids = enc.ids
            buf.extend(ids)
            buf.append(EOS_TOKEN_ID)
            total_tokens += len(ids) + 1
            num_docs += 1
        arr = np.asarray(buf, dtype="<u2")
        out_f.write(arr.tobytes())

    batch_texts: list[str] = []
    with jsonl_path.open("r", encoding="utf-8") as in_f, bin_path.open("wb") as out_f:
        for raw_line in in_f:
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            text = normalize_nfc(row.get("text", ""))
            if not text:
                continue
            total_nfc_chars += len(text)
            batch_texts.append(text)
            if len(batch_texts) >= batch_size:
                flush_batch(batch_texts, out_f)
                batch_texts.clear()
        flush_batch(batch_texts, out_f)

    chars_per_token = (total_nfc_chars / total_tokens) if total_tokens > 0 else 0.0
    return {
        "file": bin_path.name,
        "num_docs": num_docs,
        "num_tokens": total_tokens,
        "num_nfc_chars": total_nfc_chars,
        "chars_per_token": round(chars_per_token, 6),
        "doc_offsets": doc_offsets,
        "sha256": _sha256_file(bin_path),
    }


def encode_dataset_splits(
    input_dir: Path,
    tokenizer_path: Path,
    output_dir: Path,
    batch_size: int = 1000,
) -> dict:
    """Encode train/val/test JSONL splits and write unified meta.json."""
    tokenizer = load_bpe_tokenizer(tokenizer_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    dest_tok = output_dir / "tokenizer.json"
    if tokenizer_path.resolve() != dest_tok.resolve():
        shutil.copy2(tokenizer_path, dest_tok)

    splits_meta: dict[str, dict] = {}
    for split_name in ("train", "val", "test"):
        in_jsonl = input_dir / f"{split_name}.jsonl"
        if not in_jsonl.exists():
            raise FileNotFoundError(f"Missing split JSONL: {in_jsonl}")
        out_bin = output_dir / f"{split_name}.bin"
        splits_meta[split_name] = encode_split_to_bin(
            jsonl_path=in_jsonl,
            bin_path=out_bin,
            tokenizer_path=dest_tok,
            batch_size=batch_size,
        )
        print(
            f"[encode_bin] {split_name}: docs={splits_meta[split_name]['num_docs']:,}, "
            f"tokens={splits_meta[split_name]['num_tokens']:,}, "
            f"chars/tok={splits_meta[split_name]['chars_per_token']:.4f}",
            flush=True,
        )

    meta = {
        "vocab_size": tokenizer.get_vocab_size(),
        "dtype": "uint16",
        "endianness": "little",
        "special_tokens": SPECIAL_TOKEN_IDS,
        "tokenizer_file": "tokenizer.json",
        "tokenizer_sha256": _sha256_file(dest_tok),
        "splits": splits_meta,
    }
    (output_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    checksum_files = ["train.bin", "val.bin", "test.bin", "tokenizer.json", "meta.json"]
    checksum_lines = [
        f"{_sha256_file(output_dir / name)}  {name}"
        for name in checksum_files
        if (output_dir / name).exists()
    ]
    (output_dir / "CHECKSUMS.sha256").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    return meta


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Encode JSONL splits into uint16 .bin shards.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=1000)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    meta = encode_dataset_splits(
        input_dir=args.input_dir,
        tokenizer_path=args.tokenizer,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
    )
    summary = {
        "vocab_size": meta["vocab_size"],
        "dtype": meta["dtype"],
        "splits": {
            k: {fk: v[fk] for fk in ("file", "num_docs", "num_tokens", "num_nfc_chars", "chars_per_token", "sha256")}
            for k, v in meta["splits"].items()
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
