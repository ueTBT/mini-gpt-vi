"""Train Byte-level BPE tokenizers strictly on the pre-train training split."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Iterable

from tokenizers import Tokenizer, pre_tokenizers
from tokenizers.trainers import BpeTrainer

from src.data.clean import normalize_nfc
from src.tokenizer.bpe import (
    SPECIAL_TOKENS,
    SPECIAL_TOKEN_IDS,
    build_base_bpe_tokenizer,
    verify_special_tokens,
)


def iter_jsonl_texts(jsonl_path: Path) -> Iterable[str]:
    """Stream NFC-normalized document texts from a JSONL file."""
    with jsonl_path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            text = row.get("text", "")
            if text:
                yield normalize_nfc(text)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def train_bpe_tokenizer(
    train_jsonl: Path,
    output_dir: Path,
    vocab_size: int = 16384,
    min_frequency: int = 2,
    length_hint: int | None = None,
) -> tuple[Tokenizer, Path]:
    """Train a Byte-level BPE tokenizer on train_jsonl and save tokenizer.json."""
    if vocab_size <= len(SPECIAL_TOKENS):
        raise ValueError(f"vocab_size must exceed {len(SPECIAL_TOKENS)}, got {vocab_size}")

    tokenizer = build_base_bpe_tokenizer()
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=list(SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tokenizer.train_from_iterator(
        iter_jsonl_texts(train_jsonl),
        trainer=trainer,
        length=length_hint,
    )
    verify_special_tokens(tokenizer)

    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_path = output_dir / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))

    meta = {
        "requested_vocab_size": vocab_size,
        "actual_vocab_size": tokenizer.get_vocab_size(),
        "min_frequency": min_frequency,
        "special_tokens": SPECIAL_TOKEN_IDS,
        "train_source": str(train_jsonl),
        "tokenizer_sha256": _sha256_file(tokenizer_path),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output_dir / "tokenizer_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return tokenizer, tokenizer_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Byte-level BPE tokenizer on train split.")
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--length-hint", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tokenizer, tok_path = train_bpe_tokenizer(
        train_jsonl=args.train_jsonl,
        output_dir=args.output_dir,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        length_hint=args.length_hint,
    )
    print(
        json.dumps(
            {
                "tokenizer_path": str(tok_path),
                "vocab_size": tokenizer.get_vocab_size(),
                "special_tokens": SPECIAL_TOKEN_IDS,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
