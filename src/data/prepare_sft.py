"""Download, clean, filter (<256 tokens), deduplicate, and audit Vietnamese SFT datasets."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
import re
import sys
from typing import Iterable, Sequence

from src.data.clean import is_vietnamese_quality_ok, normalize_nfc, strip_control_and_normalize_whitespace
from src.tokenizer.bpe import EOS_TOKEN_ID, load_bpe_tokenizer
from src.train.sft_data import clean_optional_field, format_sft_prompt

_PLACEHOLDER_RE = re.compile(
    r"\{\{.*?\}\}|\[(?:điền|nhập|tên|insert|your|tên của bạn)[^\]]*\]|<placeholder>",
    re.IGNORECASE,
)
_AI_REFUSAL_LEAK_RE = re.compile(
    r"\b(?:openai|chatgpt|gpt-3|gpt-4|as an ai|tôi là (?:một )?mô hình ngôn ngữ)\b",
    re.IGNORECASE,
)
_ATTACHMENT_RE = re.compile(
    r"\(\s*(?:file|tệp|hình|ảnh)\s+đính kèm\s*\)|hình ảnh đính kèm|tệp đính kèm|xem (?:hình|ảnh) (?:bên dưới|trên)",
    re.IGNORECASE,
)
_MISSING_CONTEXT_RE = re.compile(
    r"(?:đoạn văn (?:sau|dưới đây|trên)|văn bản (?:sau|dưới đây)|bảng (?:sau|dưới đây)|"
    r"hình ảnh trên|dữ liệu đầu vào sau|hai số nguyên đầu vào|phần tử trong danh sách|"
    r"các số sau đây|chuỗi đầu vào)",
    re.IGNORECASE,
)
_NO_INPUT_NEEDED_RE = re.compile(
    r"không cần (?:cung cấp )?đầu vào|đầu vào[^.]{0,30}không cần thiết",
    re.IGNORECASE,
)
_DANGLING_END_RE = re.compile(r"[,;(<\\]$")


@dataclass(frozen=True)
class SFTFilterConfig:
    """Thresholds for filtering Vietnamese SFT pairs."""

    max_tokens: int = 256
    min_instruction_chars: int = 6
    min_output_chars: int = 10
    min_response_tokens: int = 4
    min_alpha_ratio: float = 0.50
    min_vi_diacritic_ratio: float = 0.03
    val_size: int = 200
    target_train_size: int = 4000
    seed: int = 42


@dataclass
class SFTCleanStats:
    """Observed counters emitted by SFT filtering."""

    raw_samples: int = 0
    kept_before_cap: int = 0
    dropped_empty_or_short: int = 0
    dropped_placeholder_or_ai_leak: int = 0
    dropped_attachment_ref: int = 0
    dropped_missing_context: int = 0
    dropped_unbalanced_or_dangling: int = 0
    dropped_non_vietnamese: int = 0
    dropped_too_long_tokens: int = 0
    dropped_short_response_tokens: int = 0
    dropped_duplicate_prompt: int = 0
    train_samples: int = 0
    val_samples: int = 0

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def _prompt_hash(instruction: str, input_text: str) -> str:
    canonical = f"{normalize_nfc(instruction).strip()}\n{clean_optional_field(input_text)}".lower()
    canonical = re.sub(r"\s+", " ", canonical).strip()
    return hashlib.sha1(canonical.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_checksums(directory: Path, filenames: Sequence[str]) -> Path:
    lines = [f"{_sha256_file(directory / name)}  {name}" for name in filenames if (directory / name).exists()]
    out = directory / "CHECKSUMS.sha256"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def has_missing_input_reference(instruction: str, input_text: str) -> bool:
    """Return True if instruction refers to absent input without providing data inline."""
    if input_text:
        return False
    if _NO_INPUT_NEEDED_RE.search(instruction):
        return False
    if not _MISSING_CONTEXT_RE.search(instruction):
        return False
    # If instruction provides inline data after ':' or inside brackets/quotes with multiple lines, allow it.
    has_inline_data = (":" in instruction and len(instruction.split(":", 1)[1].strip()) >= 4) or (
        "[" in instruction and "]" in instruction
    )
    return not has_inline_data


def has_unbalanced_or_dangling_format(text: str) -> bool:
    """Detect odd quote counts, unbalanced parentheses, or truncated output endings."""
    stripped = text.strip()
    if not stripped:
        return True
    if stripped.count('"') % 2 != 0:
        return True
    if stripped.count("(") != stripped.count(")"):
        return True
    if _DANGLING_END_RE.search(stripped):
        return True
    return False


def audit_sft_jsonl(jsonl_path: Path) -> dict[str, int]:
    """Compute objective quality indicators on an exported SFT JSONL split."""
    with jsonl_path.open("r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    seen_prompts: set[str] = set()
    dup_prompts = 0
    unbalanced_quotes = 0
    unbalanced_parens = 0
    attachment_refs = 0
    missing_context = 0
    dangling_endings = 0
    ai_leaks = 0
    empty_parens = 0

    for row in rows:
        inst = str(row.get("instruction") or "")
        inp = clean_optional_field(row.get("input"))
        out = str(row.get("output") or "")
        combined = f"{inst}\n{inp}\n{out}"

        p_hash = _prompt_hash(inst, inp)
        if p_hash in seen_prompts:
            dup_prompts += 1
        seen_prompts.add(p_hash)

        if out.count('"') % 2 != 0:
            unbalanced_quotes += 1
        if out.count("(") != out.count(")"):
            unbalanced_parens += 1
        if _ATTACHMENT_RE.search(combined):
            attachment_refs += 1
        if has_missing_input_reference(inst, inp):
            missing_context += 1
        if _DANGLING_END_RE.search(out.strip()):
            dangling_endings += 1
        if _PLACEHOLDER_RE.search(combined) or _AI_REFUSAL_LEAK_RE.search(combined):
            ai_leaks += 1
        if "()" in combined:
            empty_parens += 1

    return {
        "total_samples": len(rows),
        "duplicate_prompts": dup_prompts,
        "unbalanced_quotes": unbalanced_quotes,
        "unbalanced_parens": unbalanced_parens,
        "attachment_refs": attachment_refs,
        "missing_context_suspects": missing_context,
        "dangling_endings": dangling_endings,
        "placeholder_or_ai_leaks": ai_leaks,
        "empty_parens": empty_parens,
    }


def iter_sft_rows(
    dataset_name: str | None = None,
    input_jsonl: Path | None = None,
    split: str = "train",
) -> Iterable[dict]:
    """Stream raw SFT dicts from a local JSONL file or Hugging Face dataset."""
    if input_jsonl is not None:
        with input_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    yield json.loads(s)
        return

    if not dataset_name:
        raise ValueError("Provide either dataset_name or input_jsonl.")

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Missing optional dependency 'datasets'. Install with: python -m pip install datasets"
        ) from exc

    ds = load_dataset(dataset_name, split=split)
    for row in ds:
        yield dict(row)


def prepare_sft_dataset(
    tokenizer_path: Path,
    output_dir: Path,
    dataset_name: str | None = "bkai-foundation-models/vi-alpaca",
    input_jsonl: Path | None = None,
    config: SFTFilterConfig | None = None,
) -> dict:
    """Clean, filter (< max_tokens), deduplicate, split, and audit SFT train + val."""
    cfg = config or SFTFilterConfig()
    tokenizer = load_bpe_tokenizer(tokenizer_path)
    stats = SFTCleanStats()

    seen_hashes: set[str] = set()
    clean_rows: list[dict] = []
    source_label = str(input_jsonl) if input_jsonl is not None else str(dataset_name)

    for idx, row in enumerate(iter_sft_rows(dataset_name=dataset_name, input_jsonl=input_jsonl)):
        stats.raw_samples += 1
        inst = strip_control_and_normalize_whitespace(str(row.get("instruction") or ""))
        inp = strip_control_and_normalize_whitespace(clean_optional_field(row.get("input")))
        out = strip_control_and_normalize_whitespace(str(row.get("output") or ""))

        if len(inst) < cfg.min_instruction_chars or len(out) < cfg.min_output_chars:
            stats.dropped_empty_or_short += 1
            continue

        combined = f"{inst}\n{inp}\n{out}"
        if _PLACEHOLDER_RE.search(combined) or _AI_REFUSAL_LEAK_RE.search(combined):
            stats.dropped_placeholder_or_ai_leak += 1
            continue

        if _ATTACHMENT_RE.search(combined):
            stats.dropped_attachment_ref += 1
            continue

        if has_missing_input_reference(inst, inp):
            stats.dropped_missing_context += 1
            continue

        if has_unbalanced_or_dangling_format(out):
            stats.dropped_unbalanced_or_dangling += 1
            continue

        if not (
            is_vietnamese_quality_ok(inst, cfg.min_alpha_ratio, cfg.min_vi_diacritic_ratio)
            and is_vietnamese_quality_ok(out, cfg.min_alpha_ratio, cfg.min_vi_diacritic_ratio)
        ):
            stats.dropped_non_vietnamese += 1
            continue

        p_hash = _prompt_hash(inst, inp)
        if p_hash in seen_hashes:
            stats.dropped_duplicate_prompt += 1
            continue

        prompt_ids = tokenizer.encode(format_sft_prompt(inst, inp)).ids
        resp_ids = tokenizer.encode(out).ids + [EOS_TOKEN_ID]
        total_tokens = len(prompt_ids) + len(resp_ids)

        if len(resp_ids) < cfg.min_response_tokens:
            stats.dropped_short_response_tokens += 1
            continue
        if total_tokens >= cfg.max_tokens:
            stats.dropped_too_long_tokens += 1
            continue

        seen_hashes.add(p_hash)
        clean_rows.append(
            {
                "id": f"sft_{idx}",
                "source": source_label,
                "instruction": inst,
                "input": inp,
                "output": out,
                "prompt_tokens": len(prompt_ids),
                "total_tokens": total_tokens,
            }
        )

    stats.kept_before_cap = len(clean_rows)
    if len(clean_rows) <= cfg.val_size:
        raise ValueError(
            f"Not enough clean SFT samples ({len(clean_rows)}) to hold out {cfg.val_size} val rows."
        )

    rng = random.Random(cfg.seed)
    rng.shuffle(clean_rows)

    val_rows = clean_rows[: cfg.val_size]
    remaining = clean_rows[cfg.val_size :]
    train_rows = remaining[: cfg.target_train_size]

    stats.val_samples = len(val_rows)
    stats.train_samples = len(train_rows)

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_splits: dict[str, dict] = {}
    for split_name, rows in (("sft_train", train_rows), ("sft_val", val_rows)):
        out_path = output_dir / f"{split_name}.jsonl"
        with out_path.open("w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        lengths = [r["total_tokens"] for r in rows]
        summary_splits[split_name] = {
            "file": out_path.name,
            "num_samples": len(rows),
            "min_tokens": min(lengths) if lengths else 0,
            "max_tokens": max(lengths) if lengths else 0,
            "mean_tokens": round(sum(lengths) / len(lengths), 2) if lengths else 0.0,
            "sha256": _sha256_file(out_path),
            "quality_audit": audit_sft_jsonl(out_path),
        }

    result = {
        "source": source_label,
        "tokenizer": str(tokenizer_path),
        "filter_config": asdict(cfg),
        "stats": stats.to_dict(),
        "splits": summary_splits,
    }
    (output_dir / "sft_stats.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    _write_checksums(output_dir, ["sft_train.jsonl", "sft_val.jsonl", "sft_stats.json"])
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare cleaned Vietnamese SFT train/val JSONL.")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/sft"))
    parser.add_argument("--dataset", default="bkai-foundation-models/vi-alpaca")
    parser.add_argument("--input-jsonl", type=Path, default=None)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--val-size", type=int, default=200)
    parser.add_argument("--target-train-size", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        res = prepare_sft_dataset(
            tokenizer_path=args.tokenizer,
            output_dir=args.output_dir,
            dataset_name=args.dataset,
            input_jsonl=args.input_jsonl,
            config=SFTFilterConfig(
                max_tokens=args.max_tokens,
                val_size=args.val_size,
                target_train_size=args.target_train_size,
                seed=args.seed,
            ),
        )
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps({"stats": res["stats"], "splits": res["splits"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
