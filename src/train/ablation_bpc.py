"""Evaluate Vocab Ablation (8k vs 16k) checkpoints fairly via Bits-Per-Character (BPC)."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from src.eval.metrics import compute_bpc, compute_ppl
from src.tokenizer.bpe import load_bpe_tokenizer
from src.train.sft import _extract_logits, load_sft_model


@dataclass(frozen=True)
class AblationRunSpec:
    """Single checkpoint + dataset entry for Vocab Ablation evaluation."""

    label: str
    checkpoint_path: Path
    data_dir: Path


@dataclass(frozen=True)
class AblationEvalResult:
    """Observed validation/test BPC metrics for one vocabulary size."""

    label: str
    vocab_size: int
    total_params: int
    non_embedding_params: int
    split: str
    num_tokens_eval: int
    num_nfc_chars_eval: int
    chars_per_token: float
    avg_nll_nats: float
    ppl: float
    bpc: float
    char_count_source: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_run_spec(raw: str) -> AblationRunSpec:
    """Parse 'label::checkpoint_path::data_dir' (also accepts '|' separator for Windows paths)."""
    sep = "::" if "::" in raw else "|"
    parts = raw.split(sep)
    if len(parts) != 3:
        raise ValueError(
            f"Invalid --run spec {raw!r}. Expected 'label::checkpoint_path::data_dir'."
        )
    return AblationRunSpec(
        label=parts[0].strip(),
        checkpoint_path=Path(parts[1].strip()),
        data_dir=Path(parts[2].strip()),
    )


def _count_eval_chars(
    data_dir: Path,
    split: str,
    evaluated_tokens: np.ndarray | None,
) -> tuple[int, str]:
    """Count exact NFC characters for the evaluated split or token slice."""
    if evaluated_tokens is None:
        meta_path = data_dir / "meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            val = int(meta.get("splits", {}).get(split, {}).get("num_nfc_chars", 0))
            if val > 0:
                return val, f"meta.json:splits.{split}.num_nfc_chars"

    tok_path = data_dir / "tokenizer.json"
    if not tok_path.is_file():
        raise FileNotFoundError(f"Missing tokenizer.json in {data_dir} to decode characters for BPC.")
    tok = load_bpe_tokenizer(tok_path)

    if evaluated_tokens is None:
        bin_path = data_dir / f"{split}.bin"
        arr = np.memmap(bin_path, dtype="<u2", mode="r")
        try:
            total_chars = 0
            for start in range(0, len(arr), 8192):
                chunk = [int(t) for t in arr[start : start + 8192]]
                total_chars += len(tok.decode(chunk, skip_special_tokens=True))
        finally:
            arr._mmap.close()
            del arr
        return total_chars, f"decoded_{split}.bin"

    total_chars = 0
    for start in range(0, len(evaluated_tokens), 8192):
        chunk = [int(t) for t in evaluated_tokens[start : start + 8192]]
        total_chars += len(tok.decode(chunk, skip_special_tokens=True))
    return total_chars, "decoded_eval_slice"


@torch.no_grad()
def evaluate_ablation_run(
    spec: AblationRunSpec,
    split: str = "val",
    batch_size: int = 32,
    max_batches: int = 0,
    device: torch.device | None = None,
    use_amp: bool = True,
) -> AblationEvalResult:
    """Evaluate a checkpoint on split.bin and return tokenizer-invariant BPC."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bin_path = spec.data_dir / f"{split}.bin"
    if not bin_path.is_file():
        raise FileNotFoundError(f"Missing binary shard: {bin_path}")

    tok_path = spec.data_dir / "tokenizer.json"
    tok_vocab = load_bpe_tokenizer(tok_path).get_vocab_size() if tok_path.is_file() else 16384

    model, model_cfg = load_sft_model(
        vocab_size=tok_vocab,
        block_size=256,
        device=dev,
        checkpoint_path=spec.checkpoint_path,
    )
    model.eval()
    block_size = int(model_cfg.get("block_size", 256))
    vocab_size = int(model_cfg.get("vocab_size", tok_vocab))

    if hasattr(model, "count_parameters"):
        total_params = int(model.count_parameters(non_embedding=False))
        non_emb_params = int(model.count_parameters(non_embedding=True))
    else:
        total_params = sum(p.numel() for p in model.parameters())
        non_emb_params = total_params

    amp_enabled = bool(use_amp and dev.type == "cuda")
    data = np.memmap(bin_path, dtype="<u2", mode="r")
    total_nll_nats = 0.0
    total_tokens = 0
    evaluated_end = 0

    try:
        n_tokens = len(data)
        if n_tokens <= block_size:
            raise ValueError(f"{bin_path} has only {n_tokens} tokens, need > block_size={block_size}.")

        starts = np.arange(0, n_tokens - block_size, block_size, dtype=np.int64)
        batches = [starts[i : i + batch_size] for i in range(0, len(starts), batch_size)]
        if max_batches > 0:
            batches = batches[:max_batches]

        offsets = np.arange(block_size + 1, dtype=np.int64)
        for batch_starts in batches:
            chunk = np.asarray(data[batch_starts[:, None] + offsets[None, :]], dtype=np.int64)
            x = torch.from_numpy(np.ascontiguousarray(chunk[:, :-1])).to(dev, dtype=torch.long)
            y = torch.from_numpy(np.ascontiguousarray(chunk[:, 1:])).to(dev, dtype=torch.long)

            with torch.amp.autocast(device_type=dev.type, enabled=amp_enabled):
                logits = _extract_logits(model(x))
                loss_sum = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    y.reshape(-1),
                    reduction="sum",
                )
            total_nll_nats += float(loss_sum.item())
            total_tokens += int(y.numel())
            evaluated_end = int(batch_starts[-1]) + block_size + 1

        if max_batches == 0 and evaluated_end < n_tokens:
            # Include the final partial window when scoring the full split.
            tail = torch.from_numpy(
                np.array(data[evaluated_end - 1 :], dtype=np.int64)
            ).unsqueeze(0).to(dev)
            x, y = tail[:, :-1], tail[:, 1:]
            with torch.amp.autocast(device_type=dev.type, enabled=amp_enabled):
                logits = _extract_logits(model(x))
                tail_loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="sum")
            total_nll_nats += float(tail_loss.item())
            total_tokens += y.numel()

        slice_arr = np.array(data[:evaluated_end], dtype=np.uint16) if max_batches > 0 else None
    finally:
        data._mmap.close()
        del data

    total_chars, char_src = _count_eval_chars(spec.data_dir, split=split, evaluated_tokens=slice_arr)
    avg_nll = total_nll_nats / total_tokens
    bpc = compute_bpc(total_nll_nats, total_chars)
    ppl = compute_ppl(avg_nll)
    chars_per_tok = total_chars / total_tokens

    return AblationEvalResult(
        label=spec.label,
        vocab_size=vocab_size,
        total_params=total_params,
        non_embedding_params=non_emb_params,
        split=split,
        num_tokens_eval=total_tokens,
        num_nfc_chars_eval=total_chars,
        chars_per_token=round(chars_per_tok, 6),
        avg_nll_nats=round(avg_nll, 6),
        ppl=round(ppl, 6),
        bpc=round(bpc, 6),
        char_count_source=char_src,
    )


def evaluate_ablation_suite(
    specs: Sequence[AblationRunSpec],
    output_json: Path,
    split: str = "val",
    batch_size: int = 32,
    max_batches: int = 0,
    device: torch.device | None = None,
    use_amp: bool = True,
) -> list[dict[str, Any]]:
    """Run BPC evaluation across multiple vocab checkpoints and save JSON report."""
    results = [
        evaluate_ablation_run(
            spec,
            split=split,
            batch_size=batch_size,
            max_batches=max_batches,
            device=device,
            use_amp=use_amp,
        ).to_dict()
        for spec in specs
    ]
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps({"split": split, "results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return results


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare Vocab Ablation (8k vs 16k) checkpoints using BPC."
    )
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        help="Run spec formatted as 'label::checkpoint_path::data_dir'. Pass twice for 8k and 16k.",
    )
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--output-json", type=Path, default=Path("runs/ablation_bpc.json"))
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    specs = [parse_run_spec(r) for r in args.run]
    results = evaluate_ablation_suite(
        specs=specs,
        output_json=args.output_json,
        split=args.split,
        batch_size=args.batch_size,
        max_batches=args.max_batches,
        use_amp=not args.no_amp,
    )
    print(json.dumps({"split": args.split, "results": results}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
