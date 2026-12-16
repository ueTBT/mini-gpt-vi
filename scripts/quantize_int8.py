"""Lượng tử hóa INT8 CPU qua ``torchao``, kiểm chứng Safetensors FP32 và đánh giá đối chứng."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serving.quantization import (
    load_quantized_int8,
    quantize_gpt_int8,
    save_quantized_int8,
)
from src.models.gpt import load_gpt_from_checkpoint, load_pretrained, save_pretrained


def _dir_size_mb(path: Path) -> float:
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024 * 1024), 2)


def _measure_decode_tok_s(model: Any, vocab_size: int, max_new_tokens: int = 48) -> float:
    prompt = torch.randint(10, min(vocab_size, 500), (1, 16), dtype=torch.long)
    with torch.inference_mode():
        _ = model.generate(prompt, max_new_tokens=4, temperature=0.0, use_cache=True)
        times: list[float] = []
        for _ in range(5):
            t0 = time.perf_counter()
            out = model.generate(
                prompt, max_new_tokens=max_new_tokens, temperature=0.0, use_cache=True
            )
            dt = max(time.perf_counter() - t0, 1e-6)
            times.append(int(out.size(1) - prompt.size(1)) / dt)
    return round(sum(times) / len(times), 2)


def _evaluate_test_bin_perplexity(
    model: Any,
    bin_path: Path,
    *,
    max_batches: int = 32,
    batch_size: int = 8,
) -> float:
    """Tính perplexity trên tệp nhị phân ``test.bin`` thật (không sinh dữ liệu giả)."""
    tokens = np.memmap(bin_path, dtype=np.uint16, mode="r")
    seq_len = int(model.config.block_size)
    stride = seq_len
    n_tokens = len(tokens)
    if n_tokens <= seq_len + 1:
        raise ValueError(f"Tệp {bin_path} quá ngắn ({n_tokens} token) cho block_size={seq_len}.")

    starts = list(range(0, n_tokens - seq_len - 1, stride))[: max_batches * batch_size]
    loss_sum = 0.0
    tok_count = 0
    with torch.inference_mode():
        for i in range(0, len(starts), batch_size):
            batch_starts = starts[i : i + batch_size]
            x_rows = [torch.from_numpy(tokens[s : s + seq_len].astype(np.int64)) for s in batch_starts]
            y_rows = [
                torch.from_numpy(tokens[s + 1 : s + 1 + seq_len].astype(np.int64))
                for s in batch_starts
            ]
            xb = torch.stack(x_rows)
            yb = torch.stack(y_rows)
            logits, _ = model(xb)
            batch_loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                yb.reshape(-1),
                reduction="sum",
            )
            loss_sum += float(batch_loss.item())
            tok_count += int(yb.numel())

    mean_loss = loss_sum / max(1, tok_count)
    return round(math.exp(mean_loss), 4)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Kiểm chứng Safetensors FP32 và lượng tử hóa INT8 bằng torchao."
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/export_sft"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/export_sft_int8"))
    parser.add_argument(
        "--mode",
        choices=("int8_weight_only", "int8_dynamic"),
        default="int8_weight_only",
    )
    parser.add_argument("--test-bin", type=Path, default=Path("data/bin/test.bin"))
    parser.add_argument("--output-json", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    os.chdir(REPO_ROOT)

    proc = psutil.Process(os.getpid())
    fp32_model = load_gpt_from_checkpoint(args.checkpoint, map_location="cpu", allow_unsafe_pickle=True)
    fp32_model.eval()
    rss_fp32_mb = round(proc.memory_info().rss / (1024 * 1024), 2)

    # 1. Xác minh Safetensors FP32 round-trip parity <= 1e-6
    fp32_verify_dir = args.output_dir.parent / "_tmp_fp32_verify"
    save_pretrained(fp32_model, fp32_verify_dir)
    reloaded_fp32 = load_pretrained(fp32_verify_dir, map_location="cpu")
    reloaded_fp32.eval()
    probe_ids = torch.randint(0, fp32_model.config.vocab_size, (1, 16))
    with torch.inference_mode():
        logits_orig, _ = fp32_model(probe_ids)
        logits_st, _ = reloaded_fp32(probe_ids)
        fp32_safetensors_diff = float((logits_orig - logits_st).abs().max().item())
    fp32_size_mb = (
        round((args.checkpoint / "model.safetensors").stat().st_size / (1024 * 1024), 2)
        if (args.checkpoint / "model.safetensors").is_file()
        else round(args.checkpoint.stat().st_size / (1024 * 1024), 2)
    )
    for p in sorted(fp32_verify_dir.rglob("*"), reverse=True):
        if p.is_file():
            p.unlink()
    fp32_verify_dir.rmdir()

    fp32_tok_s = _measure_decode_tok_s(fp32_model, fp32_model.config.vocab_size)

    # 2. Lượng tử hóa INT8 bằng torchao và kiểm chứng nạp lại
    int8_model = quantize_gpt_int8(fp32_model, mode=args.mode, inplace=False)
    save_quantized_int8(int8_model, args.output_dir, mode=args.mode)
    reloaded_int8, meta = load_quantized_int8(args.output_dir, map_location="cpu")
    rss_int8_mb = round(proc.memory_info().rss / (1024 * 1024), 2)
    int8_dir_mb = _dir_size_mb(args.output_dir)

    with torch.inference_mode():
        logits_q, _ = int8_model(probe_ids)
        logits_q_reload, _ = reloaded_int8(probe_ids)
        int8_vs_fp32_max_diff = round(float((logits_orig - logits_q).abs().max().item()), 6)
        int8_reload_max_diff = round(float((logits_q - logits_q_reload).abs().max().item()), 6)

    int8_tok_s = _measure_decode_tok_s(reloaded_int8, reloaded_int8.config.vocab_size)

    ppl_report: dict[str, Any]
    if args.test_bin.is_file():
        ppl_fp32 = _evaluate_test_bin_perplexity(fp32_model, args.test_bin)
        ppl_int8 = _evaluate_test_bin_perplexity(reloaded_int8, args.test_bin)
        rel_pct = round(((ppl_int8 - ppl_fp32) / max(ppl_fp32, 1e-6)) * 100.0, 3)
        ppl_report = {
            "status": "evaluated",
            "test_bin": str(args.test_bin),
            "fp32_ppl": ppl_fp32,
            "int8_ppl": ppl_int8,
            "relative_delta_pct": rel_pct,
            "within_2pct_threshold": rel_pct <= 2.0,
        }
    else:
        ppl_report = {
            "status": "chưa chạy (thiếu data/bin/test.bin)",
            "test_bin": str(args.test_bin),
            "command_hint": (
                f"python scripts/quantize_int8.py --checkpoint {args.checkpoint} "
                f"--output-dir {args.output_dir} --mode {args.mode} --test-bin <path_to_test.bin>"
            ),
        }

    report: dict[str, Any] = {
        "mode": args.mode,
        "torchao_version": meta.get("torchao_version"),
        "fp32_safetensors_max_abs_diff": fp32_safetensors_diff,
        "fp32_safetensors_parity_ok": fp32_safetensors_diff <= 1e-6,
        "fp32_file_mb": fp32_size_mb,
        "int8_dir_mb": int8_dir_mb,
        "fp32_tok_s": fp32_tok_s,
        "int8_tok_s": int8_tok_s,
        "rss_after_fp32_mb": rss_fp32_mb,
        "rss_with_int8_process_mb": rss_int8_mb,
        "int8_vs_fp32_logits_max_diff": int8_vs_fp32_max_diff,
        "int8_reload_max_diff": int8_reload_max_diff,
        "perplexity": ppl_report,
    }

    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
