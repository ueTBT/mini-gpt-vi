"""Pipeline căn chỉnh sở thích ORPO (Odds Ratio Preference Optimization) không cần Reference Model.

Thiết kế riêng cho 1 GPU Kaggle T4 (16GB VRAM) dùng ``torch.amp.autocast("cuda", fp16) + GradScaler``
(tuyệt đối không dùng ``bf16`` trên T4). Tuân thủ chính sách Zero-Fabrication & Anti-Leakage:
- Ném ``FileNotFoundError`` nếu thiếu bộ dữ liệu preference JSONL thật, checkpoint SFT hoặc tokenizer.
- Kiểm tra rò rỉ bắt buộc với 50 prompt chuẩn trong ``src/eval/eval_prompts.json`` trước khi train.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

try:
    from src.models.gpt import GPT, load_gpt_from_checkpoint, save_pretrained
    from src.tokenizer.bpe import EOS_TOKEN_ID, PAD_TOKEN_ID
    from src.train.sft_data import IGNORE_INDEX, format_sft_prompt
    from src.train.train_lm import (
        _make_grad_scaler,
        configure_optimizer,
        get_lr,
        save_checkpoint_atomic,
        set_seed,
        strip_state_dict_prefixes,
    )
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.models.gpt import GPT, load_gpt_from_checkpoint, save_pretrained
    from src.tokenizer.bpe import EOS_TOKEN_ID, PAD_TOKEN_ID
    from src.train.sft_data import IGNORE_INDEX, format_sft_prompt
    from src.train.train_lm import (
        _make_grad_scaler,
        configure_optimizer,
        get_lr,
        save_checkpoint_atomic,
        set_seed,
        strip_state_dict_prefixes,
    )

DEFAULT_EVAL_PROMPTS_PATH = Path("src/eval/eval_prompts.json")
_WORD_RE = re.compile(r"\w+", flags=re.UNICODE)


@dataclass(frozen=True)
class PreferencePair:
    """Một cặp phản hồi ``(chosen, rejected)`` gắn với prompt gốc."""

    prompt: str
    chosen: str
    rejected: str
    input_text: str = ""
    source: str = ""
    is_synthetic: bool = False


@dataclass(frozen=True)
class EncodedPreferencePair:
    """Cặp chuỗi đã tokenize và gán nhãn mask ``-100`` cho phần prompt."""

    chosen_ids: list[int]
    chosen_labels: list[int]
    rejected_ids: list[int]
    rejected_labels: list[int]


def _normalize_text(text: str) -> str:
    """Chuẩn hóa NFC, chữ thường và khoảng trắng để đối chiếu rò rỉ dữ liệu."""
    collapsed = " ".join(unicodedata.normalize("NFC", text).lower().strip().split())
    return collapsed


def _token_set(norm_text: str) -> set[str]:
    return set(_WORD_RE.findall(norm_text))


def load_preference_pairs(jsonl_path: Path) -> list[PreferencePair]:
    """Đọc tệp preference JSONL (``prompt``, ``chosen``, ``rejected``). Ném FileNotFoundError nếu thiếu."""
    if not jsonl_path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy bộ dữ liệu preference ORPO: '{jsonl_path}'. "
            "Theo quy tắc Zero-Fabrication, cần cung cấp bộ dữ liệu cặp (chosen, rejected) "
            "đã được duyệt nguồn gốc & giấy phép trước khi chạy ORPO."
        )

    pairs: list[PreferencePair] = []
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if not isinstance(row, dict):
                raise TypeError(f"Dòng {line_no} trong {jsonl_path} không phải JSON object.")
            prompt = str(row.get("prompt") or row.get("instruction") or "").strip()
            chosen = str(row.get("chosen", "")).strip()
            rejected = str(row.get("rejected", "")).strip()
            if not prompt or not chosen or not rejected:
                raise ValueError(
                    f"Dòng {line_no} trong {jsonl_path} thiếu trường bắt buộc prompt/chosen/rejected."
                )
            if chosen == rejected:
                continue
            pairs.append(
                PreferencePair(
                    prompt=prompt,
                    chosen=chosen,
                    rejected=rejected,
                    input_text=str(row.get("input", "")),
                    source=str(row.get("source", "")),
                    is_synthetic=bool(row.get("is_synthetic", False)),
                )
            )
    if not pairs:
        raise ValueError(f"Tệp {jsonl_path} không có cặp preference hợp lệ (chosen != rejected).")
    return pairs


def check_eval_prompt_leakage(
    records: Sequence[PreferencePair],
    eval_prompts_path: Path = DEFAULT_EVAL_PROMPTS_PATH,
    *,
    jaccard_threshold: float = 0.70,
) -> list[dict[str, Any]]:
    """Kiểm tra trùng lặp / gần trùng với 50 prompt đánh giá trong ``eval_prompts.json``."""
    if not eval_prompts_path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy bộ prompt chuẩn để kiểm tra rò rỉ: '{eval_prompts_path}'."
        )
    eval_items = json.loads(eval_prompts_path.read_text(encoding="utf-8"))
    eval_norms = [
        (int(item["id"]), _normalize_text(str(item["prompt"])), _token_set(_normalize_text(str(item["prompt"]))))
        for item in eval_items
    ]

    leaks: list[dict[str, Any]] = []
    for rec_idx, rec in enumerate(records):
        cand_norm = _normalize_text(rec.prompt)
        cand_tokens = _token_set(cand_norm)
        for pid, ev_norm, ev_tokens in eval_norms:
            reason: str | None = None
            sim = 0.0
            if cand_norm == ev_norm:
                reason = "exact_match"
                sim = 1.0
            elif len(cand_norm) >= 16 and (cand_norm in ev_norm or ev_norm in cand_norm):
                reason = "substring_match"
                sim = 1.0
            elif cand_tokens and ev_tokens:
                inter = len(cand_tokens & ev_tokens)
                union = len(cand_tokens | ev_tokens)
                sim = inter / max(1, union)
                if sim >= jaccard_threshold:
                    reason = "jaccard_near_duplicate"
            if reason is not None:
                leaks.append(
                    {
                        "record_index": rec_idx,
                        "eval_prompt_id": pid,
                        "reason": reason,
                        "similarity": round(sim, 4),
                        "train_prompt": rec.prompt,
                    }
                )
                break
    return leaks


def encode_preference_pair(
    tokenizer: Tokenizer,
    pair: PreferencePair,
    *,
    max_seq_len: int = 256,
    eos_token_id: int | None = None,
) -> EncodedPreferencePair | None:
    """Mã hóa cặp ``(chosen, rejected)`` theo đúng template SFT và mask prompt bằng ``-100``."""
    resolved_eos = (
        eos_token_id
        if eos_token_id is not None
        else (tokenizer.token_to_id("<|endoftext|>") or EOS_TOKEN_ID)
    )
    prompt_str = format_sft_prompt(pair.prompt, pair.input_text)
    prompt_ids = [int(t) for t in tokenizer.encode(prompt_str).ids]
    chosen_resp = [int(t) for t in tokenizer.encode(unicodedata.normalize("NFC", pair.chosen).strip()).ids] + [
        int(resolved_eos)
    ]
    rejected_resp = [int(t) for t in tokenizer.encode(unicodedata.normalize("NFC", pair.rejected).strip()).ids] + [
        int(resolved_eos)
    ]

    def _pack(resp_ids: list[int]) -> tuple[list[int], list[int]]:
        full_ids = (prompt_ids + resp_ids)[:max_seq_len]
        labels = ([IGNORE_INDEX] * len(prompt_ids) + resp_ids)[:max_seq_len]
        return full_ids, labels

    c_ids, c_lbl = _pack(chosen_resp)
    r_ids, r_lbl = _pack(rejected_resp)
    if not any(lbl != IGNORE_INDEX for lbl in c_lbl[1:]) or not any(
        lbl != IGNORE_INDEX for lbl in r_lbl[1:]
    ):
        return None
    return EncodedPreferencePair(
        chosen_ids=c_ids,
        chosen_labels=c_lbl,
        rejected_ids=r_ids,
        rejected_labels=r_lbl,
    )


def _collate_side(
    seqs: Sequence[list[int]],
    labels_list: Sequence[list[int]],
    pad_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(s) for s in seqs)
    bsz = len(seqs)
    x = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    y = torch.full((bsz, max_len), IGNORE_INDEX, dtype=torch.long)
    for row_idx, (seq, lbl) in enumerate(zip(seqs, labels_list, strict=True)):
        x[row_idx, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        y[row_idx, : len(lbl)] = torch.tensor(lbl, dtype=torch.long)
    return x.to(device), y.to(device)


def _sequence_avg_logp_and_nll(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tính trung bình log-xác suất và NLL chỉ trên các token không bị mask ``-100``."""
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels != IGNORE_INDEX
    safe_labels = shift_labels.masked_fill(~valid_mask, 0)

    log_probs = F.log_softmax(shift_logits, dim=-1)
    tok_logp = log_probs.gather(dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    tok_logp = tok_logp * valid_mask.float()
    counts = valid_mask.sum(dim=-1).clamp(min=1).float()
    avg_logp = tok_logp.sum(dim=-1) / counts
    nll = -avg_logp
    return avg_logp, nll


def compute_orpo_loss(
    model: GPT,
    chosen_ids: torch.Tensor,
    chosen_labels: torch.Tensor,
    rejected_ids: torch.Tensor,
    rejected_labels: torch.Tensor,
    *,
    lambda_orpo: float = 0.1,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Hàm mất mát ORPO chuẩn Hong et al. (2024) — không cần mô hình tham chiếu.

    ``L = NLL(chosen) + lambda * (-log sigmoid(log_odds(chosen) - log_odds(rejected)))``
    với ``log_odds = avg_logp - log1p(-exp(clamp_max(avg_logp, -1e-6)))``.
    """
    chosen_logits, _ = model(chosen_ids)
    rejected_logits, _ = model(rejected_ids)

    avg_logp_w, nll_w = _sequence_avg_logp_and_nll(chosen_logits, chosen_labels)
    avg_logp_l, _ = _sequence_avg_logp_and_nll(rejected_logits, rejected_labels)

    def _log_odds(avg_logp: torch.Tensor) -> torch.Tensor:
        clipped = avg_logp.clamp(max=-1e-5)
        return clipped - torch.log1p(-torch.exp(clipped))

    log_odds_ratio = _log_odds(avg_logp_w) - _log_odds(avg_logp_l)
    or_loss = -F.logsigmoid(log_odds_ratio)
    total_loss = (nll_w + float(lambda_orpo) * or_loss).mean()

    metrics = {
        "loss": float(total_loss.detach().item()),
        "nll_loss": float(nll_w.mean().detach().item()),
        "or_loss": float(or_loss.mean().detach().item()),
        "reward_acc": float((avg_logp_w > avg_logp_l).float().mean().detach().item()),
    }
    return total_loss, metrics


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Phân tích tham số dòng lệnh cho ORPO."""
    parser = argparse.ArgumentParser(description="Căn chỉnh sở thích không Reference Model bằng ORPO.")
    parser.add_argument("--preference_jsonl", type=Path, required=True, help="Tệp JSONL cặp (chosen, rejected).")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Checkpoint SFT khởi đầu (.pt hoặc thư mục safetensors).")
    parser.add_argument("--tokenizer", type=Path, default=None, help="Đường dẫn tokenizer.json.")
    parser.add_argument("--out_dir", type=Path, default=Path("checkpoints/orpo_run"), help="Thư mục lưu checkpoint ORPO.")
    parser.add_argument("--eval_prompts", type=Path, default=DEFAULT_EVAL_PROMPTS_PATH, help="Tệp 50 prompt kiểm thử rò rỉ.")
    parser.add_argument("--audit_only", action="store_true", help="Chỉ kiểm tra schema và rò rỉ dataset, chưa huấn luyện.")
    parser.add_argument("--drop_leaked", action="store_true", help="Tự động loại bỏ bản ghi trùng eval_prompts thay vì dừng lỗi.")
    parser.add_argument("--epochs", type=int, default=1, help="Số epoch ORPO.")
    parser.add_argument("--batch_size", type=int, default=4, help="Micro-batch size cặp preference.")
    parser.add_argument("--grad_accum_steps", type=int, default=4, help="Số bước tích lũy gradient.")
    parser.add_argument("--lr", type=float, default=5e-5, help="Learning rate cực đại.")
    parser.add_argument("--lambda_orpo", type=float, default=0.1, help="Trọng số hạng Odds Ratio loss.")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay.")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="Ngưỡng cắt chuẩn gradient.")
    parser.add_argument("--amp", action="store_true", help="Bật torch.amp FP16 + GradScaler trên CUDA (an toàn T4).")
    parser.add_argument("--seed", type=int, default=42, help="Seed tái lập.")
    parser.add_argument("--export_safetensors", action="store_true", help="Xuất mô hình sau ORPO sang out_dir/export_best.")
    args = parser.parse_args(argv)
    if not args.audit_only and (args.checkpoint is None or args.tokenizer is None):
        parser.error("Cần --checkpoint và --tokenizer khi chạy huấn luyện (không bật --audit_only).")
    return args


def train_orpo(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """Chạy kiểm tra rò rỉ dữ liệu và (nếu không bật --audit_only) huấn luyện ORPO."""
    args = parse_args(argv)
    set_seed(args.seed)
    pairs = load_preference_pairs(args.preference_jsonl)
    leaks = check_eval_prompt_leakage(pairs, eval_prompts_path=args.eval_prompts)
    if leaks and not args.drop_leaked:
        raise ValueError(
            f"Phát hiện {len(leaks)} mẫu trong {args.preference_jsonl} trùng/rò rỉ với {args.eval_prompts}. "
            "Loại bỏ mẫu rò rỉ trước khi train (hoặc truyền --drop_leaked)."
        )
    if leaks and args.drop_leaked:
        leaked_indices = {item["record_index"] for item in leaks}
        pairs = [p for idx, p in enumerate(pairs) if idx not in leaked_indices]
        if not pairs:
            raise ValueError("Không còn mẫu hợp lệ nào sau khi lọc rò rỉ.")

    audit_summary: dict[str, Any] = {
        "preference_jsonl": str(args.preference_jsonl),
        "total_clean_pairs": len(pairs),
        "leaks_detected": len(leaks),
        "synthetic_count": sum(1 for p in pairs if p.is_synthetic),
        "sources": sorted({p.source or "unspecified" for p in pairs}),
    }
    if args.audit_only:
        print(json.dumps(audit_summary, ensure_ascii=False, indent=2))
        return audit_summary

    assert args.checkpoint is not None and args.tokenizer is not None
    if not Path(args.tokenizer).is_file():
        raise FileNotFoundError(f"Không tìm thấy tokenizer.json thật tại '{args.tokenizer}'.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    model = load_gpt_from_checkpoint(args.checkpoint, map_location="cpu").to(device)
    eos_id = tokenizer.token_to_id("<|endoftext|>") or EOS_TOKEN_ID
    pad_id = tokenizer.token_to_id("<|pad|>") or PAD_TOKEN_ID

    encoded: list[EncodedPreferencePair] = []
    for p in pairs:
        enc = encode_preference_pair(
            tokenizer, p, max_seq_len=model.config.block_size, eos_token_id=eos_id
        )
        if enc is not None:
            encoded.append(enc)
    if not encoded:
        raise ValueError("Không có cặp preference nào còn token response sau khi mã hóa.")

    optimizer = configure_optimizer(
        model,
        lr=args.lr,
        weight_decay=args.weight_decay,
        betas=(0.9, 0.95),
        device_type=device.type,
    )
    amp_enabled = bool(args.amp and device.type == "cuda")
    scaler = _make_grad_scaler(enabled=amp_enabled)

    steps_per_epoch = max(1, math.ceil(len(encoded) / (args.batch_size * args.grad_accum_steps)))
    total_steps = steps_per_epoch * max(1, args.epochs)
    warmup_steps = max(1, int(0.05 * total_steps))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    opt_step = 0
    last_metrics: dict[str, float] = {}
    history: list[dict[str, float]] = []

    for _epoch in range(args.epochs):
        perm = torch.randperm(len(encoded)).tolist()
        for start in range(0, len(perm), args.batch_size * args.grad_accum_steps):
            lr_now = get_lr(opt_step, warmup_steps, total_steps, args.lr, 0.1 * args.lr)
            for grp in optimizer.param_groups:
                grp["lr"] = lr_now
            optimizer.zero_grad(set_to_none=True)

            chunk_indices = perm[start : start + args.batch_size * args.grad_accum_steps]
            micro_batches = [
                chunk_indices[i : i + args.batch_size]
                for i in range(0, len(chunk_indices), args.batch_size)
            ]
            step_stats = {"loss": 0.0, "nll_loss": 0.0, "or_loss": 0.0, "reward_acc": 0.0}
            for mb in micro_batches:
                items = [encoded[i] for i in mb]
                c_ids, c_lbl = _collate_side(
                    [it.chosen_ids for it in items], [it.chosen_labels for it in items], pad_id, device
                )
                r_ids, r_lbl = _collate_side(
                    [it.rejected_ids for it in items], [it.rejected_labels for it in items], pad_id, device
                )
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                    loss, m = compute_orpo_loss(
                        model, c_ids, c_lbl, r_ids, r_lbl, lambda_orpo=args.lambda_orpo
                    )
                    scaled = loss / float(len(micro_batches))
                if amp_enabled:
                    scaler.scale(scaled).backward()
                else:
                    scaled.backward()
                for key in step_stats:
                    step_stats[key] += m[key] / float(len(micro_batches))

            if amp_enabled:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            if amp_enabled:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            opt_step += 1
            last_metrics = {k: round(v, 4) for k, v in step_stats.items()}
            history.append({"step": float(opt_step), **last_metrics})

    save_checkpoint_atomic(
        args.out_dir / "ckpt_orpo_latest.pt",
        {
            "config": model.config.to_dict(),
            "model_state_dict": strip_state_dict_prefixes(model.state_dict()),
            "step": opt_step,
            "orpo_metrics": last_metrics,
        },
    )
    export_dir: str | None = None
    if args.export_safetensors:
        export_dir = str(
            save_pretrained(
                model,
                args.out_dir / "export_best",
                extra_metadata={"orpo": True, "orpo_metrics": last_metrics},
            )
        )

    summary = {
        **audit_summary,
        "completed_steps": opt_step,
        "last_metrics": last_metrics,
        "history": history,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "export_dir": export_dir,
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
    }
    (args.out_dir / "orpo_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    _ = os.environ.get("PYTHONUTF8")
    train_orpo()
