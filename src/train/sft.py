"""Instruction-Tuning (SFT) trainer with -100 User/pad loss masking.

Supports loading Member B's GPT checkpoint/module via `--model-import` (or compatible
checkpoint keys), plus a built-in reference GPT for CPU smoke tests and unit tests.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, fields
import importlib
import json
import math
from pathlib import Path
import random
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.tokenizer.bpe import EOS_TOKEN_ID, PAD_TOKEN_ID, load_bpe_tokenizer
from src.train.sft_data import IGNORE_INDEX, SFTDataset, collate_sft_batch


@dataclass(frozen=True)
class ReferenceGPTConfig:
    """Minimal causal GPT config used for standalone CPU smoke tests and testing."""

    vocab_size: int = 16384
    block_size: int = 256
    n_layer: int = 4
    n_head: int = 4
    d_model: int = 128
    dropout: float = 0.0


class _CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ReferenceGPTConfig) -> None:
        super().__init__()
        if cfg.d_model % cfg.n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        self.n_head = cfg.n_head
        self.head_dim = cfg.d_model // cfg.n_head
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        q, k, v = self.qkv(x).split(dim, dim=-1)
        q = q.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.dropout.p if self.training else 0.0,
            is_causal=True,
        )
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return self.dropout(self.proj(out))


class _TransformerBlock(nn.Module):
    def __init__(self, cfg: ReferenceGPTConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = _CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, 4 * cfg.d_model, bias=False),
            nn.GELU(),
            nn.Linear(4 * cfg.d_model, cfg.d_model, bias=False),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class ReferenceMiniGPT(nn.Module):
    """Lightweight GPT reference model with weight tying for SFT verification."""

    def __init__(self, cfg: ReferenceGPTConfig) -> None:
        super().__init__()
        self.config = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.wpe = nn.Embedding(cfg.block_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([_TransformerBlock(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        _, seq_len = idx.shape
        if seq_len > self.config.block_size:
            raise ValueError(f"Sequence length {seq_len} exceeds block_size {self.config.block_size}")
        pos = torch.arange(0, seq_len, device=idx.device, dtype=torch.long)
        x = self.drop(self.wte(idx) + self.wpe(pos))
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.ln_f(x))


def set_seed(seed: int) -> None:
    """Fix random seeds for reproducible SFT runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _extract_logits(model_output: Any) -> torch.Tensor:
    if isinstance(model_output, torch.Tensor):
        return model_output
    if isinstance(model_output, tuple):
        return model_output[0]
    if hasattr(model_output, "logits"):
        return model_output.logits
    raise TypeError(f"Unsupported model output type: {type(model_output)!r}")


def _resolve_callable(import_path: str) -> Callable[..., Any]:
    if ":" not in import_path:
        raise ValueError(f"Expected 'module.path:attr' format, got {import_path!r}")
    mod_name, attr_path = import_path.split(":", 1)
    obj: Any = importlib.import_module(mod_name)
    for attr in attr_path.split("."):
        obj = getattr(obj, attr)
    return obj


def _strip_state_dict_prefixes(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Strip DDP ('module.') and torch.compile ('_orig_mod.') prefixes cleanly."""
    cleaned: dict[str, Any] = {}
    for key, value in state_dict.items():
        new_key = key
        while new_key.startswith(("module.", "_orig_mod.")):
            if new_key.startswith("module."):
                new_key = new_key[len("module.") :]
            elif new_key.startswith("_orig_mod."):
                new_key = new_key[len("_orig_mod.") :]
        cleaned[new_key] = value
    return cleaned


def _extract_state_dict(payload: Any) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    if isinstance(payload, dict):
        for key in ("model_state_dict", "model", "state_dict"):
            if key in payload and isinstance(payload[key], dict):
                cfg = payload.get("model_config") or payload.get("config") or {}
                return _strip_state_dict_prefixes(payload[key]), cfg if isinstance(cfg, dict) else {}
        if all(isinstance(v, torch.Tensor) for v in payload.values()):
            return _strip_state_dict_prefixes(payload), {}
    raise ValueError("Unrecognized checkpoint format; expected state dict or dict with model_state_dict.")


def _is_member_b_gpt_checkpoint(state_dict: dict[str, torch.Tensor], ckpt_cfg: dict[str, Any]) -> bool:
    return (
        "n_embd" in ckpt_cfg
        or "norm_style" in ckpt_cfg
        or any(k.startswith("blocks.0.ln_1.") or k.startswith("blocks.0.attn.c_attn.") for k in state_dict)
    )


def load_sft_model(
    vocab_size: int,
    block_size: int,
    device: torch.device,
    checkpoint_path: Path | None = None,
    model_import: str | None = None,
    ref_n_layer: int = 4,
    ref_n_head: int = 4,
    ref_d_model: int = 128,
    ref_dropout: float = 0.0,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load Member B's GPT checkpoint/module or fall back to ReferenceMiniGPT."""
    if model_import is not None:
        factory = _resolve_callable(model_import)
        if checkpoint_path is not None:
            model = factory(checkpoint_path=checkpoint_path, map_location=device)
        else:
            model = factory()
        model.to(device)
        return model, {"model_import": model_import}

    if checkpoint_path is not None:
        payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
        state_dict, ckpt_cfg = _extract_state_dict(payload)
        if _is_member_b_gpt_checkpoint(state_dict, ckpt_cfg):
            from src.models.gpt import GPT, GPTConfig

            valid_keys = {f.name for f in fields(GPTConfig)}
            filtered_cfg = {k: v for k, v in ckpt_cfg.items() if k in valid_keys}
            filtered_cfg.setdefault("vocab_size", vocab_size)
            filtered_cfg.setdefault("block_size", block_size)
            gpt_cfg = GPTConfig(**filtered_cfg)
            model = GPT(gpt_cfg).to(device)
            model.load_state_dict(state_dict, strict=True)
            return model, gpt_cfg.to_dict()

        cfg = ReferenceGPTConfig(
            vocab_size=int(ckpt_cfg.get("vocab_size", vocab_size)),
            block_size=int(ckpt_cfg.get("block_size", block_size)),
            n_layer=int(ckpt_cfg.get("n_layer", ref_n_layer)),
            n_head=int(ckpt_cfg.get("n_head", ref_n_head)),
            d_model=int(ckpt_cfg.get("d_model", ref_d_model)),
            dropout=float(ckpt_cfg.get("dropout", ref_dropout)),
        )
        model = ReferenceMiniGPT(cfg).to(device)
        model.load_state_dict(state_dict, strict=True)
        return model, asdict(cfg)

    cfg = ReferenceGPTConfig(
        vocab_size=vocab_size,
        block_size=block_size,
        n_layer=ref_n_layer,
        n_head=ref_n_head,
        d_model=ref_d_model,
        dropout=ref_dropout,
    )
    return ReferenceMiniGPT(cfg).to(device), asdict(cfg)


@torch.no_grad()
def evaluate_sft(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    use_amp: bool = False,
) -> float:
    """Compute exact token-weighted Cross-Entropy loss on supervised SFT tokens."""
    model.eval()
    total_nll = 0.0
    total_tokens = 0
    amp_enabled = use_amp and device.type == "cuda"

    for batch in val_loader:
        x = batch["x"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = _extract_logits(model(x))
            loss_sum = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                y.reshape(-1),
                ignore_index=IGNORE_INDEX,
                reduction="sum",
            )
        valid = int((y != IGNORE_INDEX).sum().item())
        total_nll += float(loss_sum.item())
        total_tokens += valid

    model.train()
    if total_tokens == 0:
        return float("nan")
    return total_nll / total_tokens


@dataclass(frozen=True)
class SFTTrainConfig:
    """Hyperparameters and paths for SFT training."""

    train_jsonl: Path
    val_jsonl: Path
    tokenizer_path: Path
    output_dir: Path
    checkpoint_path: Path | None = None
    resume_path: Path | None = None
    model_import: str | None = None
    block_size: int = 256
    batch_size: int = 16
    grad_accum_steps: int = 1
    epochs: int = 3
    lr: float = 3e-5
    min_lr_ratio: float = 0.1
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    eval_interval: int = 50
    max_steps: int | None = None
    seed: int = 42
    use_amp: bool = True
    ref_n_layer: int = 4
    ref_n_head: int = 4
    ref_d_model: int = 128
    ref_dropout: float = 0.0


def _cosine_lr(step: int, total_steps: int, base_lr: float, min_lr: float, warmup_steps: int) -> float:
    if total_steps <= 1:
        return base_lr
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    progress = min(1.0, max(0.0, (step - warmup_steps) / max(1, total_steps - warmup_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * cosine


def _save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    global_step: int,
    best_val_loss: float,
    model_cfg: dict[str, Any],
    train_cfg: SFTTrainConfig,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    payload = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "global_step": global_step,
        "best_val_loss": best_val_loss,
        "model_config": model_cfg,
        "sft_config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(train_cfg).items()},
    }
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def run_sft(cfg: SFTTrainConfig, device: torch.device | None = None) -> dict[str, Any]:
    """Run SFT training with -100 loss masking, validation, and checkpointing."""
    set_seed(cfg.seed)
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_bpe_tokenizer(cfg.tokenizer_path)

    train_ds = SFTDataset(cfg.train_jsonl, tokenizer=tokenizer, max_seq_len=cfg.block_size)
    val_ds = SFTDataset(cfg.val_jsonl, tokenizer=tokenizer, max_seq_len=cfg.block_size)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError(f"Empty SFT dataset: train={len(train_ds)}, val={len(val_ds)}")

    g = torch.Generator().manual_seed(cfg.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=g,
        collate_fn=collate_sft_batch,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        collate_fn=collate_sft_batch,
    )

    model, model_cfg = load_sft_model(
        vocab_size=tokenizer.get_vocab_size(),
        block_size=cfg.block_size,
        device=dev,
        checkpoint_path=cfg.resume_path or cfg.checkpoint_path,
        model_import=cfg.model_import,
        ref_n_layer=cfg.ref_n_layer,
        ref_n_head=cfg.ref_n_head,
        ref_d_model=cfg.ref_d_model,
        ref_dropout=cfg.ref_dropout,
    )

    decay_params = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    nodecay_params = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": cfg.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=cfg.lr,
        betas=(0.9, 0.95),
    )

    start_epoch = 0
    global_step = 0
    best_val_loss = float("inf")
    if cfg.resume_path is not None:
        resume_payload = torch.load(cfg.resume_path, map_location=dev, weights_only=False)
        if "optimizer_state_dict" in resume_payload:
            optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
        start_epoch = int(resume_payload.get("epoch", 0))
        global_step = int(resume_payload.get("global_step", 0))
        best_val_loss = float(resume_payload.get("best_val_loss", float("inf")))

    steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, cfg.grad_accum_steps)))
    planned_total = cfg.epochs * steps_per_epoch
    if cfg.max_steps is not None:
        planned_total = min(planned_total, cfg.max_steps)
    warmup_steps = int(round(planned_total * cfg.warmup_ratio))
    min_lr = cfg.lr * cfg.min_lr_ratio

    amp_enabled = cfg.use_amp and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = cfg.output_dir / "sft_log.jsonl"
    best_ckpt = cfg.output_dir / "ckpt_sft_best.pt"
    last_ckpt = cfg.output_dir / "ckpt_sft_last.pt"

    initial_val_loss = evaluate_sft(model, val_loader, dev, use_amp=cfg.use_amp)
    if initial_val_loss < best_val_loss:
        best_val_loss = initial_val_loss
        _save_checkpoint(best_ckpt, model, optimizer, start_epoch, global_step, best_val_loss, model_cfg, cfg)

    logs: list[dict[str, Any]] = [
        {"step": global_step, "epoch": start_epoch, "val_loss": round(initial_val_loss, 6)}
    ]
    model.train()
    optimizer.zero_grad(set_to_none=True)
    micro_step = 0
    stop_early = False

    for epoch in range(start_epoch, cfg.epochs):
        if stop_early:
            break
        running_loss = 0.0
        running_tokens = 0

        for batch in train_loader:
            x = batch["x"].to(dev, non_blocking=True)
            y = batch["y"].to(dev, non_blocking=True)
            valid_tokens = int((y != IGNORE_INDEX).sum().item())

            with torch.amp.autocast(device_type=dev.type, enabled=amp_enabled):
                logits = _extract_logits(model(x))
                loss_sum = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    y.reshape(-1),
                    ignore_index=IGNORE_INDEX,
                    reduction="sum",
                )
                loss = loss_sum / max(1, valid_tokens) / max(1, cfg.grad_accum_steps)

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite SFT loss detected at step {global_step}: {loss.item()}")

            scaler.scale(loss).backward()
            running_loss += float(loss_sum.item())
            running_tokens += valid_tokens
            micro_step += 1

            is_boundary = (micro_step % max(1, cfg.grad_accum_steps)) == 0
            if not is_boundary:
                continue

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)

            cur_lr = _cosine_lr(global_step, planned_total, cfg.lr, min_lr, warmup_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            if cfg.eval_interval > 0 and global_step % cfg.eval_interval == 0:
                val_loss = evaluate_sft(model, val_loader, dev, use_amp=cfg.use_amp)
                train_loss = running_loss / max(1, running_tokens)
                entry = {
                    "step": global_step,
                    "epoch": epoch + 1,
                    "train_loss": round(train_loss, 6),
                    "val_loss": round(val_loss, 6),
                    "lr": round(cur_lr, 8),
                }
                logs.append(entry)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    _save_checkpoint(best_ckpt, model, optimizer, epoch + 1, global_step, best_val_loss, model_cfg, cfg)
                _save_checkpoint(last_ckpt, model, optimizer, epoch + 1, global_step, best_val_loss, model_cfg, cfg)

            if cfg.max_steps is not None and global_step >= cfg.max_steps:
                stop_early = True
                break

        val_loss = evaluate_sft(model, val_loader, dev, use_amp=cfg.use_amp)
        train_loss = running_loss / max(1, running_tokens)
        entry = {
            "step": global_step,
            "epoch": epoch + 1,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "lr": round(optimizer.param_groups[0]["lr"], 8),
        }
        logs.append(entry)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            _save_checkpoint(best_ckpt, model, optimizer, epoch + 1, global_step, best_val_loss, model_cfg, cfg)
        _save_checkpoint(last_ckpt, model, optimizer, epoch + 1, global_step, best_val_loss, model_cfg, cfg)

    with log_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in logs:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "device": str(dev),
        "seed": cfg.seed,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "total_steps": global_step,
        "initial_val_loss": round(initial_val_loss, 6),
        "best_val_loss": round(best_val_loss, 6),
        "final_val_loss": round(logs[-1]["val_loss"], 6),
        "best_checkpoint": str(best_ckpt),
        "last_checkpoint": str(last_ckpt),
    }
    (cfg.output_dir / "sft_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Instruction-Tuning (SFT) on Mini-GPT-Vi.")
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--val-jsonl", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/sft"))
    parser.add_argument("--checkpoint", type=Path, default=None, help="Pre-trained checkpoint (.pt) from Member B.")
    parser.add_argument("--resume", type=Path, default=None, help="Resume SFT from ckpt_sft_last.pt.")
    parser.add_argument("--model-import", default=None, help="Optional factory 'module:attr' for Member B's GPT.")
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--eval-interval", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--smoke-test", action="store_true", help="Run fast 5-step CPU smoke verification.")
    parser.add_argument("--ref-n-layer", type=int, default=4)
    parser.add_argument("--ref-n-head", type=int, default=4)
    parser.add_argument("--ref-d-model", type=int, default=128)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    device = torch.device("cpu") if args.smoke_test else None
    max_steps = args.max_steps if args.max_steps is not None else (5 if args.smoke_test else None)
    epochs = 1 if args.smoke_test else args.epochs

    summary = run_sft(
        SFTTrainConfig(
            train_jsonl=args.train_jsonl,
            val_jsonl=args.val_jsonl,
            tokenizer_path=args.tokenizer,
            output_dir=args.output_dir,
            checkpoint_path=args.checkpoint,
            resume_path=args.resume,
            model_import=args.model_import,
            block_size=args.block_size,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum_steps,
            epochs=epochs,
            lr=args.lr,
            eval_interval=args.eval_interval,
            max_steps=max_steps,
            seed=args.seed,
            use_amp=not args.no_amp and not args.smoke_test,
            ref_n_layer=args.ref_n_layer,
            ref_n_head=args.ref_n_head,
            ref_d_model=args.ref_d_model,
        ),
        device=device,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
