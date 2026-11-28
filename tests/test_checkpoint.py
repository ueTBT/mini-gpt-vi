"""Bộ kiểm thử đơn vị (CPU) cho pipeline Pre-training ``src/train/train_lm.py``.

Kiểm chứng Data Gate (chặn thiếu file từ Thành viên A, không tự bịa nguồn), gỡ vỏ
DDP/compile, lịch trình LR + nhóm decay của AdamW, lưu nguyên tử & resume khớp
chính xác giữa 2 lần chạy, snapshot Scaling Law và hợp đồng nạp checkpoint cho SFT.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.gpt import GPT, GPTConfig
from src.train.train_lm import (
    TRAIN_METRICS_HEADER,
    close_token_array,
    compute_data_fingerprint,
    configure_optimizer,
    get_lr,
    load_token_array,
    open_token_memmap,
    sample_train_batch,
    strip_state_dict_prefixes,
    train,
    unwrap_model,
    validate_data_dir,
)


def _create_tiny_dataset_and_config(
    base_dir: Path,
    vocab_size: int = 64,
    block_size: int = 16,
) -> tuple[Path, Path]:
    """Tạo dữ liệu uint16 tạm thời CHỈ dùng trong ``tmp_path`` của pytest."""
    data_dir = base_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(1234)
    rng.integers(0, vocab_size, size=600, dtype=np.uint16).tofile(data_dir / "train.bin")
    rng.integers(0, vocab_size, size=160, dtype=np.uint16).tofile(data_dir / "val.bin")
    rng.integers(0, vocab_size, size=160, dtype=np.uint16).tofile(data_dir / "test.bin")
    (data_dir / "tokenizer.json").write_text('{"version": "1.0"}', encoding="utf-8")
    (data_dir / "meta.json").write_text(
        json.dumps({"splits": {"test": {"num_nfc_chars": 480}}}), encoding="utf-8"
    )

    cfg_path = base_dir / "tiny_gpt.yaml"
    cfg_path.write_text(
        f"vocab_size: {vocab_size}\n"
        f"block_size: {block_size}\n"
        "n_layer: 2\n"
        "n_head: 2\n"
        "n_embd: 32\n"
        "dropout: 0.0\n"
        "bias: false\n",
        encoding="utf-8",
    )
    return data_dir, cfg_path


def test_data_gate_missing_files(tmp_path: Path) -> None:
    """Kiểm chứng Data Gate ném FileNotFoundError nếu thiếu tệp thật của Thành viên A."""
    with pytest.raises(FileNotFoundError, match="Không tìm thấy thư mục dữ liệu"):
        validate_data_dir(tmp_path / "missing_dir")

    incomplete_dir = tmp_path / "incomplete"
    incomplete_dir.mkdir()
    np.arange(100, dtype=np.uint16).tofile(incomplete_dir / "train.bin")
    with pytest.raises(FileNotFoundError, match="Thiếu tệp dữ liệu bắt buộc"):
        validate_data_dir(incomplete_dir)

    # Token ID vượt quá vocab_size phải bị chặn ngay khi mở memmap
    bad_bin = incomplete_dir / "bad.bin"
    np.array([0, 1, 99], dtype=np.uint16).tofile(bad_bin)
    with pytest.raises(ValueError, match="vocab_size"):
        open_token_memmap(bad_bin, min_tokens=2, vocab_size=64)

    data_dir, _ = _create_tiny_dataset_and_config(tmp_path)
    resolved = validate_data_dir(data_dir, require_test=True)
    assert set(resolved.keys()) >= {"train.bin", "val.bin", "test.bin", "tokenizer.json", "meta.json"}
    fp = compute_data_fingerprint(data_dir)
    assert fp["train.bin"]["num_tokens"] == 600
    assert len(fp["train.bin"]["sha256_head_64k"]) == 64


def test_unwrap_model_and_strip_prefixes() -> None:
    """Kiểm chứng gỡ vỏ bọc DDP (module.) và torch.compile (_orig_mod.)."""
    cfg = GPTConfig(vocab_size=64, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
    raw = GPT(cfg)

    class _CompileWrap(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self._orig_mod = inner

    class _DDPWrap(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self.module = inner

    wrapped = _DDPWrap(_CompileWrap(raw))
    assert unwrap_model(wrapped) is raw

    prefixed_sd = {f"module._orig_mod.{k}": v for k, v in raw.state_dict().items()}
    stripped_sd = strip_state_dict_prefixes(prefixed_sd)
    assert all(not k.startswith(("module.", "_orig_mod.")) for k in stripped_sd)
    reloaded = GPT(cfg)
    reloaded.load_state_dict(stripped_sd)


def test_lr_schedule_and_optimizer_groups() -> None:
    """Kiểm chứng lịch trình Warmup + Cosine LR và phân tách nhóm weight_decay của AdamW."""
    assert math.isclose(get_lr(0, warmup_steps=4, max_steps=10, max_lr=1e-3, min_lr=1e-4), 2.5e-4)
    assert math.isclose(get_lr(3, warmup_steps=4, max_steps=10, max_lr=1e-3, min_lr=1e-4), 1e-3)
    assert math.isclose(get_lr(10, warmup_steps=4, max_steps=10, max_lr=1e-3, min_lr=1e-4), 1e-4)
    assert math.isclose(get_lr(20, warmup_steps=4, max_steps=10, max_lr=1e-3, min_lr=1e-4), 1e-4)

    cfg = GPTConfig(vocab_size=64, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
    model = GPT(cfg)
    optimizer = configure_optimizer(model, lr=1e-3, weight_decay=0.1, betas=(0.9, 0.95), device_type="cpu")

    assert len(optimizer.param_groups) == 2
    assert optimizer.param_groups[0]["weight_decay"] == 0.1
    assert optimizer.param_groups[1]["weight_decay"] == 0.0
    assert all(p.dim() >= 2 for p in optimizer.param_groups[0]["params"])
    assert all(p.dim() < 2 for p in optimizer.param_groups[1]["params"])
    opt_params = sum(p.numel() for g in optimizer.param_groups for p in g["params"])
    assert opt_params == model.count_parameters(non_embedding=False)


def test_checkpoint_save_and_exact_resume(tmp_path: Path) -> None:
    """Kiểm chứng dừng ở bước 3 và --resume lên bước 6 khớp tuyệt đối với chạy liền 0 -> 6."""
    data_dir, cfg_path = _create_tiny_dataset_and_config(tmp_path)

    out_full = tmp_path / "full_out"
    log_full = tmp_path / "full_log"
    summary_full = train(
        [
            "--config", str(cfg_path),
            "--data_dir", str(data_dir),
            "--out_dir", str(out_full),
            "--log_dir", str(log_full),
            "--batch_size", "2",
            "--grad_accum_steps", "2",
            "--max_steps", "6",
            "--warmup_steps", "2",
            "--lr", "1e-3",
            "--eval_interval", "3",
            "--eval_iters", "4",
            "--log_interval", "1",
            "--save_interval", "3",
            "--seed", "42",
            "--max_wall_hours", "0",
            "--no_tensorboard",
        ]
    )

    out_resumed = tmp_path / "resumed_out"
    log_resumed = tmp_path / "resumed_log"
    summary_part1 = train(
        [
            "--config", str(cfg_path),
            "--data_dir", str(data_dir),
            "--out_dir", str(out_resumed),
            "--log_dir", str(log_resumed),
            "--batch_size", "2",
            "--grad_accum_steps", "2",
            "--max_steps", "3",
            "--warmup_steps", "2",
            "--lr", "1e-3",
            "--eval_interval", "3",
            "--eval_iters", "4",
            "--log_interval", "1",
            "--save_interval", "3",
            "--seed", "42",
            "--max_wall_hours", "0",
            "--no_tensorboard",
            "--no_eval_test",
        ]
    )
    assert summary_part1["completed_steps"] == 3
    assert (out_resumed / "ckpt_latest.pt").is_file()

    summary_part2 = train(
        [
            "--config", str(cfg_path),
            "--data_dir", str(data_dir),
            "--out_dir", str(out_resumed),
            "--log_dir", str(log_resumed),
            "--batch_size", "2",
            "--grad_accum_steps", "2",
            "--max_steps", "6",
            "--warmup_steps", "2",
            "--lr", "1e-3",
            "--eval_interval", "3",
            "--eval_iters", "4",
            "--log_interval", "1",
            "--save_interval", "3",
            "--seed", "42",
            "--max_wall_hours", "0",
            "--resume", str(out_resumed / "ckpt_latest.pt"),
            "--no_tensorboard",
        ]
    )

    assert summary_full["completed_steps"] == summary_part2["completed_steps"] == 6
    assert summary_full["tokens_seen"] == summary_part2["tokens_seen"] == 6 * 2 * 16 * 2
    assert math.isclose(summary_full["last_train_loss"], summary_part2["last_train_loss"], rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(summary_full["best_val_loss"], summary_part2["best_val_loss"], rel_tol=1e-5, abs_tol=1e-5)
    assert math.isclose(
        summary_full["test_metrics"]["test_loss"],
        summary_part2["test_metrics"]["test_loss"],
        rel_tol=1e-5,
        abs_tol=1e-5,
    )

    ckpt_full = torch.load(out_full / "ckpt_latest.pt", map_location="cpu", weights_only=False)
    ckpt_res = torch.load(out_resumed / "ckpt_latest.pt", map_location="cpu", weights_only=False)
    for k, v in ckpt_full["model_state_dict"].items():
        assert torch.allclose(v, ckpt_res["model_state_dict"][k], atol=1e-5, rtol=1e-5), (
            f"Trọng số '{k}' lệch sau khi resume!"
        )


def test_atomic_checkpoint_artifacts_and_milestone_snapshot(tmp_path: Path) -> None:
    """Kiểm chứng giới hạn < 20GB (chỉ giữ latest/best/snapshot, không file .tmp) & log CSV/manifest."""
    data_dir, cfg_path = _create_tiny_dataset_and_config(tmp_path)
    out_dir = tmp_path / "ckpts"
    log_dir = tmp_path / "logs"

    # 2 * 16 * 2 = 64 tokens/step -> milestone_tokens=120 kích hoạt ở step 2 (128 tokens)
    train(
        [
            "--config", str(cfg_path),
            "--data_dir", str(data_dir),
            "--out_dir", str(out_dir),
            "--log_dir", str(log_dir),
            "--run_name", "test_milestone",
            "--batch_size", "2",
            "--grad_accum_steps", "2",
            "--max_steps", "4",
            "--lr", "1e-3",
            "--eval_interval", "2",
            "--eval_iters", "3",
            "--log_interval", "1",
            "--save_interval", "2",
            "--milestone_tokens", "120",
            "--seed", "42",
            "--max_wall_hours", "0",
            "--no_tensorboard",
        ]
    )

    out_files = {p.name for p in out_dir.iterdir()}
    assert out_files == {"ckpt_latest.pt", "ckpt_best.pt", "ckpt_scaling_snapshot.pt"}

    snap = torch.load(out_dir / "ckpt_scaling_snapshot.pt", map_location="cpu", weights_only=False)
    latest = torch.load(out_dir / "ckpt_latest.pt", map_location="cpu", weights_only=False)
    assert snap["tokens_seen"] == 128
    assert latest["tokens_seen"] == 256

    csv_path = log_dir / "train_metrics.csv"
    assert csv_path.is_file()
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 4
    assert list(rows[0].keys()) == TRAIN_METRICS_HEADER

    manifest = json.loads((log_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["run_id"] == "test_milestone"
    assert "train.bin" in manifest["data_fingerprint"]
    assert manifest["test_metrics"]["test_total_chars"] == 480


def test_sft_contract_load_ckpt_best(tmp_path: Path) -> None:
    """Kiểm chứng ckpt_best.pt nạp trực tiếp được sang mô hình GPT để Thành viên A chạy SFT."""
    data_dir, cfg_path = _create_tiny_dataset_and_config(tmp_path)
    out_dir = tmp_path / "ckpts"
    log_dir = tmp_path / "logs"

    train(
        [
            "--config", str(cfg_path),
            "--data_dir", str(data_dir),
            "--out_dir", str(out_dir),
            "--log_dir", str(log_dir),
            "--batch_size", "2",
            "--grad_accum_steps", "1",
            "--max_steps", "3",
            "--lr", "1e-3",
            "--eval_interval", "3",
            "--eval_iters", "2",
            "--save_interval", "3",
            "--no_tensorboard",
            "--no_eval_test",
        ]
    )

    ckpt = torch.load(out_dir / "ckpt_best.pt", map_location="cpu", weights_only=False)
    assert all(not k.startswith(("module.", "_orig_mod.")) for k in ckpt["model_state_dict"])
    cfg = GPTConfig(**ckpt["config"])
    model = GPT(cfg)
    model.load_state_dict(ckpt["model_state_dict"])

    idx = torch.randint(0, cfg.vocab_size, (2, 10))
    targets = torch.full((2, 10), -100, dtype=torch.long)
    targets[:, 5:] = torch.randint(0, cfg.vocab_size, (2, 5))
    _, sft_loss = model(idx, targets=targets)
    assert sft_loss is not None and torch.isfinite(sft_loss)
    sft_loss.backward()


def test_load_token_array_ram_and_memmap_equivalence(tmp_path: Path) -> None:
    """Kiểm chứng nạp sẵn RAM vs memmap và tính tương đương của ``sample_train_batch``."""
    data_dir, _ = _create_tiny_dataset_and_config(tmp_path, vocab_size=64, block_size=16)
    train_bin = data_dir / "train.bin"

    ram_arr, ram_mode = load_token_array(
        train_bin, min_tokens=17, vocab_size=64, preload_max_mb=1536
    )
    assert ram_mode == "ram"
    assert isinstance(ram_arr, np.ndarray)
    assert not isinstance(ram_arr, np.memmap)
    assert len(ram_arr) == 600

    mm_arr, mm_mode = load_token_array(
        train_bin, min_tokens=17, vocab_size=64, preload_max_mb=0
    )
    try:
        assert mm_mode == "memmap"
        assert isinstance(mm_arr, np.memmap)

        dev = torch.device("cpu")
        x_path, y_path = sample_train_batch(
            train_bin, batch_size=4, block_size=16, device=dev, batch_seed=77
        )
        x_ram, y_ram = sample_train_batch(
            ram_arr, batch_size=4, block_size=16, device=dev, batch_seed=77
        )
        x_mm, y_mm = sample_train_batch(
            mm_arr, batch_size=4, block_size=16, device=dev, batch_seed=77
        )

        assert torch.equal(x_path, x_ram) and torch.equal(y_path, y_ram)
        assert torch.equal(x_path, x_mm) and torch.equal(y_path, y_mm)
    finally:
        close_token_array(mm_arr)

    bad_bin = tmp_path / "bad_ram.bin"
    np.array([0, 5, 99], dtype=np.uint16).tofile(bad_bin)
    with pytest.raises(ValueError, match="vocab_size"):
        load_token_array(bad_bin, min_tokens=2, vocab_size=64, preload_max_mb=1536)

