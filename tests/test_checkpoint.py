"""Bộ kiểm thử đơn vị (CPU) cho pipeline Pre-training ``src/train/train_lm.py``.

Kiểm chứng Data Gate (chặn thiếu file từ Thành viên A, không tự bịa nguồn), gỡ vỏ
DDP/compile, lịch trình LR + nhóm decay của AdamW, lưu nguyên tử & resume khớp
chính xác giữa 2 lần chạy, snapshot Scaling Law và hợp đồng nạp checkpoint cho SFT.
"""

from __future__ import annotations

import contextlib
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

import src.train.train_lm as train_lm_mod
from src.models.gpt import GPT, GPTConfig, load_gpt_from_checkpoint
from src.train.train_lm import (
    TRAIN_METRICS_HEADER,
    DistributedContext,
    close_token_array,
    compute_data_fingerprint,
    configure_optimizer,
    evaluate_split,
    evaluate_split_extended,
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
    by_step = {int(r["step"]): r for r in rows}
    assert by_step[1]["val_loss"] == ""
    assert by_step[3]["val_loss"] == ""
    assert math.isfinite(float(by_step[2]["val_loss"]))
    assert math.isfinite(float(by_step[4]["val_loss"]))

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


def test_ddp_non_master_rank_milestone_eval_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kiểm chứng rank phụ (is_master=False) cũng cập nhật milestone_saved đồng bộ với rank 0."""
    data_dir, cfg_path = _create_tiny_dataset_and_config(tmp_path)
    orig_eval_split = train_lm_mod.evaluate_split
    eval_counts: dict[int, int] = {}

    for rank, is_master in ((0, True), (1, False)):
        calls = 0

        def _counting_eval(*args: object, **kwargs: object) -> tuple[float, float, int]:
            nonlocal calls
            calls += 1
            return orig_eval_split(*args, **kwargs)  # type: ignore[arg-type]

        def _fake_dist(r: int = rank, master: bool = is_master) -> DistributedContext:
            return DistributedContext(
                rank=r,
                local_rank=r,
                world_size=2,
                is_distributed=False,
                is_master=master,
                device=torch.device("cpu"),
            )

        monkeypatch.setattr(train_lm_mod, "setup_distributed", _fake_dist)
        monkeypatch.setattr(train_lm_mod, "evaluate_split", _counting_eval)

        out_dir = tmp_path / f"rank_{rank}_ckpts"
        log_dir = tmp_path / f"rank_{rank}_logs"
        # world_size=2 -> 2 * 16 * 2 * 2 = 128 tokens/step -> milestone_tokens=200 tại step 2
        train(
            [
                "--config", str(cfg_path),
                "--data_dir", str(data_dir),
                "--out_dir", str(out_dir),
                "--log_dir", str(log_dir),
                "--run_name", f"ddp_milestone_r{rank}",
                "--batch_size", "2",
                "--grad_accum_steps", "2",
                "--max_steps", "5",
                "--lr", "1e-3",
                "--eval_interval", "3",
                "--eval_iters", "2",
                "--log_interval", "5",
                "--save_interval", "5",
                "--milestone_tokens", "200",
                "--seed", "42",
                "--max_wall_hours", "0",
                "--no_tensorboard",
                "--no_eval_test",
            ]
        )
        eval_counts[rank] = calls

    assert eval_counts[0] == 3
    assert eval_counts[1] == 3

    rank0_out = tmp_path / "rank_0_ckpts"
    snap = torch.load(rank0_out / "ckpt_scaling_snapshot.pt", map_location="cpu", weights_only=False)
    assert snap["tokens_seen"] == 256

    csv_path = tmp_path / "rank_0_logs" / "train_metrics.csv"
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    step2_rows = [row for row in rows if row["step"] == "2"]
    assert len(step2_rows) == 1
    assert step2_rows[0]["val_loss"] != ""
    assert step2_rows[0]["val_ppl"] != ""


def test_ddp_non_master_rank_skips_test_eval_on_early_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kiểm chứng rank phụ (is_master=False) cũng bỏ qua barrier & test eval khi dừng sớm."""
    data_dir, cfg_path = _create_tiny_dataset_and_config(tmp_path)

    class _FakeDDP(torch.nn.Module):
        def __init__(self, module: torch.nn.Module, device_ids: list[int] | None = None) -> None:
            super().__init__()
            del device_ids
            self.module = module

        def forward(self, *args: object, **kwargs: object) -> object:
            return self.module(*args, **kwargs)

        def no_sync(self) -> contextlib.AbstractContextManager[None]:
            return contextlib.nullcontext()

    barrier_calls = 0
    test_eval_calls = 0
    orig_eval_split = train_lm_mod.evaluate_split

    def _fake_broadcast(tensor: torch.Tensor, src: int = 0) -> None:
        del src
        tensor.fill_(1)

    def _fake_barrier() -> None:
        nonlocal barrier_calls
        barrier_calls += 1

    def _spy_eval(*args: object, **kwargs: object) -> tuple[float, float, int]:
        nonlocal test_eval_calls
        max_batches = kwargs.get("max_batches", args[4] if len(args) > 4 else None)
        if max_batches == 0:
            test_eval_calls += 1
        return orig_eval_split(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(
        train_lm_mod,
        "setup_distributed",
        lambda: DistributedContext(
            rank=1,
            local_rank=1,
            world_size=2,
            is_distributed=True,
            is_master=False,
            device=torch.device("cpu"),
        ),
    )
    monkeypatch.setattr(train_lm_mod, "DDP", _FakeDDP)
    monkeypatch.setattr(train_lm_mod.dist, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(train_lm_mod.dist, "broadcast", _fake_broadcast)
    monkeypatch.setattr(train_lm_mod.dist, "barrier", _fake_barrier)
    monkeypatch.setattr(train_lm_mod, "evaluate_split", _spy_eval)

    summary = train(
        [
            "--config", str(cfg_path),
            "--data_dir", str(data_dir),
            "--out_dir", str(tmp_path / "rank1_out"),
            "--log_dir", str(tmp_path / "rank1_log"),
            "--batch_size", "2",
            "--grad_accum_steps", "1",
            "--max_steps", "4",
            "--eval_interval", "4",
            "--eval_iters", "2",
            "--log_interval", "4",
            "--save_interval", "4",
            "--seed", "42",
            "--max_wall_hours", "0",
            "--no_tensorboard",
        ]
    )

    assert summary["completed_steps"] == 1
    assert barrier_calls == 0
    assert test_eval_calls == 0


def test_ablation_cli_overrides_and_manifest_metrics(tmp_path: Path) -> None:
    """Kiểm chứng cờ CLI Micro-Ablation và các trường thống kê mở rộng trong run_manifest.json."""
    data_dir, cfg_path = _create_tiny_dataset_and_config(tmp_path, vocab_size=64, block_size=16)
    base_params = GPT(GPTConfig.from_yaml(cfg_path)).count_parameters(non_embedding=False)

    out_dir = tmp_path / "abl_out"
    log_dir = tmp_path / "abl_log"
    summary = train(
        [
            "--config", str(cfg_path),
            "--data_dir", str(data_dir),
            "--out_dir", str(out_dir),
            "--log_dir", str(log_dir),
            "--run_name", "test_ablation_cli",
            "--batch_size", "2",
            "--grad_accum_steps", "1",
            "--max_steps", "2",
            "--lr", "6e-4",
            "--eval_interval", "2",
            "--eval_iters", "2",
            "--log_interval", "1",
            "--save_interval", "2",
            "--norm_style", "post",
            "--no_tie_weights",
            "--no_scale_residual_init",
            "--max_wall_hours", "0",
            "--no_tensorboard",
        ]
    )

    manifest = json.loads((log_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["config"]["norm_style"] == "post"
    assert manifest["config"]["tie_weights"] is False
    assert manifest["config"]["scale_residual_init"] is False
    assert manifest["n_params"] == base_params + 64 * 32
    assert manifest["n_params"] > manifest["n_params_non_wpe"] > manifest["n_params_backbone"] > 0
    assert manifest["lr"] == 6e-4
    assert manifest["train_time_sec"] >= 0.0
    assert summary["n_params_backbone"] == manifest["n_params_backbone"]

    reloaded = load_gpt_from_checkpoint(out_dir / "ckpt_best.pt", map_location="cpu")
    assert reloaded.config.norm_style == "post"
    assert reloaded.config.tie_weights is False
    assert reloaded.config.scale_residual_init is False


def test_eval_only_ckpt_top1_top5_and_bootstrap_ci(tmp_path: Path) -> None:
    """Kiểm chứng --eval_only_ckpt đo đúng loss, PPL, BPC, Top-1/Top-5 và 95% Bootstrap CI."""
    data_dir, cfg_path = _create_tiny_dataset_and_config(tmp_path, vocab_size=64, block_size=16)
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

    ckpt_path = out_dir / "ckpt_best.pt"
    eval_model = load_gpt_from_checkpoint(ckpt_path, map_location="cpu")
    ctx = DistributedContext(rank=0, local_rank=0, world_size=1, is_distributed=False, is_master=True)
    avg_nll, _, total_toks = evaluate_split(
        eval_model,
        data_dir / "test.bin",
        batch_size=2,
        block_size=16,
        max_batches=0,
        device=torch.device("cpu"),
        use_amp=False,
        ctx=ctx,
    )
    ext = evaluate_split_extended(
        eval_model,
        data_dir / "test.bin",
        batch_size=2,
        block_size=16,
        max_batches=0,
        device=torch.device("cpu"),
        use_amp=False,
        ctx=ctx,
        bootstrap_resamples=120,
        bootstrap_seed=42,
    )
    assert math.isclose(ext["avg_nll_nats"], avg_nll, rel_tol=1e-5, abs_tol=1e-5)
    assert ext["total_tokens"] == total_toks
    assert 0.0 <= ext["top1_acc"] <= ext["top5_acc"] <= 1.0
    assert ext["loss_ci95"][0] <= ext["avg_nll_nats"] <= ext["loss_ci95"][1]
    assert ext["top1_acc_ci95"][0] <= ext["top1_acc"] <= ext["top1_acc_ci95"][1]
    assert ext["top5_acc_ci95"][0] <= ext["top5_acc"] <= ext["top5_acc_ci95"][1]

    eval_json = tmp_path / "eval_only_out.json"
    eval_summary = train(
        [
            "--eval_only_ckpt", str(ckpt_path),
            "--eval_split", "test",
            "--data_dir", str(data_dir),
            "--eval_out_json", str(eval_json),
            "--run_name", "tiny_eval_only",
            "--batch_size", "2",
            "--bootstrap_resamples", "120",
            "--seed", "42",
        ]
    )
    assert eval_json.is_file()
    saved = json.loads(eval_json.read_text(encoding="utf-8"))
    assert saved["run_id"] == "tiny_eval_only"
    assert math.isclose(saved["loss"], avg_nll, rel_tol=1e-5, abs_tol=1e-5)
    assert saved["bpc_ci95"][0] <= saved["bpc"] <= saved["bpc_ci95"][1]
    assert saved["ppl_ci95"][0] <= saved["ppl"] <= saved["ppl_ci95"][1]
    assert eval_summary["num_blocks"] == ext["num_blocks"]

    with pytest.raises(FileNotFoundError, match="Không tìm thấy checkpoint"):
        train(["--eval_only_ckpt", str(tmp_path / "missing.pt"), "--data_dir", str(data_dir)])

    (data_dir / "test.bin").unlink()
    with pytest.raises(FileNotFoundError, match="Thiếu tệp dữ liệu"):
        train(["--eval_only_ckpt", str(ckpt_path), "--eval_split", "test", "--data_dir", str(data_dir)])


def test_train_with_eval_accuracy_flag(tmp_path: Path) -> None:
    """Kiểm chứng cờ --eval_accuracy ghi Top-1/Top-5 và 95% Bootstrap CI vào run_manifest.json."""
    data_dir, cfg_path = _create_tiny_dataset_and_config(tmp_path, vocab_size=64, block_size=16)
    out_dir = tmp_path / "acc_out"
    log_dir = tmp_path / "acc_log"

    summary = train(
        [
            "--config", str(cfg_path),
            "--data_dir", str(data_dir),
            "--out_dir", str(out_dir),
            "--log_dir", str(log_dir),
            "--run_name", "test_eval_acc",
            "--batch_size", "2",
            "--grad_accum_steps", "1",
            "--max_steps", "2",
            "--eval_interval", "2",
            "--eval_iters", "2",
            "--save_interval", "2",
            "--eval_accuracy",
            "--bootstrap_resamples", "100",
            "--max_wall_hours", "0",
            "--no_tensorboard",
        ]
    )

    test_m = summary["test_metrics"]
    for key in (
        "test_loss",
        "test_loss_ci95",
        "test_ppl",
        "test_ppl_ci95",
        "test_bpc",
        "test_bpc_ci95",
        "test_top1_acc",
        "test_top1_acc_ci95",
        "test_top5_acc",
        "test_top5_acc_ci95",
    ):
        assert key in test_m, f"Thiếu trường '{key}' trong test_metrics!"
    assert 0.0 <= test_m["test_top1_acc"] <= test_m["test_top5_acc"] <= 1.0
    assert test_m["test_ppl_ci95"][0] <= test_m["test_ppl"] <= test_m["test_ppl_ci95"][1]




