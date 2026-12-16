"""Pipeline huấn luyện Pre-training Mini-GPT tiếng Việt trên Kaggle (Single GPU & T4 x2 DDP).

Hỗ trợ:
- Data Gate nghiêm ngặt (``train.bin``, ``val.bin``, ``tokenizer.json``, ``test.bin``)
  kèm dấu vân tay ``data_fingerprint`` (SHA-256) và tuyệt đối không tạo dữ liệu giả.
- Đọc ``np.memmap(..., dtype="<u2")`` không rò rỉ file descriptor, lấy mẫu phân shard
  theo ``rank`` trên cụm DDP T4 x2 và đánh giá deterministic toàn tập.
- Mixed Precision (``torch.amp`` FP16 + ``GradScaler``), ``AdamW`` phân nhóm decay,
  ``Linear Warmup + Cosine LR Decay``, ``Gradient Accumulation`` và ``model.no_sync()``.
- Lưu nguyên tử ``ckpt_latest.pt`` / ``ckpt_best.pt`` (gỡ sạch vỏ ``module.`` /
  ``_orig_mod.``), giới hạn ổ < 20GB, bảo vệ ngắt phiên Kaggle 12h (``--max_wall_hours``),
  watchdog NaN, log TensorBoard / W&B / CSV và tùy chọn sao lưu lên Hugging Face Hub.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import inspect
import json
import math
import os
import random
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

try:
    from src.eval.metrics import compute_bpc, compute_ppl
    from src.models.gpt import GPT, GPTConfig, load_gpt_from_checkpoint, save_pretrained
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.eval.metrics import compute_bpc, compute_ppl
    from src.models.gpt import GPT, GPTConfig, load_gpt_from_checkpoint, save_pretrained

DEFAULT_PRELOAD_RAM_MAX_MB = 1536

DEFAULT_GOLDEN_PROMPTS: tuple[str, ...] = (
    "Trí tuệ nhân tạo đang thay đổi",
    "Thủ đô của Việt Nam là",
    "Trong lịch sử phát triển khoa học,",
    "Một chế độ ăn uống lành mạnh gồm",
    "<|user|>\nGiải thích ngắn gọn khái niệm mạng nơ-ron nhân tạo.\n<|assistant|>\n",
    "<|user|>\nViết một đoạn ngắn giới thiệu về Vịnh Hạ Long.\n<|assistant|>\n",
    "<|user|>\nSo sánh sự khác nhau giữa học có giám sát và học không giám sát.\n<|assistant|>\n",
    "<|user|>\nLiệt kê 3 lợi ích của việc đọc sách mỗi ngày.\n<|assistant|>\n",
)

TRAIN_METRICS_HEADER = [
    "run_id",
    "model_config",
    "n_params",
    "git_commit",
    "step",
    "tokens_seen",
    "train_loss",
    "val_loss",
    "val_ppl",
    "lr",
    "dt_ms",
    "tok_per_sec",
    "peak_vram_mb",
    "hardware",
]


@dataclass
class DistributedContext:
    """Thông tin tiến trình huấn luyện đơn GPU/CPU hoặc đa GPU DDP."""

    rank: int = 0
    local_rank: int = 0
    world_size: int = 1
    is_distributed: bool = False
    is_master: bool = True
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))


class GracefulStopFlag:
    """Cờ bắt tín hiệu dừng phiên (SIGTERM/SIGINT) để lưu checkpoint an toàn."""

    def __init__(self) -> None:
        self.stop_requested = False
        self.signal_name: str | None = None

    def request_stop(self, signum: int, _frame: Any) -> None:
        self.stop_requested = True
        try:
            self.signal_name = signal.Signals(signum).name
        except ValueError:
            self.signal_name = str(signum)


def setup_distributed() -> DistributedContext:
    """Khởi tạo ngữ cảnh thiết bị và nhóm tiến trình DDP khi chạy qua ``torchrun``."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    has_cuda = torch.cuda.is_available()

    if world_size > 1:
        backend = "nccl" if has_cuda else "gloo"
        if has_cuda:
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
        if not dist.is_initialized():
            init_kwargs: dict[str, Any] = {"backend": backend}
            if has_cuda and "device_id" in inspect.signature(dist.init_process_group).parameters:
                init_kwargs["device_id"] = device
            dist.init_process_group(**init_kwargs)
        return DistributedContext(
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
            is_distributed=True,
            is_master=(rank == 0),
            device=device,
        )

    device = torch.device("cuda", 0) if has_cuda else torch.device("cpu")
    return DistributedContext(
        rank=0,
        local_rank=0,
        world_size=1,
        is_distributed=False,
        is_master=True,
        device=device,
    )


def cleanup_distributed(ctx: DistributedContext) -> None:
    """Giải phóng nhóm tiến trình DDP sau khi kết thúc huấn luyện."""
    if ctx.is_distributed and dist.is_initialized():
        dist.destroy_process_group()


def set_seed(seed: int) -> None:
    """Cố định seed ngẫu nhiên trên Python, NumPy và PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _capture_rng_states() -> dict[str, Any]:
    """Lưu trạng thái bộ sinh ngẫu nhiên để resume giữ liên tục dropout và thứ tự mẫu."""
    states: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        states["torch_cuda"] = torch.cuda.get_rng_state_all()
    return states


def _restore_rng_states(states: dict[str, Any] | None) -> None:
    """Khôi phục trạng thái bộ sinh ngẫu nhiên từ checkpoint."""
    if not states:
        return
    if "python" in states:
        random.setstate(states["python"])
    if "numpy" in states:
        np.random.set_state(states["numpy"])
    if "torch_cpu" in states:
        cpu_state = states["torch_cpu"]
        if isinstance(cpu_state, torch.Tensor):
            torch.set_rng_state(cpu_state.cpu().to(torch.uint8))
    if torch.cuda.is_available() and "torch_cuda" in states:
        cuda_states = states["torch_cuda"]
        if isinstance(cuda_states, list) and len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([s.cpu().to(torch.uint8) for s in cuda_states])


def get_git_commit_short(repo_root: Path | None = None) -> str:
    """Lấy mã commit ngắn hiện tại để truy vết thí nghiệm (trả về 'unknown' nếu lỗi)."""
    cwd = repo_root or Path(__file__).resolve().parents[2]
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            check=False,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return "unknown"


def validate_data_dir(data_dir: Path, require_test: bool = True) -> dict[str, Path]:
    """Cổng kiểm tra dữ liệu thật từ Thành viên A (tuyệt đối không tự tạo dữ liệu giả).

    Args:
        data_dir: Thư mục chứa dataset (mặc định ``/kaggle/input/mini-gpt-vi-data``).
        require_test: Có bắt buộc kiểm tra sự tồn tại của ``test.bin`` hay không.

    Returns:
        Dictionary ánh xạ tên tệp tới đường dẫn ``Path`` đã xác thực tồn tại.

    Raises:
        FileNotFoundError: Nếu thiếu thư mục hoặc bất kỳ tệp bắt buộc nào.
    """
    if not data_dir.exists() or not data_dir.is_dir():
        raise FileNotFoundError(
            f"Không tìm thấy thư mục dữ liệu: {data_dir}. "
            "Cần gắn Kaggle Dataset 'mini-gpt-vi-data' của Thành viên A trước khi chạy; "
            "theo quy tắc Zero-Fabrication, train_lm.py không tự sinh file .bin giả."
        )

    required = ["train.bin", "val.bin", "tokenizer.json"]
    if require_test:
        required.append("test.bin")

    missing = [name for name in required if not (data_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Thiếu tệp dữ liệu bắt buộc tại {data_dir}: {missing}. "
            "Hãy đợi Thành viên A cập nhật đủ bộ train.bin, val.bin, test.bin và tokenizer.json."
        )

    resolved = {name: data_dir / name for name in required}
    meta_path = data_dir / "meta.json"
    if meta_path.is_file():
        resolved["meta.json"] = meta_path
    return resolved


def compute_data_fingerprint(data_dir: Path) -> dict[str, Any]:
    """Tính dấu vân tay SHA-256 (64 KB đầu) + kích thước byte để chứng minh dùng chung dataset."""
    fingerprint: dict[str, Any] = {}
    for fname in ("train.bin", "val.bin", "test.bin", "tokenizer.json", "meta.json"):
        fpath = data_dir / fname
        if not fpath.is_file():
            continue
        size_bytes = fpath.stat().st_size
        with fpath.open("rb") as f:
            head_bytes = f.read(65536)
        entry: dict[str, Any] = {
            "size_bytes": size_bytes,
            "sha256_head_64k": hashlib.sha256(head_bytes).hexdigest(),
        }
        if fname.endswith(".bin"):
            entry["num_tokens"] = size_bytes // 2
        fingerprint[fname] = entry
    return fingerprint


def close_token_array(arr: np.ndarray | None) -> None:
    """Đóng handle mmap nếu mảng là ``np.memmap`` để tránh giữ file lock trên Windows."""
    if isinstance(arr, np.memmap):
        mmap_obj = getattr(arr, "_mmap", None)
        if mmap_obj is not None:
            mmap_obj.close()


def _validate_bin_file_header(path: Path, min_tokens: int) -> int:
    """Kiểm tra tệp ``.bin`` tồn tại, chia hết cho 2 bytes (``uint16``) và đủ độ dài."""
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp token nhị phân: {path}")
    size_bytes = path.stat().st_size
    if size_bytes % 2 != 0:
        raise ValueError(
            f"Tệp {path} có kích thước {size_bytes} bytes không chia hết cho 2 (np.uint16)."
        )
    n_tokens = size_bytes // 2
    if n_tokens < min_tokens:
        raise ValueError(
            f"Tệp {path} chỉ có {n_tokens:,} tokens, nhỏ hơn ngưỡng tối thiểu {min_tokens:,}."
        )
    return size_bytes


def open_token_memmap(path: Path, min_tokens: int, vocab_size: int) -> np.memmap:
    """Mở tệp nhị phân ``np.uint16`` (``<u2``) và kiểm tra tính hợp lệ token ID."""
    _validate_bin_file_header(path, min_tokens=min_tokens)
    arr = np.memmap(path, dtype="<u2", mode="r")
    sample_span = min(4096, len(arr))
    head_max = int(arr[:sample_span].max())
    tail_max = int(arr[-sample_span:].max())
    max_token = max(head_max, tail_max)
    if max_token >= vocab_size:
        close_token_array(arr)
        raise ValueError(
            f"Tệp {path} chứa token ID {max_token} >= vocab_size={vocab_size}. "
            "Kiểm tra lại sự đồng bộ giữa tokenizer.json và config YAML."
        )
    return arr


def load_token_array(
    path: Path,
    min_tokens: int,
    vocab_size: int,
    preload_max_mb: int = DEFAULT_PRELOAD_RAM_MAX_MB,
) -> tuple[np.ndarray, str]:
    """Nạp tệp token ``.bin`` vào RAM nếu nhỏ hơn ``preload_max_mb`` MB, ngược lại dùng ``memmap``."""
    size_bytes = _validate_bin_file_header(path, min_tokens=min_tokens)
    if preload_max_mb > 0 and size_bytes <= preload_max_mb * 1024 * 1024:
        arr = np.fromfile(path, dtype="<u2")
        max_token = int(arr.max())
        if max_token >= vocab_size:
            raise ValueError(
                f"Tệp {path} chứa token ID {max_token} >= vocab_size={vocab_size}. "
                "Kiểm tra lại sự đồng bộ giữa tokenizer.json và config YAML."
            )
        return arr, "ram"
    return open_token_memmap(path, min_tokens=min_tokens, vocab_size=vocab_size), "memmap"


def _tokens_pair_to_device(
    batch: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chuyển lát cắt ``(B, T+1)`` sang cặp ``(x, y)`` trên ``device`` (hỗ trợ pinned memory CUDA)."""
    x_cpu = torch.from_numpy(np.ascontiguousarray(batch[:, :-1])).to(dtype=torch.long)
    y_cpu = torch.from_numpy(np.ascontiguousarray(batch[:, 1:])).to(dtype=torch.long)
    if device.type == "cuda":
        return (
            x_cpu.pin_memory().to(device=device, non_blocking=True),
            y_cpu.pin_memory().to(device=device, non_blocking=True),
        )
    return x_cpu.to(device=device), y_cpu.to(device=device)


def sample_train_batch(
    bin_source: Path | np.ndarray,
    batch_size: int,
    block_size: int,
    device: torch.device,
    batch_seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lấy ngẫu nhiên 1 micro-batch từ mảng đã nạp RAM hoặc ``np.memmap`` theo ``batch_seed`` từng rank."""
    is_path = isinstance(bin_source, Path)
    data = np.memmap(bin_source, dtype="<u2", mode="r") if is_path else bin_source
    try:
        n_tokens = len(data)
        if n_tokens <= block_size:
            raise ValueError(
                f"Dữ liệu {bin_source if is_path else 'train'} có {n_tokens} tokens, cần > block_size={block_size}."
            )
        rng = np.random.default_rng(batch_seed)
        starts = rng.integers(0, n_tokens - block_size, size=batch_size, dtype=np.int64)
        offsets = np.arange(block_size + 1, dtype=np.int64)
        batch = np.asarray(data[starts[:, None] + offsets[None, :]], dtype=np.int64)
    finally:
        if is_path:
            close_token_array(data)
            del data

    return _tokens_pair_to_device(batch, device=device)


@torch.no_grad()
def evaluate_split(
    model: torch.nn.Module,
    bin_source: Path | np.ndarray,
    batch_size: int,
    block_size: int,
    max_batches: int,
    device: torch.device,
    use_amp: bool,
    ctx: DistributedContext,
) -> tuple[float, float, int]:
    """Đánh giá deterministic theo các đoạn không chồng lấn trên toàn split (hỗ trợ DDP).

    Args:
        model: Mô hình GPT (đã bọc DDP hoặc thuần).
        bin_source: Đường dẫn ``val.bin`` / ``test.bin`` hoặc mảng đã nạp sẵn.
        batch_size: Kích thước batch khi đánh giá.
        block_size: Độ dài ngữ cảnh ``T``.
        max_batches: Số batch tối đa (``<= 0`` nghĩa là quét toàn bộ split).
        device: Thiết bị tính toán.
        use_amp: Có bật ``torch.amp.autocast("cuda", fp16)`` hay không.
        ctx: Ngữ cảnh phân tán DDP.

    Returns:
        Tuple ``(avg_nll_nats, total_nll_nats, total_tokens)``.
    """
    was_training = model.training
    model.eval()
    amp_enabled = use_amp and device.type == "cuda"

    is_path = isinstance(bin_source, Path)
    data = np.memmap(bin_source, dtype="<u2", mode="r") if is_path else bin_source
    total_nll_nats = 0.0
    total_tokens = 0
    try:
        n_tokens = len(data)
        if n_tokens <= block_size:
            raise ValueError(
                f"Tệp đánh giá {bin_source if is_path else 'eval'} chỉ có {n_tokens} tokens, "
                f"cần > block_size={block_size}."
            )

        starts = np.arange(0, n_tokens - block_size, block_size, dtype=np.int64)
        all_batches = [starts[i : i + batch_size] for i in range(0, len(starts), batch_size)]
        if max_batches > 0:
            all_batches = all_batches[:max_batches]

        offsets = np.arange(block_size + 1, dtype=np.int64)
        for batch_idx, batch_starts in enumerate(all_batches):
            if ctx.is_distributed and (batch_idx % ctx.world_size != ctx.rank):
                continue
            chunk = np.asarray(
                data[batch_starts[:, None] + offsets[None, :]], dtype=np.int64
            )
            x, y = _tokens_pair_to_device(chunk, device=device)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                _, loss = model(x, targets=y)  # type: ignore[misc]
            assert loss is not None
            n_items = int(y.numel())
            total_nll_nats += float(loss.item()) * n_items
            total_tokens += n_items
    finally:
        if is_path:
            close_token_array(data)
            del data
        if was_training:
            model.train()

    if ctx.is_distributed:
        reduce_device = device if device.type == "cuda" else torch.device("cpu")
        stats = torch.tensor(
            [total_nll_nats, float(total_tokens)],
            dtype=torch.float64,
            device=reduce_device,
        )
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        total_nll_nats = float(stats[0].item())
        total_tokens = round(stats[1].item())

    if total_tokens <= 0:
        raise ValueError(
            f"Không có token hợp lệ nào được đánh giá từ {bin_source if is_path else 'eval'}."
        )
    avg_nll_nats = total_nll_nats / total_tokens
    return avg_nll_nats, total_nll_nats, total_tokens


def bootstrap_ci_mean(
    values: np.ndarray,
    n_resamples: int = 2000,
    seed: int = 42,
) -> list[float]:
    """Tính khoảng tin cậy 95% Bootstrap percentile cho trung bình mẫu."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return [float("nan"), float("nan")]
    if arr.size == 1 or n_resamples <= 0:
        val = float(arr.mean())
        return [val, val]

    rng = np.random.default_rng(seed)
    chunk_size = 250
    sample_means: list[np.ndarray] = []
    remaining = int(n_resamples)
    n_items = int(arr.size)
    while remaining > 0:
        cur = min(chunk_size, remaining)
        idx = rng.integers(0, n_items, size=(cur, n_items), dtype=np.int32)
        sample_means.append(arr[idx].mean(axis=1))
        remaining -= cur

    merged = np.concatenate(sample_means, axis=0)
    lo, hi = np.percentile(merged, [2.5, 97.5])
    return [float(lo), float(hi)]


@torch.no_grad()
def evaluate_split_extended(
    model: torch.nn.Module,
    bin_source: Path | np.ndarray,
    batch_size: int,
    block_size: int,
    max_batches: int,
    device: torch.device,
    use_amp: bool,
    ctx: DistributedContext,
    bootstrap_resamples: int = 2000,
    bootstrap_seed: int = 42,
) -> dict[str, Any]:
    """Đánh giá mở rộng trên toàn split: loss, PPL, Top-1/Top-5 accuracy và 95% Bootstrap CI."""
    was_training = model.training
    model.eval()
    amp_enabled = use_amp and device.type == "cuda"

    is_path = isinstance(bin_source, Path)
    data = np.memmap(bin_source, dtype="<u2", mode="r") if is_path else bin_source
    total_nll_nats = 0.0
    total_top1_hits = 0.0
    total_top5_hits = 0.0
    total_tokens = 0
    block_nll_parts: list[np.ndarray] = []
    block_top1_parts: list[np.ndarray] = []
    block_top5_parts: list[np.ndarray] = []

    try:
        n_tokens = len(data)
        if n_tokens <= block_size:
            raise ValueError(
                f"Tệp đánh giá {bin_source if is_path else 'eval'} chỉ có {n_tokens} tokens, "
                f"cần > block_size={block_size}."
            )

        starts = np.arange(0, n_tokens - block_size, block_size, dtype=np.int64)
        all_batches = [starts[i : i + batch_size] for i in range(0, len(starts), batch_size)]
        if max_batches > 0:
            all_batches = all_batches[:max_batches]

        offsets = np.arange(block_size + 1, dtype=np.int64)
        for batch_idx, batch_starts in enumerate(all_batches):
            if ctx.is_distributed and (batch_idx % ctx.world_size != ctx.rank):
                continue
            chunk = np.asarray(
                data[batch_starts[:, None] + offsets[None, :]], dtype=np.int64
            )
            x, y = _tokens_pair_to_device(chunk, device=device)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                logits, _ = model(x, targets=None)  # type: ignore[misc]
            bsz, seq_len, vocab_size = logits.shape
            per_tok_nll = F.cross_entropy(
                logits.float().reshape(-1, vocab_size),
                y.reshape(-1),
                reduction="none",
            ).view(bsz, seq_len)
            block_nll = per_tok_nll.mean(dim=1)

            top1_hits = logits.argmax(dim=-1) == y
            k_top = min(5, vocab_size)
            top5_idx = torch.topk(logits, k=k_top, dim=-1).indices
            top5_hits = (top5_idx == y.unsqueeze(-1)).any(dim=-1)

            total_nll_nats += float(per_tok_nll.sum(dtype=torch.float64).item())
            total_top1_hits += float(top1_hits.sum(dtype=torch.int64).item())
            total_top5_hits += float(top5_hits.sum(dtype=torch.int64).item())
            total_tokens += int(y.numel())

            block_nll_parts.append(block_nll.cpu().numpy().astype(np.float32, copy=False))
            block_top1_parts.append(
                top1_hits.float().mean(dim=1).cpu().numpy().astype(np.float32, copy=False)
            )
            block_top5_parts.append(
                top5_hits.float().mean(dim=1).cpu().numpy().astype(np.float32, copy=False)
            )
    finally:
        if is_path:
            close_token_array(data)
            del data
        if was_training:
            model.train()

    if ctx.is_distributed:
        reduce_device = device if device.type == "cuda" else torch.device("cpu")
        stats = torch.tensor(
            [total_nll_nats, total_top1_hits, total_top5_hits, float(total_tokens)],
            dtype=torch.float64,
            device=reduce_device,
        )
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        total_nll_nats = float(stats[0].item())
        total_top1_hits = float(stats[1].item())
        total_top5_hits = float(stats[2].item())
        total_tokens = round(stats[3].item())

    if total_tokens <= 0:
        raise ValueError(
            f"Không có token hợp lệ nào được đánh giá từ {bin_source if is_path else 'eval'}."
        )

    local_nll = np.concatenate(block_nll_parts) if block_nll_parts else np.empty(0, dtype=np.float32)
    local_t1 = np.concatenate(block_top1_parts) if block_top1_parts else np.empty(0, dtype=np.float32)
    local_t5 = np.concatenate(block_top5_parts) if block_top5_parts else np.empty(0, dtype=np.float32)

    if ctx.is_distributed:
        gathered_all: list[Any] = [None] * ctx.world_size
        dist.all_gather_object(
            gathered_all,
            (local_nll.tolist(), local_t1.tolist(), local_t5.tolist()),
        )
        if ctx.is_master:
            all_nll = np.asarray([v for part in gathered_all for v in part[0]], dtype=np.float32)
            all_t1 = np.asarray([v for part in gathered_all for v in part[1]], dtype=np.float32)
            all_t5 = np.asarray([v for part in gathered_all for v in part[2]], dtype=np.float32)
        else:
            all_nll = local_nll
            all_t1 = local_t1
            all_t5 = local_t5
    else:
        all_nll = local_nll
        all_t1 = local_t1
        all_t5 = local_t5

    avg_nll_nats = total_nll_nats / total_tokens
    top1_acc = total_top1_hits / total_tokens
    top5_acc = total_top5_hits / total_tokens
    ppl = compute_ppl(avg_nll_nats)
    num_blocks = int(all_nll.size) if ctx.is_master else (total_tokens // max(1, block_size))

    if ctx.is_master and bootstrap_resamples > 0 and all_nll.size > 0:
        loss_ci95 = bootstrap_ci_mean(all_nll, n_resamples=bootstrap_resamples, seed=bootstrap_seed)
        top1_acc_ci95 = bootstrap_ci_mean(all_t1, n_resamples=bootstrap_resamples, seed=bootstrap_seed + 1)
        top5_acc_ci95 = bootstrap_ci_mean(all_t5, n_resamples=bootstrap_resamples, seed=bootstrap_seed + 2)
    else:
        loss_ci95 = [avg_nll_nats, avg_nll_nats]
        top1_acc_ci95 = [top1_acc, top1_acc]
        top5_acc_ci95 = [top5_acc, top5_acc]

    return {
        "avg_nll_nats": avg_nll_nats,
        "total_nll_nats": total_nll_nats,
        "total_tokens": total_tokens,
        "num_blocks": num_blocks,
        "ppl": ppl,
        "top1_acc": top1_acc,
        "top5_acc": top5_acc,
        "loss_ci95": loss_ci95,
        "ppl_ci95": [compute_ppl(loss_ci95[0]), compute_ppl(loss_ci95[1])],
        "top1_acc_ci95": top1_acc_ci95,
        "top5_acc_ci95": top5_acc_ci95,
    }


def count_split_chars(bin_path: Path, data_dir: Path, split: str = "test") -> tuple[int, str]:
    """Đếm số ký tự chuẩn của một split theo thứ tự ưu tiên của Thành viên C."""
    meta_path = data_dir / "meta.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            value = int(meta["splits"][split]["num_nfc_chars"])
            if value > 0:
                return value, f"Đã dùng splits.{split}.num_nfc_chars từ meta.json."
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            pass

    tokenizer_path = data_dir / "tokenizer.json"
    if tokenizer_path.is_file():
        try:
            from tokenizers import Tokenizer

            tokenizer = Tokenizer.from_file(str(tokenizer_path))
            data = np.memmap(bin_path, dtype="<u2", mode="r")
            try:
                total_chars = 0
                for start in range(0, len(data), 4096):
                    chunk = [int(t) for t in data[start : start + 4096]]
                    total_chars += len(tokenizer.decode(chunk, skip_special_tokens=True))
            finally:
                close_token_array(data)
                del data
            if total_chars > 0:
                return (
                    total_chars,
                    f"Đã giải mã {bin_path.name} bằng tokenizer.json (skip_special_tokens=True).",
                )
        except ImportError:
            pass

    data = np.memmap(bin_path, dtype="<u2", mode="r")
    try:
        est = len(data) * 4
    finally:
        close_token_array(data)
        del data
    return est, "Ước lượng thô 4 ký tự/token vì thiếu meta.json và tokenizers."


def count_test_chars(test_bin_path: Path, data_dir: Path) -> tuple[int, str]:
    """Đếm số ký tự chuẩn của tập test theo thứ tự ưu tiên của Thành viên C."""
    return count_split_chars(test_bin_path, data_dir, split="test")


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    """Gỡ toàn bộ lớp bọc ``DistributedDataParallel`` (``.module``) và ``torch.compile`` (``_orig_mod``)."""
    current = model
    while hasattr(current, "module") or hasattr(current, "_orig_mod"):
        if hasattr(current, "module"):
            current = current.module  # type: ignore[assignment]
        elif hasattr(current, "_orig_mod"):
            current = current._orig_mod  # type: ignore[assignment]
    return current


def strip_state_dict_prefixes(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Loại bỏ tiền tố ``module.`` và ``_orig_mod.`` ở mọi cấp lồng nhau trong ``state_dict``."""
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


def configure_optimizer(
    model: GPT,
    lr: float,
    weight_decay: float,
    betas: tuple[float, float],
    device_type: str,
) -> torch.optim.AdamW:
    """Khởi tạo ``AdamW`` phân nhóm decay (2D có decay, 1D LayerNorm/bias không decay)."""
    seen_ptrs: set[int] = set()
    decay_params: list[torch.nn.Parameter] = []
    nodecay_params: list[torch.nn.Parameter] = []

    for param in model.parameters():
        if not param.requires_grad:
            continue
        ptr = param.data_ptr()
        if ptr in seen_ptrs:
            continue
        seen_ptrs.add(ptr)
        if param.dim() >= 2:
            decay_params.append(param)
        else:
            nodecay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    kwargs: dict[str, Any] = {"lr": lr, "betas": betas, "eps": 1e-8}
    if device_type == "cuda" and "fused" in inspect.signature(torch.optim.AdamW).parameters:
        kwargs["fused"] = True
    return torch.optim.AdamW(param_groups, **kwargs)


def get_lr(
    step: int,
    warmup_steps: int,
    max_steps: int,
    max_lr: float,
    min_lr: float,
) -> float:
    """Tính learning rate theo lịch trình Linear Warmup + Cosine Decay."""
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * float(step + 1) / float(warmup_steps)
    if step >= max_steps or max_steps <= warmup_steps:
        return min_lr
    progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


def _make_grad_scaler(enabled: bool) -> Any:
    """Tạo GradScaler tương thích mọi phiên bản PyTorch 2.x."""
    if hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=enabled)
        except TypeError:
            return torch.amp.GradScaler(enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def save_checkpoint_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Ghi checkpoint nguyên tử qua tệp tạm ``.tmp`` rồi ``os.replace`` tránh hỏng file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def _build_checkpoint_payload(
    raw_model: GPT,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    completed_steps: int,
    tokens_seen: int,
    train_loss: float,
    val_loss: float,
    best_val_loss: float,
    args: argparse.Namespace,
    git_commit: str,
    data_fingerprint: dict[str, Any],
) -> dict[str, Any]:
    """Đóng gói dictionary checkpoint chuẩn khớp hợp đồng với Thành viên A và C."""
    raw_sd = raw_model.state_dict()
    return {
        "config": raw_model.config.to_dict(),
        "model_state_dict": strip_state_dict_prefixes(raw_sd),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": {
            "step": completed_steps,
            "max_steps": args.max_steps,
            "warmup_steps": args.warmup_steps,
            "max_lr": args.lr,
            "min_lr": args.min_lr,
        },
        "scaler_state_dict": scaler.state_dict() if scaler.is_enabled() else None,
        "step": completed_steps,
        "tokens_seen": tokens_seen,
        "train_loss": float(train_loss),
        "val_loss": float(val_loss),
        "best_val_loss": float(best_val_loss),
        "git_commit": git_commit,
        "data_fingerprint": data_fingerprint,
        "rng_states": _capture_rng_states(),
    }


def _append_metrics_csv(csv_path: Path, row: dict[str, Any]) -> None:
    """Ghi thêm một dòng log chuẩn vào ``train_metrics.csv``."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TRAIN_METRICS_HEADER)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def _compute_rep_n(token_ids: Sequence[int], n: int = 4) -> float:
    """Tính tỷ lệ lặp n-gram trong danh sách token mới sinh."""
    if len(token_ids) < n or n <= 0:
        return 0.0
    total = len(token_ids) - n + 1
    unique = {tuple(token_ids[i : i + n]) for i in range(total)}
    return float(1.0 - len(unique) / total)


def _compute_distinct_n(token_ids: Sequence[int], n: int = 2) -> float:
    """Tính tỷ lệ đa dạng n-gram (Distinct-N) trong danh sách token mới sinh."""
    if len(token_ids) < n or n <= 0:
        return 0.0
    total = len(token_ids) - n + 1
    unique = {tuple(token_ids[i : i + n]) for i in range(total)}
    return float(len(unique) / total)


@torch.inference_mode()
def run_golden_prompts_eval(
    model: GPT,
    tokenizer: Any,
    prompts: Sequence[str],
    device: torch.device,
    step: int,
    max_new_tokens: int = 64,
    out_jsonl: Path | None = None,
) -> dict[str, Any]:
    """Sinh mẫu định tính trên bộ Golden Prompts (Greedy + Balanced) và ghi JSONL."""
    was_training = model.training
    model.eval()
    eos_id: int | None = tokenizer.token_to_id("<|endoftext|>")
    samples: list[dict[str, Any]] = []
    rep4_greedy_list: list[float] = []
    rep4_bal_list: list[float] = []
    dist2_bal_list: list[float] = []

    try:
        for prompt in prompts:
            enc = tokenizer.encode(prompt)
            prompt_ids = enc.ids
            if not prompt_ids:
                continue
            if len(prompt_ids) > model.config.block_size:
                prompt_ids = prompt_ids[-model.config.block_size :]
            x = torch.tensor([prompt_ids], dtype=torch.long, device=device)

            out_greedy = model.generate(
                x,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                eos_token_id=eos_id,
                use_cache=True,
            )
            gen_greedy = out_greedy[0, len(prompt_ids) :].tolist()
            if eos_id is not None and eos_id in gen_greedy:
                gen_greedy = gen_greedy[: gen_greedy.index(eos_id)]

            out_bal = model.generate(
                x,
                max_new_tokens=max_new_tokens,
                temperature=0.8,
                top_p=0.9,
                repetition_penalty=1.15,
                eos_token_id=eos_id,
                use_cache=True,
            )
            gen_bal = out_bal[0, len(prompt_ids) :].tolist()
            if eos_id is not None and eos_id in gen_bal:
                gen_bal = gen_bal[: gen_bal.index(eos_id)]

            rep4_g = _compute_rep_n(gen_greedy, n=4)
            rep4_b = _compute_rep_n(gen_bal, n=4)
            dist2_b = _compute_distinct_n(gen_bal, n=2)
            rep4_greedy_list.append(rep4_g)
            rep4_bal_list.append(rep4_b)
            dist2_bal_list.append(dist2_b)

            samples.append(
                {
                    "prompt": prompt,
                    "greedy_text": tokenizer.decode(gen_greedy, skip_special_tokens=True),
                    "balanced_text": tokenizer.decode(gen_bal, skip_special_tokens=True),
                    "rep4_greedy": round(rep4_g, 4),
                    "rep4_balanced": round(rep4_b, 4),
                    "distinct2_balanced": round(dist2_b, 4),
                }
            )
    finally:
        model.train(was_training)

    record = {
        "step": int(step),
        "mean_rep4_greedy": round(
            sum(rep4_greedy_list) / max(1, len(rep4_greedy_list)), 4
        ),
        "mean_rep4_balanced": round(sum(rep4_bal_list) / max(1, len(rep4_bal_list)), 4),
        "mean_distinct2_balanced": round(
            sum(dist2_bal_list) / max(1, len(dist2_bal_list)), 4
        ),
        "num_prompts": len(samples),
        "samples": samples,
    }
    if out_jsonl is not None:
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with out_jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def _sync_artifacts_to_hf(
    files: Sequence[Path],
    hf_repo_id: str,
    path_prefix: str,
) -> None:
    """Tùy chọn đồng bộ checkpoint/log lên Hugging Face Hub bằng ``HF_TOKEN``."""
    if not hf_repo_id:
        return
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        print("[HF Hub] Có --hf_repo_id nhưng thiếu biến môi trường HF_TOKEN; bỏ qua sync.")
        return
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.create_repo(repo_id=hf_repo_id, repo_type="model", private=True, exist_ok=True)
        for fpath in files:
            if not fpath.is_file():
                continue
            remote_path = f"{path_prefix.rstrip('/')}/{fpath.name}".lstrip("/")
            api.upload_file(
                path_or_fileobj=str(fpath),
                path_in_repo=remote_path,
                repo_id=hf_repo_id,
                repo_type="model",
            )
        print(f"[HF Hub] Đã đồng bộ {[f.name for f in files if f.is_file()]} -> {hf_repo_id}")
    except Exception as exc:  # noqa: BLE001
        print(f"[HF Hub Warning] Không thể upload lúc này (huấn luyện vẫn an toàn): {exc}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Phân tích và kiểm tra các tham số dòng lệnh của pipeline Pre-training."""
    parser = argparse.ArgumentParser(
        description="Huấn luyện Pre-training Mini-GPT tiếng Việt (AMP FP16, T4 x2 DDP, Resume)."
    )
    parser.add_argument("--config", type=Path, default=None, help="Đường dẫn file config YAML.")
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=Path("/kaggle/input/mini-gpt-vi-data"),
        help="Thư mục dữ liệu từ Thành viên A.",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=Path("checkpoints/gpt_run"),
        help="Thư mục lưu ckpt_latest.pt và ckpt_best.pt.",
    )
    parser.add_argument(
        "--log_dir",
        type=Path,
        default=Path("outputs/logs/gpt_run"),
        help="Thư mục lưu train_metrics.csv, run_manifest.json và TensorBoard.",
    )
    parser.add_argument("--run_name", type=str, default="", help="Tên định danh lượt chạy.")
    parser.add_argument("--batch_size", type=int, default=32, help="Micro-batch size trên mỗi GPU.")
    parser.add_argument("--grad_accum_steps", type=int, default=8, help="Số bước tích lũy gradient.")
    parser.add_argument("--max_steps", type=int, default=20000, help="Tổng số optimizer step.")
    parser.add_argument("--lr", type=float, default=6e-4, help="Learning rate cực đại.")
    parser.add_argument("--min_lr", type=float, default=-1.0, help="Learning rate tối thiểu (<0: 0.1*lr).")
    parser.add_argument("--warmup_steps", type=int, default=-1, help="Số bước warmup (<0: tự chọn 3% max_steps).")
    parser.add_argument("--weight_decay", type=float, default=0.1, help="Weight decay cho ma trận >= 2D.")
    parser.add_argument("--beta1", type=float, default=0.9, help="AdamW beta1.")
    parser.add_argument("--beta2", type=float, default=0.95, help="AdamW beta2.")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="Ngưỡng cắt chuẩn gradient.")
    parser.add_argument("--amp", action="store_true", help="Bật torch.amp FP16 + GradScaler trên CUDA.")
    parser.add_argument("--resume", type=Path, default=None, help="Đường dẫn ckpt_latest.pt để resume.")
    parser.add_argument("--eval_interval", type=int, default=250, help="Chu kỳ đánh giá validation.")
    parser.add_argument("--eval_iters", type=int, default=50, help="Số batch validation mỗi lần đánh giá (<=0: toàn tập).")
    parser.add_argument("--log_interval", type=int, default=25, help="Chu kỳ in log huấn luyện.")
    parser.add_argument("--save_interval", type=int, default=250, help="Chu kỳ lưu ckpt_latest.pt.")
    parser.add_argument("--seed", type=int, default=42, help="Hạt giống ngẫu nhiên.")
    parser.add_argument(
        "--max_wall_hours",
        type=float,
        default=11.4,
        help="Tự động lưu & dừng an toàn trước mốc 12h Kaggle (<=0 để tắt).",
    )
    parser.add_argument(
        "--milestone_tokens",
        type=int,
        default=0,
        help="Nếu >0, lưu snapshot riêng ckpt_scaling_snapshot.pt khi vượt ngưỡng token này.",
    )
    parser.add_argument("--hf_repo_id", type=str, default="", help="Repo ID trên Hugging Face Hub để backup.")
    parser.add_argument("--hf_path_prefix", type=str, default="", help="Thư mục con trên HF Hub.")
    parser.add_argument("--wandb", action="store_true", help="Gửi log sang Weights & Biases (cần WANDB_API_KEY).")
    parser.add_argument("--wandb_project", type=str, default="mini-gpt-vi", help="Tên project W&B.")
    parser.add_argument("--no_tensorboard", action="store_true", help="Tắt ghi event TensorBoard.")
    parser.add_argument("--no_eval_test", action="store_true", help="Bỏ qua bước đánh giá tập test cuối run.")
    parser.add_argument(
        "--preload_ram_max_mb",
        type=int,
        default=DEFAULT_PRELOAD_RAM_MAX_MB,
        help="Nạp sẵn các tệp .bin <= ngưỡng MB vào RAM thay vì memmap rời rạc (0 để luôn memmap).",
    )
    parser.add_argument(
        "--norm_style",
        type=str,
        choices=("pre", "post"),
        default=None,
        help="Ghi đè kiểu chuẩn hóa LayerNorm ('pre' hoặc 'post') cho Micro-Ablation.",
    )
    parser.add_argument(
        "--no_tie_weights",
        action="store_true",
        help="Tắt chia sẻ trọng số wte và lm_head (tie_weights=False) cho Micro-Ablation.",
    )
    parser.add_argument(
        "--no_scale_residual_init",
        action="store_true",
        help="Tắt thu nhỏ std khởi tạo lớp chiếu residual 0.02/sqrt(2L) cho Micro-Ablation.",
    )
    parser.add_argument(
        "--eval_only_ckpt",
        type=Path,
        default=None,
        help="Chỉ nạp checkpoint GPT có sẵn (Pre-train/SFT) để đo loss, PPL, BPC, Top-1/Top-5 và 95%% CI.",
    )
    parser.add_argument(
        "--eval_split",
        type=str,
        choices=("test", "val"),
        default="test",
        help="Tên split nhị phân (.bin) dùng khi bật --eval_only_ckpt.",
    )
    parser.add_argument(
        "--eval_accuracy",
        action="store_true",
        help="Khi kết thúc train, chạy evaluate_split_extended để lưu thêm Top-1/Top-5 accuracy và 95%% Bootstrap CI.",
    )
    parser.add_argument(
        "--bootstrap_resamples",
        type=int,
        default=2000,
        help="Số lần lấy mẫu lại Bootstrap trên từng block để tính 95%% CI (0 để tắt).",
    )
    parser.add_argument(
        "--eval_out_json",
        type=Path,
        default=None,
        help="Đường dẫn tệp JSON lưu kết quả của --eval_only_ckpt.",
    )
    parser.add_argument(
        "--sample_interval",
        type=int,
        default=0,
        help="Chu kỳ sinh mẫu định tính Golden Prompts theo step (0 để tắt).",
    )
    parser.add_argument(
        "--sample_max_new_tokens",
        type=int,
        default=64,
        help="Số token tối đa sinh cho mỗi Golden Prompt.",
    )
    parser.add_argument(
        "--golden_prompts_file",
        type=Path,
        default=None,
        help="Tệp JSON danh sách prompt cố định (mặc định dùng DEFAULT_GOLDEN_PROMPTS).",
    )
    parser.add_argument(
        "--tokenizer_path",
        type=Path,
        default=None,
        help="Đường dẫn tokenizer.json cho Golden Prompts (mặc định data_dir/tokenizer.json).",
    )
    parser.add_argument(
        "--export_safetensors",
        action="store_true",
        help="Xuất mô hình tốt nhất sang out_dir/export_best (model.safetensors + config.json).",
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        choices=("adamw", "muon"),
        default="adamw",
        help="Chọn optimizer huấn luyện ('adamw' mặc định hoặc 'muon' cho ma trận 2D tầng ẩn).",
    )
    parser.add_argument(
        "--muon_lr",
        type=float,
        default=0.02,
        help="Learning rate cực đại cho các ma trận 2D tầng ẩn khi dùng --optimizer muon.",
    )
    parser.add_argument(
        "--muon_momentum",
        type=float,
        default=0.95,
        help="Hệ số động lượng Nesterov cho Muon.",
    )
    parser.add_argument(
        "--reset_scheduler_on_resume",
        action="store_true",
        help="Bắt đầu lại lịch Warmup + Cosine từ step hiện tại khi resume (ví dụ chạy tiếp epoch 3).",
    )

    args = parser.parse_args(argv)

    if args.eval_only_ckpt is None and args.config is None:
        parser.error("Cần truyền --config <yaml> khi huấn luyện hoặc --eval_only_ckpt <pt> khi chỉ đánh giá.")
    for name in ("batch_size", "grad_accum_steps", "max_steps", "eval_interval", "log_interval", "save_interval"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name} phải lớn hơn 0.")
    if args.sample_interval < 0 or args.sample_max_new_tokens <= 0:
        parser.error("--sample_interval phải >= 0 và --sample_max_new_tokens phải > 0.")
    if args.preload_ram_max_mb < 0:
        parser.error("--preload_ram_max_mb phải >= 0.")
    if args.bootstrap_resamples < 0:
        parser.error("--bootstrap_resamples phải >= 0.")
    if args.lr <= 0.0 or args.muon_lr <= 0.0 or args.weight_decay < 0.0 or args.grad_clip <= 0.0:
        parser.error("lr, muon_lr và grad_clip phải > 0; weight_decay phải >= 0.")
    if args.min_lr < 0.0:
        args.min_lr = 0.1 * args.lr
    if args.warmup_steps < 0:
        args.warmup_steps = max(1, min(1000, int(0.03 * args.max_steps)))
    if not args.run_name:
        if args.eval_only_ckpt is not None:
            args.run_name = args.eval_only_ckpt.stem
        elif args.config is not None:
            args.run_name = args.out_dir.name or args.config.stem
        else:
            args.run_name = args.out_dir.name or "gpt_run"
    return args


def _compute_param_breakdown(raw_model: GPT) -> tuple[int, int, int]:
    """Trả về ``(n_params, n_params_non_wpe, n_params_backbone)`` cho mô hình GPT."""
    n_params = raw_model.count_parameters(non_embedding=False)
    n_params_non_wpe = raw_model.count_parameters(non_embedding=True)
    wte_numel = raw_model.wte.weight.numel()
    lm_head_extra = 0 if raw_model.config.tie_weights else raw_model.lm_head.weight.numel()
    n_params_backbone = n_params_non_wpe - wte_numel - lm_head_extra
    return n_params, n_params_non_wpe, n_params_backbone


def _resolve_hardware_label(ctx: DistributedContext) -> str:
    """Trả về nhãn phần cứng CUDA/CPU dùng trong log và manifest."""
    if ctx.device.type == "cuda":
        return f"{torch.cuda.get_device_name(ctx.device)} x{ctx.world_size}"
    return "CPU"


def _compute_bpc_with_ci(
    avg_nll_nats: float,
    loss_ci95: list[float],
    total_tokens: int,
    total_chars: int,
) -> tuple[float, list[float]]:
    """Quy đổi NLL (nats/token) và 95% CI tương ứng sang đơn vị BPC."""
    bpc = compute_bpc(avg_nll_nats * total_tokens, total_chars)
    bpc_ci95 = [
        compute_bpc(loss_ci95[0] * total_tokens, total_chars),
        compute_bpc(loss_ci95[1] * total_tokens, total_chars),
    ]
    return bpc, bpc_ci95


def _run_eval_only_ckpt(
    args: argparse.Namespace,
    ctx: DistributedContext,
    start_wall: float,
) -> dict[str, Any]:
    """Đánh giá checkpoint GPT có sẵn trên ``val.bin`` / ``test.bin`` (Zero-Fabrication)."""
    ckpt_path = Path(args.eval_only_ckpt)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint GPT để đánh giá: {ckpt_path}")

    if not args.data_dir.exists() or not args.data_dir.is_dir():
        raise FileNotFoundError(
            f"Không tìm thấy thư mục dữ liệu: {args.data_dir}. "
            "Cần gắn dữ liệu thật từ Thành viên A (không tự tạo dữ liệu giả)."
        )
    split_bin = args.data_dir / f"{args.eval_split}.bin"
    tokenizer_path = args.data_dir / "tokenizer.json"
    missing = [p.name for p in (split_bin, tokenizer_path) if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Thiếu tệp dữ liệu bắt buộc tại {args.data_dir} cho chế độ đánh giá: {missing}."
        )

    raw_model = load_gpt_from_checkpoint(ckpt_path, map_location="cpu").to(ctx.device)
    config = raw_model.config
    amp_enabled = bool(args.amp and ctx.device.type == "cuda")
    n_params, n_params_non_wpe, n_params_backbone = _compute_param_breakdown(raw_model)
    hardware_label = _resolve_hardware_label(ctx)
    git_commit = get_git_commit_short()

    split_data: np.ndarray | None = None
    try:
        split_data, data_mode = load_token_array(
            split_bin,
            min_tokens=config.block_size + 1,
            vocab_size=config.vocab_size,
            preload_max_mb=args.preload_ram_max_mb,
        )
        metrics = evaluate_split_extended(
            raw_model,
            split_data,
            batch_size=args.batch_size,
            block_size=config.block_size,
            max_batches=0,
            device=ctx.device,
            use_amp=amp_enabled,
            ctx=ctx,
            bootstrap_resamples=args.bootstrap_resamples,
            bootstrap_seed=args.seed,
        )
    finally:
        close_token_array(split_data)

    if not ctx.is_master:
        return {
            "run_id": args.run_name,
            "checkpoint": str(ckpt_path),
            "eval_split": args.eval_split,
        }

    total_chars, char_note = count_split_chars(split_bin, args.data_dir, split=args.eval_split)
    bpc, bpc_ci95 = _compute_bpc_with_ci(
        metrics["avg_nll_nats"],
        metrics["loss_ci95"],
        metrics["total_tokens"],
        total_chars,
    )
    out_json = args.eval_out_json or (args.log_dir / f"{args.run_name}_eval_metrics.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "run_id": args.run_name,
        "checkpoint": str(ckpt_path),
        "eval_split": args.eval_split,
        "config": config.to_dict(),
        "n_params": n_params,
        "n_params_non_wpe": n_params_non_wpe,
        "n_params_backbone": n_params_backbone,
        "loss": metrics["avg_nll_nats"],
        "loss_ci95": metrics["loss_ci95"],
        "ppl": metrics["ppl"],
        "ppl_ci95": metrics["ppl_ci95"],
        "bpc": bpc,
        "bpc_ci95": bpc_ci95,
        "top1_acc": metrics["top1_acc"],
        "top1_acc_ci95": metrics["top1_acc_ci95"],
        "top5_acc": metrics["top5_acc"],
        "top5_acc_ci95": metrics["top5_acc_ci95"],
        "total_tokens": metrics["total_tokens"],
        "num_blocks": metrics["num_blocks"],
        "total_chars": total_chars,
        "char_note": char_note,
        "bootstrap_resamples": args.bootstrap_resamples,
        "eval_time_sec": round(time.monotonic() - start_wall, 2),
        "data_mode": data_mode,
        "hardware": hardware_label,
        "git_commit": git_commit,
        "data_fingerprint": compute_data_fingerprint(args.data_dir),
    }
    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[Eval-Only:{args.eval_split}] run={args.run_name} | loss={result['loss']:.4f} "
        f"(CI {result['loss_ci95'][0]:.4f}..{result['loss_ci95'][1]:.4f}) | "
        f"ppl={result['ppl']:.2f} | bpc={result['bpc']:.4f} | "
        f"top1={result['top1_acc'] * 100:.2f}% | top5={result['top5_acc'] * 100:.2f}% | "
        f"saved={out_json}"
    )
    return result


def train(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """Chạy toàn bộ vòng đời huấn luyện Pre-training (hoặc eval-only) và trả về tóm tắt."""
    args = parse_args(argv)
    ctx = setup_distributed()
    stop_flag = GracefulStopFlag()
    signal.signal(signal.SIGTERM, stop_flag.request_stop)
    signal.signal(signal.SIGINT, stop_flag.request_stop)

    start_wall = time.monotonic()
    tb_writer: Any = None
    wandb_run: Any = None
    train_data: np.ndarray | None = None
    val_data: np.ndarray | None = None
    test_data: np.ndarray | None = None

    try:
        set_seed(args.seed + ctx.rank)
        if args.eval_only_ckpt is not None:
            return _run_eval_only_ckpt(args, ctx, start_wall)

        assert args.config is not None
        config = GPTConfig.from_yaml(args.config)
        cfg_overrides = config.to_dict()
        if args.norm_style is not None:
            cfg_overrides["norm_style"] = args.norm_style
        if args.no_tie_weights:
            cfg_overrides["tie_weights"] = False
        if args.no_scale_residual_init:
            cfg_overrides["scale_residual_init"] = False
        config = GPTConfig(**cfg_overrides)
        data_paths = validate_data_dir(args.data_dir, require_test=not args.no_eval_test)
        data_fingerprint = compute_data_fingerprint(args.data_dir)

        train_bin = data_paths["train.bin"]
        val_bin = data_paths["val.bin"]
        test_bin = data_paths.get("test.bin")

        # Nạp sẵn vào RAM (hoặc memmap nếu vượt ngưỡng) sớm trước khi cấp phát GPU VRAM
        train_data, train_data_mode = load_token_array(
            train_bin,
            min_tokens=config.block_size + 1,
            vocab_size=config.vocab_size,
            preload_max_mb=args.preload_ram_max_mb,
        )
        val_data, _ = load_token_array(
            val_bin,
            min_tokens=config.block_size + 1,
            vocab_size=config.vocab_size,
            preload_max_mb=args.preload_ram_max_mb,
        )
        if test_bin is not None:
            test_data, _ = load_token_array(
                test_bin,
                min_tokens=config.block_size + 1,
                vocab_size=config.vocab_size,
                preload_max_mb=args.preload_ram_max_mb,
            )

        model: torch.nn.Module = GPT(config).to(ctx.device)
        raw_model = unwrap_model(model)
        assert isinstance(raw_model, GPT)

        n_params, n_params_non_wpe, n_params_backbone = _compute_param_breakdown(raw_model)
        git_commit = get_git_commit_short()
        tokens_per_step = args.batch_size * config.block_size * args.grad_accum_steps * ctx.world_size
        hardware_label = _resolve_hardware_label(ctx)
        amp_enabled = bool(args.amp and ctx.device.type == "cuda")

        if args.optimizer == "muon":
            from src.train.muon import configure_muon_optimizer

            optimizer: torch.optim.Optimizer = configure_muon_optimizer(
                raw_model,
                lr=args.lr,
                muon_lr=args.muon_lr,
                weight_decay=args.weight_decay,
                betas=(args.beta1, args.beta2),
                momentum=args.muon_momentum,
            )
        else:
            optimizer = configure_optimizer(
                raw_model,
                lr=args.lr,
                weight_decay=args.weight_decay,
                betas=(args.beta1, args.beta2),
                device_type=ctx.device.type,
            )
        scaler = _make_grad_scaler(enabled=amp_enabled)

        start_step = 0
        tokens_seen = 0
        best_val_loss = float("inf")
        last_val_loss = float("nan")
        last_train_loss = float("nan")
        milestone_saved = False

        if args.resume is not None:
            if not args.resume.is_file():
                raise FileNotFoundError(f"Không tìm thấy checkpoint để resume: {args.resume}")
            ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
            raw_model.load_state_dict(strip_state_dict_prefixes(ckpt["model_state_dict"]))
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            if ckpt.get("scaler_state_dict") is not None and scaler.is_enabled():
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            start_step = int(ckpt.get("step", 0))
            tokens_seen = int(ckpt.get("tokens_seen", 0))
            best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
            last_val_loss = float(ckpt.get("val_loss", float("nan")))
            last_train_loss = float(ckpt.get("train_loss", float("nan")))
            if not ctx.is_distributed or ctx.rank == 0:
                _restore_rng_states(ckpt.get("rng_states"))
            else:
                set_seed(args.seed + ctx.rank + start_step * 1009)
            milestone_saved = (args.out_dir / "ckpt_scaling_snapshot.pt").is_file() or (
                args.milestone_tokens > 0 and tokens_seen >= args.milestone_tokens
            )
            if ctx.is_master:
                print(
                    f"[Resume] Khôi phục từ {args.resume} | step={start_step} | "
                    f"tokens_seen={tokens_seen:,} | best_val_loss={best_val_loss:.4f}"
                )

        if ctx.is_distributed:
            device_ids = [ctx.local_rank] if ctx.device.type == "cuda" else None
            model = DDP(model, device_ids=device_ids)

        csv_path = args.log_dir / "train_metrics.csv"
        manifest_path = args.log_dir / "run_manifest.json"
        golden_jsonl_path = args.log_dir / "golden_samples.jsonl"
        golden_tokenizer: Any = None
        golden_prompts: list[str] = list(DEFAULT_GOLDEN_PROMPTS)
        manifest_data: dict[str, Any] = {}
        if ctx.is_master:
            if args.sample_interval > 0:
                tok_file = args.tokenizer_path or (args.data_dir / "tokenizer.json")
                if not tok_file.is_file():
                    raise FileNotFoundError(
                        f"Bật --sample_interval={args.sample_interval} nhưng thiếu tokenizer: {tok_file}"
                    )
                from tokenizers import Tokenizer

                golden_tokenizer = Tokenizer.from_file(str(tok_file))
                if args.golden_prompts_file is not None:
                    raw_gp = json.loads(args.golden_prompts_file.read_text(encoding="utf-8"))
                    if not isinstance(raw_gp, list) or not all(isinstance(p, str) for p in raw_gp):
                        raise ValueError("--golden_prompts_file phải là JSON list[str].")
                    golden_prompts = raw_gp
            args.out_dir.mkdir(parents=True, exist_ok=True)
            args.log_dir.mkdir(parents=True, exist_ok=True)
            if not args.no_tensorboard:
                os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
                os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "2")
                try:
                    from torch.utils.tensorboard import SummaryWriter

                    tb_writer = SummaryWriter(log_dir=str(args.log_dir / "tensorboard"))
                except ImportError:
                    tb_writer = None
            if args.wandb:
                try:
                    import wandb

                    wandb_run = wandb.init(
                        project=args.wandb_project,
                        name=args.run_name,
                        config={
                            **config.to_dict(),
                            "n_params": n_params,
                            "lr": args.lr,
                            "min_lr": args.min_lr,
                            "warmup_steps": args.warmup_steps,
                            "max_steps": args.max_steps,
                            "batch_size": args.batch_size,
                            "grad_accum_steps": args.grad_accum_steps,
                            "tokens_per_step": tokens_per_step,
                            "world_size": ctx.world_size,
                            "data_mode": train_data_mode,
                            "git_commit": git_commit,
                        },
                        resume="allow",
                    )
                except Exception as exc:  # noqa: BLE001
                    print(f"[W&B Warning] Bỏ qua W&B do không thể khởi tạo: {exc}")

            manifest_data = {
                "run_id": args.run_name,
                "model_config": str(args.config),
                "config": config.to_dict(),
                "n_params": n_params,
                "n_params_non_wpe": n_params_non_wpe,
                "n_params_backbone": n_params_backbone,
                "optimizer": args.optimizer,
                "lr": args.lr,
                "muon_lr": args.muon_lr if args.optimizer == "muon" else None,
                "min_lr": args.min_lr,
                "warmup_steps": args.warmup_steps,
                "batch_size": args.batch_size,
                "grad_accum_steps": args.grad_accum_steps,
                "seed": args.seed,
                "git_commit": git_commit,
                "hardware": hardware_label,
                "world_size": ctx.world_size,
                "tokens_per_step": tokens_per_step,
                "amp_fp16": amp_enabled,
                "data_mode": train_data_mode,
                "data_fingerprint": data_fingerprint,
                "start_step": start_step,
                "max_steps": args.max_steps,
            }
            manifest_path.write_text(
                json.dumps(manifest_data, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(
                f"[Start] run={args.run_name} | params={n_params:,} | {hardware_label} | "
                f"amp={amp_enabled} | data={train_data_mode} | tokens/step={tokens_per_step:,} | "
                f"commit={git_commit}"
            )

        loss_ema: float | None = None
        completed_steps = start_step
        stopped_early_reason: str | None = None
        stopped_early = False
        max_peak_vram_mb = 0.0
        tok_per_sec_samples: list[float] = []

        for step_idx in range(start_step, args.max_steps):
            step_t0 = time.perf_counter()
            if args.reset_scheduler_on_resume and start_step > 0:
                sched_step = step_idx - start_step
                sched_max = max(1, args.max_steps - start_step)
            else:
                sched_step = step_idx
                sched_max = args.max_steps
            current_lr = get_lr(sched_step, args.warmup_steps, sched_max, args.lr, args.min_lr)
            for group in optimizer.param_groups:
                group["lr"] = current_lr * float(group.get("lr_mult", 1.0))

            model.train()
            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0

            for micro_step in range(args.grad_accum_steps):
                batch_seed = (
                    args.seed
                    + step_idx * 10_007
                    + micro_step * max(1, ctx.world_size)
                    + ctx.rank
                )
                x, y = sample_train_batch(
                    train_data,
                    batch_size=args.batch_size,
                    block_size=config.block_size,
                    device=ctx.device,
                    batch_seed=batch_seed,
                )

                sync_context = (
                    model.no_sync()
                    if (ctx.is_distributed and micro_step < args.grad_accum_steps - 1)
                    else contextlib.nullcontext()
                )
                with sync_context:
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                        _, loss = model(x, targets=y)  # type: ignore[misc]
                    assert loss is not None
                    scaled_loss = loss / float(args.grad_accum_steps)
                    accum_loss += float(scaled_loss.item())
                    if amp_enabled:
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()

            if ctx.is_distributed:
                reduce_dev = ctx.device if ctx.device.type == "cuda" else torch.device("cpu")
                loss_t = torch.tensor([accum_loss], dtype=torch.float64, device=reduce_dev)
                dist.all_reduce(loss_t, op=dist.ReduceOp.AVG)
                accum_loss = float(loss_t.item())

            if not math.isfinite(accum_loss):
                if ctx.is_master:
                    print(
                        f"[WATCHDOG] Phát hiện loss không hữu hạn ({accum_loss}) ở step "
                        f"{step_idx + 1}; bỏ qua bước cập nhật trọng số."
                    )
                optimizer.zero_grad(set_to_none=True)
                if amp_enabled:
                    scaler.update()
                completed_steps = step_idx + 1
                tokens_seen += tokens_per_step
                continue

            if (
                ctx.is_master
                and loss_ema is not None
                and completed_steps > max(args.warmup_steps, 10)
                and accum_loss > 3.0 * loss_ema
            ):
                print(
                    f"[WATCHDOG] Cảnh báo loss tăng đột biến ở step {step_idx + 1}: "
                    f"{accum_loss:.4f} > 3 * EMA ({loss_ema:.4f})."
                )
            loss_ema = accum_loss if loss_ema is None else (0.95 * loss_ema + 0.05 * accum_loss)

            if amp_enabled:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            if amp_enabled:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            completed_steps = step_idx + 1
            tokens_seen += tokens_per_step
            last_train_loss = accum_loss
            dt_ms = (time.perf_counter() - step_t0) * 1000.0
            tok_per_sec = float(tokens_per_step) / max(dt_ms / 1000.0, 1e-9)
            peak_vram_mb = (
                torch.cuda.max_memory_allocated(ctx.device) / (1024**2)
                if ctx.device.type == "cuda"
                else 0.0
            )
            tok_per_sec_samples.append(tok_per_sec)
            max_peak_vram_mb = max(max_peak_vram_mb, peak_vram_mb)

            should_eval = (
                (completed_steps % args.eval_interval == 0)
                or (completed_steps == args.max_steps)
            )
            should_save = (
                (completed_steps % args.save_interval == 0)
                or (completed_steps == args.max_steps)
            )
            milestone_hit = (
                args.milestone_tokens > 0
                and not milestone_saved
                and tokens_seen >= args.milestone_tokens
            )

            did_eval = should_eval or milestone_hit
            if did_eval:
                val_loss, _, _ = evaluate_split(
                    model,
                    val_data,
                    batch_size=args.batch_size,
                    block_size=config.block_size,
                    max_batches=args.eval_iters,
                    device=ctx.device,
                    use_amp=amp_enabled,
                    ctx=ctx,
                )
                last_val_loss = val_loss
                val_ppl = compute_ppl(val_loss)
            else:
                val_ppl = float("nan")

            if ctx.is_master:
                if did_eval or (completed_steps % args.log_interval == 0):
                    val_str = f"{last_val_loss:.4f}" if math.isfinite(last_val_loss) else "n/a"
                    print(
                        f"step {completed_steps}/{args.max_steps} | tokens={tokens_seen:,} | "
                        f"train_loss={last_train_loss:.4f} | val_loss={val_str} | "
                        f"lr={current_lr:.6g} | {tok_per_sec:,.0f} tok/s"
                    )
                    _append_metrics_csv(
                        csv_path,
                        {
                            "run_id": args.run_name,
                            "model_config": str(args.config),
                            "n_params": n_params,
                            "git_commit": git_commit,
                            "step": completed_steps,
                            "tokens_seen": tokens_seen,
                            "train_loss": round(last_train_loss, 6),
                            "val_loss": round(last_val_loss, 6)
                            if (did_eval and math.isfinite(last_val_loss))
                            else "",
                            "val_ppl": round(val_ppl, 6)
                            if (did_eval and math.isfinite(val_ppl))
                            else "",
                            "lr": current_lr,
                            "dt_ms": round(dt_ms, 2),
                            "tok_per_sec": round(tok_per_sec, 1),
                            "peak_vram_mb": round(peak_vram_mb, 1),
                            "hardware": hardware_label,
                        },
                    )
                    if tb_writer is not None:
                        tb_writer.add_scalar("train/loss", last_train_loss, completed_steps)
                        tb_writer.add_scalar("train/lr", current_lr, completed_steps)
                        tb_writer.add_scalar("perf/tokens_per_sec", tok_per_sec, completed_steps)
                        if did_eval and math.isfinite(last_val_loss):
                            tb_writer.add_scalar("val/loss", last_val_loss, completed_steps)
                            tb_writer.add_scalar("val/ppl", val_ppl, completed_steps)
                    if wandb_run is not None:
                        wb_payload: dict[str, Any] = {
                            "train/loss": last_train_loss,
                            "train/lr": current_lr,
                            "tokens_seen": tokens_seen,
                            "perf/tokens_per_sec": tok_per_sec,
                        }
                        if did_eval and math.isfinite(last_val_loss):
                            wb_payload["val/loss"] = last_val_loss
                            wb_payload["val/ppl"] = val_ppl
                        wandb_run.log(wb_payload, step=completed_steps)

                ckpt_payload: dict[str, Any] | None = None
                if did_eval and math.isfinite(last_val_loss) and last_val_loss < best_val_loss:
                    best_val_loss = last_val_loss
                    ckpt_payload = _build_checkpoint_payload(
                        raw_model,
                        optimizer,
                        scaler,
                        completed_steps,
                        tokens_seen,
                        last_train_loss,
                        last_val_loss,
                        best_val_loss,
                        args,
                        git_commit,
                        data_fingerprint,
                    )
                    save_checkpoint_atomic(args.out_dir / "ckpt_best.pt", ckpt_payload)
                    print(f"[Best] Đã lưu ckpt_best.pt (val_loss={best_val_loss:.4f})")

                if milestone_hit:
                    if ckpt_payload is None:
                        ckpt_payload = _build_checkpoint_payload(
                            raw_model,
                            optimizer,
                            scaler,
                            completed_steps,
                            tokens_seen,
                            last_train_loss,
                            last_val_loss,
                            best_val_loss,
                            args,
                            git_commit,
                            data_fingerprint,
                        )
                    save_checkpoint_atomic(args.out_dir / "ckpt_scaling_snapshot.pt", ckpt_payload)
                    print(
                        f"[Milestone] Đã đóng băng ckpt_scaling_snapshot.pt tại tokens_seen={tokens_seen:,}"
                    )

                if should_save:
                    if ckpt_payload is None:
                        ckpt_payload = _build_checkpoint_payload(
                            raw_model,
                            optimizer,
                            scaler,
                            completed_steps,
                            tokens_seen,
                            last_train_loss,
                            last_val_loss,
                            best_val_loss,
                            args,
                            git_commit,
                            data_fingerprint,
                        )
                    save_checkpoint_atomic(args.out_dir / "ckpt_latest.pt", ckpt_payload)

                if (
                    args.sample_interval > 0
                    and golden_tokenizer is not None
                    and (
                        (completed_steps % args.sample_interval == 0)
                        or (completed_steps == args.max_steps)
                    )
                ):
                    gp_summary = run_golden_prompts_eval(
                        raw_model,
                        golden_tokenizer,
                        golden_prompts,
                        device=ctx.device,
                        step=completed_steps,
                        max_new_tokens=args.sample_max_new_tokens,
                        out_jsonl=golden_jsonl_path,
                    )
                    print(
                        f"[Golden@{completed_steps}] rep4_greedy={gp_summary['mean_rep4_greedy']:.3f} | "
                        f"rep4_bal={gp_summary['mean_rep4_balanced']:.3f} | "
                        f"dist2_bal={gp_summary['mean_distinct2_balanced']:.3f}"
                    )
                    if tb_writer is not None:
                        tb_writer.add_scalar("golden/rep4_greedy", gp_summary["mean_rep4_greedy"], completed_steps)
                        tb_writer.add_scalar("golden/rep4_balanced", gp_summary["mean_rep4_balanced"], completed_steps)
                        tb_writer.add_scalar("golden/distinct2_balanced", gp_summary["mean_distinct2_balanced"], completed_steps)
                    if wandb_run is not None:
                        wandb_run.log(
                            {
                                "golden/rep4_greedy": gp_summary["mean_rep4_greedy"],
                                "golden/rep4_balanced": gp_summary["mean_rep4_balanced"],
                                "golden/distinct2_balanced": gp_summary["mean_distinct2_balanced"],
                            },
                            step=completed_steps,
                        )

            if milestone_hit:
                milestone_saved = True

            wall_elapsed_hours = (time.monotonic() - start_wall) / 3600.0
            local_stop = 0
            if ctx.is_master:
                if stop_flag.stop_requested:
                    local_stop = 1
                    stopped_early_reason = f"signal:{stop_flag.signal_name}"
                elif args.max_wall_hours > 0 and wall_elapsed_hours >= args.max_wall_hours:
                    local_stop = 1
                    stopped_early_reason = f"max_wall_hours:{args.max_wall_hours}"

            if ctx.is_distributed:
                stop_dev = ctx.device if ctx.device.type == "cuda" else torch.device("cpu")
                stop_tensor = torch.tensor([local_stop], dtype=torch.int64, device=stop_dev)
                dist.broadcast(stop_tensor, src=0)
                local_stop = int(stop_tensor.item())

            if local_stop == 1:
                stopped_early = True
                if ctx.is_master:
                    print(f"[WallGuard] Dừng an toàn ({stopped_early_reason}) và lưu ckpt_latest.pt...")
                    payload = _build_checkpoint_payload(
                        raw_model,
                        optimizer,
                        scaler,
                        completed_steps,
                        tokens_seen,
                        last_train_loss,
                        last_val_loss,
                        best_val_loss,
                        args,
                        git_commit,
                        data_fingerprint,
                    )
                    save_checkpoint_atomic(args.out_dir / "ckpt_latest.pt", payload)
                    _sync_artifacts_to_hf(
                        [args.out_dir / "ckpt_latest.pt", args.out_dir / "ckpt_best.pt", csv_path],
                        args.hf_repo_id,
                        args.hf_path_prefix or args.run_name,
                    )
                break

        test_summary: dict[str, Any] = {}
        if (
            test_bin is not None
            and test_data is not None
            and not args.no_eval_test
            and not stopped_early
        ):
            if ctx.is_distributed:
                dist.barrier()
            best_ckpt_path = args.out_dir / "ckpt_best.pt"
            if best_ckpt_path.is_file():
                best_ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
                raw_model.load_state_dict(strip_state_dict_prefixes(best_ckpt["model_state_dict"]))
            if args.eval_accuracy:
                ext = evaluate_split_extended(
                    model,
                    test_data,
                    batch_size=args.batch_size,
                    block_size=config.block_size,
                    max_batches=0,
                    device=ctx.device,
                    use_amp=amp_enabled,
                    ctx=ctx,
                    bootstrap_resamples=args.bootstrap_resamples,
                    bootstrap_seed=args.seed,
                )
                if ctx.is_master:
                    total_chars, char_note = count_test_chars(test_bin, args.data_dir)
                    test_bpc, test_bpc_ci95 = _compute_bpc_with_ci(
                        ext["avg_nll_nats"],
                        ext["loss_ci95"],
                        ext["total_tokens"],
                        total_chars,
                    )
                    test_summary = {
                        "test_loss": ext["avg_nll_nats"],
                        "test_loss_ci95": ext["loss_ci95"],
                        "test_ppl": ext["ppl"],
                        "test_ppl_ci95": ext["ppl_ci95"],
                        "test_bpc": test_bpc,
                        "test_bpc_ci95": test_bpc_ci95,
                        "test_top1_acc": ext["top1_acc"],
                        "test_top1_acc_ci95": ext["top1_acc_ci95"],
                        "test_top5_acc": ext["top5_acc"],
                        "test_top5_acc_ci95": ext["top5_acc_ci95"],
                        "test_tokens": ext["total_tokens"],
                        "test_num_blocks": ext["num_blocks"],
                        "test_total_chars": total_chars,
                        "char_note": char_note,
                    }
                    print(
                        f"[Test] loss={ext['avg_nll_nats']:.4f} | ppl={ext['ppl']:.4f} | "
                        f"bpc={test_bpc:.4f} | top1={ext['top1_acc'] * 100:.2f}% | "
                        f"top5={ext['top5_acc'] * 100:.2f}% | ({char_note})"
                    )
            else:
                test_avg_nll, test_total_nats, test_tokens = evaluate_split(
                    model,
                    test_data,
                    batch_size=args.batch_size,
                    block_size=config.block_size,
                    max_batches=0,
                    device=ctx.device,
                    use_amp=amp_enabled,
                    ctx=ctx,
                )
                test_ppl = compute_ppl(test_avg_nll)
                if ctx.is_master:
                    total_chars, char_note = count_test_chars(test_bin, args.data_dir)
                    test_bpc = compute_bpc(test_total_nats, total_chars)
                    test_summary = {
                        "test_loss": test_avg_nll,
                        "test_ppl": test_ppl,
                        "test_bpc": test_bpc,
                        "test_tokens": test_tokens,
                        "test_total_chars": total_chars,
                        "char_note": char_note,
                    }
                    print(
                        f"[Test] loss={test_avg_nll:.4f} | ppl={test_ppl:.4f} | "
                        f"bpc={test_bpc:.4f} | ({char_note})"
                    )

        if ctx.is_master:
            export_dir: Path | None = None
            if args.export_safetensors and not stopped_early:
                best_ckpt_path = args.out_dir / "ckpt_best.pt"
                if best_ckpt_path.is_file():
                    best_ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
                    raw_model.load_state_dict(strip_state_dict_prefixes(best_ckpt["model_state_dict"]))
                export_dir = save_pretrained(
                    raw_model,
                    args.out_dir / "export_best",
                    extra_metadata={
                        "best_val_loss": best_val_loss if math.isfinite(best_val_loss) else None,
                        "tokens_seen": tokens_seen,
                        "git_commit": git_commit,
                    },
                )
                print(f"[Export] Đã xuất mô hình safetensors an toàn tại {export_dir}")

            _sync_artifacts_to_hf(
                [
                    args.out_dir / "ckpt_best.pt",
                    args.out_dir / "ckpt_latest.pt",
                    args.out_dir / "ckpt_scaling_snapshot.pt",
                    csv_path,
                ],
                args.hf_repo_id,
                args.hf_path_prefix or args.run_name,
            )
            summary = {
                **manifest_data,
                "completed_steps": completed_steps,
                "tokens_seen": tokens_seen,
                "best_val_loss": best_val_loss if math.isfinite(best_val_loss) else None,
                "last_train_loss": last_train_loss if math.isfinite(last_train_loss) else None,
                "stopped_early_reason": stopped_early_reason,
                "train_time_sec": round(time.monotonic() - start_wall, 2),
                "mean_tok_per_sec": round(
                    sum(tok_per_sec_samples) / max(1, len(tok_per_sec_samples)), 1
                ),
                "peak_vram_mb": round(max_peak_vram_mb, 1),
                "test_metrics": test_summary,
                "export_dir": str(export_dir) if export_dir is not None else None,
            }
            manifest_path.write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            return summary

        return {
            "run_id": args.run_name,
            "completed_steps": completed_steps,
            "tokens_seen": tokens_seen,
        }
    finally:
        close_token_array(train_data)
        close_token_array(val_data)
        close_token_array(test_data)
        if tb_writer is not None:
            tb_writer.flush()
            tb_writer.close()
        if wandb_run is not None:
            wandb_run.finish()
        cleanup_distributed(ctx)


if __name__ == "__main__":
    train()
