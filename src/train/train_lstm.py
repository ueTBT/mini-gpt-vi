"""Huấn luyện và đánh giá mô hình ngôn ngữ LSTM cho Mini-GPT tiếng Việt."""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.amp import GradScaler, autocast
from torch.nn.utils import clip_grad_norm_

try:
    from src.eval.metrics import compute_bpc, compute_ppl
    from src.models.lstm_lm import LSTMLM
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.eval.metrics import compute_bpc, compute_ppl
    from src.models.lstm_lm import LSTMLM


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Đọc và kiểm tra các tham số dòng lệnh."""
    parser = argparse.ArgumentParser(
        description="Huấn luyện mô hình ngôn ngữ LSTM trên dữ liệu token tiếng Việt."
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=Path("/kaggle/input/mini-gpt-vi-data"),
        help="Thư mục chứa các tệp dữ liệu, tokenizer.json và meta.json.",
    )
    parser.add_argument("--vocab_size", type=int, default=16384, help="Kích thước từ điển.")
    parser.add_argument("--embed_dim", type=int, default=512, help="Kích thước embedding.")
    parser.add_argument("--hidden_dim", type=int, default=512, help="Kích thước trạng thái ẩn.")
    parser.add_argument("--num_layers", type=int, default=2, help="Số tầng LSTM.")
    parser.add_argument("--dropout", type=float, default=0.2, help="Tỷ lệ dropout.")
    parser.add_argument("--context_length", type=int, default=256, help="Độ dài mỗi đoạn huấn luyện.")
    parser.add_argument("--batch_size", type=int, default=64, help="Kích thước batch.")
    parser.add_argument("--max_steps", type=int, default=5000, help="Số bước huấn luyện tối đa.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Tốc độ học cực đại.")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Hệ số suy giảm trọng số.")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="Ngưỡng cắt gradient.")
    parser.add_argument("--eval_interval", type=int, default=500, help="Khoảng cách giữa các lần đánh giá.")
    parser.add_argument("--eval_iters", type=int, default=100, help="Số batch dùng khi đánh giá.")
    parser.add_argument(
        "--checkpoint_dir",
        type=Path,
        default=Path("checkpoints/lstm"),
        help="Thư mục lưu checkpoint.",
    )
    parser.add_argument("--resume", type=Path, default=None, help="Checkpoint .pt cần nạp để huấn luyện tiếp.")
    parser.add_argument(
        "--output_path",
        type=Path,
        default=Path("results/lstm_results.json"),
        help="Đường dẫn lưu kết quả JSON.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Hạt giống ngẫu nhiên.")
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Chạy nhanh với dữ liệu giả và cấu hình nhỏ trên CPU.",
    )
    args = parser.parse_args(argv)

    if not args.dry_run and args.data_dir is None:
        parser.error("Cần cung cấp --data_dir hoặc bật --dry_run.")
    for name in ("vocab_size", "embed_dim", "hidden_dim", "num_layers", "context_length", "batch_size", "max_steps", "eval_interval", "eval_iters"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name} phải lớn hơn 0.")
    if args.dropout < 0 or args.dropout >= 1:
        parser.error("--dropout phải nằm trong khoảng [0, 1).")
    if args.lr <= 0 or args.weight_decay < 0 or args.grad_clip <= 0:
        parser.error("Các tham số lr, grad_clip phải dương và weight_decay không được âm.")
    return args


def set_seed(seed: int) -> None:
    """Cố định các nguồn ngẫu nhiên để kết quả có thể tái lập."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def create_dry_run_data() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo dữ liệu token giả có quy luật lặp để kiểm thử nhanh."""
    motif = np.arange(1, 17, dtype=np.uint16)
    train = np.tile(motif, 100)
    val = np.tile(motif, 20)
    test = np.tile(motif, 20)
    return train, val, test


def load_data(args: argparse.Namespace) -> Tuple[Any, Any, Any, bool]:
    """Đọc dữ liệu uint16 bằng memmap hoặc tạo dữ liệu giả."""
    if args.dry_run:
        print("Đang chạy chế độ kiểm thử nhanh với dữ liệu giả.")
        return (*create_dry_run_data(), False)

    assert args.data_dir is not None
    arrays = []
    for name in ("train", "val", "test"):
        path = args.data_dir / f"{name}.bin"
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy tệp dữ liệu: {path}")
        arrays.append(np.memmap(path, dtype="<u2", mode="r"))
    return (*arrays, (args.data_dir / "tokenizer.json").is_file())


def get_batch(
    data: Any,
    batch_size: int,
    context_length: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Lấy batch đoạn token ngẫu nhiên và tạo mục tiêu lệch phải một vị trí."""
    if len(data) <= context_length:
        raise ValueError("Dữ liệu phải dài hơn context_length.")
    starts = np.random.randint(0, len(data) - context_length, size=batch_size)
    offsets = np.arange(context_length + 1)
    indices = starts[:, None] + offsets[None, :]
    batch = np.asarray(data[indices], dtype=np.int64)
    x = torch.from_numpy(batch[:, :-1]).to(device=device, dtype=torch.long)
    y = torch.from_numpy(batch[:, 1:]).to(device=device, dtype=torch.long)
    return x, y


def learning_rate_at_step(step: int, base_lr: float, max_steps: int, warmup_steps: int) -> float:
    """Tính learning rate theo warmup tuyến tính và cosine annealing."""
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    if max_steps <= warmup_steps:
        return base_lr
    progress = min(max((step - warmup_steps) / (max_steps - warmup_steps), 0.0), 1.0)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def set_learning_rate(optimizer: torch.optim.Optimizer, learning_rate: float) -> None:
    """Cập nhật learning rate cho tất cả nhóm tham số của optimizer."""
    for group in optimizer.param_groups:
        group["lr"] = learning_rate


def evaluate_model(
    model: LSTMLM,
    data: Any,
    batch_size: int,
    context_length: int,
    eval_iters: int,
    device: torch.device,
) -> float:
    """Tính loss trung bình trên một số batch đánh giá cố định."""
    was_training = model.training
    model.eval()
    losses: List[float] = []
    with torch.no_grad():
        for _ in range(eval_iters):
            x, y = get_batch(data, batch_size, context_length, device)
            with autocast(device_type=device.type, enabled=device.type == "cuda"):
                _, loss, _ = model(x, y)
            assert loss is not None
            losses.append(float(loss.item()))
    if was_training:
        model.train()
    return float(np.mean(losses))


def read_meta_test_chars(data_dir: Optional[Path]) -> Optional[int]:
    """Đọc số ký tự chuẩn của tập test từ meta.json nếu có."""
    if data_dir is None:
        return None
    meta_path = data_dir / "meta.json"
    if not meta_path.is_file():
        return None
    with meta_path.open("r", encoding="utf-8") as meta_file:
        meta = json.load(meta_file)
    try:
        total_chars = int(meta["splits"]["test"]["num_nfc_chars"])
    except (KeyError, TypeError, ValueError):
        return None
    return total_chars if total_chars > 0 else None


def count_test_chars(
    test_tokens: Any,
    data_dir: Optional[Path],
    tokenizer_path: Optional[Path],
    dry_run: bool,
) -> Tuple[int, str]:
    """Đếm ký tự test theo meta.json, tokenizer hoặc giá trị ước lượng."""
    if dry_run:
        return len(test_tokens) * 4, "Số ký tự test được ước lượng vì đang chạy dry-run."

    meta_chars = read_meta_test_chars(data_dir)
    if meta_chars is not None and meta_chars == len(test_tokens):
        print("Đã dùng số ký tự chuẩn của tập test từ meta.json.")
        return meta_chars, "Đã dùng số ký tự chuẩn từ meta.json."

    if tokenizer_path is not None and tokenizer_path.is_file():
        try:
            from tokenizers import Tokenizer
        except ImportError:
            print("Chưa cài tokenizers; số ký tự test sẽ được ước lượng.")
        else:
            tokenizer = Tokenizer.from_file(str(tokenizer_path))
            total_chars = 0
            for start in range(0, len(test_tokens), 4096):
                chunk = [int(token) for token in test_tokens[start : start + 4096]]
                total_chars += len(tokenizer.decode(chunk, skip_special_tokens=True))
            print("Đã giải mã test bằng tokenizer.json với skip_special_tokens=True.")
            return total_chars, "Đã giải mã bằng tokenizer.json với skip_special_tokens=True."

    print("Số ký tự test được ước lượng vì thiếu meta.json và tokenizer.json.")
    return len(test_tokens) * 4, "Số ký tự test được ước lượng bằng bốn lần số token."


def evaluate_test_loss(
    model: LSTMLM,
    test_tokens: Any,
    batch_size: int,
    context_length: int,
    device: torch.device,
) -> Tuple[float, int]:
    """Đánh giá loss toàn bộ test theo các đoạn không chồng lấn."""
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for start in range(0, len(test_tokens) - context_length, context_length):
            end = min(start + context_length + 1, len(test_tokens))
            chunk = np.asarray(test_tokens[start:end], dtype=np.int64)
            if len(chunk) < 2:
                continue
            x = torch.from_numpy(chunk[:-1][None, :]).to(device=device, dtype=torch.long)
            y = torch.from_numpy(chunk[1:][None, :]).to(device=device, dtype=torch.long)
            with autocast(device_type=device.type, enabled=device.type == "cuda"):
                _, loss, _ = model(x, y)
            assert loss is not None
            count = y.numel()
            total_loss += float(loss.item()) * count
            total_tokens += count
    if was_training:
        model.train()
    if total_tokens == 0:
        raise ValueError("Tập test không đủ token để đánh giá.")
    return total_loss / total_tokens, total_tokens


def save_checkpoint(
    path: Path,
    model: LSTMLM,
    optimizer: torch.optim.Optimizer,
    step: int,
    best_val_loss: float,
) -> None:
    """Lưu trạng thái mô hình, optimizer và tiến độ huấn luyện."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "step": step,
            "best_val_loss": best_val_loss,
        },
        path,
    )


def train(args: argparse.Namespace) -> Dict[str, Any]:
    """Thực hiện huấn luyện, đánh giá và lưu checkpoint mô hình."""
    if args.dry_run:
        args.max_steps = 10
        args.eval_interval = 5
        args.eval_iters = 2
        args.batch_size = 4
        args.context_length = 32
        args.embed_dim = 64
        args.hidden_dim = 64

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.dry_run else "cpu")
    train_data, val_data, test_data, tokenizer_exists = load_data(args)
    print(f"Thiết bị huấn luyện: {device}")

    model = LSTMLM(
        vocab_size=args.vocab_size,
        embed_dim=args.embed_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = GradScaler("cuda", enabled=device.type == "cuda")
    start_step = 0
    best_val_loss = float("inf")

    if args.resume is not None:
        if not args.resume.is_file():
            raise FileNotFoundError(f"Không tìm thấy checkpoint để tiếp tục: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_step = int(checkpoint.get("step", 0)) + 1
        best_val_loss = float(checkpoint.get("best_val_loss", float("inf")))
        print(f"Đã nạp checkpoint từ bước {start_step - 1}.")

    warmup_steps = max(1, min(500, args.max_steps // 10))
    train_history: List[Dict[str, float]] = []
    val_history: List[Dict[str, float]] = []
    train_start = time.perf_counter()
    model.train()

    for step in range(start_step, args.max_steps):
        learning_rate = learning_rate_at_step(step, args.lr, args.max_steps, warmup_steps)
        set_learning_rate(optimizer, learning_rate)
        x, y = get_batch(train_data, args.batch_size, args.context_length, device)
        optimizer.zero_grad(set_to_none=True)
        with autocast(device_type=device.type, enabled=device.type == "cuda"):
            _, loss, _ = model(x, y)
        assert loss is not None
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        train_history.append({"step": float(step), "loss": float(loss.item()), "lr": learning_rate})

        should_evaluate = (step + 1) % args.eval_interval == 0 or step == start_step
        if should_evaluate:
            val_loss = evaluate_model(
                model, val_data, args.batch_size, args.context_length, args.eval_iters, device
            )
            val_ppl = compute_ppl(val_loss)
            val_history.append({"step": float(step), "loss": val_loss, "ppl": val_ppl})
            print(
                f"Bước {step + 1}/{args.max_steps} | train_loss={loss.item():.4f} | "
                f"val_loss={val_loss:.4f} | val_ppl={val_ppl:.4f} | lr={learning_rate:.6g}"
            )
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(args.checkpoint_dir / "best.pt", model, optimizer, step, best_val_loss)
                print("Đã lưu checkpoint tốt nhất.")
        save_checkpoint(args.checkpoint_dir / "last.pt", model, optimizer, step, best_val_loss)

    train_time = time.perf_counter() - train_start
    best_path = args.checkpoint_dir / "best.pt"
    if best_path.is_file():
        best_checkpoint = torch.load(best_path, map_location=device)
        model.load_state_dict(best_checkpoint["model_state_dict"])
        best_val_loss = float(best_checkpoint.get("best_val_loss", best_val_loss))

    test_loss, test_token_count = evaluate_test_loss(
        model, test_data, args.batch_size, args.context_length, device
    )
    tokenizer_path = None
    if tokenizer_exists and args.data_dir is not None:
        tokenizer_path = args.data_dir / "tokenizer.json"
    total_chars, char_note = count_test_chars(
        test_data, args.data_dir, tokenizer_path, args.dry_run
    )
    test_nll = test_loss * test_token_count
    test_ppl = compute_ppl(test_loss)
    test_bpc = compute_bpc(test_nll, total_chars)

    return {
        "cau_hinh": {
            "vocab_size": args.vocab_size,
            "embed_dim": args.embed_dim,
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "dropout": args.dropout,
            "context_length": args.context_length,
            "batch_size": args.batch_size,
            "max_steps": args.max_steps,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "grad_clip": args.grad_clip,
            "seed": args.seed,
            "thiet_bi": str(device),
            "dry_run": args.dry_run,
            "data_dir": str(args.data_dir) if args.data_dir is not None else None,
        },
        "ket_qua": {
            "best_val_loss": best_val_loss,
            "val_ppl": compute_ppl(best_val_loss),
            "test_loss": test_loss,
            "test_ppl": test_ppl,
            "test_bpc": test_bpc,
            "test_total_nll_nats": test_nll,
            "test_total_chars": total_chars,
            "train_time_sec": train_time,
            "ghi_chu_so_ky_tu": char_note,
        },
        "lich_su": {
            "train_loss": train_history,
            "val_loss": val_history,
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Chạy huấn luyện và ghi kết quả cuối cùng ra JSON."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    results = train(args)
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("w", encoding="utf-8") as output_file:
        json.dump(results, output_file, ensure_ascii=False, indent=2)
    metrics = results["ket_qua"]
    print("\n===== TÓM TẮT HUẤN LUYỆN LSTM =====")
    print(f"Val PPL : {metrics['val_ppl']:.6f}")
    print(f"Test PPL: {metrics['test_ppl']:.6f}")
    print(f"Test BPC: {metrics['test_bpc']:.6f}")
    print(f"Đã lưu kết quả vào: {args.output_path}")
    print("===================================")


if __name__ == "__main__":
    main()
