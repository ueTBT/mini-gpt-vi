"""Đánh giá mô hình n-gram trên dữ liệu Mini-GPT tiếng Việt."""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

try:
    from src.eval.metrics import compute_bpc
    from src.models.ngram_lm import KneserNeyNGramLM
except ModuleNotFoundError:
    # Hỗ trợ chạy trực tiếp tệp này từ thư mục gốc của dự án.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.eval.metrics import compute_bpc
    from src.models.ngram_lm import KneserNeyNGramLM


DEFAULT_CHUNK_SIZE = 4096


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Phân tích các tham số dòng lệnh của chương trình."""
    parser = argparse.ArgumentParser(
        description="Đánh giá mô hình ngôn ngữ n-gram Kneser-Ney trên dữ liệu token."
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=Path("/kaggle/input/mini-gpt-vi-data"),
        help="Thư mục chứa train.bin, val.bin, test.bin, tokenizer.json và meta.json.",
    )
    parser.add_argument(
        "--n",
        type=int,
        choices=(3, 4, 5),
        default=3,
        help="Bậc n-gram, hỗ trợ 3, 4 hoặc 5.",
    )
    parser.add_argument(
        "--discount",
        type=float,
        default=0.75,
        help="Hệ số chiết khấu Kneser-Ney trong khoảng (0, 1).",
    )
    parser.add_argument(
        "--vocab_size",
        type=int,
        default=16384,
        help="Kích thước từ điển token.",
    )
    parser.add_argument(
        "--max_train_tokens",
        type=int,
        default=None,
        help="Số token train tối đa; bỏ trống để dùng toàn bộ.",
    )
    parser.add_argument(
        "--output_path",
        type=Path,
        default=Path("results/ngram_results.json"),
        help="Đường dẫn lưu kết quả JSON.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Chạy nhanh với dữ liệu token giả lập, không cần data_dir.",
    )
    args = parser.parse_args(argv)

    if not args.dry_run and args.data_dir is None:
        parser.error("Cần cung cấp --data_dir, hoặc dùng --dry_run để chạy dữ liệu giả.")
    if not 0.0 < args.discount < 1.0:
        parser.error("--discount phải nằm trong khoảng (0, 1).")
    if args.vocab_size <= 0:
        parser.error("--vocab_size phải lớn hơn 0.")
    if args.max_train_tokens is not None and args.max_train_tokens <= 0:
        parser.error("--max_train_tokens phải lớn hơn 0.")
    return args


def load_memmap(path: Path) -> np.memmap:
    """Mở tệp nhị phân token dạng uint16 bằng ánh xạ bộ nhớ."""
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp dữ liệu: {path}")
    return np.memmap(path, dtype="<u2", mode="r")


def create_dry_run_data() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo ba tập token nhỏ có quy luật lặp để kiểm thử toàn bộ luồng."""
    motif = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.uint16)
    train_tokens = np.tile(motif, 2500)
    val_tokens = np.tile(motif, 250)
    test_tokens = np.tile(motif, 250)
    return train_tokens, val_tokens, test_tokens


def load_data(args: argparse.Namespace) -> Tuple[Any, Any, Any, bool]:
    """Đọc dữ liệu thật hoặc tạo dữ liệu giả khi bật chế độ dry-run."""
    if args.dry_run:
        print("Đang chạy chế độ kiểm thử nhanh với dữ liệu token giả lập.")
        train, val, test = create_dry_run_data()
        return train, val, test, False

    assert args.data_dir is not None
    train = load_memmap(args.data_dir / "train.bin")
    val = load_memmap(args.data_dir / "val.bin")
    test = load_memmap(args.data_dir / "test.bin")
    return train, val, test, (args.data_dir / "tokenizer.json").is_file()


def read_meta_test_chars(data_dir: Path) -> Optional[int]:
    """Đọc số ký tự chuẩn của tập test từ meta.json nếu trường tồn tại."""
    meta_path = data_dir / "meta.json"
    if not meta_path.is_file():
        return None
    with meta_path.open("r", encoding="utf-8") as meta_file:
        meta = json.load(meta_file)
    try:
        value = meta["splits"]["test"]["num_nfc_chars"]
        total_chars = int(value)
    except (KeyError, TypeError, ValueError):
        return None
    return total_chars if total_chars > 0 else None


def count_chars_with_tokenizer(
    tokens: Any, tokenizer_path: Path, chunk_size: int = DEFAULT_CHUNK_SIZE
) -> int:
    """Giải mã token theo từng chunk và đếm tổng số ký tự UTF-8 hiển thị.

    Việc xử lý từng chunk giúp tránh tạo một chuỗi giải mã rất lớn trong RAM.
    """
    try:
        from tokenizers import Tokenizer
    except ImportError as error:
        raise RuntimeError(
            "Không thể dùng tokenizer.json vì chưa cài thư viện tokenizers."
        ) from error

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    total_chars = 0
    for start in range(0, len(tokens), chunk_size):
        chunk = [int(token) for token in tokens[start : start + chunk_size]]
        decoded = tokenizer.decode(chunk, skip_special_tokens=True)
        total_chars += len(decoded)
    return total_chars


def estimate_chars(tokens: Any) -> int:
    """Ước lượng số ký tự khi không thể giải mã bằng tokenizer."""
    return len(tokens) * 4


def evaluate(args: argparse.Namespace) -> Dict[str, Any]:
    """Huấn luyện, đánh giá và trả về toàn bộ kết quả của mô hình n-gram."""
    train_tokens, val_tokens, test_tokens, tokenizer_exists = load_data(args)
    train_for_fit = train_tokens
    if args.max_train_tokens is not None:
        train_for_fit = train_tokens[: args.max_train_tokens]

    print(f"Số token train dùng để huấn luyện: {len(train_for_fit):,}")
    print(f"Số token validation: {len(val_tokens):,}")
    print(f"Số token test: {len(test_tokens):,}")

    model = KneserNeyNGramLM(
        n=args.n,
        discount=args.discount,
        vocab_size=args.vocab_size,
    )

    train_start = time.perf_counter()
    model.fit(train_for_fit)
    train_time = time.perf_counter() - train_start

    eval_start = time.perf_counter()
    val_metrics = model.evaluate(val_tokens)
    test_metrics = model.evaluate(test_tokens)
    eval_time = time.perf_counter() - eval_start

    if args.dry_run:
        total_chars = estimate_chars(test_tokens)
        char_note = "Số ký tự test được ước lượng vì đang chạy dry-run."
        print(char_note)
    elif args.data_dir is not None:
        total_chars = read_meta_test_chars(args.data_dir) or 0
        if total_chars > 0:
            char_note = "Đã dùng số ký tự chuẩn của tập test từ meta.json."
            print(char_note)
        elif tokenizer_exists:
            total_chars = count_chars_with_tokenizer(
                test_tokens, args.data_dir / "tokenizer.json"
            )
            char_note = "Đã giải mã test bằng tokenizer.json với skip_special_tokens=True."
            print(char_note)
        else:
            total_chars = estimate_chars(test_tokens)
            char_note = "Số ký tự test được ước lượng vì thiếu meta.json và tokenizer.json."
            print(char_note)
    elif tokenizer_exists and args.data_dir is not None:
        total_chars = count_chars_with_tokenizer(
            test_tokens, args.data_dir / "tokenizer.json"
        )
        char_note = "Đã giải mã phần test bằng tokenizer.json với skip_special_tokens=True."
        print(char_note)
    else:
        total_chars = estimate_chars(test_tokens)
        char_note = "Số ký tự test được ước lượng vì thiếu tokenizer.json."
        print(char_note)

    test_bpc = compute_bpc(test_metrics["total_nll_nats"], total_chars)
    return {
        "cau_hinh": {
            "n": args.n,
            "discount": args.discount,
            "vocab_size": args.vocab_size,
            "max_train_tokens": args.max_train_tokens,
            "dry_run": args.dry_run,
            "data_dir": str(args.data_dir) if args.data_dir is not None else None,
        },
        "ket_qua": {
            "val_ppl": val_metrics["ppl"],
            "test_ppl": test_metrics["ppl"],
            "test_bpc": test_bpc,
            "train_time_sec": train_time,
            "eval_time_sec": eval_time,
            "val_total_nll_nats": val_metrics["total_nll_nats"],
            "val_avg_nll": val_metrics["avg_nll"],
            "test_total_nll_nats": test_metrics["total_nll_nats"],
            "test_avg_nll": test_metrics["avg_nll"],
            "test_total_chars": total_chars,
            "ghi_chu_so_ky_tu": char_note,
        },
    }


def print_summary(results: Dict[str, Any]) -> None:
    """In bảng tóm tắt các chỉ số đánh giá ra màn hình."""
    metrics = results["ket_qua"]
    print("\n===== TÓM TẮT ĐÁNH GIÁ N-GRAM =====")
    print(f"PPL validation : {metrics['val_ppl']:.6f}")
    print(f"PPL test       : {metrics['test_ppl']:.6f}")
    print(f"BPC test       : {metrics['test_bpc']:.6f}")
    print(f"Thời gian train: {metrics['train_time_sec']:.3f} giây")
    print(f"Thời gian đánh giá: {metrics['eval_time_sec']:.3f} giây")
    print("==================================")


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Chạy quy trình đánh giá và lưu kết quả vào tệp JSON."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    results = evaluate(args)
    print_summary(results)

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("w", encoding="utf-8") as output_file:
        json.dump(results, output_file, ensure_ascii=False, indent=2)
    print(f"Đã lưu kết quả vào: {args.output_path}")


if __name__ == "__main__":
    main()
