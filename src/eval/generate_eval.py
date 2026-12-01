##Sinh hàng loạt văn bản và xuất kết quả đánh giá Human Eval.

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

try:
    from src.eval.metrics import evaluate_generated_texts
    from src.models.gpt import load_gpt_from_checkpoint
    from src.models.lstm_lm import LSTMLM
    from src.train.sft_data import format_sft_prompt
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.eval.metrics import evaluate_generated_texts
    from src.models.gpt import load_gpt_from_checkpoint
    from src.models.lstm_lm import LSTMLM
    from src.train.sft_data import format_sft_prompt


DEFAULT_TOKENIZER_PATH = "/kaggle/input/mini-gpt-vi-data/tokenizer.json"
END_OF_TEXT_ID = 1


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ##Phân tích và kiểm tra tham số dòng lệnh.
    parser = argparse.ArgumentParser(
        description="Sinh văn bản hàng loạt và tạo bảng chấm Human Eval."
    )
    parser.add_argument(
        "--model_type",
        choices=("lstm", "gpt"),
        default="lstm",
        help="Loại mô hình sinh văn bản.",
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="Đường dẫn checkpoint mô hình.")
    parser.add_argument(
        "--tokenizer_path",
        type=Path,
        default=Path(DEFAULT_TOKENIZER_PATH),
        help="Đường dẫn tokenizer.json.",
    )
    parser.add_argument(
        "--prompts_path",
        type=Path,
        default=Path("src/eval/eval_prompts.json"),
        help="Đường dẫn bộ prompt đánh giá.",
    )
    parser.add_argument(
        "--output_json",
        type=Path,
        default=Path("results/gen_eval.json"),
        help="Đường dẫn lưu kết quả JSON.",
    )
    parser.add_argument(
        "--output_csv",
        type=Path,
        default=Path("results/human_eval_sheet.csv"),
        help="Đường dẫn xuất bảng CSV Human Eval.",
    )
    parser.add_argument("--max_new_tokens", type=int, default=80, help="Số token tối đa sinh thêm.")
    parser.add_argument("--temperature", type=float, default=0.8, help="Nhiệt độ sinh văn bản.")
    parser.add_argument("--top_k", type=int, default=40, help="Số token tối đa trong top-k.")
    parser.add_argument("--top_p", type=float, default=0.9, help="Ngưỡng xác suất tích lũy top-p.")
    parser.add_argument("--seed", type=int, default=42, help="Hạt giống ngẫu nhiên.")
    parser.add_argument(
        "--sft_format",
        action="store_true",
        help="Bọc prompt theo đúng định dạng SFT (<|user|>\\n...\\n<|assistant|>\\n).",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Sinh văn bản mẫu, không cần checkpoint hoặc tokenizer thật.",
    )
    args = parser.parse_args(argv)

    if args.max_new_tokens < 0:
        parser.error("--max_new_tokens không được âm.")
    if args.temperature <= 0:
        parser.error("--temperature phải lớn hơn 0.")
    if args.top_k <= 0:
        parser.error("--top_k phải lớn hơn 0.")
    if not 0.0 < args.top_p <= 1.0:
        parser.error("--top_p phải nằm trong khoảng (0, 1].")
    if not args.dry_run and args.model_type in ("lstm", "gpt") and args.checkpoint is None:
        parser.error("Cần cung cấp --checkpoint khi không dùng --dry_run.")
    return args


def set_seed(seed: int) -> None:
    ##Cố định các nguồn ngẫu nhiên để kết quả có thể tái lập.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_prompts(path: Path) -> List[Dict[str, Any]]:
    ##Đọc danh sách prompt từ tệp JSON và kiểm tra các trường bắt buộc.
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp prompt: {path}")
    with path.open("r", encoding="utf-8") as prompt_file:
        prompts = json.load(prompt_file)
    if not isinstance(prompts, list):
        raise ValueError("Tệp prompt phải chứa một danh sách JSON.")
    for item in prompts:
        if not isinstance(item, dict) or "id" not in item or "prompt" not in item:
            raise ValueError("Mỗi prompt phải có ít nhất trường id và prompt.")
    return prompts


def load_tokenizer(path: Path) -> Any:
    ##Nạp tokenizer Hugging Face từ tokenizer.json.
    try:
        from tokenizers import Tokenizer
    except ImportError as error:
        raise RuntimeError("Cần cài thư viện tokenizers để chạy đánh giá thật.") from error
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tokenizer: {path}")
    return Tokenizer.from_file(str(path))


def load_lstm(checkpoint_path: Path, device: torch.device) -> LSTMLM:
    ##Khởi tạo LSTM và nạp trọng số từ checkpoint.
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model = LSTMLM().to(device)
    try:
        model.load_state_dict(state_dict)
    except RuntimeError as error:
        raise RuntimeError(
            "Checkpoint không khớp cấu hình LSTMLM mặc định. "
            "Hãy dùng checkpoint được huấn luyện với cùng cấu hình mô hình."
        ) from error
    model.eval()
    return model


def load_gpt(checkpoint_path: Path, device: torch.device) -> Any:
    ##Khởi tạo GPT và nạp trọng số từ checkpoint.
    model = load_gpt_from_checkpoint(
        checkpoint_path=checkpoint_path,
        map_location=device,
    )
    model.to(device)
    model.eval()
    return model


def cut_at_end_token(token_ids: List[int], eos_token_id: int = END_OF_TEXT_ID) -> List[int]:
    ##Cắt phần sinh tại token kết thúc văn bản.
    try:
        end_position = token_ids.index(eos_token_id)
    except ValueError:
        return token_ids
    return token_ids[:end_position]


def generate_with_model(
    prompt: str,
    model: Any,
    tokenizer: Any,
    args: argparse.Namespace,
    device: torch.device,
) -> str:
    ##Mã hóa prompt, sinh token mới và giải mã riêng phần token mới.
    model_prompt = format_sft_prompt(prompt) if args.sft_format else prompt
    encoded = tokenizer.encode(model_prompt)
    prompt_ids = list(encoded.ids)
    if not prompt_ids:
        raise ValueError("Tokenizer không tạo được token cho prompt.")
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    eos_token_id = tokenizer.token_to_id("<|endoftext|>")
    if eos_token_id is None:
        eos_token_id = END_OF_TEXT_ID
    with torch.no_grad():
        if args.model_type == "gpt":
            output_ids = model.generate(
                input_ids,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                eos_token_id=eos_token_id,
                use_cache=True,
            )
        else:
            output_ids = model.generate(
                input_ids,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
            )
    generated_ids = output_ids[0, len(prompt_ids) :].tolist()
    generated_ids = cut_at_end_token([int(token_id) for token_id in generated_ids], eos_token_id=eos_token_id)
    text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return text.strip() if args.sft_format else text


def generate_dry_text(prompt: str, index: int) -> str:
    ##Tạo văn bản tiếng Việt giả lập để kiểm tra nhanh toàn bộ luồng.
    templates = (
        " Đây là đoạn văn mẫu được sinh để phục vụ đánh giá. ",
        " Nội dung được tạo tự động và sẽ được chấm về độ trôi chảy. ",
        " Mô hình tiếp tục câu prompt theo một cách đơn giản. ",
    )
    return templates[index % len(templates)] + "Mẫu số " + str(index + 1) + "."


def generate_samples(args: argparse.Namespace, prompts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    ##Sinh văn bản cho toàn bộ prompt theo nhánh mô hình được chọn.
    if args.dry_run:
        print("Đang chạy chế độ kiểm thử nhanh với văn bản mẫu tiếng Việt.")
        model = None
        tokenizer = None
        device = torch.device("cpu")
    elif args.model_type == "lstm":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = load_tokenizer(args.tokenizer_path)
        model = load_lstm(args.checkpoint, device)
        print(f"Đã nạp mô hình LSTM trên thiết bị: {device}.")
    elif args.model_type == "gpt":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = load_tokenizer(args.tokenizer_path)
        model = load_gpt(args.checkpoint, device)
        print(f"Đã nạp mô hình GPT trên thiết bị: {device} (sft_format={args.sft_format}).")
    else:
        raise ValueError(f"Loại mô hình chưa được hỗ trợ: {args.model_type}")

    samples: List[Dict[str, Any]] = []
    for index, item in enumerate(prompts):
        prompt = str(item["prompt"])
        if args.dry_run:
            generated_text = generate_dry_text(prompt, index)
        else:
            generated_text = generate_with_model(prompt, model, tokenizer, args, device)
        samples.append(
            {
                "id": item["id"],
                "category": item.get("category", ""),
                "prompt": prompt,
                "generated_text": generated_text,
            }
        )
        print(f"Đã xử lý prompt {index + 1}/{len(prompts)}.")
    return samples


def write_outputs(
    args: argparse.Namespace,
    samples: List[Dict[str, Any]],
    metrics: Dict[str, float],
) -> None:
    ##Ghi kết quả JSON và bảng CSV Human Eval.
    result = {
        "cau_hinh": {
            "model_type": args.model_type,
            "checkpoint": str(args.checkpoint) if args.checkpoint is not None else None,
            "tokenizer_path": str(args.tokenizer_path),
            "prompts_path": str(args.prompts_path),
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_k": args.top_k,
            "top_p": args.top_p,
            "seed": args.seed,
            "sft_format": args.sft_format,
            "dry_run": args.dry_run,
        },
        "text_metrics": metrics,
        "samples": samples,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open("w", encoding="utf-8") as json_file:
        json.dump(result, json_file, ensure_ascii=False, indent=2)

    fields = [
        "id",
        "category",
        "prompt",
        "generated_text",
        "fluency_1_5",
        "coherence_1_5",
        "grammar_1_5",
        "notes",
    ]
    with args.output_csv.open("w", encoding="utf-8-sig", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        for sample in samples:
            writer.writerow({**sample, "fluency_1_5": "", "coherence_1_5": "", "grammar_1_5": "", "notes": ""})


def main(argv: Optional[Sequence[str]] = None) -> None:
    ##Chạy sinh hàng loạt, tính metrics và xuất hai tệp kết quả.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    set_seed(args.seed)
    prompts = load_prompts(args.prompts_path)
    samples = generate_samples(args, prompts)
    generated_texts = [sample["generated_text"] for sample in samples]
    metrics = evaluate_generated_texts(generated_texts)
    write_outputs(args, samples, metrics)

    print("\n===== TÓM TẮT ĐÁNH GIÁ VĂN BẢN SINH =====")
    print(f"Distinct-1: {metrics['distinct_1']:.4f}")
    print(f"Distinct-2: {metrics['distinct_2']:.4f}")
    print(f"Lặp 4-gram: {metrics['rep_4']:.4f}")
    print(f"Đã lưu JSON: {args.output_json}")
    print(f"Đã lưu CSV : {args.output_csv}")
    print("==========================================")


if __name__ == "__main__":
    main()