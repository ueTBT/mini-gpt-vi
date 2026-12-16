"""Lưới suy luận Sampling có kiểm soát và trực quan hóa Attention Map tiếng Việt (Tuần 5).

Module thuộc phạm vi Thành viên B (Model & Training Lead):
- B5.2: Thực nghiệm lưới Sampling 12 cấu hình (One-Factor-at-a-Time: Greedy,
  Temperature {0.5, 0.8, 1.0, 1.2}, Top-k {10, 40, 100}, Top-p {0.8, 0.9, 0.95}
  và tổ hợp thực dụng T=0.8, Top-p=0.9) trên 50 prompt chuẩn của Thành viên C,
  tính các chỉ số Distinct-1, Distinct-2, Rep-4 qua ``src/eval/metrics.py``.
- B5.3: Trích xuất ``return_attn_weights=True`` từ ``src/models/gpt.py``, tính thống kê
  chuyên môn hóa các attention head tiếng Việt và xuất biểu đồ vector ``.pdf`` + ``.png``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Tránh xung đột hai bản sao libiomp5md.dll (MKL + PyTorch) khi vẽ matplotlib trên Windows
if sys.platform == "win32":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch

try:
    from src.eval.metrics import evaluate_generated_texts
    from src.models.gpt import GPT, load_gpt_from_checkpoint
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from src.eval.metrics import evaluate_generated_texts
    from src.models.gpt import GPT, load_gpt_from_checkpoint

DEFAULT_TOKENIZER_PATH = Path("/kaggle/input/datasets/nxb1102/mini-gpt-vi-data/tokenizer.json")
DEFAULT_PROMPTS_PATH = Path("src/eval/eval_prompts.json")
DEFAULT_OUT_DIR = Path("results/sampling_grid")
DEFAULT_EOS_TOKEN_ID = 1

OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9"]

DEFAULT_ATTENTION_SENTENCES: tuple[str, ...] = (
    "Trí tuệ nhân tạo đang thay đổi cách con người làm việc.",
    "Thủ đô của Việt Nam là thành phố nào?",
    "Các bạn sinh viên tình nguyện vẫn có mặt từ sớm để hỗ trợ thí sinh.",
)


@dataclass(frozen=True)
class SamplingConfig:
    """Mô tả một điểm cấu hình giải mã trong lưới Sampling Tuần 5."""

    config_name: str
    group: str
    temperature: float
    top_k: int | None
    top_p: float | None
    label: str


SAMPLING_GRID_CONFIGS: tuple[SamplingConfig, ...] = (
    SamplingConfig("greedy", "greedy", 0.0, None, None, "Greedy (T=0.0)"),
    SamplingConfig("temp_0.5", "temperature", 0.5, None, 1.0, "T=0.5"),
    SamplingConfig("temp_0.8", "temperature", 0.8, None, 1.0, "T=0.8"),
    SamplingConfig("temp_1.0", "temperature", 1.0, None, 1.0, "T=1.0"),
    SamplingConfig("temp_1.2", "temperature", 1.2, None, 1.0, "T=1.2"),
    SamplingConfig("topk_10", "top_k", 1.0, 10, 1.0, "Top-k=10"),
    SamplingConfig("topk_40", "top_k", 1.0, 40, 1.0, "Top-k=40"),
    SamplingConfig("topk_100", "top_k", 1.0, 100, 1.0, "Top-k=100"),
    SamplingConfig("topp_0.8", "top_p", 1.0, None, 0.8, "Top-p=0.8"),
    SamplingConfig("topp_0.9", "top_p", 1.0, None, 0.9, "Top-p=0.9"),
    SamplingConfig("topp_0.95", "top_p", 1.0, None, 0.95, "Top-p=0.95"),
    SamplingConfig("combo_t0.8_p0.9", "practical_combo", 0.8, None, 0.9, "T=0.8, Top-p=0.9"),
)

SAMPLE_CSV_COLUMNS: list[str] = [
    "prompt_id",
    "category",
    "config_name",
    "group",
    "temperature",
    "top_k",
    "top_p",
    "seed",
    "prompt",
    "generated_text",
    "num_generated_tokens",
    "stopped_by_eos",
    "latency_ms",
]

SUMMARY_CSV_COLUMNS: list[str] = [
    "config_name",
    "group",
    "label",
    "temperature",
    "top_k",
    "top_p",
    "num_prompts",
    "distinct_1",
    "distinct_2",
    "rep_4",
    "avg_gen_tokens",
    "avg_words",
    "eos_rate",
    "avg_latency_ms",
    "tokens_per_sec",
]


def _configure_matplotlib() -> None:
    """Thiết lập font hỗ trợ dấu tiếng Việt và phong cách chuẩn bài báo ACL."""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial Unicode MS", "Liberation Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def set_seed(seed: int) -> None:
    """Cố định seed cho ``random``, ``numpy`` và ``torch`` để tái lập kết quả."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    """Chọn thiết bị chạy suy luận (``auto``, ``cpu`` hoặc ``cuda``)."""
    normalized = device_arg.strip().lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalized == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Đã yêu cầu --device cuda nhưng máy không có CUDA GPU khả dụng.")
        return torch.device("cuda")
    if normalized == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Giá trị --device không hợp lệ: '{device_arg}'. Chỉ hỗ trợ auto/cpu/cuda.")


def validate_inputs(
    ckpt_path: Path,
    tokenizer_path: Path,
    prompts_path: Path | None = None,
) -> None:
    """Cổng kiểm tra dữ liệu thật (Zero-Fabrication): ném ``FileNotFoundError`` nếu thiếu."""
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy checkpoint GPT tại '{ckpt_path}'. "
            "Không tự tạo trọng số giả."
        )
    if not tokenizer_path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy tokenizer.json thật của Thành viên A tại '{tokenizer_path}'. "
            "Không tự tạo tokenizer giả."
        )
    if prompts_path is not None and not prompts_path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy bộ prompt đánh giá của Thành viên C tại '{prompts_path}'."
        )


def load_tokenizer(path: Path) -> Any:
    """Nạp BPE Tokenizer Hugging Face từ tệp ``tokenizer.json``."""
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tokenizer.json tại '{path}'.")
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise RuntimeError("Cần cài đặt thư viện 'tokenizers' để chạy sample_grid.") from exc
    return Tokenizer.from_file(str(path))


def resolve_eos_token_id(tokenizer: Any) -> int:
    """Đọc động ID của ``<|endoftext|>`` từ ``tokenizer.json`` (fallback về 1)."""
    eos_id = tokenizer.token_to_id("<|endoftext|>")
    return int(eos_id) if eos_id is not None else DEFAULT_EOS_TOKEN_ID


def load_prompts(path: Path) -> list[dict[str, Any]]:
    """Đọc danh sách prompt từ ``eval_prompts.json`` và kiểm tra schema tối thiểu."""
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp prompt: '{path}'.")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Tệp prompt '{path}' phải là danh sách JSON không rỗng.")
    for idx, item in enumerate(raw):
        if not isinstance(item, dict) or "id" not in item or "prompt" not in item:
            raise ValueError(f"Prompt ở vị trí {idx} thiếu trường bắt buộc 'id' hoặc 'prompt'.")
    return raw


def load_model_and_tokenizer(
    ckpt_path: Path,
    tokenizer_path: Path,
    device: torch.device,
) -> tuple[GPT, Any, int]:
    """Nạp checkpoint GPT thật + tokenizer thật và kiểm tra khớp ``vocab_size``."""
    validate_inputs(ckpt_path=ckpt_path, tokenizer_path=tokenizer_path, prompts_path=None)
    tokenizer = load_tokenizer(tokenizer_path)
    model = load_gpt_from_checkpoint(checkpoint_path=ckpt_path, map_location=device)
    model.eval()

    tok_vocab = int(tokenizer.get_vocab_size())
    model_vocab = int(model.config.vocab_size)
    if tok_vocab != model_vocab:
        raise ValueError(
            f"Lệch kích thước từ vựng giữa tokenizer ({tok_vocab}) và model ({model_vocab})."
        )
    eos_token_id = resolve_eos_token_id(tokenizer)
    return model, tokenizer, eos_token_id


def cut_at_eos_token(token_ids: list[int], eos_token_id: int) -> tuple[list[int], bool]:
    """Cắt phần sinh ngay trước ``eos_token_id`` và trả về cờ có gặp EOS hay không."""
    try:
        eos_pos = token_ids.index(eos_token_id)
    except ValueError:
        return token_ids, False
    return token_ids[:eos_pos], True


def _prompt_seed_offset(prompt_id: Any) -> int:
    """Tính độ lệch seed ổn định theo ``prompt_id``."""
    try:
        return int(prompt_id)
    except (TypeError, ValueError):
        return sum(ord(ch) for ch in str(prompt_id))


def generate_single_prompt(
    model: GPT,
    tokenizer: Any,
    prompt: str,
    cfg: SamplingConfig,
    max_new_tokens: int,
    seed: int,
    eos_token_id: int,
    device: torch.device,
    use_cache: bool = True,
    prompt_id: Any = 0,
) -> dict[str, Any]:
    """Sinh văn bản cho một cặp ``(prompt, SamplingConfig)`` với seed tất định."""
    encoded = tokenizer.encode(prompt)
    prompt_ids = list(encoded.ids)
    if not prompt_ids:
        raise ValueError(f"Tokenizer không tạo được token nào cho prompt: {prompt!r}")

    sample_seed = seed + _prompt_seed_offset(prompt_id)
    set_seed(sample_seed)
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=cfg.temperature,
            top_k=cfg.top_k,
            top_p=cfg.top_p,
            eos_token_id=eos_token_id,
            use_cache=use_cache,
        )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    raw_new_ids = [int(tok) for tok in output_ids[0, len(prompt_ids) :].tolist()]
    gen_ids, stopped_by_eos = cut_at_eos_token(raw_new_ids, eos_token_id)
    generated_text = tokenizer.decode(gen_ids, skip_special_tokens=True)

    return {
        "generated_text": generated_text,
        "num_generated_tokens": len(gen_ids),
        "stopped_by_eos": stopped_by_eos,
        "latency_ms": round(latency_ms, 2),
        "sample_seed": sample_seed,
    }


def _select_configs(config_names: Sequence[str] | None) -> list[SamplingConfig]:
    """Lọc danh sách cấu hình cần chạy từ ``SAMPLING_GRID_CONFIGS``."""
    if not config_names:
        return list(SAMPLING_GRID_CONFIGS)
    by_name = {cfg.config_name: cfg for cfg in SAMPLING_GRID_CONFIGS}
    unknown = [name for name in config_names if name not in by_name]
    if unknown:
        raise ValueError(
            f"Tên cấu hình sampling không hợp lệ: {unknown}. "
            f"Hợp lệ: {list(by_name.keys())}"
        )
    return [by_name[name] for name in config_names]


def _save_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[dict[str, Any]]) -> None:
    """Ghi tệp CSV UTF-8 BOM để mở trực tiếp mượt trên Excel và Python."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def run_sampling_grid(
    ckpt_path: Path,
    tokenizer_path: Path,
    prompts_path: Path = DEFAULT_PROMPTS_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
    max_new_tokens: int = 128,
    seed: int = 42,
    device_arg: str = "auto",
    use_cache: bool = True,
    config_names: Sequence[str] | None = None,
    max_prompts: int = 0,
    export_human_eval_config: str = "combo_t0.8_p0.9",
    loaded_bundle: tuple[GPT, Any, int, torch.device] | None = None,
) -> dict[str, Any]:
    """Chạy toàn bộ lưới Sampling trên tập prompt cố định và xuất CSV/JSON cho C."""
    validate_inputs(ckpt_path=ckpt_path, tokenizer_path=tokenizer_path, prompts_path=prompts_path)
    prompts = load_prompts(prompts_path)
    if max_prompts > 0:
        prompts = prompts[:max_prompts]
    selected_configs = _select_configs(config_names)

    if loaded_bundle is not None:
        model, tokenizer, eos_token_id, device = loaded_bundle
    else:
        device = resolve_device(device_arg)
        model, tokenizer, eos_token_id = load_model_and_tokenizer(
            ckpt_path=ckpt_path,
            tokenizer_path=tokenizer_path,
            device=device,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    all_sample_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    configs_payload: dict[str, Any] = {}
    t_suite_start = time.perf_counter()

    for cfg_idx, cfg in enumerate(selected_configs, start=1):
        cfg_samples: list[dict[str, Any]] = []
        cat_texts: dict[str, list[str]] = {}
        t_cfg_start = time.perf_counter()

        for item in prompts:
            prompt_id = item["id"]
            category = str(item.get("category", ""))
            prompt_text = str(item["prompt"])
            gen = generate_single_prompt(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt_text,
                cfg=cfg,
                max_new_tokens=max_new_tokens,
                seed=seed,
                eos_token_id=eos_token_id,
                device=device,
                use_cache=use_cache,
                prompt_id=prompt_id,
            )
            sample_row = {
                "id": prompt_id,
                "prompt_id": prompt_id,
                "category": category,
                "config_name": cfg.config_name,
                "group": cfg.group,
                "temperature": cfg.temperature,
                "top_k": cfg.top_k,
                "top_p": cfg.top_p,
                "seed": gen["sample_seed"],
                "prompt": prompt_text,
                "generated_text": gen["generated_text"],
                "num_generated_tokens": gen["num_generated_tokens"],
                "stopped_by_eos": gen["stopped_by_eos"],
                "latency_ms": gen["latency_ms"],
            }
            cfg_samples.append(sample_row)
            all_sample_rows.append(sample_row)
            cat_texts.setdefault(category, []).append(gen["generated_text"])

        texts = [row["generated_text"] for row in cfg_samples]
        metrics = evaluate_generated_texts(texts)
        by_category = {
            cat: evaluate_generated_texts(cat_list) for cat, cat_list in cat_texts.items()
        }

        total_gen_tokens = sum(int(row["num_generated_tokens"]) for row in cfg_samples)
        total_latency_ms = sum(float(row["latency_ms"]) for row in cfg_samples)
        avg_words = float(np.mean([len(t.strip().split()) for t in texts])) if texts else 0.0
        eos_rate = (
            sum(1 for row in cfg_samples if row["stopped_by_eos"]) / len(cfg_samples)
            if cfg_samples
            else 0.0
        )
        tok_per_sec = (
            total_gen_tokens / (total_latency_ms / 1000.0) if total_latency_ms > 0.0 else 0.0
        )

        summary_row = {
            "config_name": cfg.config_name,
            "group": cfg.group,
            "label": cfg.label,
            "temperature": cfg.temperature,
            "top_k": cfg.top_k,
            "top_p": cfg.top_p,
            "num_prompts": len(cfg_samples),
            "distinct_1": metrics["distinct_1"],
            "distinct_2": metrics["distinct_2"],
            "rep_4": metrics["rep_4"],
            "avg_gen_tokens": round(total_gen_tokens / len(cfg_samples), 2),
            "avg_words": round(avg_words, 2),
            "eos_rate": round(eos_rate, 4),
            "avg_latency_ms": round(total_latency_ms / len(cfg_samples), 2),
            "tokens_per_sec": round(tok_per_sec, 2),
        }
        summary_rows.append(summary_row)
        configs_payload[cfg.config_name] = {
            "config": asdict(cfg),
            "text_metrics": metrics,
            "by_category": by_category,
            "summary": summary_row,
            "samples": cfg_samples,
        }
        cfg_elapsed = time.perf_counter() - t_cfg_start
        print(
            f"[{cfg_idx:02d}/{len(selected_configs):02d}] {cfg.config_name:17s} | "
            f"D1={metrics['distinct_1']:.4f} D2={metrics['distinct_2']:.4f} "
            f"Rep4={metrics['rep_4']:.4f} | avg_tok={summary_row['avg_gen_tokens']:5.1f} | "
            f"{cfg_elapsed:.1f}s"
        )

    total_elapsed = round(time.perf_counter() - t_suite_start, 2)
    results_payload = {
        "metadata": {
            "checkpoint": str(ckpt_path),
            "tokenizer_path": str(tokenizer_path),
            "prompts_path": str(prompts_path),
            "model_config": model.config.to_dict(),
            "n_params": model.count_parameters(non_embedding=False),
            "device": str(device),
            "max_new_tokens": max_new_tokens,
            "seed": seed,
            "use_cache": use_cache,
            "eos_token_id": eos_token_id,
            "num_configs": len(selected_configs),
            "num_prompts": len(prompts),
            "total_samples": len(all_sample_rows),
            "total_elapsed_sec": total_elapsed,
        },
        "summary": summary_rows,
        "configs": configs_payload,
    }

    samples_csv_path = out_dir / "sampling_grid_samples.csv"
    summary_csv_path = out_dir / "sampling_grid_summary.csv"
    results_json_path = out_dir / "sampling_grid_results.json"

    _save_csv(samples_csv_path, SAMPLE_CSV_COLUMNS, all_sample_rows)
    _save_csv(summary_csv_path, SUMMARY_CSV_COLUMNS, summary_rows)
    results_json_path.write_text(
        json.dumps(results_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if export_human_eval_config and export_human_eval_config in configs_payload:
        chosen = configs_payload[export_human_eval_config]
        cfg_obj = chosen["config"]
        he_payload = {
            "cau_hinh": {
                "model_type": "gpt",
                "checkpoint": str(ckpt_path),
                "tokenizer_path": str(tokenizer_path),
                "prompts_path": str(prompts_path),
                "config_name": export_human_eval_config,
                "max_new_tokens": max_new_tokens,
                "temperature": cfg_obj["temperature"],
                "top_k": cfg_obj["top_k"],
                "top_p": cfg_obj["top_p"],
                "seed": seed,
                "use_cache": use_cache,
                "device": str(device),
            },
            "text_metrics": chosen["text_metrics"],
            "samples": [
                {
                    "id": s["prompt_id"],
                    "category": s["category"],
                    "prompt": s["prompt"],
                    "generated_text": s["generated_text"],
                }
                for s in chosen["samples"]
            ],
        }
        (out_dir / "gpt_pretrain_combo_for_human_eval.json").write_text(
            json.dumps(he_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    return results_payload


def _configure_axes(axis: Any) -> None:
    """Chuẩn hóa trục biểu đồ theo phong cách bài báo ACL nhất quán với ``plot_results.py``."""
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(axis="y", alpha=0.3, linewidth=0.7)
    axis.set_axisbelow(True)
    axis.tick_params(axis="both", labelsize=9)


def _save_figure(figure: Any, figures_dir: Path, stem: str) -> list[Path]:
    """Lưu đồng thời định dạng PDF vector và PNG 300 DPI."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = figures_dir / f"{stem}.pdf"
    png_path = figures_dir / f"{stem}.png"
    figure.savefig(pdf_path, bbox_inches="tight", pad_inches=0.15)
    figure.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(figure)
    return [pdf_path, png_path]


def _annotate_sampling_panel(
    axis: Any,
    x_pos: np.ndarray,
    vals_by_key: dict[str, list[float]],
    color_by_key: dict[str, str],
) -> None:
    """Đặt nhãn giá trị thông minh tại mỗi điểm x để tránh đè trục hoặc chồng nhãn."""
    keys = ("distinct_1", "distinct_2", "rep_4")
    for idx, xv in enumerate(x_pos):
        points = sorted(
            ((vals_by_key[k][idx], k) for k in keys if np.isfinite(vals_by_key[k][idx])),
            key=lambda item: item[0],
        )
        if len(points) != 3:
            for yv, k in points:
                axis.annotate(
                    f"{yv:.2f}",
                    xy=(xv, yv),
                    xytext=(0, 6.0),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    color=color_by_key[k],
                    fontweight="bold",
                )
            continue

        (bot_v, bot_k), (mid_v, mid_k), (top_v, top_k) = points
        offsets: dict[str, float] = {top_k: 6.0}
        if bot_v <= 0.14 and (mid_v - bot_v) >= 0.13:
            offsets[bot_k] = 6.0
        else:
            offsets[bot_k] = -11.0

        if (top_v - mid_v) < 0.10 and (mid_v - bot_v) >= 0.14:
            offsets[mid_k] = -11.0
        else:
            offsets[mid_k] = 6.0

        for yv, k in points:
            dy_pt = offsets[k]
            axis.annotate(
                f"{yv:.2f}",
                xy=(xv, yv),
                xytext=(0, dy_pt),
                textcoords="offset points",
                ha="center",
                va="bottom" if dy_pt >= 0 else "top",
                fontsize=7.5,
                color=color_by_key[k],
                fontweight="bold",
            )


def plot_sampling_grid_summary(
    summary_rows: Sequence[dict[str, Any]],
    figures_dir: Path,
) -> list[Path]:
    """Vẽ biểu đồ 3 panel tách biến (Temperature, Top-k, Top-p & Tổ hợp) xuất ``.pdf`` + ``.png``."""
    _configure_matplotlib()
    by_name = {str(row["config_name"]): row for row in summary_rows}

    panels = [
        (
            "(a) Quét Temperature (không Top-k/p)",
            [
                ("greedy", "0.0\n(Greedy)"),
                ("temp_0.5", "0.5"),
                ("temp_0.8", "0.8"),
                ("temp_1.0", "1.0"),
                ("temp_1.2", "1.2"),
            ],
            "Temperature (T)",
            False,
        ),
        (
            "(b) Quét Top-k (T = 1.0)",
            [("topk_10", "k=10"), ("topk_40", "k=40"), ("topk_100", "k=100")],
            "Top-k",
            False,
        ),
        (
            "(c) Quét Top-p (T = 1.0) & Tổ hợp",
            [
                ("topp_0.8", "p=0.8"),
                ("topp_0.9", "p=0.9"),
                ("topp_0.95", "p=0.95"),
                ("combo_t0.8_p0.9", "T=0.8\np=0.9"),
            ],
            "Top-p / Tổ hợp thực dụng",
            True,
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.4), sharey=True)
    series_spec = [
        ("distinct_1", "Distinct-1 ↑", OKABE_ITO[0], "o", "-"),
        ("distinct_2", "Distinct-2 ↑", OKABE_ITO[2], "s", "-"),
        ("rep_4", "Lặp 4-gram (Rep-4) ↓", OKABE_ITO[4], "^", "--"),
    ]
    color_by_key = {key: color for key, _, color, _, _ in series_spec}

    legend_handles: list[Any] = []
    for panel_idx, (axis, (title, items, xlabel, split_last)) in enumerate(zip(axes, panels, strict=True)):
        present = [(name, lbl) for name, lbl in items if name in by_name]
        if not present:
            continue
        x_pos = np.arange(len(present), dtype=float)
        x_labels = [lbl for _, lbl in present]
        vals_by_key: dict[str, list[float]] = {}

        for key, label, color, marker, linestyle in series_spec:
            vals = [float(by_name[name][key]) for name, _ in present]
            vals_by_key[key] = vals
            if split_last and len(vals) > 1:
                (line_obj,) = axis.plot(
                    x_pos[:-1],
                    vals[:-1],
                    color=color,
                    marker=marker,
                    linestyle=linestyle,
                    linewidth=1.9,
                    markersize=5.8,
                    label=label,
                )
                axis.plot(
                    x_pos[-1:],
                    vals[-1:],
                    color=color,
                    marker="D",
                    linestyle="None",
                    markersize=6.8,
                )
            else:
                (line_obj,) = axis.plot(
                    x_pos,
                    vals,
                    color=color,
                    marker=marker,
                    linestyle=linestyle,
                    linewidth=1.9,
                    markersize=5.8,
                    label=label,
                )
            if panel_idx == 0:
                legend_handles.append(line_obj)

        _annotate_sampling_panel(axis, x_pos, vals_by_key, color_by_key)

        if split_last and len(present) > 1:
            axis.axvline(len(present) - 1.5, color="#6B7280", linestyle=":", linewidth=1.1)

        axis.set_title(title, fontsize=10.5, pad=8)
        axis.set_xlabel(xlabel, fontsize=9.5)
        axis.set_xticks(x_pos, x_labels, fontsize=8.5)
        axis.set_xlim(-0.38, len(present) - 0.62)
        axis.set_ylim(-0.08, 1.07)
        _configure_axes(axis)

    axes[0].set_ylabel("Giá trị chỉ số (0.0 – 1.0)", fontsize=10)
    if legend_handles:
        fig.legend(
            handles=legend_handles,
            loc="upper center",
            ncol=3,
            frameon=False,
            fontsize=9.5,
            bbox_to_anchor=(0.5, 1.04),
        )
    fig.suptitle(
        "Lưới suy luận Sampling có kiểm soát trên Mini-GPT 20M (50 prompt, max_new_tokens=128)",
        fontsize=11.5,
        y=1.10,
        fontweight="bold",
    )
    fig.tight_layout()
    return _save_figure(fig, figures_dir, "sampling_grid")


def decode_token_labels(tokenizer: Any, token_ids: Sequence[int]) -> list[str]:
    """Giải mã nhãn từng token tiếng Việt bằng sai phân tiền tố UTF-8 (tránh vỡ dấu)."""
    labels: list[str] = []
    prev_text = ""
    ids_list = [int(tid) for tid in token_ids]
    for idx in range(len(ids_list)):
        cur_text = tokenizer.decode(ids_list[: idx + 1], skip_special_tokens=False)
        clean_prev = prev_text.rstrip("\ufffd")
        if cur_text.startswith(clean_prev):
            piece = cur_text[len(clean_prev) :]
        else:
            piece = tokenizer.decode([ids_list[idx]], skip_special_tokens=False)

        if "\ufffd" in piece or not piece:
            raw_tok = tokenizer.id_to_token(ids_list[idx]) or str(ids_list[idx])
            piece = raw_tok.replace("Ġ", "·")
        else:
            piece = piece.replace(" ", "·").replace("\n", "↵")
        labels.append(piece)
        prev_text = cur_text
    return labels


def _compute_head_metrics(attn_matrix: np.ndarray) -> dict[str, float]:
    """Tính các chỉ số định lượng cho một ma trận attention ``(T, T)``."""
    seq_len = int(attn_matrix.shape[0])
    if seq_len <= 1:
        return {
            "entropy": 0.0,
            "prev_token_score": 0.0,
            "self_token_score": float(attn_matrix[0, 0]) if seq_len == 1 else 0.0,
            "bos_anchor_score": float(attn_matrix[0, 0]) if seq_len == 1 else 0.0,
            "long_range_score": 0.0,
        }

    entropies: list[float] = []
    prev_scores: list[float] = []
    bos_scores: list[float] = []
    long_scores: list[float] = []
    self_scores = [float(attn_matrix[t, t]) for t in range(seq_len)]

    for t in range(1, seq_len):
        row = np.clip(attn_matrix[t, : t + 1], 1e-12, 1.0)
        ent = -float(np.sum(row * np.log(row))) / math.log(t + 1)
        entropies.append(ent)
        prev_scores.append(float(attn_matrix[t, t - 1]))
        bos_scores.append(float(attn_matrix[t, 0]))
        if t >= 3:
            long_scores.append(float(np.sum(attn_matrix[t, 1 : t - 2])))

    return {
        "entropy": round(float(np.mean(entropies)), 4),
        "prev_token_score": round(float(np.mean(prev_scores)), 4),
        "self_token_score": round(float(np.mean(self_scores)), 4),
        "bos_anchor_score": round(float(np.mean(bos_scores)), 4),
        "long_range_score": round(float(np.mean(long_scores)) if long_scores else 0.0, 4),
    }


def extract_attention_maps(
    model: GPT,
    tokenizer: Any,
    text: str,
    device: torch.device,
) -> dict[str, Any]:
    """Trích xuất ma trận attention đa tầng từ ``GPT(..., return_attn_weights=True)``."""
    encoded = tokenizer.encode(text)
    token_ids = [int(tid) for tid in encoded.ids]
    if not token_ids:
        raise ValueError(f"Chuỗi đầu vào rỗng sau tokenize: {text!r}")
    if len(token_ids) > model.config.block_size:
        token_ids = token_ids[: model.config.block_size]

    token_labels = decode_token_labels(tokenizer, token_ids)
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            _, _, attn_weights = model(input_ids, return_attn_weights=True)
    finally:
        model.train(was_training)

    # attn_weights: list n_layer tensor shape (1, n_head, T, T) -> ndarray (n_layer, n_head, T, T)
    stacked = torch.stack([layer[0].detach().cpu().float() for layer in attn_weights], dim=0).numpy()
    n_layer, n_head, _, _ = stacked.shape

    head_stats: list[dict[str, Any]] = []
    for layer_idx in range(n_layer):
        for head_idx in range(n_head):
            metrics = _compute_head_metrics(stacked[layer_idx, head_idx])
            head_stats.append(
                {
                    "layer": layer_idx,
                    "head": head_idx,
                    **metrics,
                }
            )

    return {
        "text": text,
        "token_ids": token_ids,
        "token_labels": token_labels,
        "attn_tensor": stacked,
        "head_stats": head_stats,
    }


def aggregate_head_stats(attention_records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Trung bình hóa chỉ số của từng ``(layer, head)`` qua danh sách câu mẫu."""
    grouped: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for rec in attention_records:
        for item in rec["head_stats"]:
            grouped.setdefault((int(item["layer"]), int(item["head"])), []).append(item)

    metric_keys = (
        "entropy",
        "prev_token_score",
        "self_token_score",
        "bos_anchor_score",
        "long_range_score",
    )
    aggregated: list[dict[str, Any]] = []
    for (layer_idx, head_idx), rows in sorted(grouped.items()):
        entry: dict[str, Any] = {"layer": layer_idx, "head": head_idx}
        for key in metric_keys:
            entry[key] = round(float(np.mean([float(r[key]) for r in rows])), 4)
        aggregated.append(entry)
    return aggregated


def select_representative_heads(head_stats: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Chọn tự động 3 head đại diện dựa trên số liệu định lượng."""
    if not head_stats:
        return []

    max_layer = max(int(item["layer"]) for item in head_stats)
    selected: list[dict[str, Any]] = []
    used_pairs: set[tuple[int, int]] = set()

    # 1. Head cục bộ / từ ghép: trọng số lên token liền trước (t-1) cao nhất
    prev_best = max(head_stats, key=lambda x: (x["prev_token_score"], -x["layer"]))
    used_pairs.add((int(prev_best["layer"]), int(prev_best["head"])))
    selected.append({**prev_best, "role": "Cục bộ / Từ ghép (t-1)"})

    # 2. Head ngữ cảnh xa: trọng số lên vùng j <= t-3 cao nhất trong số head còn lại
    remaining = [h for h in head_stats if (int(h["layer"]), int(h["head"])) not in used_pairs]
    if remaining:
        long_best = max(remaining, key=lambda x: (x["long_range_score"], -x["entropy"]))
        used_pairs.add((int(long_best["layer"]), int(long_best["head"])))
        selected.append({**long_best, "role": "Ngữ cảnh xa (j <= t-3)"})

    # 3. Head tầng sâu tập trung: entropy chuẩn hóa thấp nhất ở nửa tầng sâu
    remaining = [h for h in head_stats if (int(h["layer"]), int(h["head"])) not in used_pairs]
    deep_pool = [h for h in remaining if int(h["layer"]) >= max(1, (max_layer + 1) // 2)]
    candidate_pool = deep_pool or remaining
    if candidate_pool:
        deep_best = min(candidate_pool, key=lambda x: (x["entropy"], -x["layer"]))
        used_pairs.add((int(deep_best["layer"]), int(deep_best["head"])))
        deep_role = (
            "Neo đầu câu (BOS Sink)"
            if float(deep_best.get("bos_anchor_score", 0.0)) >= 0.6
            else "Tầng sâu tập trung"
        )
        selected.append({**deep_best, "role": deep_role})

    return selected


def plot_attention_maps(
    attention_records: Sequence[dict[str, Any]],
    figures_dir: Path,
    selected_heads: Sequence[dict[str, Any]] | None = None,
) -> list[Path]:
    """Xuất bản đồ nhiệt Attention từng câu và bản đồ chuyên môn hóa Layer x Head."""
    if not attention_records:
        raise ValueError("Cần tối thiểu 1 bản ghi attention để vẽ biểu đồ.")

    _configure_matplotlib()
    agg_stats = aggregate_head_stats(attention_records)
    chosen_heads = list(selected_heads) if selected_heads else select_representative_heads(agg_stats)
    n_rows = len(attention_records)
    n_cols = len(chosen_heads)

    # 1. Lưới heatmap n_rows (câu) x n_cols (head đại diện)
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad(color="#F3F4F6")

    fig_w = max(9.5, 4.2 * n_cols + 1.2)
    fig_h = max(4.2, 3.55 * n_rows + 1.1)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), squeeze=False)

    last_im = None
    for r_idx, rec in enumerate(attention_records):
        labels = rec["token_labels"]
        seq_len = len(labels)
        attn_tensor = rec["attn_tensor"]
        upper_mask = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)

        for c_idx, head_info in enumerate(chosen_heads):
            axis = axes[r_idx, c_idx]
            layer_idx = int(head_info["layer"])
            head_idx = int(head_info["head"])
            raw_mat = attn_tensor[layer_idx, head_idx]
            masked_mat = np.ma.array(raw_mat, mask=upper_mask)

            last_im = axis.imshow(
                masked_mat,
                cmap=cmap,
                vmin=0.0,
                vmax=0.85,
                aspect="equal",
                interpolation="nearest",
            )
            tick_pos = np.arange(seq_len)
            font_sz = 7.2 if seq_len <= 15 else 6.4
            axis.set_xticks(tick_pos, labels, rotation=50, ha="right", fontsize=font_sz)
            if c_idx == 0:
                axis.set_yticks(tick_pos, labels, fontsize=font_sz)
            else:
                axis.set_yticks(tick_pos, [])

            if r_idx == 0:
                axis.set_title(
                    f"L{layer_idx}·H{head_idx} — {head_info.get('role', '')}",
                    fontsize=9.5,
                    fontweight="bold",
                    pad=8,
                )
            if c_idx == 0:
                axis.set_ylabel(f"Câu {r_idx + 1} (Query)", fontsize=9.0, fontweight="bold")
            if r_idx == n_rows - 1:
                axis.set_xlabel("Key token (quá khứ)", fontsize=8.5)

            # In số liệu riêng cho cặp (câu, head) ngay góc trên phải vùng mask
            local_stat = next(
                (
                    s
                    for s in rec["head_stats"]
                    if int(s["layer"]) == layer_idx and int(s["head"]) == head_idx
                ),
                None,
            )
            if local_stat is not None and seq_len >= 4:
                axis.text(
                    0.97,
                    0.95,
                    f"prev={local_stat['prev_token_score']:.2f}\nH={local_stat['entropy']:.2f}",
                    transform=axis.transAxes,
                    ha="right",
                    va="top",
                    fontsize=7.0,
                    color="#374151",
                    bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.85, "edgecolor": "#D1D5DB"},
                )

    fig.subplots_adjust(left=0.08, right=0.90, top=0.89, bottom=0.11, wspace=0.14, hspace=0.40)
    if last_im is not None:
        cbar_ax = fig.add_axes([0.92, 0.14, 0.016, 0.72])
        cbar = fig.colorbar(last_im, cax=cbar_ax)
        cbar.set_label("Trọng số Attention (Softmax)", fontsize=9.0)

    fig.suptitle(
        "Trực quan hóa Causal Self-Attention trên tiếng Việt (Mini-GPT 20M — Phần trên đường chéo bị che -inf)",
        fontsize=11.0,
        fontweight="bold",
        y=0.97,
    )
    outputs = _save_figure(fig, figures_dir, "attention_maps")

    # 2. Bản đồ chuyên môn hóa Layer x Head (prev_token_score & normalized entropy)
    n_layer = int(attention_records[0]["attn_tensor"].shape[0])
    n_head = int(attention_records[0]["attn_tensor"].shape[1])
    prev_grid = np.zeros((n_layer, n_head), dtype=float)
    ent_grid = np.zeros((n_layer, n_head), dtype=float)
    for row in agg_stats:
        prev_grid[int(row["layer"]), int(row["head"])] = float(row["prev_token_score"])
        ent_grid[int(row["layer"]), int(row["head"])] = float(row["entropy"])

    fig2, axes2 = plt.subplots(1, 2, figsize=(10.6, 4.5))
    panels2 = [
        (axes2[0], prev_grid, "Chú ý token liền trước (t-1)", "Blues", 0.0, max(0.35, float(prev_grid.max()))),
        (axes2[1], ent_grid, "Entropy chú ý chuẩn hóa (H / ln(t+1))", "Oranges", 0.0, 1.0),
    ]
    for axis, grid, title, cmap_name, vmin, vmax in panels2:
        im = axis.imshow(grid, cmap=cmap_name, vmin=vmin, vmax=vmax, aspect="auto")
        axis.set_title(title, fontsize=10.5, pad=8)
        axis.set_xlabel("Attention Head", fontsize=9.5)
        axis.set_ylabel("Tầng Transformer (Layer)", fontsize=9.5)
        axis.set_xticks(np.arange(n_head), [f"H{h}" for h in range(n_head)], fontsize=8.5)
        axis.set_yticks(np.arange(n_layer), [f"L{layer}" for layer in range(n_layer)], fontsize=8.5)
        threshold = vmin + 0.58 * (vmax - vmin)
        for li in range(n_layer):
            for hi in range(n_head):
                val = grid[li, hi]
                axis.text(
                    hi,
                    li,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8.0,
                    color="white" if val >= threshold else "#111827",
                )
        fig2.colorbar(im, ax=axis, fraction=0.046, pad=0.04)

    fig2.suptitle(
        f"Phân tầng chuyên môn hóa các Head trên Mini-GPT 20M (trung bình {n_rows} câu tiếng Việt)",
        fontsize=11.0,
        fontweight="bold",
        y=1.02,
    )
    fig2.tight_layout()
    outputs.extend(_save_figure(fig2, figures_dir, "attention_head_summary"))
    return outputs


def run_attention_analysis(
    model: GPT,
    tokenizer: Any,
    device: torch.device,
    out_dir: Path,
    figures_dir: Path | None = None,
    sentences: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Trích xuất thống kê Attention trên các câu tiếng Việt mẫu và vẽ biểu đồ nếu yêu cầu."""
    chosen_sentences = list(sentences) if sentences else list(DEFAULT_ATTENTION_SENTENCES)
    records = [extract_attention_maps(model, tokenizer, sent, device) for sent in chosen_sentences]
    agg_stats = aggregate_head_stats(records)
    selected_heads = select_representative_heads(agg_stats)

    saved_figures: list[str] = []
    if figures_dir is not None:
        fig_paths = plot_attention_maps(records, figures_dir, selected_heads=selected_heads)
        saved_figures = [str(p) for p in fig_paths]

    summary_payload = {
        "num_sentences": len(records),
        "n_layer": int(records[0]["attn_tensor"].shape[0]),
        "n_head": int(records[0]["attn_tensor"].shape[1]),
        "selected_heads": selected_heads,
        "aggregated_head_stats": agg_stats,
        "sentences": [
            {
                "text": rec["text"],
                "num_tokens": len(rec["token_ids"]),
                "token_ids": rec["token_ids"],
                "token_labels": rec["token_labels"],
                "head_stats": rec["head_stats"],
            }
            for rec in records
        ],
        "saved_figures": saved_figures,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "attention_analysis_summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary_payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Phân tích tham số dòng lệnh cho Lưới Sampling và Attention Map."""
    parser = argparse.ArgumentParser(
        description="Lưới suy luận Sampling có kiểm soát & trực quan hóa Attention Map (Thành viên B)."
    )
    parser.add_argument(
        "--ckpt_path",
        "--checkpoint",
        dest="ckpt_path",
        type=Path,
        required=False,
        default=None,
        help="Đường dẫn checkpoint GPT thật (ckpt_best.pt).",
    )
    parser.add_argument(
        "--tokenizer_path",
        type=Path,
        default=DEFAULT_TOKENIZER_PATH,
        help="Đường dẫn tới tokenizer.json của Thành viên A.",
    )
    parser.add_argument(
        "--prompts_path",
        type=Path,
        default=DEFAULT_PROMPTS_PATH,
        help="Đường dẫn tới eval_prompts.json của Thành viên C.",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Thư mục lưu JSON/CSV kết quả (tuyệt đối không xuất .txt).",
    )
    parser.add_argument(
        "--figures_dir",
        type=Path,
        default=None,
        help="Thư mục xuất biểu đồ .pdf & .png (VD: report/figures).",
    )
    parser.add_argument("--max_new_tokens", type=int, default=128, help="Số token sinh tối đa mỗi prompt.")
    parser.add_argument("--seed", type=int, default=42, help="Seed cố định.")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cpu", "cuda"),
        help="Thiết bị suy luận.",
    )
    parser.add_argument("--no_cache", action="store_true", help="Tắt KV-Cache khi sinh.")
    parser.add_argument(
        "--configs",
        nargs="+",
        default=None,
        help="Tùy chọn lọc tên một số cấu hình con trong lưới 12 cấu hình.",
    )
    parser.add_argument(
        "--max_prompts",
        type=int,
        default=0,
        help="Giới hạn số prompt đầu tiên (0 = chạy toàn bộ).",
    )
    parser.add_argument(
        "--skip_grid",
        action="store_true",
        help="Bỏ qua chạy lưới Sampling (hữu ích khi chỉ cần xuất Attention Map).",
    )
    parser.add_argument(
        "--run_attention_viz",
        action="store_true",
        help="Trích xuất Attention Map tiếng Việt và xuất biểu đồ vào --figures_dir.",
    )
    parser.add_argument(
        "--attention_texts",
        nargs="+",
        default=None,
        help="Danh sách câu tiếng Việt tùy chỉnh cho phân tích Attention Map.",
    )
    parser.add_argument(
        "--export_human_eval_config",
        type=str,
        default="combo_t0.8_p0.9",
        help="Tên cấu hình xuất file tương thích human_eval.py (để trống để bỏ qua).",
    )
    parser.add_argument(
        "--replot_only",
        action="store_true",
        help="Chỉ vẽ lại biểu đồ sampling_grid từ sampling_grid_summary.csv sẵn có.",
    )
    args = parser.parse_args(argv)
    if args.max_new_tokens < 0:
        parser.error("--max_new_tokens không được âm.")
    if args.max_prompts < 0:
        parser.error("--max_prompts không được âm.")
    if not args.replot_only and args.ckpt_path is None:
        parser.error("Cần truyền --ckpt_path (trừ khi dùng --replot_only).")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """Điểm vào CLI cho thực nghiệm Sampling Grid & Attention Map Tuần 5."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args(argv)

    if args.replot_only:
        summary_csv = args.out_dir / "sampling_grid_summary.csv"
        if not summary_csv.is_file():
            raise FileNotFoundError(f"Không tìm thấy '{summary_csv}' để vẽ lại biểu đồ.")
        if args.figures_dir is None:
            raise ValueError("Cần truyền --figures_dir khi dùng --replot_only.")
        with summary_csv.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        paths = plot_sampling_grid_summary(rows, args.figures_dir)
        print(f"[REPLOT] Đã vẽ lại: {[str(p) for p in paths]}")
        return 0

    assert args.ckpt_path is not None
    device = resolve_device(args.device)
    model, tokenizer, eos_token_id = load_model_and_tokenizer(
        ckpt_path=args.ckpt_path,
        tokenizer_path=args.tokenizer_path,
        device=device,
    )
    print(
        f"[Model] Loaded {args.ckpt_path} ({model.count_parameters():,} params) "
        f"| device={device} | eos_id={eos_token_id}"
    )

    if not args.skip_grid:
        payload = run_sampling_grid(
            ckpt_path=args.ckpt_path,
            tokenizer_path=args.tokenizer_path,
            prompts_path=args.prompts_path,
            out_dir=args.out_dir,
            max_new_tokens=args.max_new_tokens,
            seed=args.seed,
            device_arg=args.device,
            use_cache=not args.no_cache,
            config_names=args.configs,
            max_prompts=args.max_prompts,
            export_human_eval_config=args.export_human_eval_config,
            loaded_bundle=(model, tokenizer, eos_token_id, device),
        )
        print(
            f"[Sampling Grid] Hoàn tất {payload['metadata']['total_samples']} mẫu "
            f"trong {payload['metadata']['total_elapsed_sec']:.1f}s -> {args.out_dir}"
        )
        if args.figures_dir is not None:
            grid_figs = plot_sampling_grid_summary(payload["summary"], args.figures_dir)
            print(f"[Sampling Grid Figures] {[str(p) for p in grid_figs]}")

    if args.run_attention_viz:
        attn_summary = run_attention_analysis(
            model=model,
            tokenizer=tokenizer,
            device=device,
            out_dir=args.out_dir,
            figures_dir=args.figures_dir,
            sentences=args.attention_texts,
        )
        print("[Attention Analysis] 3 head đại diện được chọn tự động:")
        for head_info in attn_summary["selected_heads"]:
            print(
                f"  - L{head_info['layer']}·H{head_info['head']} ({head_info['role']}): "
                f"prev={head_info['prev_token_score']:.4f}, "
                f"long={head_info['long_range_score']:.4f}, "
                f"H={head_info['entropy']:.4f}"
            )
        if attn_summary["saved_figures"]:
            print(f"[Attention Figures] {attn_summary['saved_figures']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
