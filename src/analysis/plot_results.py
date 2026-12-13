##Vẽ các biểu đồ phân tích kết quả Mini-GPT tiếng Việt.

import argparse
import json
import textwrap
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np


MODEL_LABELS = {
    "ngram_3_results.json": "3-gram Kneser-Ney",
    "lstm_results.json": "LSTM (2 tầng)",
    "gpt_results.json": "Mini-GPT (Pre-train)",
    "gpt_20m_eval.json": "Mini-GPT 20M (Pre-train)",
}
GEN_MODEL_LABELS = {
    "lstm_gen_eval.json": "LSTM (2 tầng)",
    "gpt_gen_eval.json": "Mini-GPT (Pre-train)",
    "gpt_sft_gen_eval.json": "Mini-GPT (SFT)",
}
OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9"]


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ##Phân tích tham số dòng lệnh.
    parser = argparse.ArgumentParser(
        description="Tạo biểu đồ phân tích kết quả huấn luyện và sinh văn bản."
    )
    parser.add_argument("--results_dir", type=Path, default=Path("results"), help="Thư mục chứa các tệp JSON kết quả.")
    parser.add_argument("--output_dir", type=Path, default=Path("report/figures"), help="Thư mục lưu biểu đồ.")
    parser.add_argument("--smooth_window", type=int, default=50, help="Cửa sổ trung bình trượt cho train loss.")
    args = parser.parse_args(argv)
    if args.smooth_window <= 0:
        parser.error("--smooth_window phải lớn hơn 0.")
    return args


def load_json(path: Path) -> Dict[str, Any]:
    ##Đọc một tệp JSON kết quả với mã hóa UTF-8.
    with path.open("r", encoding="utf-8") as json_file:
        data = json.load(json_file)
    if not isinstance(data, dict):
        raise ValueError(f"Tệp kết quả phải là một đối tượng JSON: {path}")
    return data


def nested(data: Dict[str, Any], *keys: str, default: Any = None) -> Any:
    ##Lấy giá trị theo nhiều tên khóa dự phòng.
    for key in keys:
        value = data.get(key)
        if value is not None:
            return value
    return default


def result_section(data: Dict[str, Any]) -> Dict[str, Any]:
    ##Nhận diện phần kết quả tiếng Việt hoặc tiếng Anh.
    section = nested(data, "ket_qua", "results", default=None)
    return section if isinstance(section, dict) else data


def history_section(data: Dict[str, Any]) -> Dict[str, Any]:
    ##Nhận diện phần lịch sử tiếng Việt hoặc tiếng Anh.
    section = nested(data, "lich_su", "history", default={})
    return section if isinstance(section, dict) else {}


def metric(data: Dict[str, Any], *keys: str) -> Optional[float]:
    ##Lấy một chỉ số số học từ phần kết quả.
    value = nested(result_section(data), *keys)
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def smooth(values: np.ndarray, window: int) -> np.ndarray:
    ##Tính trung bình trượt với cửa sổ không vượt quá số điểm dữ liệu.
    if len(values) == 0:
        return values
    window = min(window, len(values))
    if window == 1:
        return values.copy()
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(values, kernel, mode="valid")


def format_x_label(label: str, width: int = 12) -> str:
    ##Ngắt dòng gọn cho nhãn trục X (ưu tiên xuống dòng trước dấu ngoặc đơn).
    if " (" in label:
        return label.replace(" (", "\n(", 1)
    return textwrap.fill(label, width=width, break_on_hyphens=False)


def configure_axes(axis: Any) -> None:
    ##Áp dụng phong cách biểu đồ sạch, phù hợp bài báo khoa học.
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.grid(axis="y", alpha=0.3, linewidth=0.7)
    axis.set_axisbelow(True)
    axis.tick_params(axis="both", labelsize=9)


def save_figure(figure: Any, output_dir: Path, stem: str) -> List[Path]:
    ##Lưu một biểu đồ ở định dạng PDF vector và PNG 300 DPI.
    paths = [output_dir / f"{stem}.pdf", output_dir / f"{stem}.png"]
    figure.savefig(paths[0], bbox_inches="tight", pad_inches=0.15)
    figure.savefig(paths[1], dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(figure)
    return paths


def collect_files(results_dir: Path) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    ##Đọc các tệp kết quả mô hình và kết quả sinh nếu chúng tồn tại.
    model_results: Dict[str, Dict[str, Any]] = {}
    generation_results: Dict[str, Dict[str, Any]] = {}
    for filename in MODEL_LABELS:
        path = results_dir / filename
        if path.is_file():
            model_results[filename] = load_json(path)
            print(f"Đã đọc kết quả mô hình: {path}")
        elif filename in ("gpt_results.json", "gpt_20m_eval.json"):
            print(f"Không tìm thấy kết quả tùy chọn: {path}; sẽ bỏ qua mô hình này.")
    for filename in GEN_MODEL_LABELS:
        path = results_dir / filename
        if path.is_file():
            generation_results[filename] = load_json(path)
            print(f"Đã đọc kết quả sinh văn bản: {path}")
    return model_results, generation_results


def plot_training_curves(
    model_results: Dict[str, Dict[str, Any]], output_dir: Path, smooth_window: int
) -> Optional[List[Path]]:
    ##Vẽ đường cong train loss, validation loss và mốc NLL của n-gram.
    plotted = False
    figure, axis = plt.subplots(figsize=(6.4, 4.0))
    for index, (filename, data) in enumerate(model_results.items()):
        history = history_section(data)
        train_history = nested(history, "train_loss", "train_losses", default=[])
        val_history = nested(history, "val_loss", "val_losses", default=[])
        label = MODEL_LABELS[filename]
        color = OKABE_ITO[index % len(OKABE_ITO)]

        if isinstance(train_history, list) and train_history:
            train_values = []
            train_steps = []
            for item in train_history:
                if isinstance(item, dict):
                    value = nested(item, "loss", "train_loss")
                    step = nested(item, "step", default=len(train_values))
                else:
                    value, step = item, len(train_values)
                if value is not None:
                    train_values.append(float(value))
                    train_steps.append(float(step))
            if train_values:
                values = np.asarray(train_values)
                steps = np.asarray(train_steps)
                axis.plot(steps, values, color=color, alpha=0.25, linewidth=0.8)
                smoothed = smooth(values, smooth_window)
                smooth_steps = steps[len(steps) - len(smoothed) :]
                axis.plot(smooth_steps, smoothed, color=color, linewidth=1.8, label=f"{label} - train")
                plotted = True

        if isinstance(val_history, list) and val_history:
            val_steps = []
            val_values = []
            for item in val_history:
                if isinstance(item, dict):
                    value = nested(item, "loss", "val_loss")
                    step = nested(item, "step", default=len(val_values))
                else:
                    value, step = item, len(val_values)
                if value is not None:
                    val_values.append(float(value))
                    val_steps.append(float(step))
            if val_values:
                axis.plot(val_steps, val_values, color=color, marker="o", markersize=3.5, linewidth=1.2, label=f"{label} - validation")
                plotted = True

    ngram = model_results.get("ngram_3_results.json")
    if ngram is not None:
        test_nll = metric(ngram, "test_avg_nll", "test_nll", "avg_nll")
        if test_nll is not None:
            axis.axhline(test_nll, color="#555555", linestyle="--", linewidth=1.0, label="Mốc test NLL của 3-gram")
            plotted = True

    if not plotted:
        plt.close(figure)
        print("Không đủ dữ liệu lịch sử để tạo training_curves.")
        return None
    axis.set_title("Đường cong huấn luyện và đánh giá", fontsize=12)
    axis.set_xlabel("Bước huấn luyện", fontsize=10)
    axis.set_ylabel("NLL trung bình (logarit tự nhiên)", fontsize=10)
    axis.legend(fontsize=8, frameon=False)
    configure_axes(axis)
    figure.tight_layout()
    return save_figure(figure, output_dir, "training_curves")


def annotate_bars(axis: Any, bars: Any) -> None:
    ##Ghi giá trị số lên phía trên mỗi cột.
    for bar in bars:
        height = bar.get_height()
        if np.isfinite(height):
            axis.annotate(
                f"{height:.2f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )


def plot_ppl_bpc(model_results: Dict[str, Dict[str, Any]], output_dir: Path) -> Optional[List[Path]]:
    ##Vẽ hai biểu đồ cột so sánh PPL và BPC trên tập test.
    labels: List[str] = []
    ppl_values: List[float] = []
    bpc_values: List[float] = []
    for filename, data in model_results.items():
        ppl = metric(data, "test_ppl", "ppl")
        bpc = metric(data, "test_bpc", "bpc")
        if ppl is not None or bpc is not None:
            labels.append(MODEL_LABELS[filename])
            ppl_values.append(ppl if ppl is not None else float("nan"))
            bpc_values.append(bpc if bpc is not None else float("nan"))
    if not labels:
        print("Không đủ dữ liệu để tạo biểu đồ PPL và BPC.")
        return None

    wrapped_labels = [format_x_label(label) for label in labels]
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))
    positions = np.arange(len(labels))
    ppl_bars = axes[0].bar(positions, ppl_values, color=OKABE_ITO[: len(labels)], width=0.6)
    bpc_bars = axes[1].bar(positions, bpc_values, color=OKABE_ITO[: len(labels)], width=0.6)
    for axis, bars, title, ylabel, values in (
        (axes[0], ppl_bars, "Perplexity trên tập test", "PPL ↓", ppl_values),
        (axes[1], bpc_bars, "Bits-per-character trên tập test", "BPC ↓", bpc_values),
    ):
        configure_axes(axis)
        annotate_bars(axis, bars)
        axis.set_title(title, fontsize=11)
        axis.set_ylabel(ylabel, fontsize=10)
        axis.set_xticks(positions, wrapped_labels, rotation=0, ha="center", fontsize=8.5)
        finite = [value for value in values if np.isfinite(value)]
        if finite:
            axis.set_ylim(0, max(finite) * 1.22)
    figure.tight_layout()
    return save_figure(figure, output_dir, "ppl_bpc_comparison")


def plot_text_metrics(generation_results: Dict[str, Dict[str, Any]], output_dir: Path) -> Optional[List[Path]]:
    ##Vẽ biểu đồ cột nhóm cho các chỉ số đa dạng và lặp lại.
    labels: List[str] = []
    values = {"distinct_1": [], "distinct_2": [], "rep_4": []}
    for filename, data in generation_results.items():
        section = nested(data, "text_metrics", "metrics", default={})
        if not isinstance(section, dict):
            continue
        metrics = {key: nested(section, key) for key in values}
        if any(value is not None for value in metrics.values()):
            labels.append(GEN_MODEL_LABELS[filename])
            for key in values:
                values[key].append(float(metrics[key]) if metrics[key] is not None else float("nan"))
    if not labels:
        print("Không tìm thấy tệp kết quả sinh để tạo text_metrics_comparison.")
        return None

    wrapped_labels = [format_x_label(label) for label in labels]
    figure, axis = plt.subplots(figsize=(7.0, 4.2))
    positions = np.arange(len(labels))
    width = 0.24
    metric_labels = {
        "distinct_1": "Distinct-1 ↑",
        "distinct_2": "Distinct-2 ↑",
        "rep_4": "Lặp 4-gram ↓",
    }
    configure_axes(axis)
    for index, key in enumerate(values):
        bars = axis.bar(
            positions + (index - 1) * width,
            values[key],
            width,
            label=metric_labels[key],
            color=OKABE_ITO[index],
        )
        annotate_bars(axis, bars)
    axis.set_title("So sánh chất lượng văn bản sinh", fontsize=12, pad=26)
    axis.set_ylabel("Giá trị chỉ số", fontsize=10)
    axis.set_xticks(positions, wrapped_labels, rotation=0, ha="center", fontsize=9)
    all_finite = [val for arr in values.values() for val in arr if np.isfinite(val)]
    if all_finite:
        axis.set_ylim(0, max(all_finite) * 1.15)
    axis.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.09),
        ncol=3,
        fontsize=9,
        frameon=False,
    )
    figure.tight_layout()
    return save_figure(figure, output_dir, "text_metrics_comparison")


def main(argv: Optional[Sequence[str]] = None) -> None:
    ##Đọc kết quả, tạo ba biểu đồ và in đường dẫn tệp đã xuất.
    if hasattr(__import__("sys").stdout, "reconfigure"):
        __import__("sys").stdout.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_results, generation_results = collect_files(args.results_dir)
    output_paths: List[Path] = []
    for paths in (
        plot_training_curves(model_results, args.output_dir, args.smooth_window),
        plot_ppl_bpc(model_results, args.output_dir),
        plot_text_metrics(generation_results, args.output_dir),
    ):
        if paths:
            output_paths.extend(paths)

    print("\nDanh sách tệp biểu đồ đã xuất:")
    for path in output_paths:
        print(f"- {path}")
    if not output_paths:
        print("Chưa xuất được biểu đồ nào vì thiếu dữ liệu phù hợp.")


if __name__ == "__main__":
    main()