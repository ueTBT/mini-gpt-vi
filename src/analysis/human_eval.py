##Chuẩn bị, tổng hợp và phân tích bảng chấm Human Eval tiếng Việt.

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

COLUMNS = ["item_id", "category", "prompt", "generated_text", "fluency_1_5", "coherence_1_5", "grammar_1_5", "notes"]
CRITERIA = {"fluency": "fluency_1_5", "coherence": "coherence_1_5", "grammar": "grammar_1_5"}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ##Phân tích các lệnh con và tham số dòng lệnh.
    parser = argparse.ArgumentParser(description="Quản lý và tổng hợp đánh giá chủ quan Human Eval.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare", help="Tạo bảng chấm ẩn danh.")
    prepare.add_argument("--inputs", nargs="+", required=True, help="Các cặp ten_mo_hinh=duong_dan_json.")
    prepare.add_argument("--output_dir", type=Path, default=Path("results/human_eval"), help="Thư mục xuất bảng chấm.")
    prepare.add_argument("--annotators", nargs="+", default=["A", "B", "C"], help="Tên các người chấm.")
    prepare.add_argument("--seed", type=int, default=42, help="Hạt giống xáo trộn.")
    aggregate = subparsers.add_parser("aggregate", help="Tổng hợp điểm và tính độ đồng thuận.")
    aggregate.add_argument("--key_path", type=Path, required=True, help="Đường dẫn tới blind_key.json.")
    aggregate.add_argument("--sheets", nargs="+", required=True, type=Path, help="Các file CSV đã chấm.")
    aggregate.add_argument("--output_json", type=Path, default=Path("results/human_eval_summary.json"), help="Đường dẫn JSON tổng hợp.")
    aggregate.add_argument("--output_tex", type=Path, default=Path("report/tables/human_eval_table.tex"), help="Đường dẫn bảng LaTeX.")
    dry_run = subparsers.add_parser("dry_run", help="Kiểm thử toàn bộ luồng Human Eval.")
    dry_run.add_argument("--output_dir", type=Path, default=Path("results/human_eval_test"), help="Thư mục dữ liệu kiểm thử.")
    return parser.parse_args(argv)


def read_samples(path: Path) -> List[Dict[str, Any]]:
    ##Đọc danh sách samples từ file kết quả sinh.
    with path.open("r", encoding="utf-8") as input_file:
        data = json.load(input_file)
    samples = data.get("samples")
    if not isinstance(samples, list):
        raise ValueError(f"File {path} không có khóa samples dạng danh sách.")
    return samples


def parse_model_input(value: str) -> Tuple[str, Path]:
    ##Tách cặp tên mô hình và đường dẫn JSON.
    if "=" not in value:
        raise ValueError(f"Cặp đầu vào không hợp lệ: {value}; cần dạng ten_mo_hinh=duong_dan_json.")
    model, path = value.split("=", 1)
    if not model or not path:
        raise ValueError(f"Cặp đầu vào không hợp lệ: {value}.")
    return model, Path(path)


def prepare_tables(inputs: Sequence[str], output_dir: Path, annotators: Sequence[str], seed: int) -> Tuple[Path, List[Path]]:
    ##Gộp, xáo trộn và xuất bảng chấm ẩn danh cho các người chấm.
    records: List[Dict[str, Any]] = []
    for input_value in inputs:
        model, path = parse_model_input(input_value)
        for sample in read_samples(path):
            records.append({"model": model, "prompt_id": sample.get("id"), "category": sample.get("category", ""), "prompt": sample.get("prompt", ""), "generated_text": sample.get("generated_text", "")})
    random.Random(seed).shuffle(records)
    output_dir.mkdir(parents=True, exist_ok=True)
    key: Dict[str, Dict[str, Any]] = {}
    rows: List[Dict[str, Any]] = []
    for index, record in enumerate(records, start=1):
        item_id = f"HE_{index:04d}"
        key[item_id] = {"model": record["model"], "prompt_id": record["prompt_id"], "category": record["category"]}
        rows.append({"item_id": item_id, "category": record["category"], "prompt": record["prompt"], "generated_text": record["generated_text"], "fluency_1_5": "", "coherence_1_5": "", "grammar_1_5": "", "notes": ""})
    key_path = output_dir / "blind_key.json"
    key_path.write_text(json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8")
    sheet_paths: List[Path] = []
    for annotator in annotators:
        sheet_path = output_dir / f"human_eval_{annotator}.csv"
        with sheet_path.open("w", encoding="utf-8-sig", newline="") as sheet_file:
            writer = csv.DictWriter(sheet_file, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        sheet_paths.append(sheet_path)
    print(f"Đã tạo {len(rows)} mẫu chấm ẩn danh cho {len(annotators)} người chấm.")
    print(f"Đã lưu khóa bí mật: {key_path}")
    for path in sheet_paths:
        print(f"Đã lưu bảng chấm: {path}")
    return key_path, sheet_paths


def read_key(path: Path) -> Dict[str, Dict[str, Any]]:
    ##Đọc khóa bí mật ánh xạ mã ẩn danh.
    return json.loads(path.read_text(encoding="utf-8"))


def read_sheet(path: Path) -> List[Dict[str, str]]:
    ##Đọc một bảng CSV và kiểm tra các cột bắt buộc.
    with path.open("r", encoding="utf-8-sig", newline="") as sheet_file:
        reader = csv.DictReader(sheet_file)
        if reader.fieldnames is None or any(column not in reader.fieldnames for column in COLUMNS):
            raise ValueError(f"Bảng {path} thiếu một hoặc nhiều cột bắt buộc.")
        return list(reader)


def parse_score(value: str, path: Path, row_number: int, column: str, warnings: List[str]) -> Optional[float]:
    ##Đọc một điểm, ghi cảnh báo khi ô trống hoặc ngoài thang 1--5.
    if not value or value.strip() == "":
        warnings.append(f"{path}:{row_number}: ô {column} bị bỏ trống.")
        return None
    try:
        score = float(value)
    except ValueError:
        warnings.append(f"{path}:{row_number}: ô {column} không phải là số: {value!r}.")
        return None
    if not 1.0 <= score <= 5.0:
        warnings.append(f"{path}:{row_number}: điểm {column} ngoài thang [1, 5]: {score}.")
        return None
    return score


def pearson(first: np.ndarray, second: np.ndarray) -> Optional[float]:
    ##Tính tương quan Pearson, trả về None khi dữ liệu không đủ biến thiên.
    if len(first) < 2 or len(second) < 2:
        return None
    first -= np.mean(first)
    second -= np.mean(second)
    denominator = float(np.sqrt(np.sum(first**2) * np.sum(second**2)))
    return None if denominator == 0.0 else float(np.sum(first * second) / denominator)


def krippendorff_alpha(values: List[List[Optional[float]]]) -> Optional[float]:
    ##Tính Krippendorff's Alpha thang khoảng và bỏ qua ô thiếu.
    units = [[score for score in unit if score is not None] for unit in values]
    all_values = [score for unit in units for score in unit]
    disagreements = [(unit[left] - unit[right]) ** 2 for unit in units for left in range(len(unit)) for right in range(left + 1, len(unit))]
    if len(all_values) < 2 or not disagreements:
        return None
    observed = float(np.mean(disagreements))
    expected = float(np.mean([(value - np.mean(all_values)) ** 2 for value in all_values]) * 2.0)
    return 1.0 if expected == 0.0 else float(1.0 - observed / expected)


def krippendorff_alpha_interval(values: List[List[Optional[float]]]) -> Optional[float]:
    ##Giữ tên tương thích cho mã gọi cũ của chỉ số Alpha thang khoảng.
    return krippendorff_alpha(values)


def agreement_metrics(values: List[List[Optional[float]]]) -> Dict[str, Optional[float]]:
    ##Tính Alpha, đồng thuận trong biên một điểm và Pearson trung bình.
    complete = [unit for unit in values if len([value for value in unit if value is not None]) >= 2]
    within = [max(value for value in unit if value is not None) - min(value for value in unit if value is not None) <= 1.0 for unit in complete]
    correlations: List[float] = []
    for first_index in range(3):
        for second_index in range(first_index + 1, 3):
            pairs = [(unit[first_index], unit[second_index]) for unit in values if unit[first_index] is not None and unit[second_index] is not None]
            if pairs:
                correlation = pearson(np.asarray([pair[0] for pair in pairs], dtype=float), np.asarray([pair[1] for pair in pairs], dtype=float))
                if correlation is not None:
                    correlations.append(correlation)
    return {"krippendorff_alpha_interval": krippendorff_alpha(values), "within_1_agreement": float(np.mean(within)) if within else None, "mean_pairwise_pearson": float(np.mean(correlations)) if correlations else None}


def aggregate_scores(key_path: Path, sheets: Sequence[Path]) -> Dict[str, Any]:
    ##Gom điểm theo mô hình và category, đồng thời tính độ đồng thuận.
    key = read_key(key_path)
    warnings: List[str] = []
    annotator_rows: List[Dict[str, Dict[str, Optional[float]]]] = []
    for sheet_path in sheets:
        current: Dict[str, Dict[str, Optional[float]]] = {}
        for row_number, row in enumerate(read_sheet(sheet_path), start=2):
            item_id = row.get("item_id", "")
            if item_id not in key:
                warnings.append(f"{sheet_path}:{row_number}: item_id không có trong blind_key: {item_id}.")
                continue
            current[item_id] = {criterion: parse_score(row.get(column, ""), sheet_path, row_number, column, warnings) for criterion, column in CRITERIA.items()}
        annotator_rows.append(current)
    item_values: Dict[str, Dict[str, List[Optional[float]]]] = defaultdict(dict)
    for item_id in key:
        for criterion in CRITERIA:
            item_values[item_id][criterion] = [rows.get(item_id, {}).get(criterion) for rows in annotator_rows]
    model_values: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    category_values: Dict[str, Dict[str, Dict[str, List[float]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for item_id, criteria_values in item_values.items():
        model = str(key[item_id].get("model", "không rõ"))
        category = str(key[item_id].get("category", "không rõ"))
        for criterion, scores in criteria_values.items():
            valid = [score for score in scores if score is not None]
            model_values[model][criterion].extend(valid)
            category_values[model][category][criterion].extend(valid)

    def summarize(values: Dict[str, List[float]]) -> Dict[str, Optional[float]]:
        ##Tính trung bình và độ lệch chuẩn cho các tiêu chí.
        summary: Dict[str, Optional[float]] = {}
        all_scores: List[float] = []
        for criterion in CRITERIA:
            scores = values.get(criterion, [])
            summary[f"{criterion}_mean"] = float(np.mean(scores)) if scores else None
            summary[f"{criterion}_std"] = float(np.std(scores, ddof=1)) if len(scores) > 1 else (0.0 if scores else None)
            all_scores.extend(scores)
        summary["overall_mean"] = float(np.mean(all_scores)) if all_scores else None
        summary["overall_std"] = float(np.std(all_scores, ddof=1)) if len(all_scores) > 1 else (0.0 if all_scores else None)
        return summary

    models = {model: summarize(values) for model, values in model_values.items()}
    categories = {model: {category: summarize(values) for category, values in category_map.items()} for model, category_map in category_values.items()}
    agreement = {criterion: agreement_metrics([criteria[criterion] for criteria in item_values.values()]) for criterion in CRITERIA}
    if warnings:
        print(f"Cảnh báo: phát hiện {len(warnings)} vấn đề trong dữ liệu chấm.")
        for warning in warnings:
            print(f"- {warning}")
    return {"models": models, "categories": categories, "agreement": agreement, "metadata": {"num_annotators": len(sheets), "num_items": len(item_values), "warnings": warnings}}


def score_text(mean: Optional[float], std: Optional[float]) -> str:
    ##Định dạng điểm trung bình kèm độ lệch chuẩn.
    return "--" if mean is None else f"{mean:.2f} $\\pm$ {std or 0.0:.2f}"


def write_latex(summary: Dict[str, Any], path: Path) -> None:
    ##Xuất bảng tổng điểm theo mô hình ở định dạng LaTeX booktabs.
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["% Bảng này được tạo tự động bởi src/analysis/human_eval.py.", "\\begin{table}[t]", "\\centering", "\\caption{Điểm đánh giá chủ quan trung bình theo mô hình.}", "\\label{tab:human-eval}", "\\begin{tabular}{lcccc}", "\\toprule", "Mô hình & Trôi chảy & Mạch lạc & Chính tả và ngữ pháp & Tổng thể \\\\", "\\midrule"]
    for model, values in summary["models"].items():
        lines.append(f"{model} & {score_text(values.get('fluency_mean'), values.get('fluency_std'))} & {score_text(values.get('coherence_mean'), values.get('coherence_std'))} & {score_text(values.get('grammar_mean'), values.get('grammar_std'))} & {score_text(values.get('overall_mean'), values.get('overall_std'))} \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def write_summary(summary: Dict[str, Any], output_json: Path, output_tex: Path) -> None:
    ##Lưu JSON tổng hợp và bảng LaTeX.
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_latex(summary, output_tex)
    print(f"Đã lưu kết quả tổng hợp: {output_json}")
    print(f"Đã lưu bảng LaTeX: {output_tex}")


def print_summary(summary: Dict[str, Any]) -> None:
    ##In bảng tổng hợp điểm và độ đồng thuận ra Terminal.
    print("\n===== BẢNG ĐIỂM TRUNG BÌNH =====")
    print("Mô hình | Trôi chảy | Mạch lạc | Chính tả & Ngữ pháp | Tổng thể")
    for model, values in summary["models"].items():
        print(
            f"{model} | {values['fluency_mean']:.2f} ± {values['fluency_std']:.2f} | "
            f"{values['coherence_mean']:.2f} ± {values['coherence_std']:.2f} | "
            f"{values['grammar_mean']:.2f} ± {values['grammar_std']:.2f} | "
            f"{values['overall_mean']:.2f} ± {values['overall_std']:.2f}"
        )
    print("\n===== ĐỘ ĐỒNG THUẬN GIỮA NGƯỜI CHẤM =====")
    print("Tiêu chí | Krippendorff's Alpha | Đồng thuận ±1 | Pearson trung bình")
    for criterion, values in summary["agreement"].items():
        alpha = values["krippendorff_alpha_interval"]
        within = values["within_1_agreement"]
        correlation = values["mean_pairwise_pearson"]
        print(
            f"{criterion} | {alpha:.4f} | {within:.1%} | {correlation:.4f}"
        )


def run_dry_run(output_dir: Path) -> None:
    ##Tạo dữ liệu giả, chạy prepare, tự chấm và chạy aggregate.
    output_dir.mkdir(parents=True, exist_ok=True)
    input_paths: List[str] = []
    for model in ("lstm", "gpt"):
        samples = [{"id": index, "category": "qa" if index % 2 else "writing", "prompt": f"Prompt mẫu {index} của {model}", "generated_text": f"Văn bản sinh mẫu {model} số {index}."} for index in range(1, 11)]
        input_path = output_dir / f"{model}.json"
        input_path.write_text(json.dumps({"samples": samples}, ensure_ascii=False, indent=2), encoding="utf-8")
        input_paths.append(f"{model}={input_path}")
    key_path, sheet_paths = prepare_tables(input_paths, output_dir, ["A", "B", "C"], 42)
    blind_key = read_key(key_path)
    random_generator = random.Random(42)
    for sheet_path in sheet_paths:
        rows = read_sheet(sheet_path)
        for row_index, row in enumerate(rows):
            metadata = blind_key[row["item_id"]]
            model = str(metadata["model"])
            prompt_index = int(metadata["prompt_id"]) - 1
            ground_truth = (2.0 if model == "lstm" else 3.5) + (prompt_index % 5) * 0.375
            noise = random_generator.choice((-1, 0, 1))
            base = max(1.0, min(5.0, round(ground_truth + noise)))
            row["fluency_1_5"] = str(base)
            row["coherence_1_5"] = str(max(1.0, min(5.0, base + (1 if prompt_index % 3 == 0 else 0))))
            row["grammar_1_5"] = str(max(1.0, min(5.0, base)))
        with sheet_path.open("w", encoding="utf-8-sig", newline="") as sheet_file:
            writer = csv.DictWriter(sheet_file, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
    summary = aggregate_scores(key_path, sheet_paths)
    assert krippendorff_alpha([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [4.0, 4.0, 4.0]]) == 1.0
    write_summary(summary, output_dir / "summary.json", output_dir / "summary.tex")
    print_summary(summary)


def main(argv: Optional[Sequence[str]] = None) -> None:
    ##Điều phối lệnh prepare, aggregate hoặc dry_run.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    if args.command == "prepare":
        prepare_tables(args.inputs, args.output_dir, args.annotators, args.seed)
    elif args.command == "aggregate":
        summary = aggregate_scores(args.key_path, args.sheets)
        write_summary(summary, args.output_json, args.output_tex)
        print_summary(summary)
    else:
        run_dry_run(args.output_dir)


if __name__ == "__main__":
    main()
