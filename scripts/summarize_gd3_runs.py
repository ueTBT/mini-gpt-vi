"""Tổng hợp kết quả thực nghiệm GĐ3 (3.1 Modern vs v1, 3.2 Ablation đa seed, 3.5 Muon vs AdamW).

Chỉ đọc từ các thư mục log/manifest mới của GĐ3 và ghi ra tệp mới trong ``results/``;
tuyệt đối không ghi đè tệp kết quả cũ và không sửa các dòng lịch sử trong ``docs/06_experiment_log.csv``.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any


def load_run_summary(log_dir: Path) -> dict[str, Any]:
    """Đọc ``run_manifest.json`` và rút trích chỉ số test/val/throughput/VRAM."""
    manifest_path = log_dir / "run_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Thiếu run_manifest.json tại: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    test_m = manifest.get("test_metrics") or {}
    if not test_m:
        raise ValueError(f"Lượt chạy '{manifest.get('run_id')}' chưa có test_metrics hoàn chỉnh.")

    mean_tps = manifest.get("mean_tok_per_sec")
    peak_vram = manifest.get("peak_vram_mb")
    csv_path = log_dir / "train_metrics.csv"
    if (mean_tps is None or peak_vram is None) and csv_path.is_file():
        tps_vals: list[float] = []
        vram_vals: list[float] = []
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("tok_per_sec"):
                    tps_vals.append(float(row["tok_per_sec"]))
                if row.get("peak_vram_mb"):
                    vram_vals.append(float(row["peak_vram_mb"]))
        if mean_tps is None and tps_vals:
            mean_tps = round(statistics.fmean(tps_vals), 1)
        if peak_vram is None and vram_vals:
            peak_vram = round(max(vram_vals), 1)

    best_val_loss = manifest.get("best_val_loss")
    return {
        "run_id": manifest.get("run_id", log_dir.name),
        "model_config": manifest.get("model_config", ""),
        "optimizer": manifest.get("optimizer", "adamw"),
        "seed": int(manifest.get("seed", 42)),
        "n_params": int(manifest.get("n_params", 0)),
        "n_params_backbone": int(manifest.get("n_params_backbone", 0)),
        "block_size": int((manifest.get("config") or {}).get("block_size", 0)),
        "completed_steps": int(manifest.get("completed_steps", 0)),
        "tokens_seen": int(manifest.get("tokens_seen", 0)),
        "best_val_loss": best_val_loss,
        "best_val_ppl": round(math.exp(float(best_val_loss)), 4) if best_val_loss is not None else None,
        "test_loss": round(float(test_m["test_loss"]), 6),
        "test_ppl": round(float(test_m["test_ppl"]), 4),
        "test_bpc": round(float(test_m["test_bpc"]), 6),
        "train_time_sec": float(manifest.get("train_time_sec", 0.0)),
        "mean_tok_per_sec": mean_tps,
        "peak_vram_mb": peak_vram,
        "hardware": manifest.get("hardware", "unknown"),
        "git_commit": manifest.get("git_commit", "unknown"),
    }


def summarize_ablation_groups(grouped_runs: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Tính trung bình và độ lệch chuẩn (``mean ± std``) qua nhiều seed cho mỗi biến thể."""
    stats_out: dict[str, Any] = {}
    for variant, rows in grouped_runs.items():
        if not rows:
            continue
        test_losses = [float(r["test_loss"]) for r in rows]
        test_ppls = [float(r["test_ppl"]) for r in rows]
        test_bpcs = [float(r["test_bpc"]) for r in rows]
        tps_vals = [float(r["mean_tok_per_sec"]) for r in rows if r.get("mean_tok_per_sec") is not None]
        stats_out[variant] = {
            "n_runs": len(rows),
            "seeds": [int(r["seed"]) for r in rows],
            "n_params": int(rows[0]["n_params"]),
            "test_loss_mean": round(statistics.fmean(test_losses), 6),
            "test_loss_std": round(statistics.stdev(test_losses), 6) if len(test_losses) > 1 else 0.0,
            "test_ppl_mean": round(statistics.fmean(test_ppls), 4),
            "test_ppl_std": round(statistics.stdev(test_ppls), 4) if len(test_ppls) > 1 else 0.0,
            "test_bpc_mean": round(statistics.fmean(test_bpcs), 6),
            "test_bpc_std": round(statistics.stdev(test_bpcs), 6) if len(test_bpcs) > 1 else 0.0,
            "mean_tok_per_sec": round(statistics.fmean(tps_vals), 1) if tps_vals else None,
            "runs": rows,
        }
    return stats_out


def main(argv: list[str] | None = None) -> int:
    """Đọc danh sách ``--variant ten=thu_muc_log`` và xuất JSON đối chứng mới."""
    parser = argparse.ArgumentParser(description="Tổng hợp kết quả thực nghiệm GĐ3 không ghi đè tệp cũ.")
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        help="Cặp 'ten_bien_the=duong_dan_log_dir' (có thể truyền nhiều lần cùng biến thể cho đa seed).",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        required=True,
        help="Tệp JSON kết quả mới (ví dụ results/gd3_modern_vs_v1.json).",
    )
    args = parser.parse_args(argv)

    grouped: dict[str, list[dict[str, Any]]] = {}
    for spec in args.run:
        if "=" not in spec:
            raise ValueError(f"Định dạng --run phải là 'variant=log_dir', nhận được: {spec!r}")
        variant, log_str = spec.split("=", 1)
        grouped.setdefault(variant.strip(), []).append(load_run_summary(Path(log_str.strip())))

    payload = {
        "variants": summarize_ablation_groups(grouped),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[GD3 Summarize] Đã lưu báo cáo đối chứng tại {args.out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
