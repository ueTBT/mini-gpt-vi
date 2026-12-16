"""Tác vụ khởi tạo trọng số (model-init) & kiểm định tự động (verify) cho Docker Compose."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

from serving.export_safetensors import export_checkpoint_to_safetensors

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HF_REPO = "bach11/mini-gpt-vi"
_TRUTHY = {"1", "true", "yes", "on"}
_FINGERPRINT_ROOTS = (
    "src",
    "serving",
    "tests",
    "configs",
    "results",
    "app.py",
    "docs/06_experiment_log.csv",
)


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in _TRUTHY


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o755)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def init_models(
    *,
    repo_id: str | None = None,
    models_dir: Path | None = None,
    force_export: bool | None = None,
) -> dict[str, Any]:
    """Tải checkpoint từ Hugging Face Hub & chuyển sang safetensors vào volume dùng chung."""
    resolved_repo = (
        repo_id or os.environ.get("MINIGPT_HF_REPO") or DEFAULT_HF_REPO
    ).strip()
    resolved_dir = Path(
        models_dir or os.environ.get("MINIGPT_MODELS_DIR") or "/app/checkpoints"
    )
    resolved_force = (
        _env_flag("FORCE_EXPORT", False) if force_export is None else force_export
    )

    sft_dir = resolved_dir / "export_sft"
    pre_dir = resolved_dir / "export_pretrain"
    ready_path = resolved_dir / ".ready.json"
    required_files = [
        sft_dir / "model.safetensors",
        sft_dir / "config.json",
        sft_dir / "tokenizer.json",
        pre_dir / "model.safetensors",
        pre_dir / "config.json",
        ready_path,
    ]

    if not resolved_force and all(p.is_file() for p in required_files):
        print(
            f"[model-init] Safetensors cache already ready tại {resolved_dir}; bỏ qua tải lại."
        )
        return json.loads(ready_path.read_text(encoding="utf-8"))

    resolved_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(resolved_dir, 0o755)

    print(f"[model-init] Đang kiểm tra/tải tệp từ Hugging Face Hub ({resolved_repo})...")
    tok_src = Path(hf_hub_download(repo_id=resolved_repo, filename="tokenizer.json"))
    sft_pt = Path(hf_hub_download(repo_id=resolved_repo, filename="ckpt_sft_best.pt"))
    pre_pt = Path(hf_hub_download(repo_id=resolved_repo, filename="gpt_20m_ckpt_best.pt"))

    print("[model-init] Đang chuyển SFT -> model.safetensors (verify logits <= 1e-6)...")
    export_checkpoint_to_safetensors(sft_pt, sft_dir, verify=True)
    print("[model-init] Đang chuyển Pre-train -> model.safetensors (verify logits <= 1e-6)...")
    export_checkpoint_to_safetensors(pre_pt, pre_dir, verify=True)

    tok_dst = sft_dir / "tokenizer.json"
    shutil.copy2(tok_src, tok_dst)

    for folder in (sft_dir, pre_dir):
        os.chmod(folder, 0o755)
        for item in folder.iterdir():
            if item.is_file():
                os.chmod(item, 0o644)

    summary = {
        "status": "ready",
        "hf_repo_id": resolved_repo,
        "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
        "files_mb": {
            "sft_safetensors": round((sft_dir / "model.safetensors").stat().st_size / (1024 * 1024), 2),
            "pretrain_safetensors": round((pre_dir / "model.safetensors").stat().st_size / (1024 * 1024), 2),
            "tokenizer": round(tok_dst.stat().st_size / (1024 * 1024), 3),
        },
    }
    _atomic_write_json(ready_path, summary)
    print(f"[model-init] Hoàn tất xuất safetensors thuần vào {resolved_dir}.")
    return summary


def compute_code_fingerprint(repo_root: Path = REPO_ROOT) -> str:
    """Tính mã băm SHA-256 ổn định của mã nguồn, cấu hình, bài test và kết quả."""
    hasher = hashlib.sha256()
    candidate_files: list[Path] = []
    for rel in _FINGERPRINT_ROOTS:
        target = repo_root / rel
        if target.is_file():
            candidate_files.append(target)
        elif target.is_dir():
            for child in target.rglob("*"):
                if not child.is_file():
                    continue
                if "__pycache__" in child.parts or child.suffix in {".pyc", ".pyo"}:
                    continue
                candidate_files.append(child)

    for file_path in sorted(candidate_files, key=lambda p: p.relative_to(repo_root).as_posix()):
        rel_posix = file_path.relative_to(repo_root).as_posix()
        hasher.update(rel_posix.encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(file_path.read_bytes())
        hasher.update(b"\x00")
    return hasher.hexdigest()[:16]


def collect_experiment_summary(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Đọc và tổng hợp toàn bộ bảng kết quả thực nghiệm chính từ ``results/`` & ``docs/``."""
    res_dir = repo_root / "results"
    ngram = json.loads((res_dir / "ngram_3_results.json").read_text(encoding="utf-8"))["ket_qua"]
    lstm = json.loads((res_dir / "lstm_results.json").read_text(encoding="utf-8"))["ket_qua"]
    gpt20 = json.loads((res_dir / "gpt_20m_eval.json").read_text(encoding="utf-8"))
    gpt27 = json.loads(
        (res_dir / "audit_item12_gpt27m_2ep_vs_20m.json").read_text(encoding="utf-8")
    )["gpt_27m_2ep"]
    scaling_fit = json.loads(
        (res_dir / "audit_item12_scaling_fit.json").read_text(encoding="utf-8")
    )["fits"]["N_backbone"]["k3"]
    ablation_raw = json.loads(
        (res_dir / "audit_item6_ablation_multiseed_stats.json").read_text(encoding="utf-8")
    )

    scaling_rows: list[dict[str, Any]] = []
    with (res_dir / "audit_item12_scaling_8points.csv").open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        for row in csv.DictReader(handle):
            scaling_rows.append(
                {
                    "run_id": row["run_id"],
                    "n_params": int(row["n_params"]),
                    "n_params_backbone": int(row["n_params_backbone"]),
                    "val_loss": float(row["best_val_loss"]),
                    "test_loss": float(row["test_loss"]),
                    "test_ppl": float(row["test_ppl"]),
                    "test_bpc": float(row["test_bpc"]),
                }
            )

    ablation_rows: list[dict[str, Any]] = []
    for variant, st in ablation_raw.items():
        ablation_rows.append(
            {
                "variant": variant,
                "seeds": st["seeds"],
                "test_loss_mean": float(st["test_loss_mean"]),
                "test_loss_std": float(st["test_loss_std"]),
                "test_ppl_mean": float(st["test_ppl_mean"]),
                "test_ppl_std": float(st["test_ppl_std"]),
                "test_bpc_mean": float(st["test_bpc_mean"]),
                "delta_loss_mean": float(st["delta_test_loss_vs_baseline_mean"]),
                "delta_loss_std": float(st["delta_test_loss_vs_baseline_std"]),
            }
        )

    with (repo_root / "docs" / "06_experiment_log.csv").open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        log_rows = list(csv.DictReader(handle))

    baselines_vs_gpt = [
        {
            "model": "3-gram Kneser-Ney (d=0.75)",
            "params": None,
            "test_loss": float(ngram["test_avg_nll"]),
            "test_ppl": float(ngram["test_ppl"]),
            "test_bpc": float(ngram["test_bpc"]),
        },
        {
            "model": "LSTM 2 tầng (E=512, H=512)",
            "params": 12_591_104,
            "test_loss": float(lstm["test_loss"]),
            "test_ppl": float(lstm["test_ppl"]),
            "test_bpc": float(lstm["test_bpc"]),
        },
        {
            "model": "Mini-GPT 20M (Pre-train 2 epochs)",
            "params": int(gpt20["params"]),
            "test_loss": float(gpt20["test_loss"]),
            "test_ppl": float(gpt20["test_ppl"]),
            "test_bpc": float(gpt20["test_bpc"]),
        },
        {
            "model": "Mini-GPT 27M (Pre-train 2 epochs)",
            "params": int(gpt27["n_params"]),
            "test_loss": float(gpt27["test_loss"]),
            "test_ppl": float(gpt27["test_ppl"]),
            "test_bpc": float(gpt27["test_bpc"]),
        },
    ]

    return {
        "experiment_log_rows": len(log_rows),
        "baselines_vs_gpt": baselines_vs_gpt,
        "scaling_law_8pt": scaling_rows,
        "scaling_fit_backbone_k3": {
            "params": [float(x) for x in scaling_fit["params"]],
            "r2": float(scaling_fit["r2"]),
            "adj_r2": float(scaling_fit["adj_r2"]),
            "loo_cv_rmse": float(scaling_fit["loo_cv_rmse"]),
        },
        "ablation_3seed": ablation_rows,
    }


def _run_step(cmd: list[str], cwd: Path, label: str) -> str:
    res = subprocess.run(
        cmd,
        cwd=str(cwd),
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"Bước '{label}' thất bại (exit={res.returncode}):\n{res.stdout}\n{res.stderr}"
        )
    return res.stdout


def verify_project(
    *,
    repo_root: Path = REPO_ROOT,
    out_dir: Path | None = None,
    force_verify: bool | None = None,
) -> dict[str, Any]:
    """Chạy kiểm định tự động toàn dự án (pytest, metrics, dry-run C, số liệu) ra JSON."""
    resolved_out = Path(
        out_dir or os.environ.get("MINIGPT_VERIFY_OUT") or "/verify_out"
    )
    resolved_force = (
        _env_flag("FORCE_VERIFY", False) if force_verify is None else force_verify
    )
    summary_path = resolved_out / "verify_summary.json"
    fingerprint = compute_code_fingerprint(repo_root)

    if not resolved_force and summary_path.is_file():
        try:
            cached = json.loads(summary_path.read_text(encoding="utf-8"))
            if (
                cached.get("status") == "passed"
                and cached.get("code_fingerprint") == fingerprint
            ):
                os.chmod(resolved_out, 0o755)
                os.chmod(summary_path, 0o644)
                print(
                    f"[verify] Cached PASS (fingerprint={fingerprint}, pytest={cached['pytest']['passed']} passed)."
                )
                return cached
        except (OSError, ValueError, KeyError):
            pass

    print(f"[verify] 1/4 Chạy toàn bộ unit tests (pytest) [fingerprint={fingerprint}]...")
    t0 = time.perf_counter()
    pytest_out = _run_step(
        [sys.executable, "-m", "pytest", "-q", "-o", "cache_dir=/tmp/pytest_cache"],
        repo_root,
        "pytest",
    )
    pytest_elapsed = round(time.perf_counter() - t0, 2)
    passed_match = re.findall(r"(\d+)\s+passed", pytest_out)
    passed_count = int(passed_match[-1]) if passed_match else 0
    summary_lines = [ln.strip() for ln in pytest_out.splitlines() if ln.strip()]
    summary_line = summary_lines[-1] if summary_lines else f"{passed_count} passed"
    print(f"[verify] Pytest OK: {summary_line}")

    print("[verify] 2/4 Tự kiểm định chuẩn metrics.py...")
    metrics_out = _run_step(
        [sys.executable, "-m", "src.eval.metrics"],
        repo_root,
        "metrics_self_test",
    )
    if "Self-test: PASS" not in metrics_out:
        raise RuntimeError(f"metrics.py không báo Self-test: PASS:\n{metrics_out}")

    print("[verify] 3/4 Chạy 4 kiểm thử dry-run pipeline Thành viên C...")
    dry_runs: dict[str, str] = {}
    tmp_dir = Path(tempfile.mkdtemp(prefix="minigpt-verify-"))
    try:
        steps = [
            (
                "eval_ngram",
                [
                    sys.executable,
                    "-m",
                    "src.eval.eval_ngram",
                    "--dry_run",
                    "--output_path",
                    str(tmp_dir / "ngram.json"),
                ],
            ),
            (
                "train_lstm",
                [
                    sys.executable,
                    "-m",
                    "src.train.train_lstm",
                    "--dry_run",
                    "--max_steps",
                    "5",
                    "--eval_interval",
                    "5",
                    "--eval_iters",
                    "2",
                    "--checkpoint_dir",
                    str(tmp_dir / "lstm_ckpt"),
                    "--output_path",
                    str(tmp_dir / "lstm.json"),
                ],
            ),
            (
                "generate_eval",
                [
                    sys.executable,
                    "-m",
                    "src.eval.generate_eval",
                    "--dry_run",
                    "--output_json",
                    str(tmp_dir / "gen.json"),
                    "--output_csv",
                    str(tmp_dir / "human.csv"),
                ],
            ),
            (
                "human_eval",
                [
                    sys.executable,
                    "-m",
                    "src.analysis.human_eval",
                    "dry_run",
                    "--output_dir",
                    str(tmp_dir / "human_eval"),
                ],
            ),
        ]
        for name, cmd in steps:
            _run_step(cmd, repo_root, f"dry_run:{name}")
            dry_runs[name] = "passed"
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    print("[verify] 4/4 Tổng hợp bảng kết quả thực nghiệm & nhật ký...")
    experiments = collect_experiment_summary(repo_root)

    payload: dict[str, Any] = {
        "status": "passed",
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "code_fingerprint": fingerprint,
        "pytest": {
            "passed": passed_count,
            "elapsed_sec": pytest_elapsed,
            "summary_line": summary_line,
        },
        "metrics_self_test": "passed",
        "baseline_dry_runs": dry_runs,
        **experiments,
    }
    _atomic_write_json(summary_path, payload)
    print(f"[verify] Hoàn tất kiểm định, đã xuất {summary_path}.")
    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Phân tích tham số dòng lệnh cho ``serving.docker_tasks``."""
    parser = argparse.ArgumentParser(
        description="Tác vụ khởi tạo model & kiểm định tự động cho Docker Compose."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init-models", help="Tải HF Hub và xuất safetensors thuần.")
    p_init.add_argument("--hf-repo", default=None)
    p_init.add_argument("--models-dir", type=Path, default=None)
    p_init.add_argument("--force", action="store_true")

    p_ver = sub.add_parser("verify-project", help="Chạy pytest + dry-run + tổng hợp results.")
    p_ver.add_argument("--out-dir", type=Path, default=None)
    p_ver.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Điểm vào CLI."""
    args = parse_args(argv)
    if args.command == "init-models":
        init_models(
            repo_id=args.hf_repo,
            models_dir=args.models_dir,
            force_export=True if args.force else None,
        )
        return 0
    if args.command == "verify-project":
        verify_project(
            out_dir=args.out_dir,
            force_verify=True if args.force else None,
        )
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
