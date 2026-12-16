"""Bộ kiểm thử xác minh tính hợp lệ của kịch bản ``reproduce_results.sh``.

Kiểm tra chuẩn xuống dòng LF, không chứa ký tự CRLF làm lỗi trình thông dịch Linux,
các file YAML/module được tham chiếu tồn tại thật trong repo, cú pháp Bash sạch,
chế độ ``--print-only`` xuất đủ pipeline A/B/C và cơ chế Zero-Fabrication chặn chạy
khi thiếu dữ liệu thật.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "reproduce_results.sh"


def _find_bash() -> Path | None:
    """Tìm trình thông dịch Bash khả dụng (trên Windows tránh nhầm WSL stub nếu không cần)."""
    candidates: list[Path] = []
    if sys.platform == "win32":
        git_exe = shutil.which("git")
        if git_exe:
            git_bash = Path(git_exe).resolve().parents[1] / "bin" / "bash.exe"
            if git_bash.is_file():
                candidates.append(git_bash)
        candidates.extend(
            [
                Path(r"D:\Code\Git\bin\bash.exe"),
                Path(r"C:\Program Files\Git\bin\bash.exe"),
            ]
        )
    bash_on_path = shutil.which("bash")
    if bash_on_path:
        candidates.append(Path(bash_on_path))

    for cand in candidates:
        if not cand.is_file():
            continue
        try:
            probe = subprocess.run(
                [str(cand), "-c", "echo ok"],
                check=False,
                capture_output=True,
                text=True,
                timeout=5,
            )
            if probe.returncode == 0 and probe.stdout.strip() == "ok":
                return cand
        except (OSError, subprocess.SubprocessError):
            continue
    return None


def test_reproduce_script_format_and_referenced_targets() -> None:
    """Kiểm chứng shebang chuẩn Unix LF và sự tồn tại của mọi config/module được gọi."""
    assert SCRIPT_PATH.is_file(), "Thiếu tệp reproduce_results.sh ở thư mục gốc repo."
    raw = SCRIPT_PATH.read_bytes()
    assert b"\r\n" not in raw, "reproduce_results.sh chứa CRLF (\\r\\n), phải dùng LF (\\n)."

    text = raw.decode("utf-8")
    assert text.startswith("#!/usr/bin/env bash\n")
    assert "set -euo pipefail" in text

    for cfg_name in ("3m", "6m", "10m", "20m", "27m"):
        assert (REPO_ROOT / "configs" / f"gpt_{cfg_name}.yaml").is_file()
    assert (REPO_ROOT / "src" / "eval" / "eval_prompts.json").is_file()

    referenced_modules = sorted(set(re.findall(r"\b(src\.[a-zA-Z0-9_.]+)", text)))
    assert len(referenced_modules) >= 12
    for mod in referenced_modules:
        mod_file = REPO_ROOT / (mod.replace(".", "/") + ".py")
        assert mod_file.is_file(), f"Module tham chiếu trong reproduce_results.sh không tồn tại: {mod}"


def test_reproduce_script_bash_cli_and_data_gate(tmp_path: Path) -> None:
    """Kiểm tra cú pháp Bash, --help, --mode full --print-only và Zero-Fabrication Data Gate."""
    bash_exe = _find_bash()
    if bash_exe is None:
        pytest.skip("Không có trình thông dịch Bash khả dụng trên máy này.")

    syntax = subprocess.run(
        [str(bash_exe), "-n", str(SCRIPT_PATH)],
        check=False,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert syntax.returncode == 0, f"Lỗi cú pháp Bash: {syntax.stderr}"

    help_res = subprocess.run(
        [str(bash_exe), str(SCRIPT_PATH), "--help"],
        check=False,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert help_res.returncode == 0
    for expected_mode in ("verify", "data", "baselines", "pretrain", "scaling", "ablation", "sft", "eval", "figures", "full", "demo", "serve", "--hf-repo", "--extended-scaling"):
        assert expected_mode in help_res.stdout

    dry_demo_hf = subprocess.run(
        [
            str(bash_exe),
            str(SCRIPT_PATH),
            "--mode",
            "demo",
            "--hf-repo",
            "bach11/mini-gpt-vi",
            "--print-only",
            "--python",
            sys.executable,
        ],
        check=False,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert dry_demo_hf.returncode == 0, dry_demo_hf.stderr
    assert "--hf-repo bach11/mini-gpt-vi" in dry_demo_hf.stdout
    assert "app.py" in dry_demo_hf.stdout

    dry_serve = subprocess.run(
        [
            str(bash_exe),
            str(SCRIPT_PATH),
            "--mode",
            "serve",
            "--port",
            "8085",
            "--print-only",
            "--python",
            sys.executable,
        ],
        check=False,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert dry_serve.returncode == 0, dry_serve.stderr
    assert "uvicorn serving.api:app" in dry_serve.stdout
    assert "--port 8085" in dry_serve.stdout

    ext_data_dir = tmp_path / "ext_data"
    ext_data_dir.mkdir()
    for fname in ("train.bin", "val.bin", "test.bin", "tokenizer.json"):
        (ext_data_dir / fname).write_bytes(b"")
    dry_ext_scaling = subprocess.run(
        [
            str(bash_exe),
            str(SCRIPT_PATH),
            "--mode",
            "scaling",
            "--extended-scaling",
            "--data-dir",
            ext_data_dir.as_posix(),
            "--print-only",
            "--python",
            sys.executable,
        ],
        check=False,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert dry_ext_scaling.returncode == 0, dry_ext_scaling.stderr
    for cfg in ("configs/gpt_1_3m.yaml", "configs/gpt_14m.yaml", "configs/gpt_46m.yaml"):
        assert cfg in dry_ext_scaling.stdout, f"Thiếu {cfg} trong --extended-scaling"

    dry_full = subprocess.run(
        [
            str(bash_exe),
            str(SCRIPT_PATH),
            "--mode",
            "full",
            "--include-data",
            "--print-only",
            "--python",
            sys.executable,
            "--work-dir",
            tmp_path.as_posix(),
        ],
        check=False,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert dry_full.returncode == 0, dry_full.stderr
    for token in (
        "src.data.download_wiki",
        "src.eval.eval_ngram",
        "src.train.train_lstm",
        "--max_steps 6720",
        "--max_steps 3360",
        "--max_steps 1500",
        "src.models.gpt:load_gpt_from_checkpoint",
        "--sft_format",
        "--run_attention_viz",
        "src.analysis.plot_results",
    ):
        assert token in dry_full.stdout, f"Thiếu bước/tham số '{token}' trong chế độ full."

    missing_data = tmp_path / "absent_data_dir"
    gate = subprocess.run(
        [
            str(bash_exe),
            str(SCRIPT_PATH),
            "--mode",
            "pretrain",
            "--data-dir",
            missing_data.as_posix(),
            "--python",
            sys.executable,
        ],
        check=False,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert gate.returncode != 0
    assert "ZERO-FABRICATION" in gate.stderr
