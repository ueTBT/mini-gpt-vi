#!/usr/bin/env bash
# ==============================================================================
# reproduce_results.sh — Kịch bản tái tạo thực nghiệm Mini-GPT Tiếng Việt
# Đề tài 9: Xây dựng và Đánh giá Mô hình Mini-GPT Tiếng Việt
# Nhóm thành viên: A (Dữ liệu, BPE, SFT) | B (GPT, Pre-train, Demo) | C (Baselines, Eval)
# ==============================================================================
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_ROOT}"

# Thiết lập môi trường tái lập chung cho Linux/Kaggle và Windows Git Bash
export PYTHONUTF8=1
export KMP_DUPLICATE_LIB_OK="TRUE"
export CUBLAS_WORKSPACE_CONFIG=":4096:8"

MODE="verify"
SEED="${SEED:-42}"
PYTHON_ARG="${PYTHON:-}"
NPROC_ARG=""
DATA_DIR="${DATA_DIR:-}"
SFT_DATA_DIR="${SFT_DATA_DIR:-}"
PRETRAIN_CKPT="${PRETRAIN_CKPT:-}"
SFT_CKPT="${SFT_CKPT:-}"
LSTM_CKPT="${LSTM_CKPT:-}"
TOKENIZER_PATH="${TOKENIZER_PATH:-}"
HF_REPO="${HF_REPO:-}"
CKPT_DIR="${CKPT_DIR:-${REPO_ROOT}/checkpoints}"
LOG_DIR="${LOG_DIR:-${REPO_ROOT}/outputs/logs}"
RAW_DIR="${RAW_DIR:-${REPO_ROOT}/data/raw}"
PRETRAIN_TEXT_DIR="${PRETRAIN_TEXT_DIR:-${REPO_ROOT}/data/processed/pretrain}"
RESULTS_DIR="${RESULTS_DIR:-${REPO_ROOT}/results}"
FIGURES_DIR="${FIGURES_DIR:-${REPO_ROOT}/report/figures}"
WORK_DIR=""
DEMO_HOST="${DEMO_HOST:-127.0.0.1}"
DEMO_PORT="${DEMO_PORT:-7860}"
SERVE_PORT="${SERVE_PORT:-8000}"
INCLUDE_DATA=0
EXTENDED_SCALING=0
PRINT_ONLY=0

usage() {
  cat <<'EOF'
Sử dụng:
  bash reproduce_results.sh [tùy chọn]

Chế độ (--mode):
  verify     (mặc định) Chạy toàn bộ pytest, self-test metrics, dry-run C,
             tái tạo biểu đồ vào thư mục tạm và đối chiếu bảng số liệu results/.
  figures    Vẽ lại toàn bộ biểu đồ vào --figures-dir từ results/ sẵn có.
  data       Chạy pipeline dữ liệu & BPE của Thành viên A (cần mạng/disk lớn).
  baselines  Huấn luyện & đánh giá 3-gram Kneser-Ney + LSTM 2 tầng (Thành viên C).
  pretrain   Tiền huấn luyện Mini-GPT 20M chính (2 epochs, 6,720 steps, B).
  scaling    Chạy đủ 5 mốc Scaling Law: 3M, 6M, 10M, 20M, 27M (1 epoch, B).
  ablation   Chạy 4 biến thể Micro-Ablation trên GPT-3M (1,500 steps, B).
  sft        Chạy Instruction-Tuning SFT trên GPT-20M (3 epochs, Thành viên A).
  eval       Chạy generate_eval + sample_grid + attention_viz + plot_results.
  full       Chạy nối tiếp verify -> [data nếu bật --include-data] -> baselines
             -> pretrain -> scaling -> ablation -> sft -> eval -> figures.
  demo       Khởi chạy ứng dụng Demo Gradio 3 Tab (app.py).
  serve      Khởi chạy máy chủ FastAPI SSE + Web Chat UI (serving/api.py).

Tùy chọn chính:
  --mode MODE            Chọn chế độ chạy (mặc định: verify).
  --data-dir PATH        Thư mục chứa train.bin, val.bin, test.bin, meta.json.
  --sft-data-dir PATH    Thư mục chứa sft_train.jsonl và sft_val.jsonl.
  --pretrain-ckpt PATH   Đường dẫn checkpoint Pre-train GPT-20M thật (.pt).
  --sft-ckpt PATH        Đường dẫn checkpoint Sau SFT thật (.pt).
  --lstm-ckpt PATH       Đường dẫn checkpoint LSTM thật (.pt, tùy chọn khi eval).
  --tokenizer PATH       Đường dẫn tokenizer.json (V=16,384).
  --hf-repo REPO_ID      Kho Hugging Face Hub tải tệp còn thiếu (VD: bach11/mini-gpt-vi).
  --ckpt-dir DIR         Thư mục lưu checkpoint huấn luyện mới.
  --log-dir DIR          Thư mục lưu CSV/manifest/TensorBoard logs.
  --results-dir DIR      Thư mục đọc/ghi JSON kết quả (mặc định: results).
  --figures-dir DIR      Thư mục xuất biểu đồ PDF/PNG (mặc định: report/figures).
  --work-dir DIR         Thư mục tạm cho verify (mặc định: thư mục temp hệ thống).
  --python BIN           Chỉ định trình thông dịch Python.
  --nproc N              Số GPU DDP cho train_lm.py (mặc định: tự phát hiện).
  --seed N               Hạt giống ngẫu nhiên (mặc định: 42).
  --host HOST            Địa chỉ bind cho --mode demo (mặc định: 127.0.0.1).
  --port PORT            Cổng cho --mode demo (7860) hoặc --mode serve (8000).
  --include-data         Gồm cả bước --mode data khi chạy --mode full.
  --extended-scaling     Chạy đủ 8 mốc Scaling Law (1.3M..46M) ở --mode scaling.
  --print-only           Chỉ in kế hoạch & lệnh thực thi, không chạy huấn luyện.
  -h, --help             Hiển thị trợ giúp này.
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --mode)
      MODE="${2:-}"
      shift 2
      ;;
    --data-dir)
      DATA_DIR="${2:-}"
      shift 2
      ;;
    --sft-data-dir)
      SFT_DATA_DIR="${2:-}"
      shift 2
      ;;
    --pretrain-ckpt)
      PRETRAIN_CKPT="${2:-}"
      shift 2
      ;;
    --sft-ckpt)
      SFT_CKPT="${2:-}"
      shift 2
      ;;
    --lstm-ckpt)
      LSTM_CKPT="${2:-}"
      shift 2
      ;;
    --tokenizer)
      TOKENIZER_PATH="${2:-}"
      shift 2
      ;;
    --hf-repo)
      HF_REPO="${2:-}"
      shift 2
      ;;
    --ckpt-dir)
      CKPT_DIR="${2:-}"
      shift 2
      ;;
    --log-dir)
      LOG_DIR="${2:-}"
      shift 2
      ;;
    --results-dir)
      RESULTS_DIR="${2:-}"
      shift 2
      ;;
    --figures-dir)
      FIGURES_DIR="${2:-}"
      shift 2
      ;;
    --work-dir)
      WORK_DIR="${2:-}"
      shift 2
      ;;
    --python)
      PYTHON_ARG="${2:-}"
      shift 2
      ;;
    --nproc)
      NPROC_ARG="${2:-}"
      shift 2
      ;;
    --seed)
      SEED="${2:-}"
      shift 2
      ;;
    --host)
      DEMO_HOST="${2:-}"
      shift 2
      ;;
    --port)
      DEMO_PORT="${2:-}"
      SERVE_PORT="${2:-}"
      shift 2
      ;;
    --include-data)
      INCLUDE_DATA=1
      shift
      ;;
    --extended-scaling)
      EXTENDED_SCALING=1
      shift
      ;;
    --print-only)
      PRINT_ONLY=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[LỖI] Tham số không hợp lệ: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

log_section() {
  echo ""
  echo "=============================================================================="
  echo "$1"
  echo "=============================================================================="
}

resolve_python() {
  local cand=""
  if [ -n "${PYTHON_ARG}" ]; then
    echo "${PYTHON_ARG}"
    return 0
  fi
  for cand in \
    "python3" \
    "python" \
    "${CONDA_PREFIX:+${CONDA_PREFIX}/bin/python}" \
    "${CONDA_PREFIX:+${CONDA_PREFIX}/python.exe}" \
    "${HOME}/miniconda3/bin/python" \
    "${HOME}/miniconda3/python.exe" \
    "${HOME}/anaconda3/bin/python" \
    "${HOME}/anaconda3/python.exe"; do
    [ -z "${cand}" ] && continue
    if command -v "${cand}" >/dev/null 2>&1; then
      if "${cand}" -c "import sys; assert sys.version_info[0] == 3" >/dev/null 2>&1; then
        echo "${cand}"
        return 0
      fi
    elif [ -x "${cand}" ]; then
      if "${cand}" -c "import sys; assert sys.version_info[0] == 3" >/dev/null 2>&1; then
        echo "${cand}"
        return 0
      fi
    fi
  done
  echo "[LỖI] Không tìm thấy Python 3 khả dụng. Hãy truyền --python <đường_dẫn>." >&2
  exit 1
}

PYTHON_BIN="$(resolve_python)"

if [ -z "${WORK_DIR}" ]; then
  WORK_DIR="$("${PYTHON_BIN}" -c "import pathlib, tempfile; print((pathlib.Path(tempfile.gettempdir()) / 'mini-gpt-vi-reproduce').as_posix())")"
fi

run_cmd() {
  echo "+ $*"
  if [ "${PRINT_ONLY}" -eq 1 ]; then
    return 0
  fi
  "$@"
}

first_existing_dir() {
  local candidate=""
  for candidate in "$@"; do
    if [ -n "${candidate}" ] && [ -d "${candidate}" ]; then
      echo "${candidate}"
      return 0
    fi
  done
  return 1
}

first_existing_file() {
  local candidate=""
  for candidate in "$@"; do
    if [ -n "${candidate}" ] && [ -f "${candidate}" ]; then
      echo "${candidate}"
      return 0
    fi
  done
  return 1
}

resolve_data_dir() {
  if [ -n "${DATA_DIR}" ]; then
    echo "${DATA_DIR}"
    return 0
  fi
  local found=""
  if found="$(first_existing_dir \
    "/kaggle/input/datasets/nxb1102/mini-gpt-vi-data" \
    "/kaggle/input/mini-gpt-vi-data" \
    "${REPO_ROOT}/data/processed/bin_16k")"; then
    echo "${found}"
    return 0
  fi
  echo "${REPO_ROOT}/data/processed/bin_16k"
}

resolve_sft_data_dir() {
  if [ -n "${SFT_DATA_DIR}" ]; then
    echo "${SFT_DATA_DIR}"
    return 0
  fi
  local found=""
  if found="$(first_existing_dir \
    "${REPO_ROOT}/data/processed/sft" \
    "/kaggle/input/datasets/nxb1102/mini-gpt-vi-data" \
    "/kaggle/input/mini-gpt-vi-data")"; then
    echo "${found}"
    return 0
  fi
  echo "${REPO_ROOT}/data/processed/sft"
}

resolve_tokenizer_path() {
  local resolved_data_dir="$1"
  if [ -n "${TOKENIZER_PATH}" ]; then
    echo "${TOKENIZER_PATH}"
    return 0
  fi
  local found=""
  if found="$(first_existing_file \
    "${resolved_data_dir}/tokenizer.json" \
    "${REPO_ROOT}/data/processed/bin_16k/tokenizer.json" \
    "${REPO_ROOT}/../tokenizer.json")"; then
    echo "${found}"
    return 0
  fi
  echo "${resolved_data_dir}/tokenizer.json"
}

resolve_pretrain_ckpt() {
  if [ -n "${PRETRAIN_CKPT}" ]; then
    echo "${PRETRAIN_CKPT}"
    return 0
  fi
  local found=""
  if found="$(first_existing_file \
    "${CKPT_DIR}/gpt_20m_main/ckpt_best.pt" \
    "${REPO_ROOT}/../gpt_20m_ckpt_best.pt" \
    "/kaggle/input/datasets/tbt326/mini-gpt-vi-checkpoint/gpt_20m_ckpt_best.pt" \
    "/kaggle/input/mini-gpt-vi-checkpoint/gpt_20m_ckpt_best.pt")"; then
    echo "${found}"
    return 0
  fi
  echo "${CKPT_DIR}/gpt_20m_main/ckpt_best.pt"
}

resolve_sft_ckpt() {
  if [ -n "${SFT_CKPT}" ]; then
    echo "${SFT_CKPT}"
    return 0
  fi
  local found=""
  if found="$(first_existing_file \
    "${CKPT_DIR}/sft/ckpt_sft_best.pt" \
    "${REPO_ROOT}/data/checkpoint/gpt_20M_checkpoint/ckpt_sft_best.pt" \
    "${REPO_ROOT}/../ckpt_sft_best.pt" \
    "/kaggle/input/datasets/nxb1102/mini-gpt-vi-sft/ckpt_sft_best.pt")"; then
    echo "${found}"
    return 0
  fi
  echo ""
}

require_file() {
  local path="$1"
  local label="$2"
  if [ "${PRINT_ONLY}" -eq 1 ]; then
    return 0
  fi
  if [ -z "${path}" ] || [ ! -f "${path}" ]; then
    echo "[LỖI ZERO-FABRICATION] Thiếu ${label}: '${path}'. Không tự tạo tệp giả." >&2
    exit 1
  fi
}

require_pretrain_data() {
  local data_dir="$1"
  if [ "${PRINT_ONLY}" -eq 1 ]; then
    return 0
  fi
  local fname=""
  for fname in train.bin val.bin test.bin tokenizer.json; do
    if [ ! -f "${data_dir}/${fname}" ]; then
      echo "[LỖI ZERO-FABRICATION] Thiếu tệp dữ liệu '${data_dir}/${fname}'. Hãy truyền --data-dir hợp lệ hoặc chạy --mode data." >&2
      exit 1
    fi
  done
}

download_hf_file() {
  local repo_id="$1"
  local filename="$2"
  "${PYTHON_BIN}" - "${repo_id}" "${filename}" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import hf_hub_download

path = hf_hub_download(repo_id=sys.argv[1], filename=sys.argv[2])
print(Path(path).as_posix())
PY
}

maybe_resolve_from_hf() {
  local current_path="$1"
  local hf_filename="$2"
  if [ -n "${current_path}" ] && [ -f "${current_path}" ]; then
    echo "${current_path}"
    return 0
  fi
  if [ -n "${HF_REPO}" ] && [ "${PRINT_ONLY}" -eq 0 ]; then
    download_hf_file "${HF_REPO}" "${hf_filename}"
    return 0
  fi
  echo "${current_path}"
}

detect_cuda_count() {
  if [ -n "${NPROC_ARG}" ]; then
    echo "${NPROC_ARG}"
    return 0
  fi
  "${PYTHON_BIN}" -c "import torch; print(torch.cuda.device_count() if torch.cuda.is_available() else 0)" 2>/dev/null || echo "0"
}

launch_train_lm() {
  local gpu_count="$1"
  shift
  local -a extra_flags=()
  if [ "${gpu_count}" -ge 1 ]; then
    extra_flags+=("--amp")
  fi
  if [ "${gpu_count}" -ge 2 ]; then
    run_cmd "${PYTHON_BIN}" -m torch.distributed.run --standalone --nproc_per_node="${gpu_count}" \
      -m src.train.train_lm "$@" "${extra_flags[@]}"
  else
    run_cmd "${PYTHON_BIN}" -m src.train.train_lm "$@" "${extra_flags[@]}"
  fi
}

run_verify() {
  log_section "[VERIFY] 1/5 Chạy toàn bộ unit tests (pytest)"
  run_cmd "${PYTHON_BIN}" -m pytest -v

  log_section "[VERIFY] 2/5 Tự kiểm định chuẩn metrics.py (Thành viên C)"
  run_cmd "${PYTHON_BIN}" -m src.eval.metrics

  local verify_smoke="${WORK_DIR}/smoke"
  local verify_figs="${WORK_DIR}/figures"
  if [ "${PRINT_ONLY}" -eq 0 ]; then
    mkdir -p "${verify_smoke}" "${verify_figs}"
  fi

  log_section "[VERIFY] 3/5 Kiểm thử dry-run pipeline Thành viên C vào ${verify_smoke}"
  run_cmd "${PYTHON_BIN}" -m src.eval.eval_ngram \
    --dry_run --output_path "${verify_smoke}/ngram_smoke.json"
  run_cmd "${PYTHON_BIN}" -m src.train.train_lstm \
    --dry_run --max_steps 5 --eval_interval 5 --eval_iters 2 \
    --checkpoint_dir "${verify_smoke}/lstm_ckpt" \
    --output_path "${verify_smoke}/lstm_smoke.json"
  run_cmd "${PYTHON_BIN}" -m src.eval.generate_eval \
    --dry_run --output_json "${verify_smoke}/gen_smoke.json" \
    --output_csv "${verify_smoke}/human_eval_smoke.csv"
  run_cmd "${PYTHON_BIN}" -m src.analysis.human_eval dry_run \
    --output_dir "${verify_smoke}/human_eval_test"

  log_section "[VERIFY] 4/5 Tái tạo biểu đồ báo cáo vào ${verify_figs} từ results/"
  run_cmd "${PYTHON_BIN}" -m src.analysis.plot_results \
    --results_dir "${RESULTS_DIR}" --output_dir "${verify_figs}"
  run_cmd "${PYTHON_BIN}" -m src.train.sample_grid --replot_only \
    --out_dir "${RESULTS_DIR}/sampling_grid" --figures_dir "${verify_figs}"

  log_section "[VERIFY] 5/5 Đối chiếu bảng số liệu thực nghiệm đã đóng băng"
  if [ "${PRINT_ONLY}" -eq 0 ]; then
    "${PYTHON_BIN}" - "${RESULTS_DIR}" "${REPO_ROOT}/docs/06_experiment_log.csv" <<'PYEOF'
import csv
import json
import sys
from pathlib import Path

res_dir = Path(sys.argv[1])
log_csv = Path(sys.argv[2])

required = [
    res_dir / "ngram_3_results.json",
    res_dir / "lstm_results.json",
    res_dir / "gpt_results.json",
    res_dir / "gpt_20m_eval.json",
    res_dir / "week4_summary.json",
    res_dir / "sampling_grid" / "sampling_grid_summary.csv",
    res_dir / "sampling_grid" / "attention_analysis_summary.json",
    log_csv,
]
missing = [str(p) for p in required if not p.is_file()]
if missing:
    raise FileNotFoundError(f"Thiếu tệp kết quả chuẩn: {missing}")

ngram = json.loads((res_dir / "ngram_3_results.json").read_text(encoding="utf-8"))["ket_qua"]
lstm = json.loads((res_dir / "lstm_results.json").read_text(encoding="utf-8"))["ket_qua"]
gpt_main = json.loads((res_dir / "gpt_20m_eval.json").read_text(encoding="utf-8"))
week4 = json.loads((res_dir / "week4_summary.json").read_text(encoding="utf-8"))

print(f"{'Mô hình / Mốc':<30} | {'Test Loss':>9} | {'Test PPL':>9} | {'Test BPC':>8}")
print("-" * 66)
print(f"{'3-gram Kneser-Ney (C)':<30} | {ngram['test_avg_nll']:9.4f} | {ngram['test_ppl']:9.2f} | {ngram['test_bpc']:8.4f}")
print(f"{'LSTM 2 tầng 12.59M (C)':<30} | {lstm['test_loss']:9.4f} | {lstm['test_ppl']:9.2f} | {lstm['test_bpc']:8.4f}")

audit_8pt = res_dir / "audit_item12_scaling_8points.csv"
if audit_8pt.is_file():
    with audit_8pt.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            label = f"Scaling {row['run_id']}"
            print(f"{label:<30} | {float(row['test_loss']):9.4f} | {float(row['test_ppl']):9.2f} | {float(row['test_bpc']):8.4f}")
else:
    for item in week4.get("scaling_law", []):
        label = f"Scaling {item['run_id']}"
        print(f"{label:<30} | {item['test_loss']:9.4f} | {item['test_ppl']:9.2f} | {item['test_bpc']:8.4f}")

print(f"{'GPT-20M 2 epochs (chính, C eval)':<30} | {gpt_main['test_loss']:9.4f} | {gpt_main['test_ppl']:9.2f} | {gpt_main['test_bpc']:8.4f}")

audit_27m = res_dir / "audit_item12_gpt27m_2ep_vs_20m.json"
if audit_27m.is_file():
    g27 = json.loads(audit_27m.read_text(encoding="utf-8")).get("gpt_27m_2ep", {})
    if g27:
        print(f"{'GPT-27M 2 epochs (audit)':<30} | {g27['test_loss']:9.4f} | {g27['test_ppl']:9.2f} | {g27['test_bpc']:8.4f}")

audit_abl = res_dir / "audit_item6_ablation_multiseed_stats.json"
if audit_abl.is_file():
    abl_stats = json.loads(audit_abl.read_text(encoding="utf-8"))
    for variant, st in abl_stats.items():
        label = f"Ablation3s {variant}"
        print(f"{label:<30} | {st['test_loss_mean']:9.4f} | {st['test_ppl_mean']:9.2f} | {st['test_bpc_mean']:8.4f}")
else:
    for item in week4.get("ablation_3m", []):
        label = f"Ablation {item['run_id']}"
        print(f"{label:<30} | {item['test_loss']:9.4f} | {item['test_ppl']:9.2f} | {item['test_bpc']:8.4f}")

audit_fit = res_dir / "audit_item12_scaling_fit.json"
if audit_fit.is_file():
    fit_k3 = json.loads(audit_fit.read_text(encoding="utf-8"))["fits"]["N_backbone"]["k3"]
    print(f"[Audit Fit 8pt N_backbone k3] R2={fit_k3['r2']:.5f} | LOO-CV RMSE={fit_k3['loo_cv_rmse']:.5f}")

with log_csv.open("r", encoding="utf-8", newline="") as handle:
    rows = list(csv.DictReader(handle))
print(f"\n[OK] Đã xác minh {len(rows)} dòng thực nghiệm trong {log_csv.name}.")
PYEOF
  fi
}

run_figures() {
  log_section "[FIGURES] Tái tạo toàn bộ biểu đồ PDF/PNG từ ${RESULTS_DIR} -> ${FIGURES_DIR}"
  if [ "${PRINT_ONLY}" -eq 0 ]; then
    mkdir -p "${FIGURES_DIR}"
  fi
  run_cmd "${PYTHON_BIN}" -m src.analysis.plot_results \
    --results_dir "${RESULTS_DIR}" --output_dir "${FIGURES_DIR}"
  run_cmd "${PYTHON_BIN}" -m src.train.sample_grid --replot_only \
    --out_dir "${RESULTS_DIR}/sampling_grid" --figures_dir "${FIGURES_DIR}"
}

run_data() {
  local target_data_dir="${DATA_DIR:-${REPO_ROOT}/data/processed/bin_16k}"
  local target_sft_dir="${SFT_DATA_DIR:-${REPO_ROOT}/data/processed/sft}"
  log_section "[DATA — Thành viên A] Tải Wikipedia vi, làm sạch, dedup, BPE 16k & SFT"
  run_cmd "${PYTHON_BIN}" -m src.data.download_wiki \
    --output "${RAW_DIR}/wiki_vi.jsonl" \
    --dataset wikimedia/wikipedia --config 20231101.vi --no-streaming
  run_cmd "${PYTHON_BIN}" -m src.data.prepare_pretrain \
    --input "${RAW_DIR}/wiki_vi.jsonl" \
    --output-dir "${PRETRAIN_TEXT_DIR}" --seed "${SEED}"
  run_cmd "${PYTHON_BIN}" -m src.data.audit \
    --data-dir "${PRETRAIN_TEXT_DIR}" --check-near-dedup
  run_cmd "${PYTHON_BIN}" -m src.tokenizer.train_bpe \
    --train-jsonl "${PRETRAIN_TEXT_DIR}/train.jsonl" \
    --output-dir "${target_data_dir}" --vocab-size 16384 --min-frequency 2
  run_cmd "${PYTHON_BIN}" -m src.tokenizer.encode_bin \
    --input-dir "${PRETRAIN_TEXT_DIR}" \
    --tokenizer "${target_data_dir}/tokenizer.json" \
    --output-dir "${target_data_dir}"
  run_cmd "${PYTHON_BIN}" -m src.data.prepare_sft \
    --tokenizer "${target_data_dir}/tokenizer.json" \
    --output-dir "${target_sft_dir}" \
    --dataset bkai-foundation-models/vi-alpaca \
    --max-tokens 256 --val-size 200 --target-train-size 4000 --seed "${SEED}"
}

run_baselines() {
  local data_dir
  data_dir="$(resolve_data_dir)"
  require_pretrain_data "${data_dir}"
  log_section "[BASELINES — Thành viên C] 3-gram Kneser-Ney & LSTM 2 tầng (12.59M)"
  if [ "${PRINT_ONLY}" -eq 0 ]; then
    mkdir -p "${RESULTS_DIR}" "${CKPT_DIR}/lstm"
  fi
  run_cmd "${PYTHON_BIN}" -m src.eval.eval_ngram \
    --data_dir "${data_dir}" --n 3 --discount 0.75 --vocab_size 16384 \
    --output_path "${RESULTS_DIR}/ngram_3_results.json"
  run_cmd "${PYTHON_BIN}" -m src.train.train_lstm \
    --data_dir "${data_dir}" --vocab_size 16384 --embed_dim 512 --hidden_dim 512 \
    --num_layers 2 --dropout 0.2 --context_length 256 --batch_size 64 \
    --max_steps 5000 --lr 1e-3 --weight_decay 0.01 --grad_clip 1.0 \
    --eval_interval 500 --eval_iters 100 --seed "${SEED}" \
    --checkpoint_dir "${CKPT_DIR}/lstm" \
    --output_path "${RESULTS_DIR}/lstm_results.json"
}

run_pretrain() {
  local data_dir gpu_count grad_accum
  data_dir="$(resolve_data_dir)"
  require_pretrain_data "${data_dir}"
  gpu_count="$(detect_cuda_count)"
  grad_accum=8
  if [ "${gpu_count}" -ge 2 ]; then
    grad_accum=4
  fi
  log_section "[PRETRAIN — Thành viên B] Mini-GPT 20M chính (2 epochs = 6,720 steps, GPU=${gpu_count})"
  launch_train_lm "${gpu_count}" \
    --config configs/gpt_20m.yaml \
    --data_dir "${data_dir}" \
    --out_dir "${CKPT_DIR}/gpt_20m_main" \
    --log_dir "${LOG_DIR}/gpt_20m_main" \
    --run_name gpt_20m_main_2ep \
    --batch_size 32 --grad_accum_steps "${grad_accum}" \
    --max_steps 6720 --lr 6e-4 --weight_decay 0.1 --beta1 0.9 --beta2 0.95 \
    --grad_clip 1.0 --eval_interval 250 --eval_iters 50 \
    --log_interval 25 --save_interval 250 \
    --milestone_tokens 220200960 --seed "${SEED}"
}

run_scaling() {
  local data_dir gpu_count grad_accum size
  local -a scaling_sizes=("3m" "6m" "10m" "20m" "27m")
  if [ "${EXTENDED_SCALING}" -eq 1 ]; then
    scaling_sizes=("1_3m" "3m" "6m" "10m" "14m" "20m" "27m" "46m")
  fi
  data_dir="$(resolve_data_dir)"
  require_pretrain_data "${data_dir}"
  gpu_count="$(detect_cuda_count)"
  grad_accum=8
  if [ "${gpu_count}" -ge 2 ]; then
    grad_accum=4
  fi
  log_section "[SCALING LAW — Thành viên B] ${#scaling_sizes[@]} mốc Scaling Law (3,360 steps = 1 epoch, GPU=${gpu_count})"
  for size in "${scaling_sizes[@]}"; do
    launch_train_lm "${gpu_count}" \
      --config "configs/gpt_${size}.yaml" \
      --data_dir "${data_dir}" \
      --out_dir "${CKPT_DIR}/gpt_${size}_scale_1ep" \
      --log_dir "${LOG_DIR}/gpt_${size}_scale_1ep" \
      --run_name "gpt_${size}_scale_1ep" \
      --batch_size 32 --grad_accum_steps "${grad_accum}" \
      --max_steps 3360 --lr 6e-4 --weight_decay 0.1 --beta1 0.9 --beta2 0.95 \
      --grad_clip 1.0 --eval_interval 250 --eval_iters 50 \
      --log_interval 25 --save_interval 250 --seed "${SEED}"
  done
}

run_ablation() {
  local data_dir gpu_count grad_accum
  data_dir="$(resolve_data_dir)"
  require_pretrain_data "${data_dir}"
  gpu_count="$(detect_cuda_count)"
  grad_accum=8
  if [ "${gpu_count}" -ge 2 ]; then
    grad_accum=4
  fi
  log_section "[ABLATION — Thành viên B] 4 biến thể Micro-Ablation GPT-3M (1,500 steps)"

  launch_train_lm "${gpu_count}" \
    --config configs/gpt_3m.yaml --data_dir "${data_dir}" \
    --out_dir "${CKPT_DIR}/abl_3m_baseline" --log_dir "${LOG_DIR}/abl_3m_baseline" \
    --run_name abl_3m_baseline --batch_size 32 --grad_accum_steps "${grad_accum}" \
    --max_steps 1500 --lr 6e-4 --weight_decay 0.1 --beta1 0.9 --beta2 0.95 \
    --grad_clip 1.0 --eval_interval 250 --eval_iters 50 \
    --log_interval 25 --save_interval 250 --norm_style pre --seed "${SEED}"

  launch_train_lm "${gpu_count}" \
    --config configs/gpt_3m.yaml --data_dir "${data_dir}" \
    --out_dir "${CKPT_DIR}/abl_3m_postln" --log_dir "${LOG_DIR}/abl_3m_postln" \
    --run_name abl_3m_postln --batch_size 32 --grad_accum_steps "${grad_accum}" \
    --max_steps 1500 --lr 6e-4 --weight_decay 0.1 --beta1 0.9 --beta2 0.95 \
    --grad_clip 1.0 --eval_interval 250 --eval_iters 50 \
    --log_interval 25 --save_interval 250 --norm_style post --seed "${SEED}"

  launch_train_lm "${gpu_count}" \
    --config configs/gpt_3m.yaml --data_dir "${data_dir}" \
    --out_dir "${CKPT_DIR}/abl_3m_untied" --log_dir "${LOG_DIR}/abl_3m_untied" \
    --run_name abl_3m_untied --batch_size 32 --grad_accum_steps "${grad_accum}" \
    --max_steps 1500 --lr 6e-4 --weight_decay 0.1 --beta1 0.9 --beta2 0.95 \
    --grad_clip 1.0 --eval_interval 250 --eval_iters 50 \
    --log_interval 25 --save_interval 250 --no_tie_weights --seed "${SEED}"

  launch_train_lm "${gpu_count}" \
    --config configs/gpt_3m.yaml --data_dir "${data_dir}" \
    --out_dir "${CKPT_DIR}/abl_3m_unscaled" --log_dir "${LOG_DIR}/abl_3m_unscaled" \
    --run_name abl_3m_unscaled --batch_size 32 --grad_accum_steps "${grad_accum}" \
    --max_steps 1500 --lr 6e-4 --weight_decay 0.1 --beta1 0.9 --beta2 0.95 \
    --grad_clip 1.0 --eval_interval 250 --eval_iters 50 \
    --log_interval 25 --save_interval 250 --no_scale_residual_init --seed "${SEED}"
}

run_sft() {
  local data_dir sft_dir tok_path pre_ckpt gpu_count
  data_dir="$(resolve_data_dir)"
  sft_dir="$(resolve_sft_data_dir)"
  tok_path="$(resolve_tokenizer_path "${data_dir}")"
  pre_ckpt="$(resolve_pretrain_ckpt)"
  gpu_count="$(detect_cuda_count)"

  if [ -n "${HF_REPO}" ] && [ "${PRINT_ONLY}" -eq 1 ]; then
    echo "[HF HUB] Sẽ tự tải các tệp còn thiếu từ ${HF_REPO}"
  fi
  tok_path="$(maybe_resolve_from_hf "${tok_path}" "tokenizer.json")"
  pre_ckpt="$(maybe_resolve_from_hf "${pre_ckpt}" "gpt_20m_ckpt_best.pt")"

  require_file "${sft_dir}/sft_train.jsonl" "sft_train.jsonl của Thành viên A"
  require_file "${sft_dir}/sft_val.jsonl" "sft_val.jsonl của Thành viên A"
  require_file "${tok_path}" "tokenizer.json"
  require_file "${pre_ckpt}" "checkpoint Pre-train GPT-20M"

  local -a sft_flags=()
  if [ "${gpu_count}" -eq 0 ]; then
    sft_flags+=("--no-amp")
  fi

  log_section "[SFT — Thành viên A] Instruction-Tuning GPT-20M (3 epochs = 3,000 steps)"
  run_cmd "${PYTHON_BIN}" -m src.train.sft \
    --train-jsonl "${sft_dir}/sft_train.jsonl" \
    --val-jsonl "${sft_dir}/sft_val.jsonl" \
    --tokenizer "${tok_path}" \
    --output-dir "${CKPT_DIR}/sft" \
    --checkpoint "${pre_ckpt}" \
    --model-import src.models.gpt:load_gpt_from_checkpoint \
    --block-size 256 --batch-size 4 --grad-accum-steps 1 \
    --epochs 3 --lr 1e-4 --eval-interval 250 --seed "${SEED}" "${sft_flags[@]}"
}

run_eval() {
  local data_dir tok_path pre_ckpt sft_ckpt_resolved lstm_ckpt_resolved
  data_dir="$(resolve_data_dir)"
  tok_path="$(resolve_tokenizer_path "${data_dir}")"
  pre_ckpt="$(resolve_pretrain_ckpt)"
  sft_ckpt_resolved="$(resolve_sft_ckpt)"

  if [ -n "${HF_REPO}" ] && [ "${PRINT_ONLY}" -eq 1 ]; then
    echo "[HF HUB] Sẽ tự tải các tệp còn thiếu từ ${HF_REPO}"
  fi
  tok_path="$(maybe_resolve_from_hf "${tok_path}" "tokenizer.json")"
  pre_ckpt="$(maybe_resolve_from_hf "${pre_ckpt}" "gpt_20m_ckpt_best.pt")"
  sft_ckpt_resolved="$(maybe_resolve_from_hf "${sft_ckpt_resolved}" "ckpt_sft_best.pt")"

  require_file "${tok_path}" "tokenizer.json"
  require_file "${pre_ckpt}" "checkpoint Pre-train GPT-20M"

  if [ "${PRINT_ONLY}" -eq 0 ]; then
    mkdir -p "${RESULTS_DIR}/sampling_grid" "${FIGURES_DIR}"
  fi

  log_section "[EVAL — Thành viên C & B] Sinh văn bản 50 prompt, Lưới Sampling & Attention Map"
  run_cmd "${PYTHON_BIN}" -m src.eval.generate_eval \
    --model_type gpt \
    --checkpoint "${pre_ckpt}" \
    --tokenizer_path "${tok_path}" \
    --prompts_path src/eval/eval_prompts.json \
    --output_json "${RESULTS_DIR}/gpt_gen_eval.json" \
    --output_csv "${RESULTS_DIR}/gpt_human_eval_sheet.csv" \
    --max_new_tokens 80 --temperature 0.8 --top_k 40 --top_p 0.9 --seed "${SEED}"

  if [ -n "${sft_ckpt_resolved}" ] || [ "${PRINT_ONLY}" -eq 1 ]; then
    local target_sft="${sft_ckpt_resolved:-${CKPT_DIR}/sft/ckpt_sft_best.pt}"
    run_cmd "${PYTHON_BIN}" -m src.eval.generate_eval \
      --model_type gpt \
      --checkpoint "${target_sft}" \
      --tokenizer_path "${tok_path}" \
      --prompts_path src/eval/eval_prompts.json \
      --output_json "${RESULTS_DIR}/gpt_sft_gen_eval.json" \
      --output_csv "${RESULTS_DIR}/gpt_sft_human_eval_sheet.csv" \
      --max_new_tokens 80 --temperature 0.8 --top_k 40 --top_p 0.9 --seed "${SEED}" \
      --sft_format
  else
    echo "[BỎ QUA SFT EVAL] Chưa có ckpt_sft_best.pt; truyền --sft-ckpt nếu cần đánh giá SFT."
  fi

  lstm_ckpt_resolved="${LSTM_CKPT}"
  if [ -z "${lstm_ckpt_resolved}" ] && [ -f "${CKPT_DIR}/lstm/best.pt" ]; then
    lstm_ckpt_resolved="${CKPT_DIR}/lstm/best.pt"
  fi
  if [ -n "${lstm_ckpt_resolved}" ] || [ "${PRINT_ONLY}" -eq 1 ]; then
    local target_lstm="${lstm_ckpt_resolved:-${CKPT_DIR}/lstm/best.pt}"
    run_cmd "${PYTHON_BIN}" -m src.eval.generate_eval \
      --model_type lstm \
      --checkpoint "${target_lstm}" \
      --tokenizer_path "${tok_path}" \
      --prompts_path src/eval/eval_prompts.json \
      --output_json "${RESULTS_DIR}/lstm_gen_eval.json" \
      --output_csv "${RESULTS_DIR}/lstm_human_eval_sheet.csv" \
      --max_new_tokens 80 --temperature 0.8 --top_k 40 --top_p 0.9 --seed "${SEED}"
  fi

  run_cmd "${PYTHON_BIN}" -m src.train.sample_grid \
    --ckpt_path "${pre_ckpt}" \
    --tokenizer_path "${tok_path}" \
    --prompts_path src/eval/eval_prompts.json \
    --out_dir "${RESULTS_DIR}/sampling_grid" \
    --figures_dir "${FIGURES_DIR}" \
    --max_new_tokens 128 --seed "${SEED}" \
    --run_attention_viz

  run_cmd "${PYTHON_BIN}" -m src.analysis.plot_results \
    --results_dir "${RESULTS_DIR}" --output_dir "${FIGURES_DIR}"
}

run_demo() {
  local data_dir tok_path pre_ckpt sft_ckpt_resolved
  data_dir="$(resolve_data_dir)"
  tok_path="$(resolve_tokenizer_path "${data_dir}")"
  pre_ckpt="$(resolve_pretrain_ckpt)"
  sft_ckpt_resolved="$(resolve_sft_ckpt)"

  local -a demo_args=(
    "--host" "${DEMO_HOST}"
    "--port" "${DEMO_PORT}"
  )
  if [ -n "${HF_REPO}" ]; then
    if [ "${PRINT_ONLY}" -eq 1 ]; then
      echo "[HF HUB] Sẽ tự tải các tệp còn thiếu từ ${HF_REPO}"
    fi
    demo_args+=("--hf-repo" "${HF_REPO}")
    if [ -f "${pre_ckpt}" ]; then
      demo_args+=("--pretrain-ckpt" "${pre_ckpt}")
    fi
    if [ -f "${tok_path}" ]; then
      demo_args+=("--tokenizer" "${tok_path}")
    fi
    if [ -n "${sft_ckpt_resolved}" ] && [ -f "${sft_ckpt_resolved}" ]; then
      demo_args+=("--sft-ckpt" "${sft_ckpt_resolved}")
    fi
  else
    require_file "${tok_path}" "tokenizer.json"
    require_file "${pre_ckpt}" "checkpoint Pre-train GPT-20M"
    demo_args+=("--pretrain-ckpt" "${pre_ckpt}" "--tokenizer" "${tok_path}")
    if [ -n "${sft_ckpt_resolved}" ]; then
      demo_args+=("--sft-ckpt" "${sft_ckpt_resolved}")
    fi
  fi

  log_section "[DEMO — Thành viên B] Khởi chạy Gradio 3 Tab tại http://${DEMO_HOST}:${DEMO_PORT}"
  run_cmd "${PYTHON_BIN}" -u "${REPO_ROOT}/app.py" "${demo_args[@]}"
}

run_serve() {
  log_section "[SERVE — Thành viên B] Khởi chạy FastAPI SSE & Web UI tại http://${DEMO_HOST}:${SERVE_PORT}"
  run_cmd "${PYTHON_BIN}" -m uvicorn serving.api:app --host "${DEMO_HOST}" --port "${SERVE_PORT}"
}

case "${MODE}" in
  verify)
    run_verify
    ;;
  figures)
    run_figures
    ;;
  data)
    run_data
    ;;
  baselines)
    run_baselines
    ;;
  pretrain)
    run_pretrain
    ;;
  scaling)
    run_scaling
    ;;
  ablation)
    run_ablation
    ;;
  sft)
    run_sft
    ;;
  eval)
    run_eval
    ;;
  full)
    run_verify
    if [ "${INCLUDE_DATA}" -eq 1 ]; then
      run_data
    fi
    run_baselines
    run_pretrain
    run_scaling
    run_ablation
    run_sft
    run_eval
    ;;
  demo)
    run_demo
    ;;
  serve)
    run_serve
    ;;
  *)
    echo "[LỖI] Chế độ không hợp lệ: '${MODE}'." >&2
    usage >&2
    exit 2
    ;;
esac

echo ""
echo "[HOÀN TẤT] reproduce_results.sh --mode ${MODE} thành công."
