# GĐ3 — Báo cáo Thiết kế Nâng cao Chất lượng Mô hình & Runbook Kaggle (`b/upgrade-gd3-modeling`)

**Nhánh làm việc:** `b/upgrade-gd3-modeling` (tách từ `b/upgrade-gd2-inference` @ `7be4258`)  
**Runbook thực thi GPU:** [kaggle_runbook.md](file:///d:/MINI_GPT/mini-gpt-vi/docs/upgrade/kaggle_runbook.md)

---

## 1. Hạng mục Đã Triển khai (Mục 3.1 – 3.6)

| Mục | Nội dung kỹ thuật | Tệp chính | Trạng thái chạy GPU |
| :--- | :--- | :--- | :--- |
| **3.1 Đối chứng v2 vs v1** | Tạo `gpt_20m_modern_t256.yaml` (`arch: modern, block_size=256`, `20,453,760` tham số) khóa cùng ngữ cảnh, tổng token và LR với v1 (`gpt_20m.yaml`, `20,552,064` tham số); bổ sung logging `mean_tok_per_sec` & `peak_vram_mb` vào `train_lm.py` và aggregator `summarize_gd3_runs.py` xuất sang tệp mới `results/gd3_modern_vs_v1.json`. | [gpt_20m_modern_t256.yaml](file:///d:/MINI_GPT/mini-gpt-vi/configs/gpt_20m_modern_t256.yaml), [train_lm.py](file:///d:/MINI_GPT/mini-gpt-vi/src/train/train_lm.py), [summarize_gd3_runs.py](file:///d:/MINI_GPT/mini-gpt-vi/scripts/summarize_gd3_runs.py) | `chưa chạy` (cần Kaggle T4 x2 + dataset `.bin`) |
| **3.2 Ablation thành phần v2 (3M)** | Bổ sung khóa ghi đè độc lập `norm_type` (`layer`/`rms`), `pos_emb_type` (`learned`/`rope`), `ffn_type` (`gelu`/`swiglu`) mặc định `None` (theo `arch`), cùng 4 YAML ablation 3M (`2.85M – 2.92M`) và cell đa seed (`42, 100, 2024`). | [gpt.py](file:///d:/MINI_GPT/mini-gpt-vi/src/models/gpt.py), `configs/ablation_v2/gpt_3m_*.yaml` | `chưa chạy` (đã verify khởi tạo & forward CPU) |
| **3.3 Kiểm tra Resume bản chính 20M** | Phân tích đường cong `val_loss` từ [gpt_results.json](file:///d:/MINI_GPT/mini-gpt-vi/results/gpt_results.json): giảm đơn điệu đến bước cuối `6720` (`3.2489` -> `3.2437` -> `3.2415`, PPL `25.5724`), biên độ chậm lại (`-0.002227` / 220 steps). Bổ sung cờ `--reset_scheduler_on_resume` cho phương án chạy tiếp +1 epoch nếu muốn. | [train_lm.py](file:///d:/MINI_GPT/mini-gpt-vi/src/train/train_lm.py), [kaggle_runbook.md](file:///d:/MINI_GPT/mini-gpt-vi/docs/upgrade/kaggle_runbook.md) | Đã hoàn tất phân tích đường cong |
| **3.4 Tùy chọn GQA & QK-Norm** | Thêm `qk_norm: bool = False` (RMSNorm per-head trên Q/K) và `n_kv_heads: int \| None = None` (GQA) mặc định **tắt**. Tại `block_size=512` (`20M` `n_head=6`), GQA `n_kv_heads=2` giảm `StaticKVCache` FP32 (`batch=1`) từ **`12,288.0 KB`** (`12.0 MB`) xuống **`4,096.0 KB`** (`4.0 MB`, **tiết kiệm 3.0× / -66.7%**). | [gpt.py](file:///d:/MINI_GPT/mini-gpt-vi/src/models/gpt.py), [gpt_20m_modern_gqa_qknorm.yaml](file:///d:/MINI_GPT/mini-gpt-vi/configs/ablation_v2/gpt_20m_modern_gqa_qknorm.yaml) | Đã pass test CPU (parity `<= 1e-5`, tương thích ckpt cũ) |
| **3.5 Muon Optimizer & Min-p** | Cài đặt `MuonWithAuxAdam` (Newton-Schulz FP32 an toàn trên T4, **chỉ** áp dụng Muon cho ma trận 2D `blocks.*`, còn Embedding/LM Head/Norm giữ AdamW) + cờ `--optimizer {adamw,muon}`; xác minh và test đầy đủ `min_p` sampling có sẵn. | [muon.py](file:///d:/MINI_GPT/mini-gpt-vi/src/train/muon.py), [train_lm.py](file:///d:/MINI_GPT/mini-gpt-vi/src/train/train_lm.py) | Muon smoke test CPU `Pass`; chạy T4 `chưa chạy` |
| **3.6 ORPO Preference Alignment** | Xây dựng `src/train/orpo.py` không Reference Model (an toàn T4 `fp16 + GradScaler`), Zero-Fabrication `FileNotFoundError` và cổng chống rò rỉ đối chiếu 50 prompt [eval_prompts.json](file:///d:/MINI_GPT/mini-gpt-vi/src/eval/eval_prompts.json). **Điểm dừng:** Chưa có dataset preference tiếng Việt được duyệt cục bộ nên giữ trạng thái `chưa chạy`. | [orpo.py](file:///d:/MINI_GPT/mini-gpt-vi/src/train/orpo.py), [kaggle_runbook.md](file:///d:/MINI_GPT/mini-gpt-vi/docs/upgrade/kaggle_runbook.md) | `chưa chạy` (chờ duyệt nguồn dataset) |

---

## 2. Ràng buộc Bất biến Đã Kiểm chứng

1. **Số tham số của toàn bộ 10 YAML cũ không đổi 100%:** Đã xác minh tự động bằng unit test từ `gpt_1_3m.yaml` (`1,262,144`) tới `gpt_46m.yaml` (`46,281,216`).
2. **Tương thích checkpoint cũ (`checkpoints/export_sft`) & legacy `.pt`:** Nạp nguyên vẹn khi `qk_norm=False` và `n_kv_heads=None`.
3. **Không đụng file Thành viên A/C, `results/` cũ hoặc `docs/06_experiment_log.csv`:** Toàn bộ file cũ giữ nguyên vẹn 100%.
4. **Sẵn sàng Kaggle T4 (`fp16 + GradScaler`, không `bf16`):** Đã thêm Section **6E** vào [kaggle_runner.ipynb](file:///d:/MINI_GPT/mini-gpt-vi/notebooks/kaggle_runner.ipynb) với công tắc mặc định `RUN_GD3_SUITE = False`.

---

## 3. Kết quả Kiểm chứng GĐ3

- **Ruff (Role B + GĐ0–GĐ3):** `All checks passed!` (exit `0`).
- **Pytest toàn kho:** **`108 passed in 86.52s`** (`102` cũ + `6` test GĐ3 trong [test_gd3_modeling.py](file:///d:/MINI_GPT/mini-gpt-vi/tests/test_gd3_modeling.py)).
- **Docker Compose Config (`compose.yaml` & `compose.gpu.yaml`):** exit `0`.
- **Benchmark Serving ([gd3_metrics.json](file:///d:/MINI_GPT/mini-gpt-vi/docs/upgrade/gd3_metrics.json) vs baseline GĐ0):** Greedy `113.35` tok/s (p50 TPOT `8.52 ms`, ảnh hưởng dao động tải CPU nền laptop); `/health` p95 dưới tải `15.11 ms` (`< 100 ms`); Peak RSS `443.50 MB` (`-2.3%`).

