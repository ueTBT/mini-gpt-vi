# GĐ3 — Báo cáo Thiết kế Nâng cao Chất lượng Mô hình & Kết quả Kaggle (`b/gd3-kaggle-results`)

**Nhánh triển khai gốc:** `b/upgrade-gd3-modeling` (`72fe920`, đã hợp nhất vào `main` @ `40d0ce0`)  
**Nhánh cập nhật kết quả thật:** `b/gd3-kaggle-results` (tổng hợp từ Kaggle `trantrung2435/dlrunner`, `Tesla T4 x2`, `fp16 + GradScaler`)  
**Runbook thực thi GPU:** [kaggle_runbook.md](file:///d:/MINI_GPT/mini-gpt-vi/docs/upgrade/kaggle_runbook.md)

---

## 1. Hạng mục Đã Triển khai (Mục 3.1 – 3.6)

| Mục | Nội dung kỹ thuật | Tệp chính | Trạng thái chạy GPU |
| :--- | :--- | :--- | :--- |
| **3.1 Đối chứng v2 vs v1** | Tạo `gpt_20m_modern_t256.yaml` (`arch: modern, block_size=256`, `20,453,760` tham số) khóa cùng ngữ cảnh, tổng token (`440.40M`) và LR (`6e-4`) với v1 (`gpt_20m.yaml`, `20,552,064` tham số), cùng bản ngữ cảnh dài `T=512` (`gpt_20m_modern.yaml`). | [gpt_20m_modern_t256.yaml](file:///d:/MINI_GPT/mini-gpt-vi/configs/gpt_20m_modern_t256.yaml), [gd3_modern_vs_v1.json](file:///d:/MINI_GPT/mini-gpt-vi/results/gd3_modern_vs_v1.json) | **Hoàn tất** (`Tesla T4 x2`, PPL **`22.38`** ở `T=256` và **`21.04`** ở `T=512`, thắng v1 `24.02`) |
| **3.2 Ablation thành phần v2 (3M)** | Bổ sung khóa ghi đè độc lập `norm_type`, `pos_emb_type`, `ffn_type` + 4 YAML ablation 3M × 3 seeds (`42, 100, 2024`, `1,500` steps = `98.30M` token). | [gpt.py](file:///d:/MINI_GPT/mini-gpt-vi/src/models/gpt.py), [gd3_ablation_v2.json](file:///d:/MINI_GPT/mini-gpt-vi/results/gd3_ablation_v2.json) | **Hoàn tất** (`12/12` lượt chạy thật, `Modern` thắng toàn diện: PPL **`93.86 ± 0.38`**) |
| **3.3 Kiểm tra Resume bản chính 20M** | Đường cong `val_loss` của `v1` giảm đơn điệu đến bước `6720` (`3.2415`, PPL `25.5724`), bổ sung `--reset_scheduler_on_resume`. | [train_lm.py](file:///d:/MINI_GPT/mini-gpt-vi/src/train/train_lm.py) | Hoàn tất phân tích đường cong |
| **3.4 Tùy chọn GQA & QK-Norm** | Thêm `qk_norm: bool = False` và `n_kv_heads: int \| None = None` mặc định **tắt**. Tại `T=512` (`20M`), GQA `n_kv_heads=2` giảm `StaticKVCache` FP32 từ `12,288.0 KB` xuống `4,096.0 KB` (`-66.7%`). | [gpt.py](file:///d:/MINI_GPT/mini-gpt-vi/src/models/gpt.py), [gpt_20m_modern_gqa_qknorm.yaml](file:///d:/MINI_GPT/mini-gpt-vi/configs/ablation_v2/gpt_20m_modern_gqa_qknorm.yaml) | Đã pass test CPU (parity `<= 1e-5`); chạy GPU tùy chọn |
| **3.5 Muon Optimizer & Min-p** | Cài đặt `MuonWithAuxAdam` (Newton-Schulz FP32 an toàn trên T4, chỉ áp dụng Muon cho ma trận 2D `blocks.*`) + đối chứng 3 seeds với `AdamW` ở mốc `3M Modern`. | [muon.py](file:///d:/MINI_GPT/mini-gpt-vi/src/train/muon.py), [gd3_muon_vs_adamw.json](file:///d:/MINI_GPT/mini-gpt-vi/results/gd3_muon_vs_adamw.json) | **Hoàn tất** (`6/6` lượt chạy thật, Muon giảm PPL từ `93.86` -> **`74.43`**, `-20.7%`) |
| **3.6 ORPO Preference Alignment** | Xây dựng `src/train/orpo.py` không Reference Model, cổng chống rò rỉ 50 `eval_prompts.json`. | [orpo.py](file:///d:/MINI_GPT/mini-gpt-vi/src/train/orpo.py) | `chưa chạy` (chờ duyệt nguồn dataset preference tiếng Việt) |

---

## 2. Kết quả Thực nghiệm Thật trên Kaggle `Tesla T4 x2` (`fp16 + GradScaler`)

### 2.1. Đối chứng công bằng `v2` (`RMSNorm + RoPE + SwiGLU`) vs `v1` (`20M`, `440.40M` token, 2 epochs)

| Cấu hình | Tham số | Context (`T`) | Best Val PPL | Test Loss ↓ | Test PPL ↓ | Test BPC ↓ | Tốc độ (tok/s) | Peak VRAM (MB) | Thời gian |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpt_20m` (**v1 Baseline**) | 20,552,064 | 256 | 25.5724 | 3.1789 | 24.0213 | 1.2393 | — | — | 74.4 phút |
| `gpt_20m_modern_t256` (**v2 công bằng**) | 20,453,760 | 256 | 23.8101 | 3.1083 | **22.3833** | 1.2118 | 100,633.1 | 3,416.2 | 75.8 phút |
| `gpt_20m_modern` (**v2 `T=512`**) | 20,453,760 | 512 | **22.2982** | **3.0464** | **21.0403** | **1.1877** | 95,662.8 | 3,422.3 | 78.9 phút |

> **Nhận xét:** Dù ít hơn v1 ~98K tham số, kiến trúc `v2` ở cùng ngữ cảnh `T=256` đã giảm `-1.64` Test PPL (`-6.8%`); khi mở rộng `T=512` trên cùng tổng token, Test PPL giảm sâu xuống **`21.04`** (`-12.4%` so với v1, vượt cả `gpt_27m` 2 epochs `22.22`).

### 2.2. Ablation thành phần `v2` ở mốc `3M` (`1,500` steps = `98.30M` token, trung bình ± độ lệch chuẩn trên 3 seeds `42, 100, 2024`)

| Biến thể `GPT-3M` | Tham số | Test Loss ↓ | Test PPL ↓ | Test BPC ↓ | Tốc độ (tok/s) | Peak VRAM (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v1 Baseline` (1.5k steps, `06_experiment_log.csv`) | 2,917,504 | 4.7957 ± 0.0078 | 120.99 ± 0.90 | 1.8696 ± 0.0029 | — | — |
| `rmsnorm_only` | 2,917,504 | 4.7961 ± 0.0067 | 121.04 ± 0.81 | 1.8698 ± 0.0026 | 439,151.4 | 1,811.2 |
| `swiglu_only` | 2,884,736 | 4.7386 ± 0.0083 | 114.28 ± 0.95 | 1.8474 ± 0.0032 | 461,930.6 | 1,800.9 |
| `rope_only` | 2,884,736 | 4.6015 ± 0.0068 | 99.64 ± 0.67 | 1.7939 ± 0.0026 | 442,710.8 | 1,790.2 |
| `modern_3m` (**RMSNorm + RoPE + SwiGLU**) | 2,851,968 | **4.5418 ± 0.0040** | **93.86 ± 0.38** | **1.7707 ± 0.0016** | 403,857.8 | 1,854.3 |

### 2.3. Đối chứng Optimizer `Muon` vs `AdamW` trên `GPT-3M Modern` (`3` seeds `42, 100, 2024`, `1,500` steps)

| Optimizer | Test Loss ↓ | Test PPL ↓ | Test BPC ↓ | Tốc độ (tok/s) | Peak VRAM (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `AdamW` (`lr=6e-4`) | 4.5418 ± 0.0040 | 93.8614 ± 0.3782 | 1.7707 ± 0.0016 | 403,857.8 | 1,854.3 |
| **`Muon`** (`muon_lr=0.02`, `aux lr=6e-4`) | **4.3099 ± 0.0091** | **74.4327 ± 0.6796** | **1.6802 ± 0.0036** | 368,576.9 | **1,851.4** |

> **Nhận xét:** Muon giảm **`-19.43` PPL (`-20.7%`)** chỉ trong 1,500 bước mà không tăng VRAM (`1,851.4 MB` vs `1,854.3 MB`).

---

## 3. Ràng buộc Bất biến & Kiểm chứng
1. Toàn bộ tệp kết quả cũ trong `results/` và 27 dòng cũ trong [06_experiment_log.csv](file:///d:/MINI_GPT/mini-gpt-vi/docs/06_experiment_log.csv) được giữ nguyên vẹn; chỉ thêm 3 JSON mới (`gd3_modern_vs_v1.json`, `gd3_ablation_v2.json`, `gd3_muon_vs_adamw.json`) và nối 17 dòng chạy thật mới vào cuối CSV.
2. Hai bộ trọng số `v2` thật (`export_pretrain_modern_t256`, `export_pretrain_modern_t512`, `model.safetensors`) đã nạp kiểm chứng thành công bằng `load_gpt_from_checkpoint` trên CPU.
