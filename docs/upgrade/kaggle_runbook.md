# Hướng dẫn Chạy Thực nghiệm GPU Kaggle T4 / T4 x2 — Giai đoạn 3 (GĐ3)

> **Lưu ý phần cứng bắt buộc:** GPU Kaggle **Tesla T4** (Turing, `sm_75`) **KHÔNG hỗ trợ `bfloat16` phần cứng**. Mọi lệnh dưới đây bắt buộc dùng `--amp` (`torch.amp.autocast("cuda", fp16)` + `torch.amp.GradScaler`). Ngưỡng an toàn phiên Kaggle là `11.4` giờ (`--max_wall_hours 11.4`).

---

## 1. Ước lượng Ngân sách GPU Kaggle (Tham chiếu từ `docs/06_experiment_log.csv`)

Dữ liệu cơ sở từ lịch sử chạy thật trên `Tesla T4 x2 (DDP)`:
- `gpt_3m_1epoch` (3,360 steps, 220.20M tok): **`0.20 giờ`** (~12.2 phút)
- `gpt_20m_scale_1ep` (3,360 steps, 220.20M tok): **`0.57 giờ`** (~34.5 phút)
- `gpt_20m_main_2ep` (6,720 steps, 440.40M tok): **`1.24 giờ`** (~74.4 phút)
- `abl_3m_*` (1,500 steps, 98.30M tok): **`0.085 giờ`** (~5.1 phút/lượt)

| Hạng mục GĐ3 | Cấu hình & Khối lượng | Phần cứng khuyến nghị | Ước lượng thời gian |
| :--- | :--- | :--- | :--- |
| **3.1a Đối chứng công bằng v2 (`T=256`) vs v1** | `configs/gpt_20m_modern_t256.yaml`, 1 epoch (3,360 steps) & 2 epochs (6,720 steps) | `Tesla T4 x2` (DDP) | ~`0.7 giờ` (1ep) / ~`1.5 giờ` (2ep) |
| **3.1b Bản ngữ cảnh dài v2 (`T=512`)** | `configs/gpt_20m_modern.yaml`, 2 epochs (164M tok/epoch hoặc 6,720 steps) | `Tesla T4 x2` (DDP, `B=16, GA=8`) | ~`1.7 – 2.2 giờ` |
| **3.2 Ablation thành phần v2 (`RMSNorm`, `RoPE`, `SwiGLU`, `Modern`)** | 4 cấu hình trong `configs/ablation_v2/gpt_3m_*.yaml` × 3 seeds (`42, 100, 2024`) × `1,500` steps | `Tesla T4 x2` | `12 × ~6 phút ≈ 1.2 giờ` |
| **3.3 Resume bản chính `gpt_20m_main_2ep` (+1 epoch)** | Resume từ `ckpt_latest.pt` (step `6720` -> `10080`) với `--reset_scheduler_on_resume` | `Tesla T4 x2` | ~`0.65 giờ` (~38 phút) |
| **3.4 Opt-in GQA + QK-Norm thử nghiệm (tùy chọn)** | `configs/ablation_v2/gpt_20m_modern_gqa_qknorm.yaml`, 1 epoch | `Tesla T4 x2` | ~`1.1 giờ` |
| **3.5 Muon vs AdamW ở mốc 3M** | `configs/ablation_v2/gpt_3m_modern.yaml`, `--optimizer muon` vs `adamw`, `1,500` steps × 3 seeds | `Tesla T4 x2` | `6 × ~6.5 phút ≈ 0.65 giờ` |
| **3.6 ORPO Preference Alignment** | `src/train/orpo.py`, 1–2 epochs trên `<= 5,000` cặp | `1x Tesla T4` | ~`0.25 – 0.4 giờ` |

---

## 2. Quy trình Chuẩn bị trên Kaggle

1. Kéo nhánh mới nhất chứa mã GĐ3 về Kaggle (`/kaggle/working/mini-gpt-vi`):
   ```bash
   git fetch origin && git checkout <nhanh_gd3> && git pull
   ```
2. Gắn Kaggle Dataset `mini-gpt-vi-data` chứa `train.bin`, `val.bin`, `test.bin`, `tokenizer.json`, `meta.json` của Thành viên A tại `/kaggle/input/mini-gpt-vi-data`.
3. Tạo thư mục đầu ra mới tách biệt trong `/kaggle/working/outputs_gd3` (**tuyệt đối không ghi đè các file cũ trong `results/`**).

---

## 3. Lệnh Chạy Thực tế cho Từng Mục

### Mục 3.1 — Đối chứng Công bằng `gpt_20m_modern` (v2) vs v1
1. **Lượt đối chứng khóa cùng `block_size=256`, tổng token, LR schedule với v1:**
   ```bash
   torchrun --standalone --nproc_per_node=2 src/train/train_lm.py \
     --config configs/gpt_20m_modern_t256.yaml \
     --data_dir /kaggle/input/mini-gpt-vi-data \
     --out_dir /kaggle/working/ckpt_gd3/modern_20m_t256_2ep \
     --log_dir /kaggle/working/logs_gd3/modern_20m_t256_2ep \
     --run_name gpt_20m_modern_t256_2ep \
     --batch_size 32 --grad_accum_steps 4 --max_steps 6720 \
     --lr 6e-4 --amp --eval_accuracy --export_safetensors --seed 42
   ```
2. **Lượt bản chính `gpt_20m_modern.yaml` (`block_size=512`, khóa cùng tổng token/step = `65,536`):**
   ```bash
   torchrun --standalone --nproc_per_node=2 src/train/train_lm.py \
     --config configs/gpt_20m_modern.yaml \
     --data_dir /kaggle/input/mini-gpt-vi-data \
     --out_dir /kaggle/working/ckpt_gd3/modern_20m_t512_2ep \
     --log_dir /kaggle/working/logs_gd3/modern_20m_t512_2ep \
     --run_name gpt_20m_modern_t512_2ep \
     --batch_size 16 --grad_accum_steps 4 --max_steps 6720 \
     --lr 6e-4 --amp --eval_accuracy --export_safetensors --seed 42
   ```
3. **Tổng hợp sang tệp mới `results/gd3_modern_vs_v1.json`:**
   ```bash
   python scripts/summarize_gd3_runs.py \
     --run modern_20m_t256=/kaggle/working/logs_gd3/modern_20m_t256_2ep \
     --run modern_20m_t512=/kaggle/working/logs_gd3/modern_20m_t512_2ep \
     --out-json results/gd3_modern_vs_v1.json
   ```

### Mục 3.2 — Ablation Thành phần v2 ở mốc 3M (3 Seeds)
Chạy vòng lặp cho 4 cấu hình (`gpt_3m_rmsnorm_only`, `gpt_3m_rope_only`, `gpt_3m_swiglu_only`, `gpt_3m_modern`) × 3 seeds (`42`, `100`, `2024`), cùng `1,500` steps (`batch_size=32, grad_accum_steps=4`), sau đó tổng hợp `mean ± std`:
```bash
python scripts/summarize_gd3_runs.py \
  --run rmsnorm_only=/kaggle/working/logs_gd3/abl_rmsnorm_s42 \
  --run rmsnorm_only=/kaggle/working/logs_gd3/abl_rmsnorm_s100 \
  --run rmsnorm_only=/kaggle/working/logs_gd3/abl_rmsnorm_s2024 \
  ... \
  --out-json results/gd3_ablation_v2.json
```

### Mục 3.3 — Kiểm tra Tín hiệu Resume Bản Chính `gpt_20m_main_2ep` (+1 Epoch)
Phân tích đường cong validation từ `results/gpt_results.json` (tới step `6,720`):
- `step=5750 -> 6000`: `val_loss` `3.261307 -> 3.253178` (`Δ = -0.008129`, `val_ppl -0.2112`)
- `step=6000 -> 6250`: `val_loss` `3.253178 -> 3.248925` (`Δ = -0.004253`, `val_ppl -0.1098`)
- `step=6250 -> 6500`: `val_loss` `3.248925 -> 3.243739` (`Δ = -0.005186`, `val_ppl -0.1332`)
- `step=6500 -> 6720`: `val_loss` `3.243739 -> 3.241512` (`Δ = -0.002227`, `val_ppl -0.0570`)

Đường cong **vẫn giảm đơn điệu ở cuối epoch 2** (chưa overfitting, `best_val_loss` rơi đúng vào bước cuối `6720`), song biên độ giảm đã chững xuống `~0.0022 / 220 steps` khi `lr` chạm đáy `6e-5`. **Đề xuất:** Có thể chạy tiếp +1 epoch (`--max_steps 10080 --reset_scheduler_on_resume --lr 2e-4 --warmup_steps 100`) từ `ckpt_latest.pt` của bản chính nếu muốn kéo PPL xuống sát `gpt_27m` (~22–23); ưu tiên GPU thấp hơn Mục 3.1/3.2.

### Mục 3.5 — Thử nghiệm Muon vs AdamW ở mốc 3M
```bash
torchrun --standalone --nproc_per_node=2 src/train/train_lm.py \
  --config configs/ablation_v2/gpt_3m_modern.yaml \
  --data_dir /kaggle/input/mini-gpt-vi-data \
  --out_dir /kaggle/working/ckpt_gd3/muon_3m_s42 \
  --log_dir /kaggle/working/logs_gd3/muon_3m_s42 \
  --batch_size 32 --grad_accum_steps 4 --max_steps 1500 \
  --optimizer muon --lr 6e-4 --muon_lr 0.02 --amp --seed 42
```

### Mục 3.6 — Đề xuất Nguồn Dữ liệu & Cổng Kiểm tra Rò rỉ cho ORPO *(Điểm dừng chờ duyệt nguồn dữ liệu)*
Trước khi chạy `src/train/orpo.py`, người dùng cần duyệt và gắn **ít nhất một** nguồn dữ liệu cặp `(chosen, rejected)` tiếng Việt sạch sau (hiện **chưa có** tệp preference cục bộ nên pipeline giữ ở trạng thái `chưa chạy`):

| Nguồn đề xuất | Giấy phép | Số lượng gợi ý | Ghi chú & Kiểm tra rò rỉ |
| :--- | :--- | :--- | :--- |
| **Bản lọc tiếng Việt từ `OpenAssistant/oasst1` / `oasst2`** (lọc cây hội thoại nhiều nhánh rank 0 vs rank >= 1) | Apache-2.0 | ~`2,000 – 4,500` cặp tự nhiên | Dữ liệu người thật đa ngôn ngữ; gắn `source: oasst1_vi`, `is_synthetic: false`. |
| **Cặp đối chiếu sinh tổng hợp có kiểm duyệt** (từ tập SFT `train` gốc, tuyệt đối tách khỏi 50 `eval_prompts.json`): `chosen` = đáp án chuẩn SFT, `rejected` = đáp án lặp/ngắn từ baseline checkpoint | MIT / Apache-2.0 (tùy tập nguồn) | ~`3,000` cặp | Bắt buộc gắn nhãn `is_synthetic: true` trong JSONL. |
| **Chấm cặp nội bộ nhóm (`human_eval` mở rộng không trùng 50 prompt)** | Nội bộ dự án | ~`500 – 1,000` cặp | Ưu tiên chất lượng câu hỏi tiếng Việt chuẩn văn phong. |

**Bước kiểm tra rò rỉ bắt buộc trước khi train ORPO:**
```bash
python src/train/orpo.py --preference_jsonl <duong_dan_pref.jsonl> --audit_only
```
Lệnh huấn luyện khi đã duyệt nguồn dữ liệu (1× T4, FP16 + GradScaler):
```bash
python src/train/orpo.py \
  --preference_jsonl <duong_dan_pref.jsonl> \
  --checkpoint checkpoints/ckpt_sft_best.pt \
  --tokenizer checkpoints/tokenizer.json \
  --out_dir /kaggle/working/ckpt_gd3/orpo_20m \
  --epochs 1 --batch_size 4 --grad_accum_steps 4 --lr 5e-5 --lambda_orpo 0.1 --amp --export_safetensors
```
Chỉ nghiệm thu ORPO khi đánh giá A/B mù trên bộ giữ lại vượt trội SFT và perplexity trên `test.bin` không suy giảm đáng kể.
