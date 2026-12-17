# Mini-GPT Tiếng Việt (`mini-gpt-vi`)

> **Đề tài 9 — Đồ án Môn Học sâu:** *Xây dựng và Đánh giá Mô hình Ngôn ngữ Nhỏ Mini-GPT Tiếng Việt Từ Đầu (20.55M tham số, BPE 16,384 từ vựng)*

Dự án triển khai hoàn chỉnh quy trình xây dựng một mô hình ngôn ngữ Decoder-only Transformer tiếng Việt từ con số 0 (không sử dụng trọng số tiền huấn luyện hay lớp khối Transformer dựng sẵn): từ thu thập & làm sạch ngữ liệu Wikipedia tiếng Việt, huấn luyện bộ tách từ Byte-level BPE, tiền huấn luyện tự hồi quy trên GPU phân tán (`2× NVIDIA Tesla T4` DDP FP16), khảo sát định luật mở rộng (**Scaling Law** `1.3M–46M`, `8` mốc) và nghiên cứu phân rã kiến trúc (**Micro-Ablation** & **Vocab Ablation**), đối chứng định lượng với hai mô hình cơ sở (**3-gram Kneser-Ney** và **LSTM 2 tầng**), hậu huấn luyện theo chỉ dẫn (**SFT** trên `vi-alpaca`), trực quan hóa **Causal Attention Map**, đến ứng dụng **Demo Gradio 3 Tab** (`app.py`), kịch bản tái tạo thực nghiệm **`reproduce_results.sh`**, và **hệ thống triển khai v2 hoàn chỉnh** gồm **FastAPI SSE Streaming API** (tương thích OpenAI), **Giao diện Web Chat** (`web/`), xuất mô hình an toàn **`safetensors`**, tùy chọn kiến trúc **`arch="modern"`** (RMSNorm + RoPE + SwiGLU + SDPA), và đóng gói **Docker Compose**.

---

## Mục lục

0. [Khởi chạy Nhanh bằng 1 Lệnh Docker (Clone & Dùng Ngay)](#0-khởi-chạy-nhanh-bằng-1-lệnh-docker-clone--dùng-ngay)
1. [Thành viên Nhóm & Phân công Đóng góp](#1-thành-viên-nhóm--phân-công-đóng-góp)
2. [Kiến trúc Mini-GPT & Ranh giới Tự cài đặt](#2-kiến-trúc-mini-gpt--ranh-giới-tự-cài-đặt)
3. [Dữ liệu, BPE Tokenizer & Trọng số Checkpoint](#3-dữ-liệu-bpe-tokenizer--trọng-số-checkpoint)
4. [Kết quả Thực nghiệm Chính](#4-kết-quả-thực-nghiệm-chính)
5. [Cấu trúc Mã nguồn](#5-cấu-trúc-mã-nguồn)
6. [Hướng dẫn Cài đặt & Tái tạo Thực nghiệm (`reproduce_results.sh`)](#6-hướng-dẫn-cài-đặt--tái-tạo-thực-nghiệm-reproduce_resultssh)
7. [Hướng dẫn Chạy & Sử dụng Hệ thống v2 (Docker, FastAPI SSE & Web Chat UI)](#7-hướng-dẫn-chạy--sử-dụng-hệ-thống-v2-docker-fastapi-sse--web-chat-ui)
8. [Demo Tương tác Gradio 3 Tab (`app.py`)](#8-demo-tương-tác-gradio-3-tab-apppy)
9. [Tài liệu Đặc tả, Hồ sơ Nộp bài & Khai báo Công cụ AI](#9-tài-liệu-đặc-tả-hồ-sơ-nộp-bài--khai-báo-công-cụ-ai)

---

## 0. Khởi chạy Nhanh bằng 1 Lệnh Docker (Clone & Dùng Ngay)

Dành cho giảng viên chấm bài hoặc người dùng mới muốn kiểm tra trọn bộ mã nguồn, kiểm thử tự động, bảng kết quả thực nghiệm và giao diện sinh văn bản ngay sau khi clone:

**Yêu cầu duy nhất:** Máy đã cài [Docker Desktop](https://www.docker.com/products/docker-desktop/) (hoặc Docker Engine + Compose v2) và có kết nối Internet ở lần chạy đầu tiên để tải trọng số từ [`bach11/mini-gpt-vi`](https://huggingface.co/bach11/mini-gpt-vi) (`v1`) và [`trantrung2435/mini-gpt-vi`](https://huggingface.co/trantrung2435/mini-gpt-vi) (`v2 T=512`).

```bash
git clone https://github.com/ueTBT/mini-gpt-vi.git
cd mini-gpt-vi
docker compose up -d --build --wait
```

Chỉ với một lệnh trên, **5 microservices** tự động phối hợp khởi tạo, kiểm định và mở sẵn toàn bộ hệ thống:

| Thứ tự | Dịch vụ | Kiểu chạy | Nhiệm vụ & Điều kiện sẵn sàng |
| :---: | :--- | :--- | :--- |
| **1** | `model-init` | Khởi tạo (`Exited 0`) | Tải `tokenizer.json` + checkpoint Pre-train/SFT từ Hugging Face Hub vào `hf_cache`, chuyển đổi an toàn sang `model.safetensors` (`<= 1e-6` sai số logits) vào volume `models_data` *(tự bỏ qua ở các lần sau nếu đã cache)*. |
| **2** | `verify` | Kiểm định (`Exited 0`) | Chạy toàn bộ **`117` unit tests (`pytest -q`)**, `src.eval.metrics`, `4` dry-run Baselines/Eval (C) và tổng hợp bảng thực nghiệm từ `results/` ra `/verify_out/verify_summary.json` *(cache theo SHA-256 mã nguồn)*. |
| **3** | `api` | Thường trực (`healthy`) | FastAPI OpenAI-compatible SSE Streaming (`:8000`), nạp **4 mô hình** (`v1` Pre-train/SFT & `v2 T=512` Pre-train/SFT), hỗ trợ hàng đợi giới hạn (`503 + Retry-After`), `/metrics` Prometheus, Token Steering, Attention Inspect & Micro-batching opt-in *(chờ `model-init`)*. |
| **4** | `lab` | Thường trực (`healthy`) | Phòng thí nghiệm Gradio 3 Tab (`app.py`, `:7860`) so sánh Trước/Sau SFT, Top-10 Next-Token & Attention Map 48 Heads *(chờ `model-init`, dùng chung `hf_cache`)*. |
| **5** | `web` | Thường trực (`healthy`) | Nginx `unprivileged` (`73.4MB`, `:8080`) phục vụ Web App **TypeScript + Vite + Preact** (`/`), Dashboard Kiểm tra Dự án (`/dashboard.html`), rate-limit `429`, chặn công khai `/metrics` (`403`) & proxy SSE (`/v1/`, `/docs`) *(chờ `api`, `lab` `healthy` và `verify` hoàn tất)*. |

**4 đường dẫn mở ngay trên trình duyệt khi lệnh hoàn tất:**
- **Giao diện Web Chat Tiếng Việt (TS + Vite + Preact, Token Steering & Attention Heatmap):** `http://localhost:8080`
- **Trung tâm Kiểm tra Dự án (Trạng thái 5 dịch vụ + Kết quả Pytest & Bảng thực nghiệm):** `http://localhost:8080/dashboard.html`
- **Tài liệu API tương tác (Swagger UI):** `http://localhost:8080/docs`
- **Phòng thí nghiệm Gradio 3 Tab (Attention Map & Benchmark):** `http://localhost:7860`

**Lệnh kiểm soát từng dịch vụ dành cho giảng viên / người vận hành:**
```bash
# Kiểm tra tổng thể 5 dịch vụ (api/lab/web: healthy; model-init/verify: Exited (0))
docker compose ps -a

# Xem nhật ký kiểm định 86 tests + bảng audit thực nghiệm của service verify
docker compose logs verify
docker compose logs model-init

# Ép service verify chạy lại toàn bộ pytest & dry-run (bỏ qua cache fingerprint)
docker compose run --rm -e FORCE_VERIFY=true verify

# Theo dõi log hoặc khởi động lại riêng service api
docker compose logs -f api
docker compose restart api

# Đổi cổng nhanh nếu máy đã bận 8000 / 8080 / 7860 (sửa trong .env hoặc biến môi trường)
cp .env.example .env
# PowerShell Windows: $env:API_PORT=8001; $env:WEB_PORT=8081; $env:LAB_PORT=7860; docker compose up -d --wait
# Linux/macOS/Bash:   API_PORT=8001 WEB_PORT=8081 LAB_PORT=7860 docker compose up -d --wait

# Tùy chọn chạy API trên NVIDIA GPU & dừng hệ thống an toàn (giữ lại cache trọng số)
docker compose -f compose.yaml -f compose.gpu.yaml up -d --build --wait
docker compose down    # Tránh dùng `docker compose down -v` nếu muốn giữ lại hf_cache/models_data
```

---

## 1. Thành viên Nhóm & Phân công Đóng góp

- **Đề tài 9 — Nhóm 3 thành viên** | **Tỷ lệ đóng góp:** `33.3% / 33.3% / 33.3%`

| Vai trò | Thành viên & Tài khoản GitHub / Kaggle | Tỷ lệ | Phạm vi Module & Sản phẩm Chính |
| :--- | :--- | :---: | :--- |
| **Thành viên A**<br>*(Data, Tokenizer & SFT Lead)* | **Nguyễn Xuân Bách** `24022262`<br>GitHub: `xuanbach11` · Kaggle: `nxb1102` | **33.3%** | Pipeline làm sạch Wikipedia (`NFC`, SHA-1 exact dedup, MinHash LSH, chia 90/5/5 theo `doc_id`, kiểm toán `0` rò rỉ) trong [src/data/](src/data/), huấn luyện BPE `16,384` / `8,192` & đóng gói `uint16` trong [src/tokenizer/](src/tokenizer/), lọc `vi-alpaca` & huấn luyện SFT (`ignore_index=-100`) trong [src/train/sft.py](src/train/sft.py) & [src/train/sft_data.py](src/train/sft_data.py), đặc tả [docs/02_data_spec.md](docs/02_data_spec.md). |
| **Thành viên B**<br>*(Model & Pre-training Lead)* | **Trần Đức Trung** `24022477`<br>GitHub: `Trung` · Kaggle: `trantrung2435` | **33.3%** | Tự cài kiến trúc Transformer (`GPTConfig`, `CausalSelfAttention`, `MLP`, `TransformerBlock`, `GPT`, KV-Cache, CTRL `repetition_penalty`) trong [src/models/gpt.py](src/models/gpt.py), 8 cấu hình [configs/](configs/), pipeline pre-train `FP16 AMP + T4 x2 DDP + Atomic Resume` [src/train/train_lm.py](src/train/train_lm.py), [notebooks/kaggle_runner.ipynb](notebooks/kaggle_runner.ipynb), thực nghiệm Scaling Law (`1.3M..46M`, 8 mốc) & Micro-Ablation đa seed (`3M`), Lưới Sampling 12 cấu hình & Attention Map [src/train/sample_grid.py](src/train/sample_grid.py), Demo Gradio 3 Tab [app.py](app.py), kịch bản [reproduce_results.sh](reproduce_results.sh) & bộ test `test_gpt` / `test_checkpoint` / `test_sampling` / `test_app` / `test_reproduce_script`, đặc tả [docs/04_training_spec.md](docs/04_training_spec.md). |
| **Thành viên C**<br>*(Baselines, Eval & Analysis Lead)* | **Trần Bình Trọng** `24022471`<br>GitHub / Kaggle: `ueTBT` | **33.3%** | Mô hình cơ sở 3-gram Kneser-Ney [src/models/ngram_lm.py](src/models/ngram_lm.py) & LSTM 2 tầng [src/models/lstm_lm.py](src/models/lstm_lm.py) + [src/train/train_lstm.py](src/train/train_lstm.py), bộ đo chuẩn (`PPL`, `BPC`, `Distinct-1/2`, `Rep-4`) & 50 prompt cố định trong [src/eval/](src/eval/), vẽ biểu đồ tổng hợp & quy trình Human Eval trong [src/analysis/](src/analysis/), quản trị PR & báo cáo Overleaf. |

---

## 2. Kiến trúc Mini-GPT & Ranh giới Tự cài đặt

### 2.1. Các mốc cấu hình mô hình (`configs/gpt_*.yaml`)

Tất cả cấu hình dùng chung bộ từ điển BPE `V = 16,384`, độ dài ngữ cảnh `T = 256`, **Pre-LayerNorm**, **Weight Tying** (`lm_head.weight = wte.weight`), hàm kích hoạt **GELU** ($d_{\text{ff}} = 4 d_{\text{model}}$), không bias trên `Linear`/`LayerNorm` (`bias = false`), và thu nhỏ độ lệch chuẩn khởi tạo các lớp chiếu residual theo $0.02 / \sqrt{2L}$ (Radford et al., 2019). Số tham số duy nhất dưới đây khớp chính xác với `GPT.count_parameters()` (đã khử trùng lặp qua `p.data_ptr()`):

| Mốc cấu hình | Tệp YAML | $L$ | $H$ | $d_{\text{model}}$ | $d_{\text{head}}$ | Tham số Backbone | Tổng tham số duy nhất ($N_{\text{total}}$) | Tốc độ tham chiếu T4 FP16 (`B=16`) | Peak VRAM (`MB`) |
| :--- | :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: |
| **1.3M** *(Scaling mở rộng)* | [configs/gpt_1_3m.yaml](configs/gpt_1_3m.yaml) | 4 | 2 | 64 | 32 | 197,184 | **1,262,144** | — | — |
| **3M** *(Ablation & Pilot)* | [configs/gpt_3m.yaml](configs/gpt_3m.yaml) | 4 | 4 | 128 | 32 | 787,584 | **2,917,504** | 166,065.3 tok/s | 1,018.2 |
| **6M** *(Scaling)* | [configs/gpt_6m.yaml](configs/gpt_6m.yaml) | 6 | 6 | 192 | 32 | 2,656,704 | **5,851,584** | 101,617.7 tok/s | 1,294.8 |
| **10M** *(Scaling)* | [configs/gpt_10m.yaml](configs/gpt_10m.yaml) | 8 | 8 | 256 | 32 | 6,295,808 | **10,555,648** | 64,582.5 tok/s | 1,687.1 |
| **14M** *(Scaling mở rộng)* | [configs/gpt_14m.yaml](configs/gpt_14m.yaml) | 12 | 8 | 256 | 32 | 9,443,584 | **13,703,424** | — | — |
| **20M (Mô hình chính)** | [configs/gpt_20m.yaml](configs/gpt_20m.yaml) | 8 | 6 | 384 | 64 | 14,162,304 | **20,552,064** | 53,414.9 tok/s | 1,875.8 |
| **27M** *(Scaling)* | [configs/gpt_27m.yaml](configs/gpt_27m.yaml) | 12 | 6 | 384 | 64 | 21,243,264 | **27,633,024** | 38,498.9 tok/s | 2,370.1 |
| **46M** *(Scaling mở rộng)* | [configs/gpt_46m.yaml](configs/gpt_46m.yaml) | 12 | 8 | 512 | 64 | 37,761,536 | **46,281,216** | — | — |

> *(Ghi chú: Các cột tốc độ `B=16` trên `1× T4` đến từ benchmark `SYNTHETIC_SPEED_BENCHMARK` cho 5 mốc gốc; thông số thời gian & tốc độ huấn luyện thực tế trên `2× T4 DDP` của cả 8 mốc `1.3M–46M` xem tại Mục 4.2.)*

### 2.2. Ranh giới "Tự cài đặt từ đầu" vs "Thư viện sử dụng"

| Thành phần | Mức độ cài đặt | Chi tiết trong mã nguồn |
| :--- | :--- | :--- |
| Kiến trúc Transformer (`CausalSelfAttention`, `causal_mask`, `MLP`/`SwiGLUMLP`, `RMSNorm`, `RoPE`, `TransformerBlock`, `GPT`, KV-Cache) | **Tự cài đặt 100%** bằng lớp cơ sở `torch.nn` | Không gọi `nn.Transformer*` hay `transformers.AutoModel`. Toàn bộ các mốc thực nghiệm v1 ở Mục 4 dùng `arch="classic"` (công thức attention viết tay + LayerNorm + GELU + Learned PE); hệ thống v2 bổ sung tùy chọn `F.scaled_dot_product_attention` (tự động chuyển về công thức viết tay khi `return_attn_weights=True`), tùy chọn `arch="modern"` (`configs/gpt_20m_modern.yaml`), `GPT.generate_stream()` và xuất/nạp `safetensors` (`save_pretrained` / `load_pretrained`). |
| Chiến lược giải mã (`Greedy`, `Temperature`, `Top-k`, `Nucleus Top-p`, CTRL `Repetition Penalty`) | **Tự cài đặt 100%** | `GPT.generate()`, `GPT.generate_stream()` và `GPT.predict_next_token_probs()` trong [src/models/gpt.py](src/models/gpt.py) |
| Vòng lặp Pre-training, `Linear Warmup + Cosine Decay`, phân nhóm `weight_decay`, DDP shard & Watchdog | **Tự cài đặt 100%** | [src/train/train_lm.py](src/train/train_lm.py) |
| Mô hình cơ sở 3-gram Interpolated Kneser-Ney & bộ đo PPL/BPC/Distinct-$n$/Rep-4 | **Tự cài đặt 100%** | [src/models/ngram_lm.py](src/models/ngram_lm.py), [src/eval/metrics.py](src/eval/metrics.py) |
| Hạ tầng tính toán tensor, tự động vi phân, đọc `uint16`, tokenization, biểu đồ & giao diện | **Thư viện chuẩn** | `torch` (tensor/autograd/AMP/DDP), `tokenizers` (BPE), `numpy` (`memmap`), `matplotlib`, `gradio` |

---

## 3. Dữ liệu, BPE Tokenizer & Trọng số Checkpoint

### 3.1. Bộ dữ liệu Pre-training & SFT đã đóng băng

- **Ngữ liệu Pre-training (Wikipedia tiếng Việt `wikimedia/wikipedia`, `20231101.vi`):**
  - Từ `1,288,680` bài viết thô, sau chuẩn hóa **Unicode NFC**, lọc nhiễu/bảng MediaWiki, khử trùng lặp đoạn văn bằng SHA-1 (`194,608` đoạn trùng) và khử trùng lặp gần ở mức bài viết bằng MinHash LSH (`1,837` bài), còn **`354,217` bài viết sạch**.
  - Chia theo `doc_id` (tỷ lệ `90% / 5% / 5%`, `seed = 42`), kiểm toán đạt **`0` rò rỉ** chéo tập và `0` tài liệu sai NFC ([docs/02_data_spec.md](docs/02_data_spec.md)).
  - **Mã hóa nhị phân `np.uint16` (`<u2`) với BPE `16,384` từ vựng:**
    - `train.bin`: **`220,188,513` tokens** (`419.98 MB`, `318,795` bài, `817,152,667` ký tự NFC)
    - `val.bin`: **`12,244,888` tokens** (`23.36 MB`, `17,711` bài, `45,466,104` ký tự NFC)
    - `test.bin`: **`12,023,780` tokens** (`22.93 MB`, `17,711` bài, `44,493,828` ký tự NFC)
  - **4 Special Tokens cố định:** `0: <|pad|>`, `1: <|endoftext|>`, `2: <|user|>`, `3: <|assistant|>`.
- **Ngữ liệu Instruction-Tuning SFT (`bkai-foundation-models/vi-alpaca`):**
  - Lọc nhiễu/placeholder/rò rỉ AI & cắt độ dài `< 256` tokens từ `50,006` mẫu thô còn `28,703` mẫu sạch; trích chọn tất định **`4,000` mẫu train** (21–255 tokens) và **`200` mẫu validation** (30–252 tokens), định dạng `<|user|>\n...\n<|assistant|>\n...<|endoftext|>`.

### 3.2. Kho Dữ liệu & Checkpoint Công khai

> Các tệp `.bin`, `.jsonl`, `.pt` không theo dõi trực tiếp trên Git (theo [.gitignore](.gitignore)) và được lưu tập trung trên Kaggle Datasets / Hugging Face Hub:

- **Kaggle Dataset Dữ liệu Pre-train & SFT (A):** `/kaggle/input/datasets/nxb1102/mini-gpt-vi-data` (`train.bin`, `val.bin`, `test.bin`, `tokenizer.json`, `meta.json`, `sft_train.jsonl`, `sft_val.jsonl`)
- **Kaggle Dataset Checkpoint Pre-train (B):** `/kaggle/input/datasets/tbt326/mini-gpt-vi-checkpoint/gpt_20m_ckpt_best.pt`
- **Checkpoint Trước & Sau SFT `v1` (A — Hugging Face Hub Public):** [`bach11/mini-gpt-vi`](https://huggingface.co/bach11/mini-gpt-vi/tree/main) (dùng với `--hf-repo bach11/mini-gpt-vi`):
  - **Trước SFT (Pre-train 20M `v1`):** `gpt_20m_ckpt_best.pt` (`237.28 MB`)
  - **Sau SFT (Instruction-tuned 20M `v1`):** `ckpt_sft_best.pt` (`237.27 MB`)
  - **Tokenizer BPE 16k:** `tokenizer.json` (`0.63 MB`)
- **Checkpoint `v2` (`RMSNorm + RoPE + SwiGLU`, `T=512`, Safetensors — Hugging Face Hub Public):** [`trantrung2435/mini-gpt-vi`](https://huggingface.co/trantrung2435/mini-gpt-vi/tree/main):
  - **Pre-train 20M `v2` (`T=512`, Test PPL `21.04`):** `export_pretrain_modern_t512/` (`model.safetensors`, `config.json`, `tokenizer.json`)
  - **SFT 20M `v2` (`T=512`):** `export_sft_modern_t512/` (`model.safetensors`, `config.json`)

Tải nhanh trọn bộ trọng số & tokenizer về máy hoặc Kaggle chỉ với 1 lệnh:

```bash
hf download bach11/mini-gpt-vi --local-dir checkpoints/hf_public
```

---

## 4. Kết quả Thực nghiệm Chính

Toàn bộ kết quả định lượng dưới đây được ghi nhận nguyên gốc từ nhật ký thực nghiệm thực tế tại [docs/06_experiment_log.csv](docs/06_experiment_log.csv) và thư mục [results/](results/).

### 4.1. So sánh Baselines vs Mini-GPT 20M (Pre-train & SFT)

| Mô hình | Số tham số | Token huấn luyện | Phần cứng | Val Loss | Test Loss | Test PPL ($\downarrow$) | Test BPC ($\downarrow$) | Top-1 / Top-5 Acc |
| :--- | ---: | ---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **3-gram Kneser-Ney** ($d=0.75$) | — | 220,188,513 | Kaggle CPU | 4.1185 *(PPL: 61.46)* | 4.0976 | 60.20 | 1.5975 | — |
| **LSTM 2 tầng** (`E=512, H=512`) | 12,591,104 | 81,920,000 | 1× Tesla T4 | 4.9452 | 4.9325 | 138.73 | 1.9230 | — |
| **Mini-GPT 20M** *(Pre-train 2 epochs)* | **20,552,064** | **440,401,920** | 2× Tesla T4 (DDP) | **3.2415** *(C: 3.2013)* | **3.1789** | **24.02** `[23.89, 24.16]` | **1.2393** *(C: 1.2394)* | **40.37% / 60.58%** |
| **Mini-GPT 27M** *(Pre-train 2 epochs)* | **27,633,024** | **440,401,920** | 2× Tesla T4 (DDP) | **3.1636** | **3.1008** | **22.22** `[22.09, 22.34]` | **1.2089** | **41.38% / 61.68%** |
| **Mini-GPT 20M** *(Sau SFT 3 epochs)* | 20,552,064 | 3,000 steps (`vi-alpaca`) | 1× Tesla T4 | **2.3438** *(từ 2.8363)* | 4.0809 | 59.20 `[58.85, 59.57]` *(Val: 10.42)* | 1.5910 | 32.85% / 52.87% |

> **Lưu ý so sánh công bằng & độ bất định (`95% Bootstrap CI`, `2,000` lần trên `46,967` blocks = `12.02M` tokens `test.bin`):**
> 1. Mô hình cơ sở **LSTM 2 tầng** mới huấn luyện qua `81,920,000` tokens (`< 1 epoch`, `5,000` bước trên `1× Tesla T4`) do đặc thù tuần tự BPTT, thấp hơn ngân sách `440,401,920` tokens (`2 epochs`) của **Mini-GPT 20M / 27M**.
> 2. Ở cùng ngân sách `2 epochs`, **Mini-GPT 20M** vượt `LSTM` **`5.78×`** & `3-gram` **`2.51×`**; nâng dung lượng lên **Mini-GPT 27M** hạ tiếp `Test PPL` xuống **`22.22`** (tốt hơn `LSTM` **`6.24×`** và `3-gram` **`2.71×`**). Khoảng tin cậy 95% trên `test.bin` ([audit_item10_test_accuracy.json](results/audit_item10_test_accuracy.json)) cũng định lượng rõ **Alignment Tax** trên miền Wikipedia sau 3 epoch pure-SFT (`Top-1`: `40.37% → 32.85%`).

<p align="center">
  <img src="report/figures/training_curves.png" alt="Đường cong huấn luyện LSTM vs Mini-GPT vs 3-gram" width="49%" />
  <img src="report/figures/ppl_bpc_comparison.png" alt="So sánh Test PPL và Test BPC giữa 3-gram, LSTM và Mini-GPT" width="49%" />
</p>

### 4.2. Định luật Mở rộng (Scaling Law `8` mốc: `1.3M – 46M` trên cùng ngân sách `220.20M` tokens)

Cả **`8` cấu hình** (dải $N_{\text{backbone}}$ trải dài **`191.5×`** từ `197K` đến `37.76M`) được huấn luyện bình đẳng trên cùng tập `train.bin`/`val.bin`/`test.bin` với đúng `3,360` optimizer steps (`65,536` tokens/step $\Rightarrow$ `220,200,960` tokens, `lr = 6e-4`, `seed = 42`, [audit_item12_scaling_8points.csv](results/audit_item12_scaling_8points.csv)):

| Mốc mô hình | $N_{\text{total}}$ | $N_{\text{backbone}}$ | Val Loss | Test Loss | Test PPL ($\downarrow$) | Test BPC ($\downarrow$) | Top-1 / Top-5 Acc | Thời gian (`2× T4`) |
| :--- | ---: | ---: | :---: | :---: | :---: | :---: | :---: | ---: |
| **GPT-1.3M** *(Mở rộng)* | 1,262,144 | 197,184 | 4.9827 | 4.9190 | 136.86 | 1.9177 | 20.76% / 37.61% | 483.85s (0.13h) |
| **GPT-3M** | 2,917,504 | 787,584 | 4.4061 | 4.3301 | 75.95 | 1.6881 | — | 732.00s (0.20h) |
| **GPT-6M** | 5,851,584 | 2,656,704 | 3.9673 | 3.8974 | 49.27 | 1.5194 | — | 1,165.52s (0.32h) |
| **GPT-10M** | 10,555,648 | 6,295,808 | 3.6651 | 3.5985 | 36.54 | 1.4029 | — | 1,749.69s (0.49h) |
| **GPT-14M** *(Mở rộng)* | 13,703,424 | 9,443,584 | 3.5820 | 3.5182 | 33.72 | 1.3716 | 36.55% / 56.08% | 2,409.09s (0.67h) |
| **GPT-20M** *(1 epoch)* | 20,552,064 | 14,162,304 | 3.4271 | 3.3647 | 28.92 | 1.3118 | — | 2,068.27s (0.57h) |
| **GPT-27M** | 27,633,024 | 21,243,264 | 3.3550 | 3.2921 | 26.90 | 1.2835 | — | 2,884.90s (0.80h) |
| **GPT-46M** *(Mở rộng)* | 46,281,216 | 37,761,536 | **3.2969** | **3.1699** | **23.80** | **1.2358** | **40.48% / 60.75%** | 4,256.92s (1.18h) |

- **Khớp đường cong & Giải quyết triệt để vấn đề overfit bằng mở rộng `5 → 8` mốc** ([audit_item12_scaling_fit.json](results/audit_item12_scaling_fit.json)):
  - Khi mới có **5 điểm cũ (`3M–27M`, `df = 2`)**, mô hình 3 tham số trên `N_backbone` ($20.82 \cdot N_{\text{bb}}^{-0.1503} + 1.6282$) bị **overfit rõ rệt** (`LOO-CV RMSE = 0.08464` tệ gấp 2.7× so với `0.03108` của hàm 2 tham số), còn trên `N_total` (`1555.68 · N^{-0.4612} + 2.7106`) `LOO-CV RMSE` (`0.04474`) gấp `6.4×` `in-RMSE` (`0.00702`).
  - Khi bổ sung thêm 3 mốc `1.3M`, `14M`, `46M` lên **`8` điểm (`df = 5`)**, **mô hình 3 tham số theo `N_backbone` hết hoàn toàn overfit và trở thành mô hình tốt nhất**:
    $$L(N_{\text{bb}}) = 19.01 \cdot N_{\text{bb}}^{-0.1421} + 1.5629 \quad (R^2 = \mathbf{0.99925},\ \text{Adj-}R^2 = \mathbf{0.99895},\ \text{in-RMSE} = 0.01528,\ \mathbf{\text{LOO-CV RMSE} = 0.02880})$$
    *(vượt trội hàm 2 tham số $13.89 \cdot N_{\text{bb}}^{-0.0856}$ có `LOO-CV RMSE = 0.04505`, ngoại suy `46M` lệch chỉ `-0.0321` vs `-0.0685`; khoảng bất định LOO siết chặt: $\alpha_{\text{LOO}} \in [0.1279, 0.1651]$, $c_{\text{LOO}} \in [1.278, 1.849]$).*
  - Trên trục `N_total` (`8` điểm), hàm 3 tham số $369.51 \cdot N^{-0.3567} + 2.4698$ (`Adj-R² = 0.99854`, `LOO-CV RMSE = 0.06721`) cũng giảm gần một nửa sai số kiểm định chéo so với hàm 2 tham số (`0.11351`); đồng thời `GPT-46M` mới học `1 epoch` đã đạt `Test PPL = 23.80` (ngang/nhỉnh hơn `GPT-20M × 2 epochs` ở `24.02`).

### 4.3. Nghiên cứu Phân rã Kiến trúc Đa Seed (`GPT-3M`, 3 Seeds × 4 Biến thể) & Vocab Ablation

- **Micro-Ablation đa seed trên `GPT-3M`** (`12` runs trên `2× Tesla T4` qua `3` seed độc lập **`42, 100, 2024`**, cùng `1,500` steps = `98,304,000` tokens, [audit_item6_ablation_multiseed_stats.json](results/audit_item6_ablation_multiseed_stats.json)):

| Biến thể | Số tham số | Test Loss (`mean ± std`) | Test PPL (`mean ± std`) | Test BPC (`mean ± std`) | $\Delta$ Test Loss vs Baseline *(cặp theo seed)* |
| :--- | ---: | :---: | :---: | :---: | :---: |
| **Baseline** (`Pre-LN`, `Tied`, `Scaled Init`) | 2,917,504 | `4.7957 ± 0.0075` | `120.99 ± 0.90` | `1.8696 ± 0.0029` | `0.0000` *(Mốc chuẩn)* |
| **Post-LayerNorm** (`--norm_style post`) | 2,917,504 | `4.9750 ± 0.0027` | `144.75 ± 0.39` | `1.9395 ± 0.0011` | **`+0.1793 ± 0.0096`** *(`~18.7σ` — tệ hơn chắc chắn)* |
| **Untied Weights** (`--no_tie_weights`) | 5,014,656 *(+71.9%)* | `4.6242 ± 0.0021` | `101.92 ± 0.21` | `1.8028 ± 0.0008` | `-0.1715 ± 0.0054` *(tốn +2.10M tham số)* |
| **Unscaled Residual** (`--no_scale_residual_init`) | 2,917,504 | `4.8178 ± 0.0045` | `123.69 ± 0.56` | `1.8782 ± 0.0018` | **`+0.0221 ± 0.0033`** *(`~6.7σ` — cả 3 seed đều kém hơn)* |

- **Vocab Ablation Pilot của Thành viên A** (`GPT-3M`, `300` steps CPU, `153,600` tokens, `128` tài liệu test = `366,348` ký tự NFC):
  - **`V = 8,192`** (`1.87M` params, `3.6364` ký tự/token): `Test PPL = 1,208.97` | `Test BPC = 2.8159`.
  - **`V = 16,384`** (`2.92M` params, `3.7722` ký tự/token): `Test PPL = 1,321.26` | **`Test BPC = 2.7484`** *(khẳng định không được dùng token-level PPL để so sánh chéo hai tokenizer khác kích thước từ điển; phải quy về `BPC`)*.

<p align="center">
  <img src="report/figures/scaling_law.png" alt="Đường cong Scaling Law 8 mốc 1.3M-46M" width="49%" />
  <img src="report/figures/ablation_study.png" alt="Kết quả Micro-Ablation đa seed trên GPT-3M" width="49%" />
</p>

### 4.4. Đánh giá Sinh Văn bản, Lưới Sampling 12 Cấu hình & Attention Map Tiếng Việt

- **Chất lượng sinh trên 50 prompt chuẩn (`max_new_tokens = 80`, `T = 0.8, k = 40, p = 0.9, seed = 42`):**
  - `LSTM 2 tầng` ([lstm_gen_eval.json](results/lstm_gen_eval.json)): `Distinct-1 = 0.2445` | `Distinct-2 = 0.6356` | `Rep-4 = 0.0258`
  - `Mini-GPT 20M (Pre-train)` ([gpt_gen_eval.json](results/gpt_gen_eval.json)): **`Distinct-1 = 0.2842`** | **`Distinct-2 = 0.6553`** | `Rep-4 = 0.1174`
  - `Mini-GPT 20M (Sau SFT, sft_format)` ([gpt_sft_gen_eval.json](results/gpt_sft_gen_eval.json)): `Distinct-1 = 0.2815` | `Distinct-2 = 0.5895` | `Rep-4 = 0.2108` *(tuân thủ khuôn `<|user|>...<|assistant|>` và biết dừng đúng lúc tại `<|endoftext|>`; ở cấu hình batch `generate_eval.py` với `T=0.8, k=40, p=0.9`, `seed=42` toàn cục, câu #11 vẫn xuất hiện lệch sự kiện `"Thành phố Hồ Chí Minh."` như phân tích ảo giác ở Slide trang 13, trong khi ở chế độ Auto-Tune trọng tâm trên `app.py` với `T=0.35, Min-p=0.10, penalize_prompt=False` mô hình đáp đúng `"Thủ đô của Việt Nam là Hà Nội."`)*
- **Bootstrap 95% CI & Kiểm định Wilcoxon–Holm trên từng prompt (bộ 50 prompt đóng băng):**
  - `LSTM`: `Distinct-2 = 0.9442` (`[0.9291, 0.9573]`), `Rep-4 = 0.0057` (`[0.0015, 0.0122]`). `Pre-train`: `Distinct-2 = 0.7704` (`[0.7209, 0.8173]`), `Rep-4 = 0.1062` (`[0.0672, 0.1512]`). `Sau SFT`: `Distinct-2 = 0.7504` (`[0.6961, 0.8015]`), `Rep-4 = 0.1561` (`[0.1093, 0.2069]`).
  - Khác biệt giữa `Pre-train`/`Sau SFT` với `LSTM` đều có ý nghĩa thống kê ($p_{\text{Holm}} < 2 \times 10^{-6}$); trước khi bật chống lặp, chênh lệch `Rep-4` trung bình giữa `Sau SFT` và `Pre-train` chưa đạt ngưỡng ý nghĩa ($p_{\text{Holm}} = 0.168$).
- **Thử nghiệm chống lặp có hệ thống trên cả 50 prompt (`T=0.8, k=40, p=0.9, max=80, penalize_prompt=False`):**
  - Trên **Sau SFT**, bổ sung `RP = 1.15–1.20` + `no_repeat_ngram_size = 3` kéo `corpus Rep-4` từ **`0.2130` → `0.0271`** (giảm gần `8×`, `corpus Distinct-2`: `0.5803 → 0.8020`) và đưa tỷ lệ lặp 4-gram trong từng câu về **`0.0000`** ($p_{\text{Holm}} = 2.50 \times 10^{-7}$); trên **Trước SFT**, `RP=1.15 + ng=3` đưa `corpus Rep-4` từ `0.0826 → 0.0058` (từng câu **`0.0000`**, $p_{\text{Holm}} = 8.83 \times 10^{-7}$).
- **Lưới Sampling 12 cấu hình tách biến trên GPT-20M (`max_new_tokens = 128`, 600 mẫu):**
  - `Greedy (T=0.0)`: thoái hóa lặp cụm nặng (`Distinct-1 = 0.0779`, `Rep-4 = 0.8091`).
  - `T = 1.0` (tắt `k, p`): giảm lặp hơn 160 lần (`Rep-4 = 0.0050`, `Distinct-2 = 0.8953`).
  - `Top-p = 0.9` ($T=1.0$): cân bằng độ phong phú & lọc đuôi vô nghĩa (`Distinct-2 = 0.8349`, `Rep-4 = 0.0208`).
  - Tổ hợp thực dụng mặc định `(T=0.8, Top-p=0.9)`: `Distinct-1 = 0.2673`, `Distinct-2 = 0.6685`, `Rep-4 = 0.1119`.
  - Bổ sung **CTRL `repetition_penalty`** (kèm tùy chọn `penalize_prompt=False` chỉ phạt phần mới sinh để không bóp nghẹt từ khóa câu hỏi) + **Min-p** + **No-Repeat N-gram** trên [src/models/gpt.py](src/models/gpt.py) & `app.py`.
- **Chuyên môn hóa Attention Head Tiếng Việt (`8 × 6 = 48` heads):**
  - **`L3·H1` (Ghép từ liền trước $t-1$):** `prev_token_score = 0.9031`, ghép chặt các từ ghép hai âm tiết (*"Tr"+"í"*, *"tuệ"*, *"nhân"+"tạo"*, *"Thủ"+"đô"*).
  - **`L5·H5` (Ngữ cảnh xa $j \le t-3$):** `long_range_score = 0.5179`, liên kết động từ/đại từ về chủ ngữ và thực từ đầu câu.
  - **`L4·H5` (Neo đầu câu BOS Sink):** `bos_anchor_score = 0.8707`, điều tiết xác suất dư thừa tại token khởi đầu.

<p align="center">
  <img src="report/figures/sampling_grid.png" alt="Ảnh hưởng của Temperature, Top-k và Top-p lên Distinct-1/2 và Rep-4" width="49%" />
  <img src="report/figures/attention_maps.png" alt="Bản đồ nhiệt Causal Self-Attention tiếng Việt trên các Head tiêu biểu" width="49%" />
</p>

### 4.5. Đánh giá Định tính Con người (Human Evaluation — `50` prompt, `3` thành viên chấm mù ẩn danh)

Kết quả chấm mù 3 người chấm độc lập *(là 3 thành viên trong nhóm chấm ẩn danh trên 150 mẫu trộn ngẫu nhiên, thang điểm `1–5` cho Fluency / Coherence / Grammar)*:
- **Độ đồng thuận liên người chấm (mức chấp nhận được, $\alpha \in [0.667, 0.800]$):** Krippendorff's $\alpha$ theo tiêu chí: **Fluency `0.7488`**, **Coherence `0.6647`**, **Grammar `0.7284`** (`Within-1 Agreement = 94.00%–99.33%`, Pearson $r = 0.69\text{–}0.80$).

| Mô hình | Điểm TB chung ($\uparrow$) | Fluency / Coherence / Grammar | Nhiễm Wiki | Lạc đề (`Off-topic`) | Lỗi ngữ pháp | Lặp từ/cụm | Dừng sớm | Ảo giác (`Hallucination`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LSTM 2 tầng** | `1.34 ± 0.61` | `1.27` / `1.03` / `1.72` | `32%` | `94%` | `78%` | `6%` | `12%` | `2%` |
| **Mini-GPT 20M (Pre-train)** | `2.00 ± 0.90` | `2.00` / `1.29` / `2.70` | `42%` | `74%` | `2%` | `64%` | `24%` | `6%` |
| **Mini-GPT 20M (Sau SFT)** | **`2.33 ± 0.98`** | `2.19` / `1.77` / `3.01` | **`0%`** *(triệt tiêu)* | **`26%`** | `8%` | `68%` | `16%` | `16%` |

- **Giới hạn nghiên cứu (*Limitations*):**
  1. **Người chấm nội bộ:** 3 giám khảo chấm mù là 3 thành viên trong nhóm (tiềm ẩn thiên lệch nội bộ dù đã ẩn danh mã mô hình và đạt $\alpha \in [0.66, 0.75]$).
  2. **Chênh ngân sách LSTM:** LSTM 2 tầng chỉ huấn luyện `81.92M` token (`< 1 epoch`) do tốc độ BPTT tuần tự trên `1× T4`.
  3. **Vocab Ablation Pilot:** Cặp `8k` vs `16k` mới chạy thử nghiệm `300` bước CPU trên `128` tài liệu test (`366,348` ký tự NFC).
  4. **Quy mô mô hình & ngữ cảnh:** Dung lượng `20.55M` tham số và `block_size = 256` giới hạn khả năng suy luận đa bước và ghi nhớ tri thức hiếm (`16%` ảo giác sau SFT).

### 4.6. Thực nghiệm Kiến trúc `v2` (`RMSNorm + RoPE + SwiGLU`) & Optimizer `Muon` (Kaggle `Tesla T4 x2`)

Các lượt chạy đối chứng công bằng trên cùng tập `440.40M` token (`6,720` steps, `lr=6e-4`, `seed=42`, [gd3_modern_vs_v1.json](results/gd3_modern_vs_v1.json), [gd3_ablation_v2.json](results/gd3_ablation_v2.json), [gd3_muon_vs_adamw.json](results/gd3_muon_vs_adamw.json)):
- **Đối chứng `20M v2` vs `v1` (`20.45M` tham số):** Cùng `T=256`, bản `v2` đạt **Test PPL `22.3833`** (`Test Loss = 3.1083`), giảm **`-1.64` PPL (`-6.8%`)** so với `v1` (`24.0213`). Mở rộng ngữ cảnh lên **`T=512`**, bản `v2` đạt **Test PPL `21.0403`** (`Test Loss = 3.0464`, `95,662.8 tok/s`), vượt cả `GPT-27M v1` (`22.22`).
- **Ablation thành phần `v2` (`GPT-3M × 3 seeds`, `1,500` steps):** `rmsnorm_only` (`121.04 ± 0.81`) $\to$ `swiglu_only` (`114.28 ± 0.95`) $\to$ `rope_only` (`99.64 ± 0.67`, đóng góp đơn lẻ lớn nhất) $\to$ **`modern_3m` (`93.86 ± 0.38`)**.
- **Optimizer `Muon` vs `AdamW` (`GPT-3M Modern × 3 seeds`, `1,500` steps):** Áp dụng `Muon` cho ma trận 2D các khối ẩn (`blocks.*`) giúp **giảm Test PPL từ `93.86 ± 0.38` xuống `74.43 ± 0.68` (`-20.7%`)** với Peak VRAM thấp hơn nhẹ (`1,851.4 MB` vs `1,854.3 MB`).

---

## 5. Cấu trúc Mã nguồn

```text
mini-gpt-vi/
├── app.py                              # Ứng dụng Demo Gradio 3 Tab (Pre-train vs SFT, Top-N, Attention Map)
├── compose.yaml                        # Docker Compose thống nhất 5 dịch vụ (model-init, verify, api, lab, web)
├── compose.gpu.yaml                    # Tùy chọn cấu hình NVIDIA GPU cho dịch vụ api
├── .env.example                        # Mẫu biến môi trường đổi cổng WEB_PORT / API_PORT / LAB_PORT
├── .dockerignore                       # Loại trừ dữ liệu/checkpoint nặng khi build Docker image
├── reproduce_results.sh                # Kịch bản tái tạo toàn bộ quy trình A/B/C & phục vụ (LF, +x)
├── pyproject.toml                      # Khai báo package, extras [serving]/[demo]/[dev] và FastAPI entrypoint
├── requirements.txt                    # Danh sách thư viện cài đặt (PyTorch, tokenizers<1.0, fastapi, gradio, ...)
├── .github/workflows/ci.yml            # CI tự động chạy ruff, OpenAPI sync, TypeScript/Vitest/Vite, pytest & Compose config
├── configs/
│   ├── gpt_{1_3m,3m,6m,10m,14m,20m,27m,46m}.yaml # 5 mốc chuẩn + 3 mốc mở rộng Scaling Law (B)
│   ├── gpt_20m_modern.yaml             # Cấu hình v2: RMSNorm + RoPE + SwiGLU (block_size=512, ~20.45M params)
│   ├── gpt_20m_modern_t256.yaml        # Cấu hình v2 đối chứng công bằng T=256 với v1
│   ├── ablation_v2/                    # 4 cấu hình 3M (rmsnorm/rope/swiglu/modern) & 20M GQA + QK-Norm
│   ├── gpt_3m_vocab8k.yaml             # Cấu hình Pilot Vocab Ablation V=8,192 (A)
│   └── serving.yaml                    # Cấu hình 4 mô hình (v1 + v2), giới hạn hàng đợi & Micro-batching opt-in
├── docker/
│   ├── Dockerfile.api                  # Multi-stage CPU/CUDA runtime (non-root) cho FastAPI API & model-init
│   ├── Dockerfile.verify               # Multi-stage runtime tự động chạy 117 pytest, metrics & tổng hợp results/
│   ├── Dockerfile.web                  # Multi-stage Node Vite + Nginx unprivileged (73.4MB), rate-limit 429 & chặn /metrics
│   ├── Dockerfile.lab                  # Multi-stage runtime (non-root) cho Gradio Lab (app.py)
│   └── nginx.conf                      # Cấu hình Nginx proxy SSE không buffer & định tuyến /verify/
├── serving/
│   ├── api.py                          # FastAPI OpenAI-compatible + /metrics Prometheus + /v1/inspect/attention
│   ├── attention.py                    # Trích xuất causal attention & representative heads (không cần matplotlib)
│   ├── autotune.py                     # Phân loại ngữ nghĩa prompt & chấm điểm chọn lọc Best-of-3/4
│   ├── docker_tasks.py                 # CLI cho service model-init & verify-project trong Docker Compose
│   ├── engine.py                       # InferenceEngine (Bounded queue 503, StaticKVCache, Steering, per-model HF repo)
│   ├── export_openapi.py               # Xuất & kiểm tra đồng bộ web/openapi.json
│   ├── export_safetensors.py           # CLI chuyển đổi .pt -> model.safetensors + đối chiếu logits <= 1e-6
│   ├── metrics.py                      # Prometheus exposition registry (TTFT, TPOT, tok/s, queue_depth)
│   ├── microbatch.py                   # MicroBatchScheduler left-padded (opt-in, đạt 2.058x E2E HTTP 8 client)
│   ├── quantization.py                 # Lượng tử hóa INT8 CPU qua torchao
│   ├── schemas.py                      # Lược đồ Pydantic v2 cho request/response, TokenStepInfo & SSE chunk
│   └── streaming.py                    # IncrementalUTF8Decoder chống vỡ dấu tiếng Việt khi stream từng token
├── web/
│   ├── index.html & public/dashboard.* # App shell TypeScript + Vite + Preact (0 CDN ngoài) & Dashboard Kiểm tra
│   ├── openapi.json                    # Lược đồ OpenAPI đồng bộ 100% với Python
│   └── src/                            # App.tsx, ChatView, CompareView, AttentionView, InspectDrawer, IndexedDB, XSS-safe Markdown
├── docs/
│   ├── 02_data_spec.md                 # Đặc tả dữ liệu, kiểm toán rò rỉ, BPE & SFT (A)
│   ├── 04_training_spec.md             # Đặc tả kiến trúc, Pre-train, Scaling, Sampling & Demo (B)
│   ├── 06_experiment_log.csv           # Nhật ký tổng hợp 44 lượt thực nghiệm thật (27 v1 + 17 GĐ3 v2/Muon Kaggle)
│   └── upgrade/                        # Hồ sơ kiểm toán & nâng cấp GĐ0–GĐ5 (00_baseline..04_frontend, decisions.md, kaggle_runbook.md)
├── notebooks/
│   └── kaggle_runner.ipynb             # Notebook điều phối chung cho GPU Kaggle T4 / T4 x2 (gồm Section 6E GĐ3)
├── report/
│   └── figures/                        # Các biểu đồ vector (.pdf) và ảnh 300 DPI (.png) cho báo cáo ACL
├── results/
│   ├── ngram_3_results.json            # Kết quả test Baseline 3-gram Kneser-Ney (C)
│   ├── lstm_results.json               # Kết quả train/test Baseline LSTM 2 tầng (C)
│   ├── gpt_results.json                # Lịch sử huấn luyện & test GPT-20M chính 2 epochs (B)
│   ├── gpt_20m_eval.json               # Đánh giá độc lập GPT-20M trên toàn bộ test.bin (C)
│   ├── {lstm,gpt,gpt_sft}_gen_eval.json# Kết quả sinh 50 prompt của 3 mô hình (C)
│   ├── week4_{scaling,ablation}_summary.csv & week4_summary.json
│   ├── audit_item{6,10,12}_*.{csv,json}# Kết quả GPU Audit: đa seed, Top-1/Top-5 & CI, Scaling 8 mốc, 27M 2ep
│   ├── gd3_{modern_vs_v1,ablation_v2,muon_vs_adamw}.json # Kết quả thật GĐ3 Kaggle T4 x2 (v2, ablation 3M, Muon)
│   └── sampling_grid/                  # Lưới Sampling 12 cấu hình & thống kê 48 Attention Heads (B)
├── src/
│   ├── data/                           # download_wiki.py, clean.py, dedup.py, split.py, audit.py, prepare_pretrain.py, prepare_sft.py
│   ├── tokenizer/                      # bpe.py, train_bpe.py, encode_bin.py
│   ├── models/                         # gpt.py (B: Classic + Modern + GQA + QK-Norm + StaticKVCache), ngram_lm.py (C), lstm_lm.py (C)
│   ├── train/                          # train_lm.py (B), muon.py (B), orpo.py (B), sample_grid.py (B), train_lstm.py (C), sft*.py & ablation_bpc.py (A)
│   ├── eval/                           # metrics.py, eval_ngram.py, generate_eval.py, eval_prompts.json (50 câu)
│   └── analysis/                       # plot_results.py, human_eval.py (C)
└── tests/                              # 117 kiểm thử đơn vị & tích hợp (CPU)
    ├── test_data_pipeline.py           # Làm sạch NFC, MinHash LSH, chia 90/5/5 không rò rỉ
    ├── test_tokenizer.py               # 4 special tokens, round-trip 100 câu, uint16 .bin
    ├── test_sft_masking.py             # Mặt nạ -100 SFT & khói CPU
    ├── test_ablation_and_sft_eval.py   # Kiểm thử Vocab BPC Ablation & SFT Eval (A)
    ├── test_gpt.py                     # Causal mask, init loss ln(V), 8 YAML, KV-Cache, sampling & repetition_penalty
    ├── test_checkpoint.py              # DDP, memmap/RAM parity, atomic save & exact resume
    ├── test_sampling.py                # Data Gate, lưới 12 cấu hình, heatmap attention
    ├── test_app.py                     # Zero-Fabrication Gate, Auto-Tune v3, Best-of-4 filters & 3 Tab Gradio
    ├── test_reproduce_script.py        # Kiểm chứng định dạng LF, cú pháp Bash và cờ CLI của reproduce_results.sh
    ├── test_v2_system.py               # Modern arch/SDPA, Safetensors, UTF-8 stream, Vite bundle & FastAPI SSE smoke test
    ├── test_serving_resilience.py      # Non-blocking event loop, hủy SSE, hàng đợi 503 + Retry-After, Prometheus /metrics
    ├── test_inference_optimization.py  # StaticKVCache parity, Best-of-3 shared prefill & torchao INT8
    ├── test_gd3_modeling.py            # GQA, QK-Norm, Muon, ORPO leakage gate & parity 10 YAML cũ
    ├── test_gd4_backend.py             # Token Steering prefix_token_ids, /v1/inspect/attention, OpenAPI sync & Human Eval JSON
    └── test_gd5_microbatch.py          # Micro-batching left-padded parity, stream HTTP, hủy giữa batch & tải HF subdir
```

---

## 6. Hướng dẫn Cài đặt & Tái tạo Thực nghiệm (`reproduce_results.sh`)

### 6.1. Cài đặt môi trường

```bash
git clone https://github.com/ueTBT/mini-gpt-vi.git
cd mini-gpt-vi
pip install -r requirements.txt
```

### 6.2. Kiểm chứng nhanh trên mọi máy sạch (`verify`)

Chạy một lệnh duy nhất để kiểm tra toàn bộ **117 unit tests**, self-test `metrics.py`, 4 luồng `--dry_run` của baselines/eval, tái tạo toàn bộ biểu đồ từ [results/](results/) vào thư mục tạm hệ thống (không làm bẩn repo) và đối chiếu đầy đủ bảng số liệu tổng hợp (gồm cả Scaling 8 mốc, Ablation đa seed, GPT-27M × 2 epochs và kết quả GĐ3 `v2` / Muon):

```bash
bash reproduce_results.sh
```

### 6.3. Các chế độ tái tạo đầy đủ (`--mode`)

Xem trước toàn bộ danh sách lệnh A $\to$ C $\to$ B $\to$ Eval mà không thực thi nặng:

```bash
bash reproduce_results.sh --mode full --include-data --print-only
```

Chạy từng giai đoạn trên máy có GPU CUDA hoặc Kaggle (`--nproc 2` cho `Tesla T4 x2`):

```bash
# 1. Tái tạo toàn bộ biểu đồ PDF/PNG trực tiếp vào report/figures/ từ results/
bash reproduce_results.sh --mode figures

# 2. (Tùy chọn — Thành viên A) Tải Wikipedia vi, làm sạch, train BPE 16k & tạo bin/SFT
bash reproduce_results.sh --mode data --data-dir data/processed/bin_16k --sft-data-dir data/processed/sft

# 3. (Thành viên C) Đánh giá 3-gram Kneser-Ney và huấn luyện LSTM 2 tầng
bash reproduce_results.sh --mode baselines --data-dir /kaggle/input/datasets/nxb1102/mini-gpt-vi-data

# 4. (Thành viên B) Pre-train Mini-GPT 20M chính (2 epochs = 6,720 steps, DDP T4 x2)
bash reproduce_results.sh --mode pretrain --data-dir /kaggle/input/datasets/nxb1102/mini-gpt-vi-data

# 5. (Thành viên B) Chạy Scaling Law (5 mốc mặc định, hoặc thêm --extended-scaling cho đủ 8 mốc) & 4 biến thể Micro-Ablation 3M
bash reproduce_results.sh --mode scaling --extended-scaling --data-dir /kaggle/input/datasets/nxb1102/mini-gpt-vi-data
bash reproduce_results.sh --mode ablation --data-dir /kaggle/input/datasets/nxb1102/mini-gpt-vi-data

# 6. (Thành viên A) Instruction-Tuning SFT 3 epochs nạp trực tiếp checkpoint Pre-train GPT-20M
bash reproduce_results.sh --mode sft --pretrain-ckpt checkpoints/gpt_20m_main/ckpt_best.pt

# 7. Đánh giá sinh 50 prompt, Lưới Sampling 12 cấu hình, Attention Map & vẽ biểu đồ
bash reproduce_results.sh --mode eval --pretrain-ckpt /path/to/gpt_20m_ckpt_best.pt --sft-ckpt /path/to/ckpt_sft_best.pt --tokenizer /path/to/tokenizer.json

# Hoặc chạy trực tiếp trên máy mới (tự tải checkpoint & tokenizer từ HF Hub nếu chưa có cục bộ):
bash reproduce_results.sh --mode eval --hf-repo bach11/mini-gpt-vi
```

> **Trên Kaggle Notebook:** Mở [notebooks/kaggle_runner.ipynb](notebooks/kaggle_runner.ipynb), khai báo Kaggle Secret `GITHUB_TOKEN`, gắn dataset `nxb1102/mini-gpt-vi-data` và thực thi các cell tương ứng.

---

## 7. Hướng dẫn Chạy & Sử dụng Hệ thống v2 (Docker, FastAPI SSE & Web Chat UI)

Hệ thống v2 đóng gói trọn vẹn hai mô hình thật (**Mini-GPT 20M Pre-train** và **Mini-GPT 20M SFT**) thành hệ thống 5 dịch vụ Docker (xem lệnh clone & khởi chạy ngay tại [Mục 0](#0-khởi-chạy-nhanh-bằng-1-lệnh-docker-clone--dùng-ngay)), hoặc chạy trực tiếp bằng Python trên máy cục bộ.

### 7.1. Kiến trúc Giao tiếp 5 Dịch vụ trong Docker (`compose.yaml`)

- **Volume dùng chung `hf_cache` & `models_data`:** Service `model-init` tải một lần các tệp từ `bach11/mini-gpt-vi`, xuất sang `model.safetensors` vào `models_data`, giúp `api` khởi chạy với `MINIGPT_ALLOW_LEGACY_PT=false` (không giải nén pickle khi phục vụ) và `lab` đọc chung bộ đệm `hf_cache`.
- **Volume kiểm định `verify_data`:** Service `verify` chạy toàn bộ `pytest -q`, `metrics.py`, `4` dry-run Baselines C và trích xuất bảng số liệu từ `results/` ra `/verify_out/verify_summary.json`, được `web` mount read-only tại `/usr/share/nginx/verify/`.
- **Cổng giao tiếp thống nhất (`Nginx Gateway :8080`):** Cổng `8080` phục vụ cả Web Chat (`/`), Dashboard Kiểm tra Dự án (`/dashboard.html`), dữ liệu kiểm định (`/verify/verify_summary.json`), Swagger UI (`/docs`) và SSE API (`/v1/`).

### 7.2. Chạy trực tiếp bằng Python trên máy (Không cần Docker)

1. **Cài đặt thư viện & kiểm tra môi trường Python (`>= 3.10`):**
   ```bash
   pip install -r requirements.txt
   ```
2. **(Khuyên dùng — Bảo mật & Nạp nhanh hơn) Chuyển checkpoint `.pt` sang `safetensors`:**
   Lệnh dưới đây trích xuất riêng trọng số mô hình (giảm kích thước từ `~249 MB` `.pt` xuống **`~84.3 MB`** `model.safetensors`, loại bỏ hoàn toàn pickle) và tự động đối chiếu sai số logits (`<= 1e-6`):
   ```bash
   python -m serving.export_safetensors --checkpoint /path/to/ckpt_sft_best.pt --output-dir checkpoints/export_sft
   python -m serving.export_safetensors --checkpoint /path/to/gpt_20m_ckpt_best.pt --output-dir checkpoints/export_pretrain
   # Đặt kèm tokenizer.json vào checkpoints/export_sft/tokenizer.json
   ```
   Sau khi xuất cục bộ xong, bạn có thể đặt `allow_legacy_pt: false` trong [configs/serving.yaml](configs/serving.yaml).
3. **Build Frontend (nếu chỉnh sửa `web/src/`) & Khởi chạy API + Web Chat UI trên một cổng duy nhất (`8000`):**
   ```bash
   npm --prefix web ci && npm --prefix web run build
   MINIGPT_SERVE_STATIC=true uvicorn serving.api:app --host 127.0.0.1 --port 8000
   # Hoặc qua kịch bản tái tạo:
   bash reproduce_results.sh --mode serve --port 8000
   ```
   Mở trình duyệt tại **`http://127.0.0.1:8000`** để dùng Web Chat hoặc **`http://127.0.0.1:8000/docs`** để thử API. Khi chưa có `checkpoints/export_*`, hệ thống tự động tải và đệm `v1` từ `bach11/mini-gpt-vi` và `v2 T=512` từ `trantrung2435/mini-gpt-vi`.

### 7.3. Hướng dẫn sử dụng Giao diện Web Chat (`web/`) & Trang Kiểm tra Dự án (`dashboard.html`)

1. **Chọn chế độ suy luận (thanh bên trái):**
   - **Hỏi đáp SFT (`mini-gpt-vi-sft`):** Tự động bọc khuôn `<|user|>...<|assistant|>`. Tùy chọn **Nhớ lịch sử hội thoại nhiều lượt** mặc định **TẮT** (do mô hình 20M được SFT 1-lượt trên `vi-alpaca`, tắt giúp mỗi câu hỏi xử lý độc lập và tránh lỗi chép lại câu trả lời cũ; khi bật, hệ thống tự cắt trái nếu vượt `block_size=256`). Hỗ trợ **Chỉ dẫn hệ thống**.
   - **Viết tiếp (`mini-gpt-vi-pretrain`):** Nối tiếp đoạn văn bản tiếng Việt theo đúng văn phong tiền huấn luyện trên Wikipedia.
2. **Auto-Tune & Chọn lọc ứng viên (`serving/autotune.py`):**
   - **Auto-Tune theo ngữ nghĩa prompt:** Tự phân loại 5 dạng ý định (*Hỏi đáp*, *Tóm tắt & Suy luận*, *Giải thích*, *Viết đoạn văn*, *Viết tiếp*) qua `/v1/autotune` và đồng bộ tham số giải mã tối ưu.
   - **Chọn bản sát nghĩa nhất (Best-of-3):** Sinh song song 3 ứng viên và chấm điểm loại lặp cụm, boilerplate Wikipedia/Alpaca, thưởng khớp từ khóa chủ đề và dừng EOS trọn câu.
   - Hoặc chuyển sang 3 preset thủ công (**Cân bằng**, **Chính xác**, **Sáng tạo**) và thanh trượt `Nhiệt độ`, `Ngưỡng Min-p`, `Top-k`, `Top-p`, `Phạt lặp`, `Chặn lặp N-gram`, `Độ dài tối đa`.
3. **Thao tác nhanh khi chat:** Nhấn `Enter` để gửi, `Shift + Enter` để xuống dòng, `Esc` hoặc nút **Dừng tạo** để ngắt sinh chữ tức thì. Dưới mỗi câu trả lời hiển thị số token, tốc độ `tok/s`, nhãn Auto-Tune, nút **Sao chép** và nút **Soi tiếp**.
4. **Ngăn trượt "Soi & Ghép từng token tiếp theo":** Bấm **Soi token tiếp theo** ở góc trên bên phải để xem **Top-10 token ứng viên** (`POST /v1/inspect/next-tokens`). Ngăn này mặc định bật **Xem phân phối xác suất gốc (T=1.0, không cắt lọc)** để tránh hiệu ứng `100% / 0%` khi `Min-p` cắt mất ứng viên phụ, tự động nhận diện bật/tắt **Bọc khuôn hỏi đáp SFT** theo prompt nhập vào, đồng thời cho phép bấm trực tiếp vào bất kỳ token nào hoặc dùng **`Nối Top-1 & soi tiếp`**, **`Ghép nhanh 5 từ`**, **`Lùi 1 bước`**, **`Đặt lại`**.
5. **Trung tâm Kiểm tra Dự án (`http://localhost:8080/dashboard.html`):** Bấm nút **Kiểm tra Dự án** trên thanh tiêu đề để xem trực tiếp sức khỏe 5 microservices Docker, số bài `pytest` đã vượt qua từ service `verify`, 4 dry-run Baselines C và các bảng số liệu đối chứng (`3-gram`, `LSTM`, `Mini-GPT 20M/27M`, `Scaling Law 8 mốc`, `Micro-Ablation 3 seed`).

### 7.4. Hướng dẫn gọi API FastAPI (Chuẩn OpenAI & SSE Streaming)

| Method | Endpoint | Chức năng |
| :--- | :--- | :--- |
| `GET` | `/health` | Trạng thái máy chủ (`ok`), thiết bị (`cpu`/`cuda`) và danh sách mô hình đã nạp |
| `GET` | `/v1/models` | Thông tin kiến trúc (`arch`, `block_size`, `n_params`) của từng mô hình |
| `POST` | `/v1/autotune` | Gợi ý bộ tham số giải mã tối ưu theo ngữ nghĩa câu prompt tiếng Việt |
| `POST` | `/v1/chat/completions` | Hỏi đáp tương thích OpenAI; hỗ trợ `auto_tune`, `best_of`, `min_p` và `stream: true` (`data: [DONE]`) |
| `POST` | `/v1/generate` | Sinh văn bản viết tiếp cho mô hình nền; hỗ trợ `auto_tune`, `best_of`, `min_p` và `stream: true/false` |
| `POST` | `/v1/inspect/next-tokens` | Trả về Top-N token ứng viên tiếp theo và hỗ trợ ghép nối từng bước (`token_ids`, `append_token_id`) |

**Ví dụ gọi nhanh bằng `curl` (trỏ tới cổng `8080` khi chạy Docker hoặc `8000` khi chạy trực tiếp):**

```bash
# 1. Hỏi đáp JSON hoàn chỉnh (không streaming)
curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mini-gpt-vi-sft",
    "messages": [{"role": "user", "content": "Thủ đô của Việt Nam là gì?"}],
    "max_tokens": 64,
    "temperature": 0.0,
    "stream": false
  }'

# 2. Hỏi đáp SSE Streaming từng token (-N để tắt buffer của curl)
curl -N -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mini-gpt-vi-sft",
    "messages": [{"role": "user", "content": "Giới thiệu ngắn gọn về Vịnh Hạ Long."}],
    "max_tokens": 96,
    "temperature": 0.7,
    "top_p": 0.9,
    "repetition_penalty": 1.2,
    "stream": true
  }'

# 3. Sinh văn bản viết tiếp (Pre-train base model)
curl -X POST http://localhost:8080/v1/generate \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mini-gpt-vi-pretrain",
    "prompt": "Trí tuệ nhân tạo đang thay đổi",
    "max_new_tokens": 64,
    "temperature": 0.8,
    "top_p": 0.9
  }'
```

### 7.5. Kiểm thử xác minh & Xử lý sự cố thường gặp

- **Chạy kiểm thử đầy đủ & lint mã nguồn:**
  ```bash
  pytest -q
  ruff check src/models/gpt.py src/train/train_lm.py serving tests/test_v2_system.py
  ```
- **Sự cố 1 — `Bind for 127.0.0.1:8000 failed: port is already allocated`:** Máy đang có dịch vụ khác chiếm cổng `8000`/`8080`. Đổi cổng bằng `API_PORT=8001` và `WEB_PORT=8081` khi chạy `docker compose up`.
- **Sự cố 2 — Container báo `Temporary failure in name resolution` khi tải từ Hugging Face:** File [compose.yaml](compose.yaml) đã cấu hình sẵn `dns: ["8.8.8.8", "1.1.1.1"]`; nếu vẫn lỗi do proxy công ty/mạng nội bộ, truyền `HF_ENDPOINT` hoặc mount volume chứa thư mục `safetensors`.
- **Sự cố 3 — Lỗi `PermissionError` khi nạp tệp `.pt` cũ:** Xuất hiện khi bật `allow_legacy_pt: false` nhưng trỏ vào file `.pt` chứa đối tượng pickle (`rng_states`). Hãy chuyển sang `safetensors` bằng `python -m serving.export_safetensors` hoặc đặt `MINIGPT_ALLOW_LEGACY_PT=true` khi dùng tệp nguồn tin cậy trên HF Hub.

---

## 8. Demo Tương tác Gradio 3 Tab (`app.py`)

Khởi chạy ứng dụng Demo cục bộ (tự động tải từ kho công khai [`bach11/mini-gpt-vi`](https://huggingface.co/bach11/mini-gpt-vi) hoặc đọc checkpoint Pre-train, Sau SFT và `tokenizer.json` cục bộ theo nguyên tắc Zero-Fabrication):

```bash
# Cách 1 (Nhanh nhất trên máy mới): Tự tải trọn bộ checkpoint & tokenizer từ Hugging Face Hub
python -u app.py --hf-repo bach11/mini-gpt-vi --host 127.0.0.1 --port 7860
# Hoặc qua kịch bản tái tạo:
bash reproduce_results.sh --mode demo --hf-repo bach11/mini-gpt-vi

# Cách 2: Trỏ trực tiếp tới tệp đã tải về máy / Kaggle
python -u app.py \
  --pretrain-ckpt /path/to/gpt_20m_ckpt_best.pt \
  --sft-ckpt /path/to/ckpt_sft_best.pt \
  --tokenizer /path/to/tokenizer.json \
  --host 127.0.0.1 --port 7860
```

Hoặc dùng kịch bản tái tạo khi đã có sẵn tệp cục bộ: `bash reproduce_results.sh --mode demo`.

**3 Tab chức năng chính:**
1. **Tab 1 — Sinh văn bản & So sánh Trước / Sau SFT:**
   - Chọn nhanh từ 50 prompt chuẩn (`eval_prompts.json`) hoặc gõ trực tiếp câu hỏi tiếng Việt; soi từng mảnh BPE subword so với `block_size=256` & bản xem trước khuôn `<|user|>...<|assistant|>` qua **BPE Token Inspector**, kèm hai nút chuyển nhanh **`Chuyển câu này sang Tab 2 soi xác suất`** và **`Chuyển sang Tab 3 soi Attention`**.
   - **Auto-Tune v3 & 5 Phong cách giải mã (mặc định bật):** Nhận diện 5 dạng ý định (`QA`, `Giải thích`, `Tóm tắt & Suy luận`, `Viết đoạn văn`, `Viết tiếp câu mở đầu`), **tinh chỉnh & rà soát thủ công riêng từng bộ tham số cho trọn bộ 50 prompt chuẩn `#01..#50`** (`36/50` cấu hình nâng cấp, giữ `Temperature`, `Min-p`, `Top-k`, `Top-p`, `RP` chỉ phạt phần sinh, `No-Repeat N-gram`, `Max New Tokens`, khuôn SFT & `Seed tái lập`, đạt **`50/50 Rep-4 = 0.0000`**, **`39/50` dừng EOS (`37/40` SFT; khóa gọn `8..48` token trên 8 câu viết tiếp chống nhảy bài Wiki)**, **`mean Distinct-2 = 0.9974`** trên checkpoint 20M thật) và tự bật **Best-of-4 Batched Reranking** (`_has_short_phrase_stutter`, lọc nhảy đoạn `\n\n`/cụt câu, lọc câu nhại nghi vấn, phạt boilerplate web lạc đề & thưởng cấu trúc danh sách) khi người dùng gõ câu hỏi mới ngoài tập chuẩn (100% PyTorch tự sinh, Zero-Fabrication). Cho phép chọn nhanh 5 phong cách (*Tự động*, *Chính xác*, *Mượt mà*, *Sáng tạo*, *Thủ công*).
   - Hiển thị **xác suất bước 1, `P(TB)` & bảng xác suất từng token đã sinh** ngay trong Tab 1 (giải thích rõ lý do vì sao Sampling khác với Top-1), cùng Accordion **Cấu hình giải mã thủ công (Nâng cao)** và 4 preset.
2. **Tab 2 — Xác suất Token Tiếp theo (`Top-N`) & Nối chuỗi Top-1:**
   - **Auto-Tune Tab 2 (mặc định bật):** Tự động chuyển sang `Sau SFT + Bọc khuôn SFT` cho câu hỏi hoặc giữ `Trước SFT (Pre-train 20M)` (`T=0.60`) cho câu viết tiếp, chỉ phạt lặp phần đã nối (`RP=1.15`) và chặn 3-gram để bấm **`Nối token Top-1 và phân tích tiếp`** nhiều lần vẫn mượt, không lặp vòng.
   - Giữ chuỗi Token-ID chính xác qua từng bước (khắc phục lỗi mất `\n` cuối dòng), hiển thị **Lịch sử nối Top-1**, hỗ trợ **`Lùi 1 bước (Undo)`**, **`Đặt lại câu gốc (Reset)`**, chú thích ký hiệu `↵`/`·`/`<|endoftext|>`, và cảnh báo chẩn đoán khi dùng `Trước SFT` cho câu hỏi `?`.
3. **Tab 3 — Bản đồ Attention Tiếng Việt:**
   - Chọn từ **53 câu mẫu** (`3` câu kinh điển Tuần 5 + đầy đủ **`50` prompt chuẩn** từ Tab 1), chuyển thẳng từ Tab 1, hoặc tự nhập bất kỳ câu hỏi/đoạn văn nào; biểu đồ tự động vẽ lại tức thì khi đổi câu, đổi mô hình (`Trước/Sau SFT`), bật/tắt khuôn SFT hoặc đổi `(Layer, Head)`.
   - Bấm **`Sinh câu trả lời & Soi Attention`** để mô hình tự sinh câu trả lời thật (qua Auto-Tune v3 / Best-of-4) rồi vẽ ma trận Causal Self-Attention tam giác dưới trên cả **Prompt + Câu trả lời**, kèm bản đồ chuyên môn hóa `48` head và 3 nút nhảy nhanh (`L3·H1` từ ghép $t-1$, `L5·H5` ngữ cảnh xa, `L4·H5` neo BOS).

---

## 9. Tài liệu Đặc tả, Hồ sơ Nộp bài & Khai báo Công cụ AI

### 9.1. Tài liệu & Liên kết Theo dõi Dự án
- **Đặc tả Dữ liệu & SFT (A):** [docs/02_data_spec.md](docs/02_data_spec.md)
- **Đặc tả Mô hình, Huấn luyện, Sampling & Demo (B):** [docs/04_training_spec.md](docs/04_training_spec.md)
- **Nhật ký Thực nghiệm Hợp nhất:** [docs/06_experiment_log.csv](docs/06_experiment_log.csv)
- **Kho Trọng số & Tokenizer Công khai (Hugging Face Hub):** [https://huggingface.co/bach11/mini-gpt-vi](https://huggingface.co/bach11/mini-gpt-vi)
- **Log Huấn luyện & Kết quả Audit Thực nghiệm:** Lưu trữ có cấu trúc trong [docs/06_experiment_log.csv](docs/06_experiment_log.csv) và [results/](results/); chạy `src.train.train_lm` xuất đầy đủ `metrics.csv`, `golden_samples.jsonl`, TensorBoard (`--log_dir`) và W&B (`--wandb`).
- **Hồ sơ Nộp bài Môn học (Báo cáo ACL & Slide Thuyết trình):** Biên soạn theo template ACL tiếng Việt 8 trang trên Overleaf và nộp kèm tệp PDF theo quy định môn học.

### 9.2. Khai báo Minh bạch Công cụ AI
Trong quá trình thực hiện, nhóm có sử dụng trợ lý AI hỗ trợ sinh khung kiểm thử đơn vị (`tests/`), rà soát mã nguồn tĩnh (`ruff`), định dạng biểu đồ/LaTeX, soạn tài liệu hướng dẫn và đóng gói hạ tầng phục vụ suy luận v2 (`serving/`, `web/`, `docker/`). Toàn bộ thiết kế kiến trúc lõi Mini-GPT, quyết định siêu tham số, quy trình xử lý dữ liệu không rò rỉ, chạy thực nghiệm trên GPU T4, kiểm chứng định lượng và phân tích lỗi trong báo cáo đều do các thành viên trực tiếp thực hiện, kiểm tra và làm chủ hoàn toàn.

### 9.3. Tài liệu Tham khảo Chính
- Vaswani et al. (2017). *Attention Is All You Need*. NeurIPS 2017.
- Radford et al. (2019). *Language Models are Unsupervised Multitask Learners* (GPT-2 Pre-LN & Residual Scaling).
- Holtzman et al. (2020). *The Curious Case of Neural Text Degeneration* (Nucleus Top-$p$ Sampling).
- Kaplan et al. (2020). *Scaling Laws for Neural Language Models*.
- Keskar et al. (2019). *CTRL: A Conditional Transformer Language Model for Controllable Generation* (Repetition Penalty).
