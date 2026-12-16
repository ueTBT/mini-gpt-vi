# GĐ0 — Báo cáo Khảo sát Mã nguồn & Baseline Hệ thống `mini-gpt-vi`

**Nhánh làm việc:** `b/upgrade-gd0-baseline` (tách từ `b/unified-docker-stack` @ `9617a83`, trên gốc PR `#3` `c276865`)  
**Phạm vi GĐ0:** Chỉ đọc mã nguồn, kiểm thử hiện trạng, viết `scripts/benchmark_serving.py` và lập báo cáo baseline. **Không chỉnh sửa mã sản phẩm.**

---

## 1. Môi trường & Trạng thái Hiện trạng

### 1.1 Phần cứng & Phần mềm đo thực tế
| Thành phần | Giá trị thực tế |
| :--- | :--- |
| Hệ điều hành | `Windows-11-10.0.26300-SP0` |
| CPU | `Intel64 Family 6 Model 170 Stepping 4, GenuineIntel` (`14` physical cores / `18` logical threads) |
| RAM hệ thống | `15.61 GB` |
| Python Interpreter | `C:\Users\Admin\miniconda3\python.exe` (`Python 3.13.5`) |
| PyTorch | `2.14.0+cpu` (`cuda_available = False`) |
| Thư viện chính | `numpy 2.3.3`, `tokenizers 0.23.3`, `safetensors 0.8.0`, `fastapi 0.136.1`, `uvicorn 0.46.0`, `httpx 0.28.1`, `psutil 7.2.2`, `pytest 9.1.1` |

### 1.2 Kết quả Kiểm tra Tính toàn vẹn Hiện trạng
- **Ruff (phạm vi Role B + `scripts/benchmark_serving.py`):**
  - Lệnh: `python -m ruff check scripts/benchmark_serving.py app.py src/models/gpt.py src/train/train_lm.py src/train/sample_grid.py serving tests/test_gpt.py tests/test_checkpoint.py tests/test_sampling.py tests/test_app.py tests/test_reproduce_script.py tests/test_v2_system.py`
  - Kết quả: **`All checks passed!`** (`0` lỗi, exit `0`).
- **Ruff toàn kho (`ruff check . --statistics`):**
  - Kết quả: **`227` lỗi** (exit `1`), trong đó `226` lỗi nằm trong tệp của Thành viên A/C (`src/analysis/human_eval.py`: `73`, `src/analysis/plot_results.py`: `44`, `src/train/train_lstm.py`: `21`, `src/eval/generate_eval.py`: `19`, `src/models/ngram_lm.py`: `16`, `src/eval/metrics.py`: `12`, `src/eval/eval_ngram.py`: `10`, `src/models/lstm_lm.py`: `10`, `src/train/sft.py`: `7`, `src/tokenizer/train_bpe.py`: `2`, `src/train/ablation_bpc.py`: `2`, `src/train/sft_data.py`: `2`, `src/train/sft_eval.py`: `2`, `tests/test_sft_masking.py`: `2`, `src/tokenizer/encode_bin.py`: `1`, `tests/test_ablation_and_sft_eval.py`: `1`, `tests/test_data_pipeline.py`: `1`, `tests/test_tokenizer.py`: `1`) và `1` lỗi `F401` (unused `Path` tại `src/tokenizer/bpe.py:5`). Theo `AGENTS.md` (Quy tắc 2), Role B không tự ý sửa tệp thuộc A/C.
- **Pytest (`python -m pytest -q`):**
  - Kết quả: **`86 passed in 64.75s`**, `0` failed, `0` skipped.
- **Docker Compose Validation:**
  - `docker compose config --quiet` -> exit **`0`**.
  - `docker compose -f compose.yaml -f compose.gpu.yaml config --quiet` -> exit **`0`**.
- **Kích thước Docker Images hiện tại (`docker images mini-gpt-vi*`):**

| Repository | Tag | Kích thước (Docker CLI) | Vai trò |
| :--- | :--- | ---: | :--- |
| `mini-gpt-vi-api` | `latest` | `1.66GB` (`1,663,421,232` B / `1586.36 MiB`) | Backend FastAPI CPU |
| `mini-gpt-vi-model-init` | `latest` | `1.66GB` | Init & export `.safetensors` (dùng chung image `Dockerfile.api`) |
| `mini-gpt-vi-lab` | `latest` | `2.24GB` | Gradio 3 Tab (`app.py`) |
| `mini-gpt-vi-verify` | `latest` | `2.28GB` | Runner kiểm thử GĐ0/CI trong Docker |
| `mini-gpt-vi-web` | `latest` | `73.3MB` | Nginx tĩnh + reverse proxy |

---

## 2. Số đo Baseline GĐ0 (`docs/upgrade/baseline_metrics.json`)

**Nguồn trọng số:** `real_checkpoint` — mô hình thật `mini-gpt-vi-sft` (`checkpoints/export_sft/model.safetensors`, kiến trúc `classic` Pre-LN + GELU + Learned PosEmb, `20,552,064` tham số, `block_size=256`, `vocab_size=16384`).  
**Phương pháp đo:** 5 câu prompt tiếng Việt cố định (`qa`, `explanation`, `writing`, `summarization`, `continuation`), `seed=42`, `max_new_tokens=64`, loại 1 lượt warm-up, lặp `5` lần (`n=25` lượt cho Prefill/Greedy, `n=10` lượt trên 2 prompt đầu cho Best-of-3). Thử nghiệm HTTP đồng thời bắn `concurrency=4` luồng SSE (`best_of=1`, `max_concurrency=2`) song song probe `GET /health` mỗi `20ms`.

| Chỉ số | Giá trị đo | Chi tiết / Phân bố |
| :--- | ---: | :--- |
| **Prefill p50 / p95** | **`8.54 ms` / `13.64 ms`** | `min=6.70`, `mean=8.97`, `max=20.03 ms` (`prompt_len` = 15..28 token) |
| **TTFT p50 / p95 (Greedy)** | **`9.47 ms` / `15.30 ms`** | `min=8.02`, `mean=10.60`, `max=22.98 ms` (`stream_chat`) |
| **TPOT p50 / p95 (Greedy)** | **`5.93 ms` / `7.71 ms/tok`** | `min=5.24`, `mean=6.19`, `max=8.51 ms/tok` |
| **Throughput Greedy** | **`159.24 tok/s` (mean)** | `p50=163.25 tok/s`, tổng hợp `164.14 tok/s` trên `1,095` token |
| **Best-of-3 p50 / p95** | **`533.21 ms` / `766.96 ms`** | `min=120.24`, `mean=475.49`, `max=786.82 ms`; effective `81.39 tok/s` (`387` token thắng) |
| **`/health` khi rảnh (Idle)** | **`6.11 ms` / `13.84 ms`** | `n=10`, `min=4.69`, `mean=7.26`, `max=19.04 ms` |
| **`/health` dưới tải HTTP (`concurrency=4`)** | **`11.90 ms` / `14.69 ms`** | `n=36`, `health_errors=0`, `min=8.62`, `mean=12.34`, `max=25.81 ms`; HTTP status `200: 4`; SSE TTFT `p50=161.35 ms`, `p95=870.60 ms` (`max=982.22 ms`) |
| **RAM đỉnh (`Peak RSS`)** | **`453.90 MB`** | Trước nạp engine: `230.25 MB`; sau nạp 2 model `classic`: `402.51 MB` |
| **Docker Image `mini-gpt-vi-api`** | **`1586.36 MiB`** | `1,663,421,232 bytes` (`1.66 GB` theo SI) |

- **Kiểm chứng phụ cờ `--synthetic-weights` & `--compare`:** Chạy `python scripts/benchmark_serving.py --synthetic-weights --repeats 1 --max-new-tokens 16 --skip-http-load --compare docs/upgrade/baseline_metrics.json` với `configs/gpt_20m_modern.yaml` (`arch=modern`, `20,453,760` tham số) -> exit `0`, nhãn tách biệt `synthetic random weights — chỉ đo latency/throughput`, in bảng so sánh `%` chuẩn xác.
- **Lệnh tái chạy sau mỗi giai đoạn:**
  ```bash
  python scripts/benchmark_serving.py --repeats 5 --compare docs/upgrade/baseline_metrics.json
  ```

---

## 3. Trả lời 7 Câu hỏi Kiểm toán (kèm trích dẫn `file:dòng`)

### (1) Vòng lặp inference trong `serving/engine.py` / `serving/api.py` có đang chặn asyncio event loop của FastAPI không?
- **Có điểm nghẽn gián tiếp và chặn trực tiếp khi đóng stream / tokenize:**
  - **Luồng SSE (`/v1/generate`, `/v1/chat/completions`):** Generator đồng bộ của `InferenceEngine` chạy trong `threading.Thread` riêng nối qua `loop.call_soon_threadsafe(queue.put_nowait, ...)` (`serving/api.py:56-91`), nên bản thân bước decode không chạy trên thread của event loop. **Tuy nhiên**, mỗi request SSE tự `spawn` một `threading.Thread(..., daemon=True)` không giới hạn (`serving/api.py:74`) thay vì dùng một `ThreadPoolExecutor` chuyên biệt có giới hạn.
  - **Chặn trực tiếp event loop trong `finally`:** Tại `serving/api.py:91`, `worker.join(timeout=2.0)` là lời gọi đồng bộ chặn **trực tiếp trên asyncio event loop** sau khi generator kết thúc hoặc khi client ngắt kết nối — có thể làm đứng toàn bộ event loop tối đa 2 giây mỗi lượt hủy/kết thúc!
  - **Chặn nhẹ đồng bộ trước khi sinh:** `eng.encode_prompt_for_completion` (`serving/api.py:221`) và `eng.encode_chat_prompt` (`serving/api.py:332`) gọi `tokenizer.encode(...)` đồng bộ trực tiếp bên trong hàm `async def`.
  - **Tranh chấp threadpool mặc định với `/health`:** Route không streaming dùng `await asyncio.to_thread(...)` (`serving/api.py:232,343`) dùng chung default executor của AnyIO; trong khi **`GET /health` (`serving/api.py:187-190`) và `POST /v1/inspect/next-tokens` (`serving/api.py:440-441`) đều khai báo `def` đồng bộ**, khiến `/health` cũng phải xếp hàng vào chung AnyIO worker threadpool với inference non-stream và `inspect_next_tokens`!
  - **Giải trình số đo GĐ0:** Trên bài đo `concurrency=4, best_of=1`, `GET /health` chỉ tăng nhẹ từ `p50=6.11 ms` (idle) lên `11.90 ms` vì cả 4 client đều dùng `stream=True` (chạy qua `threading.Thread` riêng thay vì chiếm hết default executor) và `CPU 18 threads` còn dư năng lực. Dù vậy, khi có tải non-stream/`inspect` đồng thời hoặc khi client SSE ngắt ngang (`worker.join`), default threadpool và event loop vẫn có nguy cơ nghẽn -> **GĐ1.1** cần chuyển `/health` sang `async def` thuần và đưa toàn bộ inference vào `ThreadPoolExecutor` riêng.

### (2) Khi client ngắt kết nối SSE giữa chừng, server có phát hiện và dừng bước decode ngay lập tức không?
- **Chưa trọn vẹn — có 3 lỗ hổng:**
  1. **Không chủ động kiểm tra `request.is_disconnected()`:** `_bridge_sync_stream` (`serving/api.py:56-91`) không nhận `Request` và không theo dõi `await request.is_disconnected()`. Nó chỉ phát hiện ngắt kết nối **thụ động** khi Starlette/Uvicorn ném cancellation lúc `yield` chunk kế tiếp tại `serving/api.py:87`, rồi mới bật `stop_event.set()` ở `serving/api.py:90`.
  2. **Nhánh `best_of=1` có dừng theo bước, NHƯNG nhánh `best_of > 1` hoàn toàn bỏ qua hủy:** `model.generate_stream(...)` kiểm tra `stop_event.is_set()` đầu mỗi bước (`src/models/gpt.py:1173-1174`) và `serving/engine.py:434-436` dừng vòng lặp. Ngược lại, khi `best_of > 1` (`serving/engine.py:450-465`), engine gọi `model.generate(...)` (`src/models/gpt.py:994-1129`) — hàm này **không nhận tham số `stop_event`**. Vì vậy nếu client hủy giữa chừng trong lúc `best_of=3`, GPU/CPU vẫn chạy cạn đủ `max_new_tokens` trước khi vòng phát lại kết quả kiểm tra `stop_event` tại `serving/engine.py:494`.
  3. **Treo event loop khi hủy:** Như đã nêu ở (1), `worker.join(timeout=2.0)` (`serving/api.py:91`) chặn event loop trong khi đợi luồng decode dừng.

### (3) Khi `Semaphore` đã đầy, request mới đang chờ vô hạn, bị treo hay trả lỗi gì?
- **Chờ trong worker không giới hạn kích thước hàng đợi tối đa `max_queue_size`, tối đa `acquire_timeout_sec=15.0s`, sau đó trả sai mã/giao thức:**
  - `serving/engine.py:238-239,401-405,700-702` sử dụng `self._semaphore.acquire(timeout=self._acquire_timeout_sec)` (mặc định `max_concurrency=2`, `acquire_timeout_sec=15.0` tại `configs/serving.yaml:4-5`).
  - Không có biến đếm hoặc trần hàng đợi `max_queue_size`: nếu 100 request tới cùng lúc, cả 100 luồng/coroutine đều được tạo và bị block tối đa `15s` chờ `Semaphore` (không từ chối sớm fail-fast).
  - **Khi hết timeout:**
    - Ở route non-stream (`/v1/generate`, `/v1/chat/completions`, `/v1/inspect/next-tokens`), `ConcurrencyLimitError` bị bắt và trả HTTP **`429`** (`serving/api.py:242-243,353-354,462-463`), **không có header `Retry-After`** và không phải `503 Service Unavailable`.
    - **Lỗi ẩn ở route SSE (`stream=True`):** `_bridge_sync_stream` trả `StreamingResponse` (HTTP `200 text/event-stream`) ngay lập tức tại `serving/api.py:307-311` và `434-438`, còn `_semaphore.acquire()` chỉ chạy bên trong `_worker` (`serving/engine.py:401` <- `serving/api.py:67`). Khi hết timeout 15s, `ConcurrencyLimitError` rơi vào `except Exception:` (`serving/api.py:69-70`) và bị đẩy ra dưới dạng chunk SSE JSON trên **HTTP `200 OK`** (`serving/api.py:81-84`) thay vì trả HTTP `503` từ chối kết nối!

### (4) KV-Cache đang được cấp phát/nối như thế nào, và khi tổng độ dài vượt `block_size` thì xử lý ra sao?
- **Cấp phát động bằng nối tensor (`torch.cat`) mỗi bước:**
  - Trong `CausalSelfAttention.forward` (`src/models/gpt.py:316-322`), mỗi bước decode tạo K/V mới cho toàn bộ độ dài quá khứ bằng `k = torch.cat((past_k, k), dim=2)` và `v = torch.cat((past_v, v), dim=2)`, sinh mới cấp phát ở mọi tầng tại mọi token (`O(T^2)` cấp phát bộ nhớ và sao chép).
- **Xử lý khi vượt `block_size`:**
  - `GPT._forward_decode_step` (`src/models/gpt.py:902-924`) kiểm tra `if use_cache and seq.size(1) <= self.config.block_size:` (`src/models/gpt.py:909`).
  - Ngay khi `seq.size(1) > block_size`, code **hủy toàn bộ KV-Cache** (`return logits, None` tại `src/models/gpt.py:924`) và chuyển sang tính lại full forward trên cửa sổ trượt `seq[:, -self.config.block_size:]` ở mọi token kế tiếp (`src/models/gpt.py:920-923`). Cách này bảo toàn chính xác toán học so với `use_cache=False`, nhưng đánh mất toàn bộ tăng tốc của KV-Cache sau mốc `block_size`. (Ngoài ra nếu gọi thẳng `CausalSelfAttention.forward` với `past_len + T > block_size` sẽ ném `ValueError` tại `src/models/gpt.py:304-307`.)

### (5) `serving/autotune.py` (Best-of-3) và `tests/test_app.py` / `app.py` (Best-of-4) là cùng một logic hay hai bản triển khai tách biệt?
- **Là hai bản triển khai tách biệt nhưng trùng lặp nhiều logic lõi:**
  - **Bản 1 — API Serving (`serving/autotune.py:1-339`, dùng ở `serving/engine.py:450-491`):** Chứa `AutoTuneProfile`, `recommend_autotune` (phân loại ngữ nghĩa theo từ khóa, mặc định `best_of=3` ở UI/API), `_has_short_phrase_stutter` (`serving/autotune.py:260-267`, kiểm tra lặp bigram/trigram/4-gram liên tiếp), và `score_candidate` (`serving/autotune.py:270-339`) — bổ sung phạt cụm từ Alpaca (`_ALPACA_FILLER_CUES`, `serving/autotune.py:82-90`) và dấu backtick/nháy đơn lẻ (`serving/autotune.py:315-318`), thưởng `novel_ratio` + `topic_stems` + `stopped_by_eos`.
  - **Bản 2 — Gradio Lab (`app.py:260-605`, Best-of-4 gọi tại `app.py:1595-1667`, test tại `tests/test_app.py:823-1169`):** Ngoài phân loại ngữ nghĩa, `app.py:275-294` có bảng tra cứu riêng `PROMPT_TUNED_PROFILES` (`#01..#50` từ `eval_prompts.json`), phong cách `STYLE_PRECISE` (`app.py:608+`), hàm `_has_short_phrase_stutter` riêng (`app.py:354-368`, cửa sổ 6–12 từ), và `score_generated_candidate` (`app.py:398-502`) có tính thêm `evaluate_generated_texts` (`distinct_1`, `distinct_2`, `rep_4`), lọc trộn chữ hoa giữa từ (`app.py:430`) và **chạy thêm 1 forward toàn chuỗi (`app.py:1615`) để lấy `avg_prob_pct`** truyền vào điểm số (`tests/test_app.py:914-1169` kiểm chứng trực tiếp signature và các ca chấm điểm này).
  - **Khuyến nghị GĐ1.7:** Trích xuất bộ luật chấm điểm/phân loại lõi (CJK, stutter, boilerplate, Alpaca filler, novel_ratio, EOS bonus, cues) về module dùng chung (VD `serving/autotune.py` hoặc `src/models/autotune_core.py`) và giữ adapter tương thích cho `score_generated_candidate` của `app.py` (50-prompt table + `avg_prob_pct`) để không làm gãy 2 test lớn trong `tests/test_app.py`.

### (6) `gpt_20m_modern` đã có kết quả train và đánh giá chính thức trong `results/` hoặc `docs/06_experiment_log.csv` chưa?
- **Chưa.** Bằng chứng kiểm chứng trực tiếp:
  - `docs/06_experiment_log.csv:1-28` có `27` lượt chạy (`ngram_3_kneser_ney`, `lstm_2layer_12m`, 8 mốc Scaling Law `classic` `1.3M..46M`, `gpt_20m_main_2ep`, `gpt_27m_2ep`, `gpt_20m_sft_3ep`, 12 lượt micro-ablation `3M` đa seed, 2 pilot vocab `8k/16k`) — **không có bất kỳ dòng nào** dùng `configs/gpt_20m_modern.yaml` hay `arch=modern`.
  - Thư mục `results/` chỉ chứa kết quả của `ngram_3`, `lstm`, `gpt` (`classic`), `gpt_sft`, `week4_*`, `audit_item*` — **chưa có tệp kết quả `modern`**.
  - Lưu ý quan trọng cho **GĐ3.1**: `configs/gpt_20m_modern.yaml:10` đặt `block_size: 512` (trong khi `configs/gpt_20m.yaml:8` là `block_size: 256`), `n_params ≈ 20,453,760`. Cần cả 1 lượt chạy đối chứng ở `block_size=256` và 1 lượt ở `block_size=512` trên Kaggle T4 để so sánh công bằng với v1.
  - Lưu ý cho **GĐ3.3**: Trong `results/gpt_results.json:2633-2686`, `gpt_20m_main_2ep` kết thúc epoch 2 tại step `6720` với `val_loss` giảm từ `3.243739` (`step 6700`) xuống `3.241512` (`step 6720`, `ppl 25.572`), cho thấy đường cong val loss mới đi gần bình nguyên nhưng vẫn còn dư địa giảm nhẹ (xem xét resume 1 epoch nữa nếu ngân sách T4 cho phép).

### (7) `docker/Dockerfile.api` hiện cài PyTorch bản CPU-only hay đang kéo kèm gói CUDA thừa, và những dependency nặng nào có thể cắt gọn?
- **Đã cài PyTorch bản CPU-only, không kéo CUDA thừa:** `docker/Dockerfile.api:12-13` dùng `pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.1.0"`. Image runtime `mini-gpt-vi-api` hiện chiếm **`1.66GB` (`1586.36 MiB`)**.
- **Thành phần có thể cắt gọn để giảm dung lượng ở GĐ1/GĐ2:**
  1. `numpy>=1.24.0` (`docker/Dockerfile.api:16`): **không được import** trong bất kỳ file nào thuộc `serving/`, `src/models/gpt.py`, hay `src/tokenizer/bpe.py` (chỉ có `pyproject.toml` khai báo ở mức gốc).
  2. `uvicorn[standard]>=0.30.0` (`docker/Dockerfile.api:22`): kéo kèm `watchfiles`, `websockets`, `python-dotenv`, `PyYAML` dư thừa trong production; có thể thay bằng `"uvicorn>=0.30.0"` + `"httptools"`/`"uvloop"` (hoặc thuần `uvicorn`).
  3. Trong builder `/opt/venv`: dọn `*.pyc` / `__pycache__` dư, thư mục `torch/test`, `torch/include`, `pip`/`setuptools` nếu không cần lúc runtime.
- **Lỗi ẩn tìm thấy ở `compose.gpu.yaml`:** `compose.gpu.yaml:4` đặt `MINIGPT_DEVICE: cuda`, nhưng `docker/Dockerfile.api:13` khóa cứng wheel CPU và `_resolve_device` (`serving/engine.py:110-114`) trả nguyên `"cuda"` không kiểm tra `torch.cuda.is_available()`. Khi chạy `docker compose -f compose.yaml -f compose.gpu.yaml up`, service `api` sẽ fail do `PyTorch` không biên dịch CUDA -> cần bổ sung build-arg `TORCH_INDEX_URL` cho bản GPU và fallback/cảnh báo rõ.

---

## 4. Sai lệch giữa `<boi_canh>` / `<giai_doan>` và Mã thực tế

| Chủ đề | Mô tả trong `<boi_canh>` / `<giai_doan>` | Thực tế kiểm chứng trong mã nguồn |
| :--- | :--- | :--- |
| **Số lượng unit test** | `"85 test tự động"` | Hiện có **`86` test** pass (`pytest -q`), nhờ bổ sung `test_docker_tasks_verify_and_fastpath` tại `tests/test_v2_system.py` trên gốc `b/unified-docker-stack`. |
| **Kiến trúc Docker stack** | Nêu chủ yếu `serving/`, `web/`, `docker/` | Hiện có stack **5 service** trong `compose.yaml` (`model-init`, `verify`, `api`, `lab`, `web`) kèm `serving/docker_tasks.py`, `docker/Dockerfile.verify`, `web/dashboard.html`, `web/dashboard.js`. |
| **`GPTConfig.use_sdpa`** | Coi là chuẩn cho v2 | `src/models/gpt.py:80` đặt **`use_sdpa: bool = True` mặc định cho cả v1 (`classic`) lẫn v2 (`modern`)**. |
| **`min_p` sampling** | Đề xuất bổ sung ở GĐ3.5 (và giữ tắt ở GĐ2) | **Đã cài đặt sẵn** trong `src/models/gpt.py:674,776-784,1004,1142` (mặc định `None` = tắt) và đang được bật trong `serving/autotune.py` / `app.py`. |
| **Luồng `best_of` trong `serving`** | Kịch bản GĐ2.3 mô tả đối chứng với tuần tự | `serving/engine.py:451-452` đã gộp batch `idx.expand(n_cand, -1)` (nhưng vẫn chạy `n_cand` bản sao prefill thay vì share prefill 1 lần, dùng chung 1 bộ tham số sampling và thiếu `stop_event`). |
| **Độ sạch Lint (`ruff`)** | Mong đợi `ruff check .` sạch sau mỗi giai đoạn | `ruff check .` hiện báo **`227` lỗi** (`226` lỗi nằm trong mã đồng đội A/C, `1` `F401` trong `src/tokenizer/bpe.py:5`). Mã Role B + `serving/` sạch `0` lỗi (khớp đúng bước CI `.github/workflows/ci.yml:27`). |
| **Nhánh Git & CI Trigger** | `<cau_hinh>` gợi ý `upgrade/gd0-baseline` | `d:\MINI_GPT\AGENTS.md` và `.github/workflows/ci.yml:5` dùng `b/**`; theo xác nhận của người dùng, dùng quy ước `b/upgrade-gd<N>-...`. |
| **File test & CI trỏ `web/app.js`** | Dự kiến GĐ4 chuyển sang TS + Vite + Preact | Hai chỗ kiểm tra cứng `app.js`: `.github/workflows/ci.yml:35` (`node --check web/app.js`) và `tests/test_v2_system.py:416,419` (`app.js?v=2.3`, `GET /app.js`) — cần xin phép cập nhật khi vào GĐ4. |

---

## 5. Kế hoạch Tệp Dự kiến & Rủi ro cho GĐ1–GĐ5

- **GĐ1 (`b/upgrade-gd1-serving` — Độ bền Serving):**
  - Tệp dự kiến sửa/tạo: `configs/serving.yaml` (`max_queue_size`, `queue_timeout_s`, `max_prompt_tokens`, `max_output_tokens`), `serving/engine.py` (`ThreadPoolExecutor` chuyên biệt, queue có giới hạn + `queue_timeout_s`, kiểm tra `stop_event` kể cả nhánh `best_of > 1`), `serving/api.py` (`async def health`, hủy qua `request.is_disconnected()`, không chặn event loop ở `finally`, trả HTTP `503` + `Retry-After` trước khi mở SSE stream khi quá tải/đầy hàng đợi, `/metrics` Prometheus), `serving/schemas.py`, `serving/metrics.py` (mới), `serving/autotune.py` + `app.py` (thống nhất lõi chấm điểm + cờ tắt), `docker/nginx.conf` (`limit_req_zone` + `limit_req_status 429;` + chặn công khai `location = /metrics { return 403; }`), `docker/Dockerfile.api` (tỉa dependency an toàn + `ARG TORCH_INDEX_URL`), `tests/test_v2_system.py` / `tests/test_serving_resilience.py`.
  - Rủi ro chính: Test cũ trong `tests/test_app.py` phụ thuộc chặt chữ ký `score_generated_candidate` và `Best-of-4`; thay đổi lỗi quá tải từ `429` sang `503` + `Retry-After` cần rà xem test nào đang kỳ vọng `429`.

- **GĐ2 (`b/upgrade-gd2-inference` — Tối ưu Suy luận):**
  - Tệp dự kiến sửa/tạo: `src/models/gpt.py` (Static KV-Cache tùy chọn khi `eval`/`inference_mode` với `cache_pos`, giữ parity `<= 1e-5` và giữ hành vi sliding window sau `block_size`; share prefill `1` lần cho `best_of > 1`; cờ `torch.compile`), `serving/engine.py`, `scripts/quantize_int8.py` (tùy chọn `torchao` INT8 / fallback ONNX Runtime nếu cần trên CPU PyTorch 2.14 + Python 3.13 — cần kiểm chứng tương thích `torchao` trước khi viết), `tests/test_kv_cache_static.py`, `docs/upgrade/02_inference.md`.
  - Rủi ro chính: PyTorch `2.14.0+cpu` trên Python `3.13.5` Windows có thể chưa hỗ trợ tốt `torch.compile(mode="reduce-overhead")` hoặc `torchao` — cần benchmark định lượng trước khi bật, nếu hồi quy hoặc thiếu backend ổn định sẽ giữ tắt theo nguyên tắc GĐ2.2/GĐ2.4.

- **GĐ3 (`b/upgrade-gd3-modeling` — Chất lượng Mô hình & Kaggle Runbook):**
  - Tệp dự kiến sửa/tạo: `configs/gpt_20m_modern_t256.yaml` (đối chứng công bằng cùng `block_size=256` với v1), `src/models/gpt.py` (cờ mặc định tắt: `qk_norm`, `n_kv_heads` cho GQA, Muon optimizer experiment), `src/train/train_lm.py`, `notebooks/kaggle_runner.ipynb`, `docs/upgrade/kaggle_runbook.md`, `tests/test_gpt.py`. (Mục 3.6 ORPO chỉ triển khai sau khi người dùng duyệt nguồn cặp dữ liệu `(chosen, rejected)` sạch leakage khỏi `src/eval/eval_prompts.json`).

- **GĐ4 (`b/upgrade-gd4-frontend` — Frontend TypeScript + Vite + Preact):**
  - Đọc kỹ `src/analysis/human_eval.py:37-71` (schema xuất JSON `{"samples": [{"id", "category", "prompt", "generated_text"}]}` tương thích lệnh `prepare` của `human_eval.py`!) trước khi triển khai GĐ4.7.
  - Tạo dự án Vite + Preact + `tsconfig.json` (`"strict": true`) trong `web/`, script sinh OpenAPI TypeScript (`serving/export_openapi.py` + `openapi-typescript`), endpoint backend `POST /v1/inspect/attention` & `prefix_token_ids`, nâng cấp `docker/Dockerfile.web` multi-stage Node -> Nginx `nginxinc/nginx-unprivileged`, xin phép cập nhật `tests/test_v2_system.py:416,419` và `.github/workflows/ci.yml:35`.

- **GĐ5 (`b/upgrade-gd5-conditional` — Hạng mục có điều kiện):**
  - Chỉ mở khóa khi số liệu đo từ GĐ1–GĐ4 đạt điều kiện kích hoạt (`Prefill > 20% TTFT`, load test 8 client tăng throughput `>= 1.5x`, v.v.); mọi hạng mục không đạt ngưỡng ghi quyết định `"Không triển khai"` vào `docs/upgrade/decisions.md`.
