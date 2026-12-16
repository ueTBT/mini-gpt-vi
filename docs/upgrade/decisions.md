# Quyết định Data-Driven Giai đoạn 5 (GĐ5 — Conditional Features)

Tài liệu này ghi nhận toàn bộ kết quả đo đạc thực nghiệm bằng script [eval_gd5_triggers.py](../../scripts/eval_gd5_triggers.py) trên checkpoint thật `checkpoints/export_sft` (`mini-gpt-vi-sft`, `classic`, `20,552,064` tham số, `block_size=256`) và tệp dữ liệu thô [gd5_triggers.json](./gd5_triggers.json), từ đó chốt quyết định **Triển khai** hoặc **Không triển khai** cho 6 hạng mục có điều kiện ở GĐ5.

---

## Bảng tổng hợp quyết định

| Hạng mục GĐ5 | Điều kiện kích hoạt bắt buộc | Số liệu đo thực tế | Quyết định |
| :--- | :--- | :--- | :--- |
| **1. Prefix Cache cho System Prompt** | Mô hình thực tế có dùng system prompt cố định VÀ `prefix_prefill_ms / ttft_p50_ms > 20%` | `uses_fixed_system_prompt_in_prod = false`, `tokenizer_has_system_token = false`; tiền tố mặc định `<|user|>\n` chỉ dài `2` token (`7.605 ms` / TTFT `15.568 ms`); kịch bản giả lập system prompt 44 token đạt `26.812 / 29.647 = 90.44%`. | **Không triển khai** |
| **2. Micro-batching nhiều request** | Load test 8 client đồng thời cho thấy chờ hàng đợi là nút thắt chính VÀ prototype tăng throughput `>= 1.5x` | Load test 8 client HTTP (`max_concurrency=2`): `queue_wait_mean = 765.80 ms` vs `compute_mean = 598.31 ms` (**`queue_share_pct = 56.14%`**, `wave_ms = 2205.86 ms`). Prototype left-padded CPU đạt `362.51 tok/s` (`B=8`) vs `97.57 tok/s` tuần tự (**`3.715x`**; `3.879x` khi chạy riêng). Đối chứng E2E HTTP 8 client sau tích hợp: `1071.64 ms`, `156.77 tok/s` (**`2.058x`**, `queue_wait_mean = 0.01 ms`, parity `true`). | **Triển khai (opt-in, mặc định tắt)** |
| **3. Dynamic NTK / YaRN cho RoPE** | Nhu cầu thực tế yêu cầu ngữ cảnh `> 512` token (chỉ áp dụng cho kiến trúc `v2` RoPE) | SFT chính hiện dùng `arch="classic"` (`wpe` cố định `block_size=256`); chưa có checkpoint `v2` 512 cục bộ và chưa phát sinh tác vụ vượt `512` token. | **Không triển khai** |
| **4. ONNX INT8 trong trình duyệt** | Có nhu cầu chạy bản demo offline hoàn toàn không cần backend server | Frontend Vite + Preact chỉ `61.65 kB` JS (`20.88 kB` gzip) kết nối backend FastAPI/Docker; chưa có yêu cầu chạy offline trình duyệt và chưa có nhu cầu tự viết lại tokenizer/sampling bằng TypeScript. | **Không triển khai** |
| **5. Xuất GGUF cho `llama.cpp`** | Thực sự cần chạy suy luận qua hệ sinh thái `llama.cpp` | Kiến trúc hiện tại vận hành trọn vẹn trên PyTorch CPU + Safetensors FP32 / `torchao` INT8 + Docker; không có yêu cầu tích hợp `llama.cpp`. | **Không triển khai** |
| **6. Runtime Rust (`Candle` / `PyO3`)** | Tốc độ CPU hoặc kích thước Docker image vẫn không đạt mục tiêu sau GĐ2 | Tốc độ greedy đơn luồng `141.90 tok/s`, bật micro-batching 8 client đạt `156.77 tok/s` qua HTTP (`362.51–580.39 tok/s` ở lớp model), `/health` p95 `13.98 ms`, image `mini-gpt-vi-api` `1655.63 MiB` (`1.74 GB` trên đĩa, `web` `73.4 MB`). Chi phí bảo trì FFI Rust không xứng đáng với lợi ích bổ sung. | **Không triển khai** |

---

## Chi tiết căn cứ kỹ thuật & Ngưỡng tái kích hoạt

### 1. Prefix Cache cho System Prompt — `Không triển khai`
- **Bằng chứng đo đạc (`gd5_triggers.json`):**
  - Kiểm tra `checkpoints/export_sft/tokenizer.json` và `configs/serving.yaml`: `tokenizer.token_to_id("<|system|>")` là `None`, cấu hình phục vụ và giao diện không chèn system prompt cố định nào ở phía server (`uses_fixed_system_prompt_in_prod = false`).
  - Chuỗi tiền tố dùng chung thực tế trong chế độ SFT mặc định chỉ là `<|user|>\n` (`2` token). Dù phép đo prefill riêng `2` token tốn `7.605 ms` so với `TTFT p50 = 15.568 ms` (`48.85%`) do chi phí khởi chạy kernel cố định trên CPU, việc lưu đệm trạng thái KV của đúng `2` token không giảm được chi phí prefill của phần câu hỏi người dùng thực sự và không thỏa mãn điều kiện tiên quyết "mô hình thực tế có dùng system prompt cố định".
- **Điều kiện tái kích hoạt:** Nếu phiên bản SFT v2 trong tương lai bổ sung `<|system|>` kèm system prompt cố định >= 32 token trong `configs/serving.yaml` (kịch bản giả lập 44 token đo được `26.812 ms / 29.647 ms = 90.44%`), lúc đó triển khai `serving/prefix_cache.py` LRU khóa `(model_id, tuple(prefix_ids))` kèm kiểm chứng parity logits.

### 2. Micro-batching nhiều request — `Triển khai (opt-in, mặc định tắt)`
- **Bằng chứng đo đạc đạt ngưỡng (`gd5_triggers.json`):**
  - **Cửa 1 (Chờ hàng đợi là nút thắt chính):** Khi bắn đồng thời 8 request HTTP `/v1/chat/completions` vào `InferenceEngine` với `max_concurrency=2, max_queue_size=8, max_tokens=24`, trung bình mỗi client mất `765.80 ms` chờ xếp hàng trong `BoundedConcurrencyGate` (`p50 = 597.49 ms`, `p95 = 1597.57 ms`) so với `598.31 ms` thời gian tính toán — chiếm **`56.14%`** tổng độ trễ (`total_8_client_wave_ms = 2205.86 ms`).
  - **Cửa 2 (Prototype tăng tốc >= 1.5x):** Bộ giải mã batch dùng left-padding + per-sample `pos_ids` + causal/pad mask tường minh chạy trên 8 prompt tiếng Việt lệch độ dài (`[15, 18, 20, 28, 21, 21, 23, 25]` token) tăng từ **`97.57 tok/s`** (`batch=1`, StaticKVCache) lên **`247.93 tok/s`** (`B=4`, `2.54x`) và **`362.51 tok/s`** (`B=8`, **`3.715x`**, vượt ngưỡng `1.5x`; ở lượt đo rảnh đạt `580.39 tok/s` / `3.879x`).
- **Kiến trúc triển khai (`serving/microbatch.py`, `serving/engine.py`, `configs/serving.yaml`):**
  - Bổ sung `MicroBatchScheduler` chạy worker gom batch theo cửa sổ cấu hình `micro_batch_window_ms: 15.0` và `micro_batch_max_size: 8` — giữ **mặc định `micro_batch_enabled: false`** để không đổi hành vi đơn luồng và tương thích ngược 100%.
  - Đường batch `len >= 2` hỗ trợ SSE streaming từng token theo thời gian thực qua hàng đợi đầu ra riêng của từng request, hỗ trợ `repetition_penalty`, `no_repeat_ngram_size`, `temperature`/`top_k`/`top_p`/`min_p`, `return_token_probs`, dừng `EOS` lệch bước và hủy `stop_event` tức thì mà không ảnh hưởng các request khác trong batch.
  - **Kết quả E2E HTTP 8 client sau triển khai:** tổng wave giảm từ **`2205.86 ms` xuống `1071.64 ms`**, throughput tăng từ **`76.16 tok/s` lên `156.77 tok/s` (`2.058x`)**, p95 độ trễ client giảm từ `2189.92 ms` xuống `1064.83 ms`, chờ hàng đợi về `0.01 ms`, `coalesced_batches = 2`, giữ `exact_greedy_text_parity = true`.

### 3. Dynamic NTK / YaRN cho RoPE — `Không triển khai`
- Checkpoint phục vụ chính hiện là bản `classic` (`block_size=256`, `Learned Positional Embedding`), hoàn toàn không sử dụng RoPE. Các cấu hình `v2` trong `configs/gpt_20m_modern.yaml` cũng dừng ở `block_size=512` và chưa có checkpoint thực nghiệm vượt 512 token.
- **Điều kiện tái kích hoạt:** Chỉ bật khi hoàn tất train `v2` và phát sinh bài toán dài > 512 token kèm báo cáo đánh giá perplexity tại mốc 768 và 1024.

### 4–5. ONNX INT8 trình duyệt & Xuất GGUF — `Không triển khai`
- Chưa có yêu cầu vận hành demo không backend hoặc chạy qua `llama.cpp`. Triển khai ONNX trong trình duyệt đòi hỏi viết lại hoàn chỉnh BPE decoder + sampling bằng TypeScript và vận chuyển trọng số hàng chục MB xuống client, đi ngược mục tiêu giữ frontend gọn nhẹ (`20.88 kB` JS gzip).

### 6. Runtime Rust (`Candle` / `PyO3`) — `Không triển khai`
- Với PyTorch CPU-only + `StaticKVCache` + Best-of-3 song song (GĐ2) + Micro-batching opt-in (GĐ5), thông lượng đạt `141.90 tok/s` (đơn luồng) và `156.77 tok/s` E2E HTTP dưới tải 8 client, `/health` p95 luôn `< 15 ms`. Image `mini-gpt-vi-api` ở mức `1655.63 MiB` (PyTorch CPU-only + Safetensors + Vite dist), không có chỉ số nào chạm ngưỡng khủng hoảng để cần viết lại engine sang Rust.
