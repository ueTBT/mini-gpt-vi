# GĐ1 — Báo cáo Độ đúng & Độ bền Serving (`b/upgrade-gd1-serving`)

**Nhánh làm việc:** `b/upgrade-gd1-serving` (tách từ `b/upgrade-gd0-baseline` @ `81c77cc`)  
**Dữ liệu benchmark đối chứng:** [gd1_metrics.json](file:///d:/MINI_GPT/mini-gpt-vi/docs/upgrade/gd1_metrics.json) vs [baseline_metrics.json](file:///d:/MINI_GPT/mini-gpt-vi/docs/upgrade/baseline_metrics.json)

---

## 1. Tổng quan Thay đổi theo Từng Mục (1.1 – 1.7)

| Mục | Giải pháp triển khai | Tệp liên quan |
| :--- | :--- | :--- |
| **1.1 Tách inference khỏi event loop** | Tạo `ThreadPoolExecutor(max_workers=max_concurrency, thread_name_prefix="minigpt-infer")` riêng trong `InferenceEngine`; chuyển `GET /health`, `GET /v1/models`, `POST /v1/autotune`, `GET /metrics` sang `async def`; toàn bộ non-stream và worker SSE chạy qua `loop.run_in_executor(eng.executor, ...)` (không dùng default AnyIO executor). | [engine.py](file:///d:/MINI_GPT/mini-gpt-vi/serving/engine.py), [api.py](file:///d:/MINI_GPT/mini-gpt-vi/serving/api.py) |
| **1.2 Hủy sinh sạch khi ngắt SSE** | Bổ sung `stop_event: threading.Event \| None = None` vào `GPT.generate` (phủ cả `best_of > 1`); `_bridge_sync_stream` theo dõi `await request.is_disconnected()` trong chu kỳ `0.05s`, bật `stop_event.set()` ở `finally` **không chặn** (loại bỏ `worker.join(timeout=2.0)`). | [gpt.py](file:///d:/MINI_GPT/mini-gpt-vi/src/models/gpt.py), [engine.py](file:///d:/MINI_GPT/mini-gpt-vi/serving/engine.py), [api.py](file:///d:/MINI_GPT/mini-gpt-vi/serving/api.py) |
| **1.3 Hàng đợi giới hạn & 503** | Thay `threading.Semaphore` không trần bằng `BoundedConcurrencyGate` có `max_queue_size=8`, `queue_timeout_s=15.0`, `retry_after_sec=2` và cơ chế chuyển giao async FIFO chống rò rỉ slot. Xin slot **trước khi mở `StreamingResponse`** -> đầy queue hoặc hết timeout trả HTTP `503 Service Unavailable` + header `Retry-After` cho cả stream lẫn non-stream. | [serving.yaml](file:///d:/MINI_GPT/mini-gpt-vi/configs/serving.yaml), [engine.py](file:///d:/MINI_GPT/mini-gpt-vi/serving/engine.py), [api.py](file:///d:/MINI_GPT/mini-gpt-vi/serving/api.py) |
| **1.4 Trần `max_tokens` & độ dài prompt** | Đọc `max_output_tokens=256`, `max_prompt_chars=4096`, `max_prompt_tokens=1024` từ `configs/serving.yaml` + env override; xác thực sớm qua `validate_output_tokens`, `encode_prompt_for_completion`, `encode_chat_prompt` và `prepare_inspect_inputs` (`422` khi vượt trần; giữ cắt lịch sử `prompt_truncated=True` khi dài hơn `block_size` nhưng `<= max_prompt_tokens`). | [serving.yaml](file:///d:/MINI_GPT/mini-gpt-vi/configs/serving.yaml), [engine.py](file:///d:/MINI_GPT/mini-gpt-vi/serving/engine.py), [api.py](file:///d:/MINI_GPT/mini-gpt-vi/serving/api.py) |
| **1.5 Rate limit IP ở Nginx** | Bổ sung `limit_req_zone $binary_remote_addr zone=api_rate:10m rate=10r/s;` và `limit_req zone=api_rate burst=20 nodelay;` + `limit_req_status 429;` cho `location /v1/`; giữ nguyên `proxy_buffering off;` cho SSE. | [nginx.conf](file:///d:/MINI_GPT/mini-gpt-vi/docker/nginx.conf) |
| **1.6 Endpoint `/metrics` Prometheus** | Thêm `MetricsRegistry` nội bộ (0 dependency mới) xuất `ttft_seconds`, `tpot_seconds`, `tokens_per_second`, `queue_depth`, `active_requests`, `requests_total`, `requests_rejected_total`; nhãn dùng allowlist (không bao giờ chứa prompt). Nginx chặn public `location ^~ /metrics { return 403; }`. | [metrics.py](file:///d:/MINI_GPT/mini-gpt-vi/serving/metrics.py), [api.py](file:///d:/MINI_GPT/mini-gpt-vi/serving/api.py), [nginx.conf](file:///d:/MINI_GPT/mini-gpt-vi/docker/nginx.conf) |
| **1.7 Thống nhất chấm điểm Auto-Tune** | Trích xuất `extract_words`, `has_adjacent_word_repeat`, `has_short_phrase_stutter` và `score_vietnamese_candidate` về `serving/autotune.py`; `app.py` gọi lại lõi chung này (bỏ ~190 dòng trùng lặp, giữ nguyên tương thích `tests/test_app.py`). Bổ sung cờ tắt toàn cục `auto_tune_enabled` (`MINIGPT_AUTO_TUNE_ENABLED`) giúp phân biệt rõ chế độ bật/tắt auto-tune ở `/v1/generate` và `/v1/chat/completions`. | [autotune.py](file:///d:/MINI_GPT/mini-gpt-vi/serving/autotune.py), [app.py](file:///d:/MINI_GPT/mini-gpt-vi/app.py), [serving.yaml](file:///d:/MINI_GPT/mini-gpt-vi/configs/serving.yaml) |
| **Phụ trợ Docker GPU/CPU** | Bổ sung `ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu` trong `Dockerfile.api` và truyền `TORCH_INDEX_URL` từ `compose.gpu.yaml` để tránh lỗi build CPU-only khi bật GPU; `_resolve_device` báo lỗi rõ ràng nếu đặt `MINIGPT_DEVICE=cuda` trên bản CPU. | [Dockerfile.api](file:///d:/MINI_GPT/mini-gpt-vi/docker/Dockerfile.api), [compose.gpu.yaml](file:///d:/MINI_GPT/mini-gpt-vi/compose.gpu.yaml), [engine.py](file:///d:/MINI_GPT/mini-gpt-vi/serving/engine.py) |

---

## 2. Kết quả Kiểm chứng Tự động & Docker Smoke

- **Ruff (Role B + `serving/` + `scripts/benchmark_serving.py` + `tests/test_serving_resilience.py`):** `All checks passed!` (exit `0`).
- **Pytest toàn bộ suite:** `95 passed in 64.30s` (`86` test gốc không đổi + `9` test mới trong [test_serving_resilience.py](file:///d:/MINI_GPT/mini-gpt-vi/tests/test_serving_resilience.py)):
  - `test_health_p95_under_heavy_concurrent_load`: `/health` p95 `< 100 ms`, `0` lỗi.
  - `test_sse_disconnect_stops_decode_within_one_step_and_releases_slot[1]` & `[3]`: hủy giữa chừng dừng vòng decode sớm cả ở `best_of=1` lẫn `best_of=3`, `active_requests == 0`.
  - `test_bounded_queue_full_and_timeout_return_503_with_retry_after`: cả SSE và non-stream trả `503` + `Retry-After: 3` khi đầy hàng đợi hoặc hết timeout, không rò rỉ slot.
  - `test_hard_limits_max_tokens_and_prompt_length`: trả `422` cho mọi ca vượt `max_output_tokens`, `max_prompt_chars`, `max_prompt_tokens`.
  - `test_prometheus_metrics_endpoint_and_no_prompt_leakage`: `/metrics` xuất đủ metric chuẩn Prometheus và không lộ chuỗi prompt.
  - `test_unified_autotune_scoring_consistency_and_disable_flag`: đồng nhất thứ tự xếp hạng API/Gradio và tôn trọng `auto_tune_enabled=False`.
- **Docker Compose & Container Smoke (`API_PORT=8001 WEB_PORT=8081`):**
  - `docker compose config --quiet` -> exit `0`
  - `docker compose -f compose.yaml -f compose.gpu.yaml config --quiet` -> exit `0`
  - `docker compose exec -T web nginx -t` -> `syntax is ok`, `test is successful`
  - Non-root user check: `mini-gpt-vi-api` chạy bằng `uid=1000(appuser)`, `mini-gpt-vi-web` chạy bằng `uid=101(nginx)`
  - HTTP smoke check:
    - `GET http://127.0.0.1:8001/health` -> `200` (`models_loaded: ["mini-gpt-vi-sft", "mini-gpt-vi-pretrain"]`)
    - `GET http://127.0.0.1:8001/metrics` -> `200` (có `queue_depth`, `active_requests`)
    - `GET http://127.0.0.1:8081/metrics` (qua Nginx công khai) -> `403 Forbidden`

---

## 3. Đối chiếu Hiệu năng Trước vs Sau (`real_checkpoint`)

Chạy bởi `python scripts/benchmark_serving.py --repeats 5 --compare docs/upgrade/baseline_metrics.json --output-json docs/upgrade/gd1_metrics.json` trên cùng phần cứng (`Intel64 Family 6 Model 170 Stepping 4`, `18 threads`, `15.61 GB RAM`, `mini-gpt-vi-sft`, `20,552,064` params, `seed=42`, `5` repeats):

| Chỉ số | Trước (GĐ0 Baseline) | Sau (GĐ1) | Chênh lệch | Đơn vị |
| :--- | ---: | ---: | ---: | :--- |
| Prefill p50 | `8.54` | `9.53` | `+11.6%` | ms |
| Prefill p95 | `13.64` | `26.77` | `+96.3%` | ms |
| TTFT p50 (Greedy) | `9.47` | `10.09` | `+6.5%` | ms |
| TTFT p95 (Greedy) | `15.30` | `14.07` | `-8.0%` | ms |
| TPOT p50 (Greedy) | `5.93` | `5.88` | `-0.8%` | ms/tok |
| TPOT p95 (Greedy) | `7.71` | `7.19` | `-6.7%` | ms/tok |
| Throughput Mean (Greedy) | `159.24` | `163.22` | `+2.5%` | tok/s |
| Best-of-3 p50 | `533.21` | `527.18` | `-1.1%` | ms |
| Best-of-3 p95 | `766.96` | `763.16` | `-0.5%` | ms |
| `/health` p50 under load | `11.90` | **`10.86`** | **`-8.7%`** | ms |
| `/health` p95 under load | `14.69` | **`13.51`** | **`-8.0%`** | ms |
| Peak RSS RAM | `453.90` | `449.12` | `-1.1%` | MB |
| Docker API Image | `1586.36` | `1654.94` | `+4.3%` | MiB |

*Ghi chú trung thực:*
- `/health` p95 dưới tải HTTP đạt `13.51 ms` (tốt hơn nhiều so với ngưỡng `< 100 ms`); bài test tải trong `tests/test_serving_resilience.py` mô phỏng 6 request song song chậm trên executor vẫn giữ `/health` p95 `< 100 ms`.
- Dung lượng Docker `mini-gpt-vi-api` tăng `+68.58 MiB` (`+4.3%`) không đến từ mã GĐ1 mà do trong `docker/Dockerfile.api` dùng `"torch>=2.1.0"` không ghim phiên bản cứng, nên lượt build mới kéo `torch-2.16.0+cpu` / `fastapi-0.168.1` thay cho bản cũ trong image trước. Việc ghim phiên bản và tỉa dependency sẽ xử lý gọn ở GĐ2/GĐ5.
