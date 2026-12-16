# Báo cáo Giai đoạn 4 (GĐ4) — Nâng cấp Frontend TypeScript + Vite + Preact & Đồng bộ Schema (`b/upgrade-gd4-frontend`)

## 1. Tóm tắt
Giai đoạn 4 chuyển toàn bộ giao diện người dùng tại `web/` sang **TypeScript (`strict: true`) + Vite `7.3.8` + Preact `10.29.8`** mà vẫn giữ nguyên vai trò phòng thí nghiệm chuyên sâu của Gradio (`app.py`) và giữ sạch tương thích ngược mọi endpoint OpenAI-style (`/v1/chat/completions`, `/v1/generate`, `/v1/autotune`, `/health`). Backend bổ sung trường `prefix_token_ids` cho Interactive Token Steering, trả xác suất Top-N theo từng bước token (`return_token_probs`, `top_logprobs`), thông tin nhánh thắng Auto-Tune (`best_of_winner`) và endpoint soi bản đồ chú ý `POST /v1/inspect/attention` không phụ thuộc `matplotlib`. Toàn bộ schema API & SSE chunk được sinh kiểm chứng 100% qua `web/openapi.json` -> `openapi-typescript`, build thành công không cảnh báo và đã smoke test trực tiếp trên stack Docker đa tầng (`api`, `lab`, `verify`, `web`).

---

## 2. Chi tiết triển khai theo mục 4.1 – 4.8

| Mục | Tệp chính | Nội dung kỹ thuật |
| :--- | :--- | :--- |
| **4.1 Stack TS + Vite + Preact & Docker multi-stage** | `web/package.json`, `web/tsconfig.json`, `web/vite.config.ts`, `docker/Dockerfile.web`, `docker/Dockerfile.api`, `.github/workflows/ci.yml` | Gỡ bỏ `web/app.js` và `web/styles.css` kiểu thủ công; chuyển dashboard sang `web/public/dashboard.{html,js,css}`; loại bỏ hoàn toàn CDN Google Fonts ở `web/index.html` và `web/public/dashboard.html`. `docker/Dockerfile.web` dùng stage `node:22-alpine` build `dist/` -> stage `nginxinc/nginx-unprivileged:1.27.4-alpine` chạy dưới `uid=101(nginx)` (`73.4MB`). |
| **4.2 Đồng bộ schema OpenAPI + SSE** | `serving/export_openapi.py`, `serving/schemas.py`, `serving/api.py`, `web/openapi.json`, `web/src/api/schema.d.ts` | Xuất schema trực tiếp từ `create_app(...).openapi()` không cần mở server; đăng ký tường minh `ChatCompletionChunk`, `TextCompletionChunk`, `AttentionInspectResponse` vào `components.schemas`. CI kiểm tra đồng bộ Python (`export_openapi.py --check`) lẫn TypeScript (`openapi-typescript ... --check`). |
| **4.3 Interactive Token Steering** | `src/models/gpt.py`, `serving/engine.py`, `web/src/components/InspectDrawer.tsx`, `ChatView.tsx` | Bổ sung `GPT.generate_stream_with_probs(...)` và `prefix_token_ids` (xác thực chặt kiểu `int` khác `bool`, `0 <= id < vocab_size`, `1 <= len <= block_size` để không re-tokenize gây lệch ranh giới BPE tiếng Việt). Người dùng có thể click vào bất kỳ token đã sinh để đổi sang ứng viên khác và rẽ nhánh từ đúng vị trí đó. |
| **4.4 So sánh song song Pre-train vs SFT** | `web/src/components/CompareView.tsx` | Chế độ chia đôi gửi hai luồng SSE song song với cùng prompt (tôn trọng danh sách model đang cấu hình trong `configs/serving.yaml` để không tăng RAM mặc định khi tắt pre-train). |
| **4.5 Attention Heatmap nhẹ** | `serving/attention.py`, `serving/api.py`, `configs/serving.yaml`, `web/src/components/AttentionView.tsx` | Endpoint `POST /v1/inspect/attention` với trần cứng `max_attention_tokens: 64` (vượt trần trả HTTP `422`), chọn representative heads (tìm điểm cực đại `prev_attn`, entropy cao, sink), tính eager trong mutex riêng của model rồi khôi phục cờ `use_sdpa`. Frontend render Canvas/SVG không cần `matplotlib`. |
| **4.6 Render Markdown & UTF-8 an toàn** | `web/src/utils/sse.ts`, `web/src/utils/markdown.ts`, `web/src/__tests__/{sse,markdown}.test.ts` | Dùng `TextDecoder("utf-8", { stream: true })` ghép đúng các chunk SSE bị cắt giữa byte tiếng Việt; parser Markdown escape HTML thô trước khi định dạng code block/link an toàn `http(s)/mailto`, chống XSS `<script>`, `onerror=`, `javascript:`. |
| **4.7 IndexedDB & Xuất JSON Human Eval** | `web/src/utils/storage.ts`, `web/src/utils/humanEvalExport.ts`, `tests/test_gd4_backend.py` | Lưu hội thoại, preset và phiếu chấm A/B cục bộ qua `IndexedDB` (fallback an toàn khi trình duyệt khóa IndexedDB). Xuất JSON khớp 100% lược đồ `src/analysis/human_eval.py:read_samples` (`samples[].{id,category,prompt,generated_text}`). |
| **4.8 Thanh thông số dưới phản hồi** | `web/src/components/ChatView.tsx`, `web/src/styles.css` | Hiển thị TTFT, throughput `tok/s`, lý do dừng (`stop`/`length`/`cancelled`), nhánh thắng `Auto-Tune` + nút sinh lại và nút dừng `AbortController`. |

---

## 3. Giải trình cập nhật bài test cũ (`tests/test_v2_system.py:412-427`)
- Trong giai đoạn trước khi chuyển frontend sang Vite, `tests/test_v2_system.py` kiểm tra chuỗi `app.js?v=2.3` và `styles.css?v=2.3` trực tiếp trong HTML trả về từ `GET /`.
- Sau khi di chuyển sang Vite + Preact, HTML được build phát sinh hash asset (`/assets/main-*.js` và `/assets/main-*.css`), đồng thời xóa `web/app.js` và `web/styles.css`. Vì vậy `tests/test_v2_system.py:412-427` được cập nhật theo đúng thay đổi đã duyệt để kiểm tra bundle `/assets/*.js`, `/assets/*.css`, các tệp dashboard (`/dashboard.html`, `/dashboard.js`, `/dashboard.css`) và xác nhận không có `fonts.googleapis.com`, giữ nguyên toàn bộ các assertion chức năng còn lại.

---

## 4. Kết quả sửa & Smoke test Docker Compose đa tầng
Quá trình chạy `docker compose up -d --build --wait api web` phát hiện hai thiếu sót ở Dockerfile các service liên quan và đã khắc phục triệt để:
1. `docker/Dockerfile.verify`: thiếu `scripts/`, `docker/`, `compose.yaml`, `compose.gpu.yaml` và gói `psutil>=5.9.0` khiến bước collect `tests/test_inference_optimization.py` lỗi khi chạy trong container `verify`. Đã bổ sung đầy đủ vào `docker/Dockerfile.verify`, `pyproject.toml` (`[project.optional-dependencies].dev`) và `requirements.txt`.
2. `docker/Dockerfile.lab`: chưa copy thư mục `serving/` nên `app.py` (import `serving.autotune` từ GĐ1) gặp `ModuleNotFoundError` khi container `lab` khởi động. Đã bổ sung `COPY --chown=appuser:appuser serving/ serving/`.

Sau khi sửa và rebuild (`$env:API_PORT=8001; $env:WEB_PORT=8081; docker compose up -d --build --wait api web`):
- **`verify`:** `[verify] Pytest OK: 111 passed, 1 skipped, 11 warnings in 56.22s` (1 skipped do `torchao` tùy chọn không cài trong `Dockerfile.verify`), cùng `metrics.py` self-test và 4 dry-run pipeline Thành viên C đạt hết -> exit `0`.
- **Non-root & Nginx:** `api` -> `uid=1000(appuser)`, `lab` -> `uid=1000(appuser)`, `web` -> `uid=101(nginx)`, `nginx -t` -> `syntax is ok`.
- **Kích thước Docker image (`docker images`):** `mini-gpt-vi-web:latest` = `73.4MB`, `mini-gpt-vi-api:latest` = `1.74GB` (`1655.63 MiB`), `mini-gpt-vi-lab:latest` = `2.24GB`, `mini-gpt-vi-verify:latest` = `2.28GB`.
- **Kiểm tra HTTP thực tế:**
  - `GET http://127.0.0.1:8001/health` -> `200`, `status: ok`, `['mini-gpt-vi-sft', 'mini-gpt-vi-pretrain']`
  - `GET http://127.0.0.1:8001/metrics` -> `200` (có `ttft_seconds`, `queue_depth`, `active_requests`)
  - `POST http://127.0.0.1:8001/v1/inspect/attention` -> `200` (`tokens=5`, `heads=3`, ma trận causal tam giác dưới)
  - `GET http://127.0.0.1:8081/` -> `200`, phục vụ bundle `/assets/*.js`, không có `fonts.googleapis.com`
  - `GET http://127.0.0.1:8081/dashboard.html` -> `200`, không có `fonts.googleapis.com`
  - `GET http://127.0.0.1:8081/metrics` -> `403 Forbidden` (Nginx chặn lộ metrics ra ngoài)

---

## 5. Benchmark Trước vs Sau (`docs/upgrade/gd4_metrics.json` vs `docs/upgrade/baseline_metrics.json`)
Chạy trên CPU `Intel64 Family 6 Model 170 Stepping 4` (18 threads, 15.61 GB RAM), model thật `mini-gpt-vi-sft` (`classic`, 20,552,064 tham số), `repeats=5`:

| Chỉ số | Baseline (GĐ0) | GĐ4 Hiện tại | Chênh lệch | Đơn vị |
| :--- | ---: | ---: | ---: | :--- |
| Prefill p50 | 8.54 | 13.96 | +63.5% | ms |
| Prefill p95 | 13.64 | 19.69 | +44.4% | ms |
| TTFT p50 (Greedy) | 9.47 | 12.92 | +36.4% | ms |
| TTFT p95 (Greedy) | 15.30 | 16.73 | +9.3% | ms |
| TPOT p50 (Greedy) | 5.93 | 6.76 | +14.0% | ms/tok |
| TPOT p95 (Greedy) | 7.71 | 8.26 | +7.1% | ms/tok |
| Throughput Mean (Greedy) | 159.24 | 141.90 | -10.9% | tok/s |
| Best-of-3 p50 | 533.21 | 629.76 | +18.1% | ms |
| Best-of-3 p95 | 766.96 | 907.04 | +18.3% | ms |
| `/health` p50 under load | 11.90 | 10.18 | -14.5% | ms |
| `/health` p95 under load | 14.69 | 13.98 | -4.8% | ms |
| Peak RSS RAM | 453.90 | 443.79 | -2.2% | MB |
| Docker API Image | 1586.36 | 1655.63 | +4.4% | MiB |

*Ghi chú:* Mức tăng nhẹ ở image `api` (`+69.27 MiB`) do nhúng sẵn bản build `web/dist/` phục vụ fallback chế độ đơn container (`MINIGPT_SERVE_STATIC=true`). `/health` dưới tải đạt `p95 = 13.98 ms` (< 100 ms), RAM đỉnh giảm `-2.2%`.
