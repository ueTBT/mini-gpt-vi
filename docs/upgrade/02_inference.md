# GĐ2 — Báo cáo Tối ưu Hiệu năng Suy luận (`b/upgrade-gd2-inference`)

**Nhánh làm việc:** `b/upgrade-gd2-inference` (tách từ `b/upgrade-gd1-serving` @ `6fdbb26`)  
**Dữ liệu benchmark đối chứng:** [gd2_metrics.json](file:///d:/MINI_GPT/mini-gpt-vi/docs/upgrade/gd2_metrics.json) vs [baseline_metrics.json](file:///d:/MINI_GPT/mini-gpt-vi/docs/upgrade/baseline_metrics.json) và [gd2_quant_metrics.json](file:///d:/MINI_GPT/mini-gpt-vi/docs/upgrade/gd2_quant_metrics.json)

---

## 1. Kiến trúc Tối ưu Đã Triển khai (Mục 2.1 – 2.4)

| Mục | Giải pháp | Tệp chính |
| :--- | :--- | :--- |
| **2.1 Static KV-Cache** | Thêm `StaticKVCache` với bộ đệm cố định `(B, n_kv_heads, max_seq_len, head_dim)` khởi tạo `0`, precompute `key_positions` và `pos_arange`, cập nhật in-place qua `index_copy_(2, cache_pos, ...)`. Cấm kích hoạt khi `training=True` hoặc autograd đang bật (`RuntimeError`), dùng `static_attn_mask` tường minh che vị trí tương lai & phần chưa điền, và tự động chuyển về cửa sổ trượt khi tổng độ dài vượt `block_size`. | [gpt.py](file:///d:/MINI_GPT/mini-gpt-vi/src/models/gpt.py) |
| **2.2 `torch.compile` sau cờ cấu hình** | Thêm `GPT.configure_compile_decode(enabled, mode="reduce-overhead")` chỉ biên dịch bước decode 1 token; bổ sung `compile_decode: false` (env `MINIGPT_COMPILE_DECODE`, mặc định **tắt**) vào `ServingConfig` và fallback an toàn sang eager nếu compiler C++ vắng mặt tại runtime. | [gpt.py](file:///d:/MINI_GPT/mini-gpt-vi/src/models/gpt.py), [serving.yaml](file:///d:/MINI_GPT/mini-gpt-vi/configs/serving.yaml), [engine.py](file:///d:/MINI_GPT/mini-gpt-vi/serving/engine.py) |
| **2.3 Best-of-3 chia sẻ Prefill** | Thêm `GPT.generate_best_of_parallel`: chạy `_prefill_step` **đúng 1 lần** (`batch=1`), nhân bản `StaticKVCache.expand_batch(n_cand)`, sau đó decode song song `n_cand` nhánh bằng đường vectorized khi các ứng viên dùng chung filter/greedy (nhánh API chỉ khác `temperature`: `0.85T`, `1.0T`, `1.15T`), mặt nạ `EOS` độc lập từng nhánh và dừng sớm theo `stop_event`. | [gpt.py](file:///d:/MINI_GPT/mini-gpt-vi/src/models/gpt.py), [engine.py](file:///d:/MINI_GPT/mini-gpt-vi/serving/engine.py) |
| **2.4 Lượng tử hóa INT8 (`torchao`)** | Cài và ghim `torchao==0.18.0`; thêm [quantization.py](file:///d:/MINI_GPT/mini-gpt-vi/serving/quantization.py) & [quantize_int8.py](file:///d:/MINI_GPT/mini-gpt-vi/scripts/quantize_int8.py) (chỉ lượng tử hóa Linear trong các Transformer block, giữ `wte`/`lm_head` Weight Tying ở FP32); thêm cờ `quantization: none` mặc định **tắt**. Đường xuất Safetensors FP32 (`export_safetensors.py`) giữ nguyên vẹn. | [quantization.py](file:///d:/MINI_GPT/mini-gpt-vi/serving/quantization.py), [quantize_int8.py](file:///d:/MINI_GPT/mini-gpt-vi/scripts/quantize_int8.py), [pyproject.toml](file:///d:/MINI_GPT/mini-gpt-vi/pyproject.toml), [serving.yaml](file:///d:/MINI_GPT/mini-gpt-vi/configs/serving.yaml) |

---

## 2. Kết quả Kiểm chứng Toàn diện

- **Ruff (Role B + GĐ0–GĐ2):** `All checks passed!` (exit `0`).
- **Pytest toàn kho:** **`102 passed in 61.90s`** (`86` gốc + `9` GĐ1 + `7` GĐ2 trong [test_inference_optimization.py](file:///d:/MINI_GPT/mini-gpt-vi/tests/test_inference_optimization.py)).
  - `test_static_kv_cache_parity_and_boundary`: xác minh sai số logits `<= 1e-5` (FP32) ở mọi bước tới biên `block_size=16` cho cả `classic` lẫn `modern`, `batch=1` và `batch=3`, bảo vệ autograd/`train()`, và khớp 100% token khi vượt sang cửa sổ trượt.
  - `test_compile_decode_flag_default_off_and_safe_fallback`: xác minh cờ tắt mặc định, tương đương backend `eager` và fallback khi compiler lỗi.
  - `test_best_of_3_parallel_shared_prefill_greedy_eos_and_speedup`: xác minh `prefill_calls == 1`, greedy khớp tuyệt đối tuần tự, 3 nhánh dừng `EOS` lệch bước (`2`, `5`, không `EOS`), tôn trọng `stop_event`, và nhanh hơn chạy tuần tự.
  - `test_safetensors_fp32_parity_and_int8_quantization_cpu`: xác minh Safetensors FP32 parity `<= 1e-6` và lượng tử hóa INT8 + lưu/nạp lại hoạt động ổn định.
- **Docker Compose & Smoke (`API_PORT=8001 WEB_PORT=8081`):** `docker compose config --quiet` & `compose.gpu.yaml` exit `0`; image `api` build/khởi động `healthy` dưới `uid=1000(appuser)`, `GET /health -> 200`.

---

## 3. Đối chiếu Hiệu năng Thực tế

### 3.1 Bảng Serving Benchmark (`real_checkpoint`, `5` repeats, `seed=42`)
Chạy bởi `python scripts/benchmark_serving.py --repeats 5 --compare docs/upgrade/baseline_metrics.json --output-json docs/upgrade/gd2_metrics.json`:

| Chỉ số | Trước (GĐ0 Baseline) | Sau (GĐ2) | Chênh lệch | Đơn vị |
| :--- | ---: | ---: | ---: | :--- |
| Prefill p50 / p95 | `8.54` / `13.64` | `16.65` / `22.16` | `+95.0%` / `+62.5%` | ms |
| TTFT p50 / p95 (Greedy) | `9.47` / `15.30` | `13.48` / `22.07` | `+42.3%` / `+44.2%` | ms |
| TPOT p50 / p95 (Greedy) | `5.93` / `7.71` | `6.48` / `10.63` | `+9.3%` / `+37.9%` | ms/tok |
| Throughput Mean (Greedy) | `159.24` | `141.16` | `-11.4%` | tok/s |
| **Best-of-3 p50 / p95** | `533.21` / `766.96` | **`494.56`** / `771.38` | **`-7.2%`** / `+0.6%` | ms |
| **Best-of-3 throughput hiệu dụng** | `81.39` (`387` tok) | **`86.83` (`409` tok)** | **`+6.7%`** | tok/s |
| `/health` p50 / p95 under load | `11.90` / `14.69` | `12.36` / `15.61` | `+3.9%` / `+6.3%` | ms |
| **Peak RSS RAM** | `453.90` | **`444.78`** | **`-2.0%`** | MB |
| Docker API Image | `1586.36` | `1654.98` | `+4.3%` | MiB |

### 3.2 Đo Đối chứng Kiểm soát (Mục 2.1 – 2.4)
- **Best-of-3 cố định độ dài (`48` token, `eos_token_id=None`, `5` repeats trên `mini-gpt-vi-sft`):**
  - `3x sequential` (3 lượt `model.generate`): mean `1028.50 ms`, p50 `1042.75 ms`.
  - `generate_best_of_parallel` (1 Prefill dùng chung + batched sampling vectorized): mean **`533.91 ms`**, p50 **`537.50 ms`** (**nhanh gấp `1.93x`**).
  - *Lưu ý luồng sinh ngẫu nhiên (RNG):* Khi `temperature > 0`, một lượt `torch.multinomial` trên batch `(3, V)` tiêu thụ khác số lượng mẫu ngẫu nhiên ở một số bước so với 3 lần chạy tuần tự độc lập; ở `temperature = 0` (greedy) kết quả khớp tuyệt đối 100% từng token.
- **Static KV-Cache vs Legacy `torch.cat` (đo tách cô lập 48 bước trên CPU):** `255.9 ms` (`static_fullmask`) vs `260.5 ms` (`legacy`); chênh lệch giữa lượt `baseline_metrics.json` và `gd2_metrics.json` phản ánh dao động tần số/nhiệt CPU laptop và chi phí mask cố định ở chuỗi ngắn khi chưa có `torch.compile`.
- **Thử nghiệm `torch.compile(mode="reduce-overhead")` (Mục 2.2):**
  - Probe trên `mini-gpt-vi-sft` (`torch 2.14.0+cpu`, Windows): `configure_compile_decode(True)` chuyển sang `enabled:inductor:reduce-overhead`, ngay bước decode đầu fallback về **`fallback_eager:InductorError`** (`InvalidCxxCompiler: Compiler: cl is not found.`).
  - **Quyết định:** Giữ **`compile_decode: false`** mặc định; chỉ khuyến nghị bật trên Linux container / GPU node có `gcc`/`triton` đầy đủ sau khi đo lại benchmark.
- **Lượng tử hóa INT8 bằng `torchao==0.18.0` (Mục 2.4, [gd2_quant_metrics.json](file:///d:/MINI_GPT/mini-gpt-vi/docs/upgrade/gd2_quant_metrics.json)):**
  - Safetensors FP32 round-trip parity: max abs diff = **`0.0`** (`<= 1e-6`).
  - Kích thước tệp checkpoint: `80.41 MB` (FP32 `.safetensors`) -> **`40.08 MB`** (`int8_weight_only`, giảm **`50.2%`**), reload max abs diff = **`0.0`**, logits max abs diff vs FP32 = `0.139975`.
  - RAM RSS tiến trình độc lập nạp INT8: từ `202.17 MB` lên **`382.55 MB`** (`+180.38 MB` cho 1 mô hình INT8).
  - Tốc độ decode CPU eager (`48` token): `180.34 tok/s` (FP32) vs **`114.94 tok/s`** (`int8_weight_only`, chậm hơn `36.3%` do thiếu kernel fused C++/Inductor trên Windows CPU).
  - Perplexity trên `test.bin`: **`chưa chạy (thiếu data/bin/test.bin)`** (môi trường hiện tại không chứa tệp `.bin` cục bộ).
  - **Quyết định:** Giữ **`quantization: none`** mặc định đúng theo ràng buộc *"Không đặt INT8 làm mặc định nếu chưa đạt ngưỡng"*. Khi có `test.bin`, chạy lệnh sau để kiểm tra ngưỡng tăng PPL `<= 2%`:
    ```bash
    python scripts/quantize_int8.py --checkpoint checkpoints/export_sft --output-dir checkpoints/export_sft_int8 --mode int8_weight_only --test-bin <duong_dan_toi_test.bin>
    ```
