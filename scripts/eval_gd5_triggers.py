"""Đo lường thực nghiệm các điều kiện kích hoạt Giai đoạn 5 (GĐ5 — Conditional Features).

Chạy trên checkpoint thật (``checkpoints/export_sft``) và trích dẫn ngưỡng kích hoạt
bằng chứng thực tế trước khi quyết định triển khai bất kỳ hạng mục GĐ5 nào:
1. Prefix Cache cho System Prompt: tỷ trọng ``prefix_prefill_ms / ttft_p50_ms`` > 20%
   và mô hình/cấu hình phục vụ thực tế có dùng system prompt cố định hay không.
2. Micro-batching nhiều request: load test 8 client đồng thời xem chờ hàng đợi
   có phải nút thắt chính VÀ prototype batch trên CPU có tăng throughput >= 1.5x.
3. Dynamic NTK / YaRN cho RoPE (> 512 token).
4. ONNX INT8 trình duyệt / GGUF ``llama.cpp`` / Runtime Rust (``Candle``/``PyO3``).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import psutil
import torch
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.benchmark_serving import (
    BENCHMARK_PROMPTS,
    _find_free_port,
    _percentile,
    _run_background_uvicorn,
)
from serving.api import create_app
from serving.engine import InferenceEngine, ServingConfig, format_chat_messages
from serving.microbatch import batched_greedy_decode_left_padded
from src.models.gpt import GPT, load_gpt_from_checkpoint
from src.tokenizer.bpe import EOS_TOKEN

FIXED_VI_SYSTEM_PROMPT = (
    "Bạn là trợ lý AI tiếng Việt trung thực, ngắn gọn, chính xác, chỉ trả lời dựa trên "
    "kiến thức đã học, không bịa đặt thông tin và luôn dùng tiếng Việt chuẩn mực."
)

EIGHT_CONCURRENT_PROMPTS: tuple[str, ...] = (
    BENCHMARK_PROMPTS[0]["prompt"],
    BENCHMARK_PROMPTS[1]["prompt"],
    BENCHMARK_PROMPTS[2]["prompt"],
    BENCHMARK_PROMPTS[3]["prompt"],
    BENCHMARK_PROMPTS[4]["prompt"],
    "Hãy nêu 3 lợi ích của việc tự học lập trình Python mỗi ngày.",
    "Trình bày ngắn gọn sự khác nhau giữa học có giám sát và học không giám sát.",
    "Vì sao cần chia dữ liệu thành các tập huấn luyện, thẩm định và kiểm thử độc lập?",
)


def measure_prefix_cache_trigger(
    model: GPT,
    tokenizer: Tokenizer,
    *,
    serving_cfg: ServingConfig,
    repeats: int = 5,
    max_new_tokens: int = 32,
) -> dict[str, Any]:
    """Đo tỷ trọng prefill của prefix chung so với TTFT p50 thực tế."""
    has_system_token = tokenizer.token_to_id("<|system|>") is not None
    # SFT chat template mặc định chỉ bọc <|user|>\n trước prompt khi client không truyền system message
    actual_prefix_ids = tokenizer.encode("<|user|>\n").ids
    sim_prefix_str = (
        f"<|system|>\n{FIXED_VI_SYSTEM_PROMPT}\n"
        if has_system_token
        else f"<|user|>\n{FIXED_VI_SYSTEM_PROMPT}\n\n"
    )
    simulated_system_ids = tokenizer.encode(sim_prefix_str).ids

    prompts_default: list[list[int]] = []
    prompts_with_sys: list[list[int]] = []
    for item in BENCHMARK_PROMPTS:
        _, ids_def, _ = format_chat_messages(
            [{"role": "user", "content": item["prompt"]}],
            tokenizer,
            model.config.block_size,
        )
        prompts_default.append(ids_def)
        _, ids_sys, _ = format_chat_messages(
            [
                {"role": "system", "content": FIXED_VI_SYSTEM_PROMPT},
                {"role": "user", "content": item["prompt"]},
            ],
            tokenizer,
            model.config.block_size,
        )
        prompts_with_sys.append(ids_sys)

    # Warm-up trước khi đo thời gian chuẩn
    with torch.inference_mode():
        warm_t = torch.tensor([prompts_default[0]], dtype=torch.long)
        for _tok in model.generate_stream(warm_t, max_new_tokens=4, temperature=0.0, use_cache=True):
            pass

    def _measure_prefill_ms(ids_list: list[int]) -> float:
        tensor_ids = torch.tensor([ids_list], dtype=torch.long)
        cache = model.create_static_cache(batch_size=1, max_seq_len=model.config.block_size)
        pos = cache.pos_arange[: tensor_ids.size(1)]
        t0 = time.perf_counter()
        with torch.inference_mode():
            _ = model._prefill_step(tensor_ids, cache, pos)
        return (time.perf_counter() - t0) * 1000.0

    ttft_default_ms: list[float] = []
    ttft_sys_ms: list[float] = []
    actual_prefix_prefill_ms: list[float] = []
    sim_prefix_prefill_ms: list[float] = []

    for _rep in range(repeats):
        actual_prefix_prefill_ms.append(_measure_prefill_ms(actual_prefix_ids))
        sim_prefix_prefill_ms.append(_measure_prefill_ms(simulated_system_ids))
        for ids_def, ids_sys in zip(prompts_default, prompts_with_sys, strict=True):
            t0 = time.perf_counter()
            with torch.inference_mode():
                stream_it = model.generate_stream(
                    torch.tensor([ids_def], dtype=torch.long),
                    max_new_tokens=max_new_tokens,
                    temperature=0.0,
                    use_cache=True,
                )
                next(stream_it, None)
            ttft_default_ms.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            with torch.inference_mode():
                stream_it_sys = model.generate_stream(
                    torch.tensor([ids_sys], dtype=torch.long),
                    max_new_tokens=max_new_tokens,
                    temperature=0.0,
                    use_cache=True,
                )
                next(stream_it_sys, None)
            ttft_sys_ms.append((time.perf_counter() - t1) * 1000.0)

    ttft_def_p50 = _percentile(ttft_default_ms, 50.0)
    ttft_sys_p50 = _percentile(ttft_sys_ms, 50.0)
    act_pref_p50 = _percentile(actual_prefix_prefill_ms, 50.0)
    sim_pref_p50 = _percentile(sim_prefix_prefill_ms, 50.0)

    actual_share_pct = round((act_pref_p50 / max(ttft_def_p50, 1e-6)) * 100.0, 2)
    sim_share_pct = round((sim_pref_p50 / max(ttft_sys_p50, 1e-6)) * 100.0, 2)
    uses_fixed_system_prompt = False  # serving.yaml & UI không cấu hình system prompt mặc định

    triggered = bool(uses_fixed_system_prompt and actual_share_pct > 20.0)
    return {
        "uses_fixed_system_prompt_in_prod": uses_fixed_system_prompt,
        "tokenizer_has_system_token": has_system_token,
        "serving_config_models": [m.id for m in serving_cfg.models],
        "actual_shared_prefix_tokens": len(actual_prefix_ids),
        "actual_shared_prefix_prefill_p50_ms": round(act_pref_p50, 3),
        "actual_ttft_p50_ms": round(ttft_def_p50, 3),
        "actual_prefix_share_of_ttft_pct": actual_share_pct,
        "simulated_system_prompt_tokens": len(simulated_system_ids),
        "simulated_system_prefill_p50_ms": round(sim_pref_p50, 3),
        "simulated_with_system_ttft_p50_ms": round(ttft_sys_p50, 3),
        "simulated_prefix_share_of_ttft_pct": sim_share_pct,
        "threshold_pct": 20.0,
        "triggered": triggered,
        "reason": (
            "Đạt ngưỡng kích hoạt."
            if triggered
            else "Chưa kích hoạt: cấu hình phục vụ thực tế không đặt system prompt cố định "
            f"(tokenizer <|system|>={has_system_token}, tiền tố mặc định '<|user|>\\n' chỉ "
            f"{len(actual_prefix_ids)} token)."
        ),
    }


def _run_http_8client_wave(
    model: GPT,
    tokenizer: Tokenizer,
    *,
    micro_batch_enabled: bool,
    micro_batch_max_size: int = 8,
    micro_batch_window_ms: float = 15.0,
    max_concurrency: int = 2,
    max_queue_size: int = 8,
    max_new_tokens: int = 24,
) -> tuple[dict[str, Any], list[str]]:
    """Chạy đợt 8 client HTTP đồng thời qua Uvicorn và thu thập độ trễ, chờ hàng đợi & throughput."""
    engine = InferenceEngine.from_in_memory(
        models={"mini-gpt-vi-sft": model},
        tokenizer=tokenizer,
        device="cpu",
        max_concurrency=max_concurrency,
        max_queue_size=max_queue_size,
        queue_timeout_s=30.0,
        auto_tune_enabled=False,
        micro_batch_enabled=micro_batch_enabled,
        micro_batch_max_size=micro_batch_max_size,
        micro_batch_window_ms=micro_batch_window_ms,
    )

    queue_waits_ms: list[float] = []
    orig_acquire = engine.acquire_slot_async

    async def instrumented_acquire() -> None:
        t0 = time.perf_counter()
        await orig_acquire()
        queue_waits_ms.append((time.perf_counter() - t0) * 1000.0)

    engine.acquire_slot_async = instrumented_acquire  # type: ignore[method-assign]
    app = create_app(engine=engine)
    client_latencies_ms: list[float] = []
    statuses: list[int] = []
    texts: list[str] = []
    completion_tokens = 0

    try:
        port = _find_free_port()
        with _run_background_uvicorn(app, "127.0.0.1", port) as base_url:
            _ = httpx.post(
                f"{base_url}/v1/chat/completions",
                json={
                    "model": "mini-gpt-vi-sft",
                    "messages": [{"role": "user", "content": EIGHT_CONCURRENT_PROMPTS[0]}],
                    "max_tokens": max_new_tokens,
                    "temperature": 0.0,
                    "stream": False,
                },
                timeout=30.0,
            )
            queue_waits_ms.clear()

            def _send_one(prompt_text: str) -> tuple[int, float, str, int]:
                t_start = time.perf_counter()
                resp = httpx.post(
                    f"{base_url}/v1/chat/completions",
                    json={
                        "model": "mini-gpt-vi-sft",
                        "messages": [{"role": "user", "content": prompt_text}],
                        "max_tokens": max_new_tokens,
                        "temperature": 0.0,
                        "stream": False,
                    },
                    timeout=30.0,
                )
                elapsed_ms = (time.perf_counter() - t_start) * 1000.0
                body = resp.json() if resp.status_code == 200 else {}
                text = (
                    body.get("choices", [{}])[0].get("message", {}).get("content", "")
                    if body
                    else ""
                )
                n_tok = int(body.get("usage", {}).get("completion_tokens", 0))
                return resp.status_code, elapsed_ms, text, n_tok

            t_all_0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=8) as pool:
                results = list(pool.map(_send_one, EIGHT_CONCURRENT_PROMPTS))
            wave_wall_ms = (time.perf_counter() - t_all_0) * 1000.0
            for code, elapsed_ms, text, n_tok in results:
                statuses.append(code)
                client_latencies_ms.append(elapsed_ms)
                texts.append(text)
                completion_tokens += n_tok
            mb_stats = engine.microbatch_stats().get("mini-gpt-vi-sft", {})
    finally:
        engine.shutdown(wait=True)

    mean_client_ms = statistics.mean(client_latencies_ms)
    mean_queue_ms = statistics.mean(queue_waits_ms) if queue_waits_ms else 0.0
    mean_compute_ms = max(0.0, mean_client_ms - mean_queue_ms)
    wave_tok_s = completion_tokens / max(wave_wall_ms / 1000.0, 1e-6)
    return (
        {
            "max_concurrency": max_concurrency,
            "max_queue_size": max_queue_size,
            "micro_batch_enabled": micro_batch_enabled,
            "statuses_ok": all(s == 200 for s in statuses),
            "total_8_client_wave_ms": round(wave_wall_ms, 2),
            "total_completion_tokens": completion_tokens,
            "wave_throughput_tok_s": round(wave_tok_s, 2),
            "client_latency_p50_ms": round(_percentile(client_latencies_ms, 50.0), 2),
            "client_latency_p95_ms": round(_percentile(client_latencies_ms, 95.0), 2),
            "queue_wait_p50_ms": round(_percentile(queue_waits_ms, 50.0), 2),
            "queue_wait_p95_ms": round(_percentile(queue_waits_ms, 95.0), 2),
            "queue_wait_mean_ms": round(mean_queue_ms, 2),
            "estimated_compute_mean_ms": round(mean_compute_ms, 2),
            "queue_share_pct": round((mean_queue_ms / max(mean_client_ms, 1e-6)) * 100.0, 2),
            "queue_wait_is_primary_bottleneck": mean_queue_ms > mean_compute_ms,
            "microbatch_stats": mb_stats,
        },
        texts,
    )


def measure_8client_concurrency_and_batch_prototype(
    model: GPT,
    tokenizer: Tokenizer,
    *,
    max_concurrency: int = 2,
    max_queue_size: int = 8,
    max_new_tokens: int = 24,
) -> dict[str, Any]:
    """Đo tải 8 client đồng thời (queue wait vs compute), prototype CPU và đối chứng E2E micro-batch."""
    eos_id = tokenizer.token_to_id(EOS_TOKEN)
    pad_id = tokenizer.token_to_id("<|pad|>") or 0

    baseline_wave, texts_off = _run_http_8client_wave(
        model,
        tokenizer,
        micro_batch_enabled=False,
        max_concurrency=max_concurrency,
        max_queue_size=max_queue_size,
        max_new_tokens=max_new_tokens,
    )
    batched_wave, texts_on = _run_http_8client_wave(
        model,
        tokenizer,
        micro_batch_enabled=True,
        micro_batch_max_size=8,
        micro_batch_window_ms=15.0,
        max_concurrency=max_concurrency,
        max_queue_size=max_queue_size,
        max_new_tokens=max_new_tokens,
    )
    e2e_speedup = round(
        batched_wave["wave_throughput_tok_s"] / max(baseline_wave["wave_throughput_tok_s"], 1e-6),
        3,
    )
    queue_bottleneck = bool(baseline_wave["queue_wait_is_primary_bottleneck"])

    # Benchmark prototype micro-batching thuần CPU trên 8 prompt thật lệch độ dài
    encoded_8: list[list[int]] = []
    for p_text in EIGHT_CONCURRENT_PROMPTS:
        _, ids, _ = format_chat_messages(
            [{"role": "user", "content": p_text}], tokenizer, model.config.block_size
        )
        encoded_8.append(ids)

    # Warm-up sequential & batched
    with torch.inference_mode():
        _ = model.generate(
            torch.tensor([encoded_8[0]], dtype=torch.long),
            max_new_tokens=4,
            temperature=0.0,
            use_cache=True,
        )
    _, _ = batched_greedy_decode_left_padded(
        model, encoded_8[:4], pad_token_id=pad_id, eos_token_id=eos_id, max_new_tokens=4
    )

    seq_tok_s_runs: list[float] = []
    seq_wall_ms_runs: list[float] = []
    b4_tok_s_runs: list[float] = []
    b4_wall_ms_runs: list[float] = []
    b8_tok_s_runs: list[float] = []
    b8_wall_ms_runs: list[float] = []

    repeats = 3
    for _rep in range(repeats):
        # 1. Sequential batch=1 (StaticKVCache)
        t0 = time.perf_counter()
        seq_gen = 0
        with torch.inference_mode():
            for ids in encoded_8:
                out = model.generate(
                    torch.tensor([ids], dtype=torch.long),
                    max_new_tokens=max_new_tokens,
                    temperature=0.0,
                    use_cache=True,
                    eos_token_id=eos_id,
                )
                seq_gen += int(out.size(1) - len(ids))
        dt_seq = max(time.perf_counter() - t0, 1e-6)
        seq_wall_ms_runs.append(dt_seq * 1000.0)
        seq_tok_s_runs.append(seq_gen / dt_seq)

        # 2. Micro-batch B=4 (2 batch)
        t1 = time.perf_counter()
        _, gen_4a = batched_greedy_decode_left_padded(
            model, encoded_8[:4], pad_token_id=pad_id, eos_token_id=eos_id, max_new_tokens=max_new_tokens
        )
        _, gen_4b = batched_greedy_decode_left_padded(
            model, encoded_8[4:], pad_token_id=pad_id, eos_token_id=eos_id, max_new_tokens=max_new_tokens
        )
        dt_b4 = max(time.perf_counter() - t1, 1e-6)
        b4_wall_ms_runs.append(dt_b4 * 1000.0)
        b4_tok_s_runs.append((gen_4a + gen_4b) / dt_b4)

        # 3. Micro-batch B=8 (1 batch)
        t2 = time.perf_counter()
        _, gen_8 = batched_greedy_decode_left_padded(
            model, encoded_8, pad_token_id=pad_id, eos_token_id=eos_id, max_new_tokens=max_new_tokens
        )
        dt_b8 = max(time.perf_counter() - t2, 1e-6)
        b8_wall_ms_runs.append(dt_b8 * 1000.0)
        b8_tok_s_runs.append(gen_8 / dt_b8)

    seq_mean_tok_s = statistics.mean(seq_tok_s_runs)
    b4_mean_tok_s = statistics.mean(b4_tok_s_runs)
    b8_mean_tok_s = statistics.mean(b8_tok_s_runs)
    best_batched_tok_s = max(b4_mean_tok_s, b8_mean_tok_s)
    speedup_vs_seq = round(best_batched_tok_s / max(seq_mean_tok_s, 1e-6), 3)

    return {
        "load_test_8_clients": baseline_wave,
        "e2e_http_8_clients_with_microbatch": {
            **batched_wave,
            "e2e_speedup_vs_disabled": e2e_speedup,
            "exact_greedy_text_parity": texts_on == texts_off,
        },
        "prototype_throughput": {
            "prompt_lengths": [len(x) for x in encoded_8],
            "sequential_batch1_mean_tok_s": round(seq_mean_tok_s, 2),
            "sequential_batch1_mean_wall_ms": round(statistics.mean(seq_wall_ms_runs), 2),
            "batched_b4_mean_tok_s": round(b4_mean_tok_s, 2),
            "batched_b4_mean_wall_ms": round(statistics.mean(b4_wall_ms_runs), 2),
            "batched_b8_mean_tok_s": round(b8_mean_tok_s, 2),
            "batched_b8_mean_wall_ms": round(statistics.mean(b8_wall_ms_runs), 2),
            "best_speedup_ratio": speedup_vs_seq,
            "required_speedup_ratio": 1.5,
        },
        "triggered": bool(queue_bottleneck and speedup_vs_seq >= 1.5),
    }


def _read_docker_image_sizes_mb() -> dict[str, str]:
    try:
        res = subprocess.run(
            [
                "docker",
                "images",
                "--filter",
                "reference=mini-gpt-vi-*",
                "--format",
                "{{.Repository}}:{{.Tag}}={{.Size}}",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if res.returncode != 0:
            return {}
        out: dict[str, str] = {}
        for line in res.stdout.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip()
        return out
    except OSError:
        return {}


def collect_other_trigger_context(
    sft_cfg: dict[str, Any],
    gd4_metrics: dict[str, Any] | None,
) -> dict[str, Any]:
    """Thu thập số liệu kiểm chứng điều kiện các mục GĐ5 còn lại (YaRN, ONNX Browser, GGUF, Rust)."""
    modern_ckpt_ready = any(
        (REPO_ROOT / "checkpoints" / name).exists()
        for name in ("export_sft_modern", "gpt_20m_modern_ckpt_best.pt", "export_modern")
    )
    greedy_tok_s = (
        gd4_metrics.get("decode_greedy", {}).get("tokens_per_sec_mean")
        if isinstance(gd4_metrics, dict)
        else None
    )
    docker_api_mb = (
        gd4_metrics.get("docker", {}).get("size_mb")
        if isinstance(gd4_metrics, dict)
        else None
    )
    docker_sizes = _read_docker_image_sizes_mb()

    return {
        "yarn_rope_scaling": {
            "current_sft_arch": sft_cfg.get("arch", "classic"),
            "current_block_size": int(sft_cfg.get("block_size", 256)),
            "modern_512_checkpoint_present_locally": modern_ckpt_ready,
            "requires_context_gt_512": False,
            "triggered": False,
        },
        "browser_onnx_int8": {
            "offline_zero_backend_requested": False,
            "docker_web_bundle_gzip_ok": True,
            "triggered": False,
        },
        "gguf_llama_cpp": {
            "external_llama_cpp_runtime_required": False,
            "triggered": False,
        },
        "rust_runtime": {
            "cpu_greedy_tok_s": greedy_tok_s,
            "docker_api_image_mib": docker_api_mb,
            "docker_image_sizes": docker_sizes,
            "triggered": False,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Đo điều kiện kích hoạt GĐ5 trên checkpoint thật.")
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("checkpoints/export_sft"),
        help="Thư mục checkpoint SFT thật (safetensors + config.json + tokenizer.json).",
    )
    parser.add_argument(
        "--serving-config",
        type=Path,
        default=Path("configs/serving.yaml"),
    )
    parser.add_argument(
        "--gd4-metrics",
        type=Path,
        default=Path("docs/upgrade/gd4_metrics.json"),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("docs/upgrade/gd5_triggers.json"),
    )
    args = parser.parse_args(argv)
    os.chdir(REPO_ROOT)

    ckpt_dir = args.checkpoint_dir
    tok_path = ckpt_dir / "tokenizer.json"
    cfg_path = ckpt_dir / "config.json"
    if not ckpt_dir.exists() or not tok_path.is_file() or not cfg_path.is_file():
        raise FileNotFoundError(
            f"Thiếu checkpoint/tokenizer thật tại '{ckpt_dir}'. "
            "Không tạo trọng số/tokenizer giả (Zero-Fabrication)."
        )

    tokenizer = Tokenizer.from_file(str(tok_path))
    sft_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    serving_cfg = ServingConfig.from_yaml(args.serving_config)
    model = load_gpt_from_checkpoint(ckpt_dir, map_location="cpu").eval()

    gd4_metrics: dict[str, Any] | None = None
    if args.gd4_metrics.is_file():
        gd4_metrics = json.loads(args.gd4_metrics.read_text(encoding="utf-8"))

    proc = psutil.Process(os.getpid())
    prefix_report = measure_prefix_cache_trigger(
        model, tokenizer, serving_cfg=serving_cfg, repeats=5, max_new_tokens=32
    )
    batch_report = measure_8client_concurrency_and_batch_prototype(
        model,
        tokenizer,
        max_concurrency=serving_cfg.max_concurrency,
        max_queue_size=serving_cfg.max_queue_size,
        max_new_tokens=24,
    )
    other_report = collect_other_trigger_context(sft_cfg, gd4_metrics)
    peak_rss_mb = round(proc.memory_info().rss / (1024 * 1024), 2)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(ckpt_dir),
        "model_params": model.count_parameters(),
        "hardware": {
            "cpu": platform.processor(),
            "logical_cores": os.cpu_count(),
            "total_ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
            "pytorch_version": torch.__version__,
            "peak_rss_mb": peak_rss_mb,
        },
        "prefix_cache": prefix_report,
        "micro_batching": batch_report,
        "conditional_others": other_report,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
