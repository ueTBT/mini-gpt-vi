"""Benchmark chuẩn hóa hiệu năng suy luận và Serving cho Mini-GPT Tiếng Việt (GĐ0–GĐ5).

Đo lặp lại với seed và bộ prompt tiếng Việt cố định (bỏ qua warm-up):
- Thời gian Prefill (p50/p95/mean ms)
- Decode Greedy Streaming: TTFT (p50/p95 ms), TPOT (p50/p95 ms/tok), Throughput (tok/s)
- Best-of-3 Reranking (p50/p95 ms) làm đối chứng cho GĐ2.3
- RAM đỉnh RSS (MB) qua psutil
- Kích thước Docker image ``mini-gpt-vi-api`` (nếu có Docker daemon)
- Độ trễ ``GET /health`` (p50/p95/max ms) dưới tải đồng thời nặng vượt ``max_concurrency``
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import platform
import socket
import statistics
import subprocess
import sys
import threading
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import psutil
import torch
import uvicorn
import yaml
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serving.api import create_app
from serving.engine import InferenceEngine, ServingConfig
from src.models.gpt import GPT, GPTConfig
from src.tokenizer.bpe import SPECIAL_TOKENS

BENCHMARK_PROMPTS: tuple[dict[str, str], ...] = (
    {
        "id": "qa_capital",
        "category": "qa",
        "prompt": "Thủ đô của Việt Nam là thành phố nào?",
    },
    {
        "id": "explain_nn",
        "category": "explanation",
        "prompt": "Giải thích ngắn gọn khái niệm mạng nơ-ron nhân tạo.",
    },
    {
        "id": "writing_books",
        "category": "writing",
        "prompt": "Viết một đoạn văn ngắn về lợi ích của việc đọc sách mỗi ngày.",
    },
    {
        "id": "summ_volunteer",
        "category": "summarization",
        "prompt": "Tóm tắt ý chính: Các bạn sinh viên tình nguyện có mặt từ sớm để hỗ trợ thí sinh dự thi.",
    },
    {
        "id": "cont_ai",
        "category": "continuation",
        "prompt": "Trí tuệ nhân tạo đang thay đổi cách con người làm việc và học tập",
    },
)


def _percentile(values: list[float], pct: float) -> float:
    """Tính phân vị tuyến tính trên danh sách số thực (trả 0.0 nếu rỗng)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return float(ordered[lo])
    frac = rank - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def _summarize_ms(samples: list[float]) -> dict[str, Any]:
    """Tổng hợp n, min, mean, p50, p95, max làm tròn 2 chữ số."""
    if not samples:
        return {"n": 0, "min_ms": 0.0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    return {
        "n": len(samples),
        "min_ms": round(min(samples), 2),
        "mean_ms": round(statistics.fmean(samples), 2),
        "p50_ms": round(_percentile(samples, 50.0), 2),
        "p95_ms": round(_percentile(samples, 95.0), 2),
        "max_ms": round(max(samples), 2),
    }


def _git_info() -> tuple[str, str]:
    """Đọc nhánh và commit hiện tại (best-effort)."""
    branch = "unknown"
    commit = "unknown"
    with suppress(Exception):
        branch = (
            subprocess.check_output(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                cwd=REPO_ROOT,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            ).strip()
            or "unknown"
        )
        commit = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=REPO_ROOT,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            ).strip()
            or "unknown"
        )
    return branch, commit


def _docker_api_image_info(image_name: str = "mini-gpt-vi-api") -> dict[str, Any]:
    """Truy vấn dung lượng Docker image `mini-gpt-vi-api` (nếu Docker khả dụng)."""
    try:
        out = subprocess.check_output(
            ["docker", "image", "inspect", image_name, "--format", "{{.Size}}"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        size_bytes = int(out)
        return {
            "status": "ok",
            "image": image_name,
            "size_bytes": size_bytes,
            "size_mb": round(size_bytes / (1024 * 1024), 2),
            "size_gb_si": round(size_bytes / (1000**3), 3),
        }
    except (subprocess.SubprocessError, OSError, ValueError):
        return {
            "status": "unavailable",
            "image": image_name,
            "size_bytes": None,
            "size_mb": None,
            "size_gb_si": None,
        }


def _build_in_memory_tokenizer(vocab_size: int) -> Tokenizer:
    """Tạo BPE Tokenizer tạm trong RAM khi chạy `--synthetic-weights` mà thiếu file tokenizer."""
    tok = Tokenizer(models.BPE(byte_fallback=False))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    corpus = [item["prompt"] for item in BENCHMARK_PROMPTS] + [
        "Hà Nội là thủ đô của nước Cộng hòa xã hội chủ nghĩa Việt Nam.",
        "Mạng nơ-ron nhân tạo học biểu diễn dữ liệu qua các tầng tuyến tính và phi tuyến.",
    ]
    trainer = trainers.BpeTrainer(
        vocab_size=max(256, min(vocab_size, 1024)),
        min_frequency=1,
        special_tokens=list(SPECIAL_TOKENS),
    )
    tok.train_from_iterator(corpus, trainer=trainer)
    return tok


def _sample_rss_mb(proc: psutil.Process, current_peak: float) -> float:
    """Cập nhật mức RSS đỉnh (MB) của tiến trình hiện tại."""
    rss_mb = proc.memory_info().rss / (1024 * 1024)
    return max(current_peak, rss_mb)


def _select_target_model_id(engine: InferenceEngine, requested: str | None) -> str:
    """Chọn model_id mục tiêu (ưu tiên mô hình SFT/chat đầu tiên nếu không chỉ định)."""
    ids = engine.model_ids
    if not ids:
        raise RuntimeError("InferenceEngine không có mô hình nào được nạp.")
    if requested:
        if requested not in ids:
            raise ValueError(f"Model '{requested}' không có trong engine ({ids}).")
        return requested
    for meta in engine.list_models():
        if meta.get("mode") == "chat":
            return str(meta["id"])
    return ids[0]


def _load_engine(
    args: argparse.Namespace,
) -> tuple[InferenceEngine, str, str]:
    """Nạp InferenceEngine từ checkpoint thật hoặc trọng số tổng hợp (khi được yêu cầu)."""
    if not args.synthetic_weights:
        cfg = ServingConfig.from_yaml(args.serving_config)
        engine = InferenceEngine.from_config(cfg)
        model_id = _select_target_model_id(engine, args.model_id)
        return engine, model_id, "real_checkpoint"

    raw_cfg = yaml.safe_load(Path(args.synthetic_config).read_text(encoding="utf-8"))
    if not isinstance(raw_cfg, dict):
        raise TypeError(f"Config mô hình '{args.synthetic_config}' không hợp lệ.")
    gpt_cfg = GPTConfig.from_yaml(args.synthetic_config)

    tok_candidate = Path(args.tokenizer_path)
    if tok_candidate.is_file():
        tokenizer = Tokenizer.from_file(str(tok_candidate))
    else:
        tokenizer = _build_in_memory_tokenizer(gpt_cfg.vocab_size)

    torch.manual_seed(args.seed)
    model = GPT(gpt_cfg)
    model.eval()
    model_id = args.model_id or str(raw_cfg.get("model_name", "synthetic-gpt"))
    engine = InferenceEngine.from_in_memory(
        models={model_id: model},
        tokenizer=tokenizer,
        device="cpu",
        modes={model_id: "chat"},
        max_concurrency=args.engine_max_concurrency,
    )
    return (
        engine,
        model_id,
        f"synthetic random weights — chỉ đo latency/throughput ({args.synthetic_config})",
    )


def _benchmark_prefill(
    engine: InferenceEngine,
    model_id: str,
    *,
    max_new_tokens: int,
    repeats: int,
    proc: psutil.Process,
    peak_rss_mb: float,
) -> tuple[dict[str, Any], float]:
    """Đo tách riêng thời gian prefill forward `model(prompt_ids, use_cache=True)`."""
    model = engine.get_model(model_id)
    device = model.lm_head.weight.device
    encoded_prompts = [
        engine.encode_chat_prompt(
            model_id,
            [{"role": "user", "content": item["prompt"]}],
            max_new_tokens,
        )[1]
        for item in BENCHMARK_PROMPTS
    ]
    tensors = [torch.tensor([ids], dtype=torch.long, device=device) for ids in encoded_prompts]

    with torch.inference_mode():
        # 1 lượt warm-up loại khỏi thống kê
        for x in tensors:
            _ = model(x, use_cache=True)
        peak_rss_mb = _sample_rss_mb(proc, peak_rss_mb)

        latencies_ms: list[float] = []
        for _ in range(repeats):
            for x in tensors:
                t0 = time.perf_counter()
                _ = model(x, use_cache=True)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            peak_rss_mb = _sample_rss_mb(proc, peak_rss_mb)

    summary = _summarize_ms(latencies_ms)
    summary["prompt_token_lengths"] = [len(ids) for ids in encoded_prompts]
    return summary, peak_rss_mb


def _benchmark_decode_greedy(
    engine: InferenceEngine,
    model_id: str,
    *,
    max_new_tokens: int,
    repeats: int,
    seed: int,
    proc: psutil.Process,
    peak_rss_mb: float,
) -> tuple[dict[str, Any], float]:
    """Đo Greedy streaming qua `engine.stream_chat`: TTFT, TPOT, tokens/sec."""

    def _run_once(prompt: str, run_seed: int) -> tuple[float, float, float, int]:
        torch.manual_seed(run_seed)
        t_start = time.perf_counter()
        ttft_s: float | None = None
        comp_tokens = 0
        for evt in engine.stream_chat(
            model_id,
            [{"role": "user", "content": prompt}],
            max_tokens=max_new_tokens,
            temperature=0.0,
            top_k=None,
            top_p=None,
            min_p=None,
            repetition_penalty=1.0,
            no_repeat_ngram_size=0,
            use_cache=True,
            best_of=1,
            source_prompt=prompt,
        ):
            if evt["event"] == "delta" and ttft_s is None:
                ttft_s = time.perf_counter() - t_start
            elif evt["event"] == "done":
                comp_tokens = int(evt.get("completion_tokens", 0))
        total_s = max(time.perf_counter() - t_start, 1e-6)
        if ttft_s is None:
            ttft_s = total_s
        decode_tail_s = max(0.0, total_s - ttft_s)
        tpot_ms = (decode_tail_s * 1000.0) / max(1, comp_tokens - 1) if comp_tokens > 1 else 0.0
        tok_s = comp_tokens / total_s
        return ttft_s * 1000.0, tpot_ms, tok_s, comp_tokens

    # 1 lượt warm-up
    for item in BENCHMARK_PROMPTS:
        _run_once(item["prompt"], seed)
    peak_rss_mb = _sample_rss_mb(proc, peak_rss_mb)

    ttft_list: list[float] = []
    tpot_list: list[float] = []
    tok_s_list: list[float] = []
    total_tokens = 0
    total_ms_acc = 0.0

    for rep in range(repeats):
        for idx_p, item in enumerate(BENCHMARK_PROMPTS):
            ttft_ms, tpot_ms, tok_s, n_tok = _run_once(item["prompt"], seed + rep * 100 + idx_p)
            ttft_list.append(ttft_ms)
            if n_tok > 1:
                tpot_list.append(tpot_ms)
            tok_s_list.append(tok_s)
            total_tokens += n_tok
            total_ms_acc += (n_tok / tok_s) * 1000.0 if tok_s > 0 else 0.0
        peak_rss_mb = _sample_rss_mb(proc, peak_rss_mb)

    aggregate_tok_s = total_tokens / max(total_ms_acc / 1000.0, 1e-6)
    return (
        {
            "ttft": _summarize_ms(ttft_list),
            "tpot": _summarize_ms(tpot_list),
            "tokens_per_sec_mean": round(statistics.fmean(tok_s_list), 2),
            "tokens_per_sec_p50": round(_percentile(tok_s_list, 50.0), 2),
            "aggregate_tokens_per_sec": round(aggregate_tok_s, 2),
            "total_generated_tokens": total_tokens,
            "runs": len(tok_s_list),
        },
        peak_rss_mb,
    )


def _benchmark_best_of_3(
    engine: InferenceEngine,
    model_id: str,
    *,
    max_new_tokens: int,
    repeats: int,
    seed: int,
    proc: psutil.Process,
    peak_rss_mb: float,
) -> tuple[dict[str, Any], float]:
    """Đo Best-of-3 trên 2 prompt chuẩn làm baseline cho GĐ2.3."""
    target_prompts = BENCHMARK_PROMPTS[:2]

    def _run_once(prompt: str, run_seed: int) -> tuple[float, int]:
        torch.manual_seed(run_seed)
        t0 = time.perf_counter()
        res = engine.chat(
            model_id,
            [{"role": "user", "content": prompt}],
            max_tokens=max_new_tokens,
            temperature=0.7,
            top_k=40,
            top_p=0.9,
            min_p=0.1,
            repetition_penalty=1.2,
            no_repeat_ngram_size=3,
            penalize_prompt=False,
            use_cache=True,
            best_of=3,
            source_prompt=prompt,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return elapsed_ms, int(res.get("completion_tokens", 0))

    for item in target_prompts:
        _run_once(item["prompt"], seed)
    peak_rss_mb = _sample_rss_mb(proc, peak_rss_mb)

    latencies_ms: list[float] = []
    tokens_total = 0
    for rep in range(repeats):
        for idx_p, item in enumerate(target_prompts):
            ms, n_tok = _run_once(item["prompt"], seed + rep * 10 + idx_p)
            latencies_ms.append(ms)
            tokens_total += n_tok
        peak_rss_mb = _sample_rss_mb(proc, peak_rss_mb)

    total_sec = max(sum(latencies_ms) / 1000.0, 1e-6)
    summary = _summarize_ms(latencies_ms)
    summary["effective_tokens_per_sec"] = round(tokens_total / total_sec, 2)
    summary["total_winner_tokens"] = tokens_total
    return summary, peak_rss_mb


def _find_free_port() -> int:
    """Mở socket tạm trên 127.0.0.1:0 để lấy số cổng trống."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextmanager
def _run_background_uvicorn(app_instance: Any, host: str, port: int) -> Iterator[str]:
    """Chạy FastAPI/Uvicorn trên thread nền với startup/shutdown đồng bộ an toàn."""
    config = uvicorn.Config(
        app_instance,
        host=host,
        port=port,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(config)
    # Vô hiệu hóa cài đặt signal handler khi chạy ngoài main thread
    server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.perf_counter() + 15.0
        while time.perf_counter() < deadline:
            if server.started:
                break
            if not thread.is_alive():
                raise RuntimeError("Uvicorn server dừng đột ngột trước khi sẵn sàng.")
            time.sleep(0.05)
        else:
            raise TimeoutError("Hết thời gian chờ Uvicorn server khởi động.")
        yield f"http://{host}:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


async def _measure_health_under_load_async(
    base_url: str,
    model_id: str,
    *,
    concurrency: int,
    max_new_tokens: int,
    best_of: int,
) -> dict[str, Any]:
    """Bắn đồng thời `concurrency` luồng SSE nặng và đo độ trễ `/health` song song."""
    limits = httpx.Limits(max_connections=concurrency + 16, max_keepalive_connections=concurrency + 8)
    status_counts: Counter[int] = Counter()
    sse_ttft_ms: list[float] = []
    health_idle_ms: list[float] = []
    health_ms: list[float] = []
    health_errors = 0

    async with httpx.AsyncClient(base_url=base_url, timeout=120.0, limits=limits) as client:
        for _ in range(10):
            t_h = time.perf_counter()
            r_idle = await client.get("/health")
            if r_idle.status_code == 200:
                health_idle_ms.append((time.perf_counter() - t_h) * 1000.0)

        done_event = asyncio.Event()

        async def _load_worker(worker_idx: int) -> None:
            prompt_item = BENCHMARK_PROMPTS[worker_idx % len(BENCHMARK_PROMPTS)]
            payload = {
                "model": model_id,
                "messages": [{"role": "user", "content": prompt_item["prompt"]}],
                "max_tokens": max_new_tokens,
                "temperature": 0.7 if best_of > 1 else 0.0,
                "top_p": 0.9,
                "min_p": 0.1 if best_of > 1 else None,
                "repetition_penalty": 1.15 if best_of > 1 else 1.0,
                "best_of": best_of,
                "stream": True,
                "use_cache": True,
            }
            t_req = time.perf_counter()
            first_delta = False
            async with client.stream("POST", "/v1/chat/completions", json=payload) as resp:
                status_counts[resp.status_code] += 1
                async for line in resp.aiter_lines():
                    if not line.startswith("data:") or first_delta:
                        continue
                    data_str = line.removeprefix("data:").strip()
                    if data_str == "[DONE]":
                        break
                    with suppress(json.JSONDecodeError):
                        chunk = json.loads(data_str)
                        choices = chunk.get("choices") or []
                        delta_txt = choices[0].get("delta", {}).get("content") if choices else None
                        if delta_txt:
                            first_delta = True
                            sse_ttft_ms.append((time.perf_counter() - t_req) * 1000.0)

        async def _probe_health() -> None:
            nonlocal health_errors
            attempts = 0
            while not done_event.is_set() or attempts < 10:
                t_h = time.perf_counter()
                try:
                    r = await client.get("/health")
                    if r.status_code == 200:
                        health_ms.append((time.perf_counter() - t_h) * 1000.0)
                    else:
                        health_errors += 1
                except httpx.HTTPError:
                    health_errors += 1
                attempts += 1
                if done_event.is_set() and attempts >= 10:
                    break
                await asyncio.sleep(0.02)

        probe_task = asyncio.create_task(_probe_health())
        workers = [asyncio.create_task(_load_worker(i)) for i in range(concurrency)]
        await asyncio.gather(*workers)
        done_event.set()
        await probe_task

    return {
        "concurrency": concurrency,
        "load_best_of": best_of,
        "load_http_status_counts": {str(k): int(v) for k, v in sorted(status_counts.items())},
        "health_errors": health_errors,
        "health_idle_latency": _summarize_ms(health_idle_ms),
        "health_latency": _summarize_ms(health_ms),
        "http_sse_ttft": _summarize_ms(sse_ttft_ms),
    }


def _benchmark_health_under_load(
    engine: InferenceEngine,
    model_id: str,
    *,
    concurrency: int,
    max_new_tokens: int,
    best_of: int,
    server_url: str | None,
    proc: psutil.Process,
    peak_rss_mb: float,
) -> tuple[dict[str, Any], float]:
    """Chạy tải HTTP đồng thời (tự khởi tạo Uvicorn nội bộ nếu không truyền `--server-url`)."""
    if server_url:
        res = asyncio.run(
            _measure_health_under_load_async(
                server_url.rstrip("/"),
                model_id,
                concurrency=concurrency,
                max_new_tokens=max_new_tokens,
                best_of=best_of,
            )
        )
        peak_rss_mb = _sample_rss_mb(proc, peak_rss_mb)
        return res, peak_rss_mb

    app_instance = create_app(engine=engine, serve_static=False)
    port = _find_free_port()
    with _run_background_uvicorn(app_instance, "127.0.0.1", port) as base_url:
        res = asyncio.run(
            _measure_health_under_load_async(
                base_url,
                model_id,
                concurrency=concurrency,
                max_new_tokens=max_new_tokens,
                best_of=best_of,
            )
        )
    peak_rss_mb = _sample_rss_mb(proc, peak_rss_mb)
    return res, peak_rss_mb


def _extract_flat_metrics(report: dict[str, Any]) -> list[tuple[str, float | None, str]]:
    """Trích xuất các chỉ số cốt lõi dạng `(tên, giá_trị, đơn_vị)` để đối chiếu Trước/Sau."""
    prefill = report.get("prefill", {})
    greedy = report.get("decode_greedy", {})
    ttft = greedy.get("ttft", {})
    tpot = greedy.get("tpot", {})
    bo3 = report.get("best_of_3", {})
    mem = report.get("memory", {})
    docker = report.get("docker", {})
    hul = report.get("health_under_load", {})
    hl = hul.get("health_latency", {}) if isinstance(hul, dict) else {}

    return [
        ("Prefill p50", prefill.get("p50_ms"), "ms"),
        ("Prefill p95", prefill.get("p95_ms"), "ms"),
        ("TTFT p50 (Greedy)", ttft.get("p50_ms"), "ms"),
        ("TTFT p95 (Greedy)", ttft.get("p95_ms"), "ms"),
        ("TPOT p50 (Greedy)", tpot.get("p50_ms"), "ms/tok"),
        ("TPOT p95 (Greedy)", tpot.get("p95_ms"), "ms/tok"),
        ("Throughput Mean (Greedy)", greedy.get("tokens_per_sec_mean"), "tok/s"),
        ("Best-of-3 p50", bo3.get("p50_ms"), "ms"),
        ("Best-of-3 p95", bo3.get("p95_ms"), "ms"),
        ("/health p50 under load", hl.get("p50_ms"), "ms"),
        ("/health p95 under load", hl.get("p95_ms"), "ms"),
        ("Peak RSS RAM", mem.get("peak_rss_mb"), "MB"),
        ("Docker API Image", docker.get("size_mb"), "MB"),
    ]


def format_comparison_markdown(
    current: dict[str, Any], baseline: dict[str, Any] | None = None
) -> str:
    """Định dạng bảng kết quả Markdown (kèm cột Trước vs Sau nếu truyền `--compare`)."""
    cur_rows = _extract_flat_metrics(current)
    lines: list[str] = []

    if baseline is None:
        lines.append("| Chỉ số | Giá trị | Đơn vị |")
        lines.append("| :--- | ---: | :--- |")
        for name, val, unit in cur_rows:
            val_str = "N/A" if val is None else f"{val:.2f}"
            lines.append(f"| {name} | {val_str} | {unit} |")
        return "\n".join(lines)

    base_map = {name: val for name, val, _ in _extract_flat_metrics(baseline)}
    lines.append("| Chỉ số | Trước (Baseline) | Sau (Hiện tại) | Chênh lệch (%) | Đơn vị |")
    lines.append("| :--- | ---: | ---: | ---: | :--- |")
    for name, cur_val, unit in cur_rows:
        base_val = base_map.get(name)
        b_str = "N/A" if base_val is None else f"{base_val:.2f}"
        c_str = "N/A" if cur_val is None else f"{cur_val:.2f}"
        if base_val not in (None, 0) and cur_val is not None:
            pct = ((float(cur_val) - float(base_val)) / float(base_val)) * 100.0
            delta_str = f"{pct:+.1f}%"
        else:
            delta_str = "N/A"
        lines.append(f"| {name} | {b_str} | {c_str} | {delta_str} | {unit} |")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Phân tích tham số dòng lệnh."""
    parser = argparse.ArgumentParser(
        description="Đo hiệu năng chuẩn hóa (Serving & Inference) cho Mini-GPT Tiếng Việt."
    )
    parser.add_argument("--serving-config", default="configs/serving.yaml")
    parser.add_argument("--model-id", default=None, help="Tên model_id trong engine.")
    parser.add_argument("--repeats", type=int, default=5, help="Số lượt lặp đo (mặc định 5).")
    parser.add_argument("--max-new-tokens", type=int, default=64, help="Số token sinh tối đa.")
    parser.add_argument("--seed", type=int, default=42, help="Seed cố định.")
    parser.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="Số request `/v1/chat/completions` đồng thời khi đo `/health` dưới tải.",
    )
    parser.add_argument(
        "--load-best-of",
        type=int,
        default=1,
        help="Giá trị best_of cho bài test tải HTTP đồng thời.",
    )
    parser.add_argument(
        "--server-url",
        default=None,
        help="URL server đang chạy (nếu bỏ trống sẽ tự khởi tạo Uvicorn nội bộ).",
    )
    parser.add_argument("--skip-http-load", action="store_true", help="Bỏ qua bài đo tải HTTP.")
    parser.add_argument(
        "--synthetic-weights",
        action="store_true",
        help="Dùng trọng số ngẫu nhiên theo YAML (chỉ đo latency/throughput).",
    )
    parser.add_argument("--synthetic-config", default="configs/gpt_20m_modern.yaml")
    parser.add_argument("--tokenizer-path", default="checkpoints/export_sft/tokenizer.json")
    parser.add_argument(
        "--engine-max-concurrency",
        type=int,
        default=2,
        help="max_concurrency khi khởi tạo engine chế độ synthetic.",
    )
    parser.add_argument("--output-json", default=None, help="Đường dẫn lưu JSON kết quả.")
    parser.add_argument(
        "--compare",
        default=None,
        help="Đường dẫn JSON baseline để in bảng đối chiếu Trước vs Sau.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Điểm vào chính cho script benchmark."""
    args = parse_args(argv)
    os.chdir(REPO_ROOT)

    proc = psutil.Process(os.getpid())
    rss_before_mb = proc.memory_info().rss / (1024 * 1024)
    peak_rss_mb = rss_before_mb

    engine, model_id, weights_source = _load_engine(args)
    rss_after_load_mb = proc.memory_info().rss / (1024 * 1024)
    peak_rss_mb = max(peak_rss_mb, rss_after_load_mb)

    model = engine.get_model(model_id)
    branch, commit = _git_info()
    env_info: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "logical_cores": os.cpu_count(),
        "physical_cores": psutil.cpu_count(logical=False),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "git_branch": branch,
        "git_commit": commit,
        "weights_source": weights_source,
        "model_id": model_id,
        "model_arch": model.config.arch,
        "num_params": model.count_parameters(),
        "block_size": model.config.block_size,
        "vocab_size": model.config.vocab_size,
        "repeats": args.repeats,
        "max_new_tokens": args.max_new_tokens,
        "seed": args.seed,
    }

    prefill_stats, peak_rss_mb = _benchmark_prefill(
        engine,
        model_id,
        max_new_tokens=args.max_new_tokens,
        repeats=args.repeats,
        proc=proc,
        peak_rss_mb=peak_rss_mb,
    )
    greedy_stats, peak_rss_mb = _benchmark_decode_greedy(
        engine,
        model_id,
        max_new_tokens=args.max_new_tokens,
        repeats=args.repeats,
        seed=args.seed,
        proc=proc,
        peak_rss_mb=peak_rss_mb,
    )
    bo3_stats, peak_rss_mb = _benchmark_best_of_3(
        engine,
        model_id,
        max_new_tokens=args.max_new_tokens,
        repeats=args.repeats,
        seed=args.seed,
        proc=proc,
        peak_rss_mb=peak_rss_mb,
    )

    health_stats: dict[str, Any] | None = None
    if not args.skip_http_load:
        health_stats, peak_rss_mb = _benchmark_health_under_load(
            engine,
            model_id,
            concurrency=args.concurrency,
            max_new_tokens=args.max_new_tokens,
            best_of=args.load_best_of,
            server_url=args.server_url,
            proc=proc,
            peak_rss_mb=peak_rss_mb,
        )

    docker_stats = _docker_api_image_info("mini-gpt-vi-api")

    report: dict[str, Any] = {
        "environment": env_info,
        "prefill": prefill_stats,
        "decode_greedy": greedy_stats,
        "best_of_3": bo3_stats,
        "memory": {
            "rss_before_load_mb": round(rss_before_mb, 2),
            "rss_after_load_mb": round(rss_after_load_mb, 2),
            "peak_rss_mb": round(peak_rss_mb, 2),
        },
        "health_under_load": health_stats,
        "docker": docker_stats,
    }

    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    baseline_data: dict[str, Any] | None = None
    if args.compare:
        baseline_data = json.loads(Path(args.compare).read_text(encoding="utf-8"))

    print(f"# Benchmark Mini-GPT Tiếng Việt ({weights_source})")
    print(f"- Model: `{model_id}` | arch=`{model.config.arch}` | params=`{model.count_parameters():,}`")
    print(f"- Hardware: `{env_info['cpu']}` ({env_info['logical_cores']} threads, {env_info['ram_total_gb']} GB RAM)")
    print()
    print(format_comparison_markdown(report, baseline_data))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
