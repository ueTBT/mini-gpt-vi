"""Kiểm thử độ bền Serving (GĐ1): executor tách rời, hủy SSE, hàng đợi 503, giới hạn cứng, /metrics và Auto-Tune."""

from __future__ import annotations

import asyncio
import math
import socket
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
import torch
import uvicorn
from fastapi.testclient import TestClient

import app as demo_app
from serving.api import create_app
from serving.autotune import score_candidate
from serving.engine import InferenceEngine, ServingConfig
from src.models.gpt import GPT, GPTConfig
from tests.test_v2_system import _tiny_cfg, _train_tiny_vi_tokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextmanager
def _live_uvicorn(app_instance: Any) -> Iterator[str]:
    port = _find_free_port()
    config = uvicorn.Config(
        app_instance,
        host="127.0.0.1",
        port=port,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(config)
    server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.perf_counter() + 10.0
        while time.perf_counter() < deadline:
            if server.started:
                break
            if not thread.is_alive():
                raise RuntimeError("Uvicorn test server exited unexpectedly.")
            time.sleep(0.02)
        else:
            raise TimeoutError("Timed out waiting for Uvicorn test server.")
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


def _make_tiny_engine(
    tmp_path: Path,
    *,
    block_size: int = 48,
    max_concurrency: int = 2,
    max_queue_size: int = 8,
    queue_timeout_s: float = 5.0,
    retry_after_sec: int = 2,
    max_output_tokens: int = 256,
    max_prompt_chars: int = 4096,
    max_prompt_tokens: int = 1024,
    auto_tune_enabled: bool = True,
) -> tuple[InferenceEngine, GPT]:
    tok_path = tmp_path / "tokenizer.json"
    tok = _train_tiny_vi_tokenizer(tok_path, vocab_size=256)
    torch.manual_seed(42)
    cfg = GPTConfig(
        vocab_size=256,
        block_size=block_size,
        n_layer=2,
        n_head=4,
        n_embd=32,
        dropout=0.0,
        bias=False,
        arch="modern",
        use_sdpa=True,
    )
    sft_model = GPT(cfg)
    pre_model = GPT(_tiny_cfg("classic"))
    engine = InferenceEngine.from_in_memory(
        models={"mini-gpt-vi-sft": sft_model, "mini-gpt-vi-pretrain": pre_model},
        tokenizer=tok,  # type: ignore[arg-type]
        device="cpu",
        max_concurrency=max_concurrency,
        max_queue_size=max_queue_size,
        queue_timeout_s=queue_timeout_s,
        retry_after_sec=retry_after_sec,
        max_output_tokens=max_output_tokens,
        max_prompt_chars=max_prompt_chars,
        max_prompt_tokens=max_prompt_tokens,
        auto_tune_enabled=auto_tune_enabled,
    )
    return engine, sft_model


def test_serving_yaml_parses_gd1_bounds() -> None:
    """Kiểm tra ``configs/serving.yaml`` đọc đúng toàn bộ cấu hình hàng đợi và giới hạn GĐ1."""
    cfg = ServingConfig.from_yaml(REPO_ROOT / "configs" / "serving.yaml")
    assert cfg.max_concurrency >= 1
    assert cfg.max_queue_size >= 1
    assert cfg.queue_timeout_s > 0.0
    assert cfg.retry_after_sec >= 1
    assert cfg.max_output_tokens == 256
    assert cfg.max_prompt_chars == 4096
    assert cfg.max_prompt_tokens == 1024
    assert cfg.auto_tune_enabled is True


def test_health_p95_under_heavy_concurrent_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mục 1.1: `/health` đạt p95 < 100 ms kể cả khi toàn bộ worker đang bận xử lý."""
    engine, model = _make_tiny_engine(
        tmp_path,
        max_concurrency=2,
        max_queue_size=12,
        queue_timeout_s=10.0,
    )
    orig_step = model._forward_decode_step

    def _slow_step(seq: torch.Tensor, past: Any, use_cache: bool) -> Any:
        time.sleep(0.012)
        return orig_step(seq, past, use_cache)

    monkeypatch.setattr(model, "_forward_decode_step", _slow_step)
    app = create_app(engine=engine, serve_static=False)

    async def _exercise(base_url: str) -> list[float]:
        health_latencies_ms: list[float] = []
        done = asyncio.Event()
        async with httpx.AsyncClient(base_url=base_url, timeout=30.0) as client:

            async def _worker(idx: int) -> None:
                payload = {
                    "model": "mini-gpt-vi-sft",
                    "messages": [{"role": "user", "content": "Thủ đô của Việt Nam là gì?"}],
                    "max_tokens": 10,
                    "temperature": 0.0,
                    "stream": (idx % 2 == 0),
                }
                r = await client.post("/v1/chat/completions", json=payload)
                assert r.status_code == 200

            async def _prober() -> None:
                while not done.is_set() or len(health_latencies_ms) < 25:
                    t0 = time.perf_counter()
                    rh = await client.get("/health")
                    assert rh.status_code == 200
                    health_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                    if done.is_set() and len(health_latencies_ms) >= 25:
                        break
                    await asyncio.sleep(0.015)

            probe_task = asyncio.create_task(_prober())
            await asyncio.gather(*[_worker(i) for i in range(6)])
            done.set()
            await probe_task
        return health_latencies_ms

    try:
        with _live_uvicorn(app) as base_url:
            latencies = asyncio.run(_exercise(base_url))
        ordered = sorted(latencies)
        p95 = ordered[math.ceil(0.95 * (len(ordered) - 1))]
        assert len(ordered) >= 25
        assert p95 < 100.0
        assert engine.active_requests == 0
        assert engine.queue_depth == 0
    finally:
        engine.shutdown(wait=True)


@pytest.mark.parametrize("best_of", [1, 3])
def test_sse_disconnect_stops_decode_within_one_step_and_releases_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, best_of: int
) -> None:
    """Mục 1.2: Ngắt kết nối SSE giữa chừng làm decode dừng ngay và trả slot (kể cả best_of=3)."""
    engine, model = _make_tiny_engine(
        tmp_path,
        max_concurrency=1,
        max_queue_size=4,
        queue_timeout_s=5.0,
    )
    orig_step = model._forward_decode_step
    orig_adjust = model._adjust_next_logits
    step_count = 0
    step_lock = threading.Lock()
    two_steps_ran = threading.Event()

    def _counted_step(seq: torch.Tensor, past: Any, use_cache: bool) -> Any:
        nonlocal step_count
        time.sleep(0.035)
        with step_lock:
            step_count += 1
            if step_count >= 2:
                two_steps_ran.set()
        return orig_step(seq, past, use_cache)

    def _never_stop_early(*args: Any, **kwargs: Any) -> torch.Tensor:
        logits = orig_adjust(*args, **kwargs)
        logits[:, 1] = -1e9  # Ẩn token EOS để đảm bảo có tối đa 30 bước nếu không hủy
        return logits

    monkeypatch.setattr(model, "_forward_decode_step", _counted_step)
    monkeypatch.setattr(model, "_adjust_next_logits", _never_stop_early)
    app = create_app(engine=engine, serve_static=False)

    async def _abort_client(base_url: str) -> None:
        async with httpx.AsyncClient(base_url=base_url, timeout=15.0) as client:
            req_task = asyncio.create_task(
                client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "mini-gpt-vi-sft",
                        "messages": [{"role": "user", "content": "Giải thích trí tuệ nhân tạo"}],
                        "max_tokens": 30,
                        "temperature": 0.7 if best_of > 1 else 0.0,
                        "best_of": best_of,
                        "stream": True,
                    },
                )
            )
            # Chờ đúng 2 bước decode xảy ra rồi chủ động đóng kết nối HTTP client
            while not two_steps_ran.is_set():
                await asyncio.sleep(0.01)
            req_task.cancel()
            try:
                await req_task
            except asyncio.CancelledError:
                pass

    try:
        with _live_uvicorn(app) as base_url:
            asyncio.run(_abort_client(base_url))
            deadline = time.perf_counter() + 2.0
            while engine.active_requests > 0 and time.perf_counter() < deadline:
                time.sleep(0.02)

            assert engine.active_requests == 0
            assert engine.queue_depth == 0
            assert step_count < 12

            # Kiểm tra server vẫn phục vụ bình thường sau hủy
            r_ok = httpx.post(
                f"{base_url}/v1/chat/completions",
                json={
                    "model": "mini-gpt-vi-sft",
                    "messages": [{"role": "user", "content": "Xin chào"}],
                    "max_tokens": 2,
                    "temperature": 0.0,
                    "stream": False,
                },
                timeout=10.0,
            )
            assert r_ok.status_code == 200
    finally:
        engine.shutdown(wait=True)


def test_bounded_queue_full_and_timeout_return_503_with_retry_after(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mục 1.3: Đầy hàng đợi hoặc hết timeout đều trả HTTP 503 + Retry-After (cả non-stream & SSE)."""
    engine, model = _make_tiny_engine(
        tmp_path,
        max_concurrency=1,
        max_queue_size=1,
        queue_timeout_s=0.18,
        retry_after_sec=3,
    )
    orig_step = model._forward_decode_step
    gate_lock = threading.Lock()
    first_entered = threading.Event()
    release_first = threading.Event()
    use_blocker = True

    def _blocking_step(seq: torch.Tensor, past: Any, use_cache: bool) -> Any:
        with gate_lock:
            block_now = use_blocker
        if block_now:
            first_entered.set()
            release_first.wait(timeout=5.0)
        return orig_step(seq, past, use_cache)

    monkeypatch.setattr(model, "_forward_decode_step", _blocking_step)
    app = create_app(engine=engine, serve_static=False)

    async def _run(base_url: str) -> None:
        nonlocal use_blocker
        async with httpx.AsyncClient(base_url=base_url, timeout=15.0) as client:
            # Yêu cầu #1: chiếm slot duy nhất
            req1 = asyncio.create_task(
                client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "mini-gpt-vi-sft",
                        "messages": [{"role": "user", "content": "Thủ đô"}],
                        "max_tokens": 2,
                        "stream": False,
                    },
                )
            )
            while not first_entered.is_set():
                await asyncio.sleep(0.01)

            # Yêu cầu #2: vào hàng đợi giới hạn (kích thước tối đa = 1)
            req2 = asyncio.create_task(
                client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "mini-gpt-vi-sft",
                        "messages": [{"role": "user", "content": "Hàng đợi"}],
                        "max_tokens": 2,
                        "stream": False,
                    },
                )
            )
            deadline = time.perf_counter() + 1.0
            while engine.queue_depth < 1 and time.perf_counter() < deadline:
                await asyncio.sleep(0.01)
            assert engine.active_requests == 1
            assert engine.queue_depth == 1

            # Yêu cầu #3 (SSE stream=True) & #4 (non-stream): hàng đợi đã đầy -> 503 + Retry-After ngay lập tức
            r_sse_full = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "mini-gpt-vi-sft",
                    "messages": [{"role": "user", "content": "Quá tải SSE"}],
                    "max_tokens": 2,
                    "stream": True,
                },
            )
            assert r_sse_full.status_code == 503
            assert r_sse_full.headers.get("retry-after") == "3"

            r_sync_full = await client.post(
                "/v1/generate",
                json={"model": "mini-gpt-vi-pretrain", "prompt": "Quá tải", "max_new_tokens": 2},
            )
            assert r_sync_full.status_code == 503
            assert r_sync_full.headers.get("retry-after") == "3"

            # Chờ Yêu cầu #2 hết timeout (0.18s) -> trả 503 + Retry-After
            r2 = await req2
            assert r2.status_code == 503
            assert r2.headers.get("retry-after") == "3"

            # Mở khóa Yêu cầu #1 -> hoàn tất sạch và giải phóng hoàn toàn slot
            with gate_lock:
                use_blocker = False
            release_first.set()
            r1 = await req1
            assert r1.status_code == 200
            assert engine.active_requests == 0
            assert engine.queue_depth == 0

            # Lượt mới phục vụ 200 bình thường
            r_after = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "mini-gpt-vi-sft",
                    "messages": [{"role": "user", "content": "Khôi phục"}],
                    "max_tokens": 2,
                    "stream": False,
                },
            )
            assert r_after.status_code == 200

    try:
        with _live_uvicorn(app) as base_url:
            asyncio.run(_run(base_url))
    finally:
        engine.shutdown(wait=True)


def test_hard_limits_max_tokens_and_prompt_length(tmp_path: Path) -> None:
    """Mục 1.4: Kiểm tra mọi trường hợp vượt trần `max_output_tokens`, `max_prompt_chars` và `max_prompt_tokens`."""
    engine, _ = _make_tiny_engine(
        tmp_path,
        block_size=48,
        max_output_tokens=16,
        max_prompt_chars=90,
        max_prompt_tokens=18,
    )
    app = create_app(engine=engine, serve_static=False)
    try:
        with TestClient(app) as client:
            # 1. Vượt trần max_output_tokens (cấu hình engine 16 & Pydantic 256)
            assert (
                client.post(
                    "/v1/generate",
                    json={"model": "mini-gpt-vi-pretrain", "prompt": "Hà Nội", "max_new_tokens": 17},
                ).status_code
                == 422
            )
            assert (
                client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "mini-gpt-vi-sft",
                        "messages": [{"role": "user", "content": "Hà Nội"}],
                        "max_tokens": 17,
                    },
                ).status_code
                == 422
            )
            assert (
                client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "mini-gpt-vi-sft",
                        "messages": [{"role": "user", "content": "Hà Nội"}],
                        "max_tokens": 300,
                    },
                ).status_code
                == 422
            )

            # 2. Vượt trần ký tự prompt (91 > 90)
            long_chars = "a " * 46  # 92 chars
            assert (
                client.post(
                    "/v1/generate",
                    json={"model": "mini-gpt-vi-pretrain", "prompt": long_chars, "max_new_tokens": 4},
                ).status_code
                == 422
            )
            assert (
                client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "mini-gpt-vi-sft",
                        "messages": [{"role": "user", "content": long_chars}],
                        "max_tokens": 4,
                    },
                ).status_code
                == 422
            )
            assert (
                client.post(
                    "/v1/inspect/next-tokens",
                    json={"model": "mini-gpt-vi-sft", "text": long_chars},
                ).status_code
                == 422
            )

            # 3. Vượt trần số token (<= 90 ký tự nhưng > 18 token)
            many_tokens_text = "x y z w " * 10  # 80 chars, > 18 tokens
            assert (
                client.post(
                    "/v1/generate",
                    json={"model": "mini-gpt-vi-pretrain", "prompt": many_tokens_text, "max_new_tokens": 4},
                ).status_code
                == 422
            )
            assert (
                client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "mini-gpt-vi-sft",
                        "messages": [{"role": "user", "content": many_tokens_text}],
                        "max_tokens": 4,
                    },
                ).status_code
                == 422
            )
            assert (
                client.post(
                    "/v1/inspect/next-tokens",
                    json={"model": "mini-gpt-vi-sft", "token_ids": list(range(5, 25))},
                ).status_code
                == 422
            )

            # 4. Đầu vào hợp lệ vẫn thành công 200
            r_valid = client.post(
                "/v1/chat/completions",
                json={
                    "model": "mini-gpt-vi-sft",
                    "messages": [{"role": "user", "content": "Thủ đô"}],
                    "max_tokens": 8,
                    "temperature": 0.0,
                },
            )
            assert r_valid.status_code == 200
    finally:
        engine.shutdown(wait=True)


def test_prometheus_metrics_endpoint_and_no_prompt_leakage(tmp_path: Path) -> None:
    """Mục 1.6: `/metrics` xuất đủ Prometheus metrics và không rò rỉ nội dung prompt vào nhãn."""
    engine, _ = _make_tiny_engine(tmp_path)
    secret_prompt = "BI_MAT_NGUOI_DUNG_XYZ_999"
    app = create_app(engine=engine, serve_static=False)
    try:
        with TestClient(app) as client:
            r0 = client.get("/metrics")
            assert r0.status_code == 200
            assert "text/plain" in r0.headers["content-type"]
            assert "queue_depth 0" in r0.text
            assert "active_requests 0" in r0.text

            r_chat = client.post(
                "/v1/chat/completions",
                json={
                    "model": "mini-gpt-vi-sft",
                    "messages": [{"role": "user", "content": secret_prompt}],
                    "max_tokens": 6,
                    "temperature": 0.0,
                    "stream": False,
                },
            )
            assert r_chat.status_code == 200

            with client.stream(
                "POST",
                "/v1/generate",
                json={
                    "model": "mini-gpt-vi-pretrain",
                    "prompt": secret_prompt,
                    "max_new_tokens": 6,
                    "temperature": 0.0,
                    "stream": True,
                },
            ) as resp_sse:
                assert resp_sse.status_code == 200
                _ = "".join(resp_sse.iter_text())

            r_metrics = client.get("/metrics")
            assert r_metrics.status_code == 200
            body = r_metrics.text
            for metric_name in (
                "ttft_seconds_bucket",
                "ttft_seconds_sum",
                "ttft_seconds_count",
                "tpot_seconds_bucket",
                "tokens_per_second_bucket",
                "queue_depth",
                "active_requests",
                "requests_total",
            ):
                assert metric_name in body
            assert secret_prompt not in body
    finally:
        engine.shutdown(wait=True)


def test_nginx_and_gpu_build_configs_hardening() -> None:
    """Mục 1.5, 1.6 & Q7: Nginx rate limit 429, giữ không buffer SSE, chặn `/metrics` và CUDA arg."""
    nginx_conf = (REPO_ROOT / "docker" / "nginx.conf").read_text(encoding="utf-8")
    assert "limit_req_zone $binary_remote_addr" in nginx_conf
    assert "limit_req zone=" in nginx_conf
    assert "limit_req_status 429;" in nginx_conf
    assert "proxy_buffering off;" in nginx_conf
    assert "location ^~ /metrics" in nginx_conf
    assert "return 403;" in nginx_conf

    dockerfile_api = (REPO_ROOT / "docker" / "Dockerfile.api").read_text(encoding="utf-8")
    assert "ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu" in dockerfile_api
    assert "USER appuser" in dockerfile_api

    gpu_compose = (REPO_ROOT / "compose.gpu.yaml").read_text(encoding="utf-8")
    assert "TORCH_INDEX_URL" in gpu_compose


def test_unified_autotune_scoring_consistency_and_disable_flag(tmp_path: Path) -> None:
    """Mục 1.7: API & Gradio dùng chung lõi chấm điểm và hỗ trợ cờ tắt ``auto_tune_enabled``."""
    prompt = "Giải thích ngắn gọn khái niệm mạng nơ-ron nhân tạo."
    good = "Mạng nơ-ron nhân tạo học biểu diễn dữ liệu qua nhiều tầng kết nối và tối ưu hóa."
    bad_filler = (
        "Để giải thích ngắn gọn về các vấn đề và giao tiếp, bạn có thể sử dụng phương thức "
        "`mắc-ron nhân tạo để truyền đạt thông tin chi tiết về các sự kiện hoặc dự án."
    )
    bad_stutter = "Mạng nơ-ron là mạng nơ-ron là mạng nơ-ron là mạng nơ-ron."

    api_good = score_candidate(prompt, good, stopped_by_eos=True, category="explanation")
    api_filler = score_candidate(prompt, bad_filler, stopped_by_eos=True, category="explanation")
    api_stutter = score_candidate(prompt, bad_stutter, stopped_by_eos=False, category="explanation")

    lab_good = demo_app.score_generated_candidate(
        prompt, good, stopped_by_eos=True, avg_prob_pct=70.0, apply_sft_template=True, category="explanation"
    )
    lab_filler = demo_app.score_generated_candidate(
        prompt, bad_filler, stopped_by_eos=True, avg_prob_pct=70.0, apply_sft_template=True, category="explanation"
    )
    lab_stutter = demo_app.score_generated_candidate(
        prompt, bad_stutter, stopped_by_eos=False, avg_prob_pct=70.0, apply_sft_template=True, category="explanation"
    )

    assert api_good > api_filler
    assert api_good > api_stutter
    assert lab_good > lab_filler
    assert lab_good > lab_stutter

    engine_disabled, _ = _make_tiny_engine(tmp_path, auto_tune_enabled=False)
    app_disabled = create_app(engine=engine_disabled, serve_static=False)
    try:
        with TestClient(app_disabled) as client:
            r_chat = client.post(
                "/v1/chat/completions",
                json={
                    "model": "mini-gpt-vi-sft",
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 5,
                    "temperature": 0.0,
                    "auto_tune": True,
                },
            )
            assert r_chat.status_code == 200
            assert r_chat.json()["auto_tune"] is None

            r_gen = client.post(
                "/v1/generate",
                json={
                    "model": "mini-gpt-vi-pretrain",
                    "prompt": prompt,
                    "max_new_tokens": 5,
                    "temperature": 0.0,
                    "auto_tune": True,
                },
            )
            assert r_gen.status_code == 200
            assert r_gen.json()["auto_tune"] is None
    finally:
        engine_disabled.shutdown(wait=True)
