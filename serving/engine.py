"""Inference Engine tập trung cho Mini-GPT Tiếng Việt (tách khỏi tầng UI và HTTP)."""

from __future__ import annotations

import asyncio
import os
import threading
import time
from collections import deque
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import yaml
from tokenizers import Tokenizer

from serving.attention import extract_attention_for_tokens
from serving.autotune import recommend_autotune, score_candidate
from serving.metrics import MetricsRegistry
from serving.microbatch import MicroBatchScheduler
from serving.streaming import IncrementalUTF8Decoder
from src.models.gpt import GPT, load_gpt_from_checkpoint
from src.tokenizer.bpe import ASSISTANT_TOKEN, EOS_TOKEN, USER_TOKEN

_ENV_FALSE = {"0", "false", "no", "off"}


class UnknownModelError(KeyError):
    """Ném ra khi yêu cầu ``model_id`` chưa được nạp trong InferenceEngine."""


class ConcurrencyLimitError(RuntimeError):
    """Ném ra khi hết hạn mức xử lý hoặc hàng đợi suy luận quá tải."""


class ServiceOverloadedError(ConcurrencyLimitError):
    """Ngoại lệ quá tải hàng đợi chuẩn HTTP 503 kèm ``retry_after`` và ``reason``."""

    def __init__(self, message: str, *, reason: str, retry_after: int = 2) -> None:
        super().__init__(message)
        self.reason = reason
        self.retry_after = max(1, int(retry_after))


class QueueFullError(ServiceOverloadedError):
    """Ném ngay khi độ sâu hàng đợi đạt trần ``max_queue_size``."""

    def __init__(self, message: str = "Hàng đợi suy luận đã đầy. Vui lòng thử lại sau.", *, retry_after: int = 2) -> None:
        super().__init__(message, reason="queue_full", retry_after=retry_after)


class QueueTimeoutError(ServiceOverloadedError):
    """Ném khi yêu cầu chờ slot suy luận vượt quá ``queue_timeout_s``."""

    def __init__(self, message: str = "Yêu cầu chờ quá thời gian cho phép. Vui lòng thử lại sau.", *, retry_after: int = 2) -> None:
        super().__init__(message, reason="queue_timeout", retry_after=retry_after)


@dataclass
class _QueueWaiter:
    """Thông tin một yêu cầu đang xếp hàng chờ slot thực thi."""

    kind: str
    event: threading.Event | None = None
    loop: asyncio.AbstractEventLoop | None = None
    future: asyncio.Future[None] | None = None
    granted: bool = False
    cancelled: bool = False
    slot_returned: bool = False


class BoundedConcurrencyGate:
    """Cổng giới hạn đồng thời kèm hàng đợi có trần (hỗ trợ cả async và sync không rò rỉ slot)."""

    def __init__(
        self,
        *,
        max_concurrency: int,
        max_queue_size: int,
        queue_timeout_s: float,
        retry_after_sec: int = 2,
    ) -> None:
        self._max_concurrency = max(1, int(max_concurrency))
        self._max_queue_size = max(0, int(max_queue_size))
        self._queue_timeout_s = max(0.01, float(queue_timeout_s))
        self._retry_after_sec = max(1, int(retry_after_sec))
        self._lock = threading.Lock()
        self._active = 0
        self._waiters: deque[_QueueWaiter] = deque()

    @property
    def active_requests(self) -> int:
        with self._lock:
            return self._active

    @property
    def queue_depth(self) -> int:
        with self._lock:
            return len(self._waiters)

    def acquire_sync(self) -> None:
        """Xin slot đồng bộ cho caller Python; ném ``QueueFullError`` hoặc ``QueueTimeoutError``."""
        waiter: _QueueWaiter | None = None
        with self._lock:
            if self._active < self._max_concurrency and not self._waiters:
                self._active += 1
                return
            if len(self._waiters) >= self._max_queue_size:
                raise QueueFullError(retry_after=self._retry_after_sec)
            waiter = _QueueWaiter(kind="sync", event=threading.Event())
            self._waiters.append(waiter)

        assert waiter.event is not None
        signaled = waiter.event.wait(timeout=self._queue_timeout_s)
        release_needed = False
        with self._lock:
            if waiter.granted:
                if signaled:
                    return
                waiter.cancelled = True
                if not waiter.slot_returned:
                    waiter.slot_returned = True
                    release_needed = True
            else:
                waiter.cancelled = True
                with suppress(ValueError):
                    self._waiters.remove(waiter)
        if release_needed:
            self.release()
        raise QueueTimeoutError(retry_after=self._retry_after_sec)

    async def acquire_async(self) -> None:
        """Xin slot bất đồng bộ không chặn event loop; hỗ trợ hủy và timeout an toàn."""
        loop = asyncio.get_running_loop()
        waiter: _QueueWaiter | None = None
        with self._lock:
            if self._active < self._max_concurrency and not self._waiters:
                self._active += 1
                return
            if len(self._waiters) >= self._max_queue_size:
                raise QueueFullError(retry_after=self._retry_after_sec)
            fut: asyncio.Future[None] = loop.create_future()
            waiter = _QueueWaiter(kind="async", loop=loop, future=fut)
            self._waiters.append(waiter)

        assert waiter.future is not None
        try:
            await asyncio.wait_for(asyncio.shield(waiter.future), timeout=self._queue_timeout_s)
            return
        except (TimeoutError, asyncio.CancelledError) as exc:
            release_needed = False
            with self._lock:
                waiter.cancelled = True
                if waiter.granted:
                    if not waiter.slot_returned:
                        waiter.slot_returned = True
                        release_needed = True
                else:
                    with suppress(ValueError):
                        self._waiters.remove(waiter)
            if not waiter.future.done():
                waiter.future.cancel()
            if release_needed:
                self.release()
            if isinstance(exc, asyncio.CancelledError):
                raise
            raise QueueTimeoutError(retry_after=self._retry_after_sec) from exc

    def _handoff_async(self, waiter: _QueueWaiter) -> None:
        """Đánh thức ``asyncio.Future`` trên đúng event loop và hoàn trả slot nếu đã bị hủy."""
        release_slot = False
        with self._lock:
            if waiter.cancelled or waiter.future is None or waiter.future.done():
                if not waiter.slot_returned:
                    waiter.slot_returned = True
                    release_slot = True
            else:
                waiter.future.set_result(None)
        if release_slot:
            self.release()

    def release(self) -> None:
        """Trả slot thực thi và đánh thức waiter FIFO hợp lệ kế tiếp (nếu có)."""
        handoff: _QueueWaiter | None = None
        with self._lock:
            while self._waiters:
                cand = self._waiters.popleft()
                if cand.cancelled:
                    continue
                cand.granted = True
                if cand.kind == "sync" and cand.event is not None:
                    cand.event.set()
                    return
                if cand.kind == "async" and cand.loop is not None:
                    handoff = cand
                    break
            if handoff is None:
                if self._active > 0:
                    self._active -= 1
                return

        assert handoff.loop is not None
        try:
            handoff.loop.call_soon_threadsafe(self._handoff_async, handoff)
        except RuntimeError:
            with self._lock:
                if not handoff.slot_returned:
                    handoff.slot_returned = True
                else:
                    return
            self.release()


@dataclass
class ModelEntryConfig:
    """Khai báo một mô hình trong ``configs/serving.yaml``."""

    id: str
    mode: str = "chat"
    local_path: str = ""
    hf_filename: str = ""
    hf_repo_id: str = ""
    description: str = ""
    enabled: bool = True


@dataclass
class ServingConfig:
    """Cấu hình toàn cục cho dịch vụ suy luận FastAPI."""

    device: str = "cpu"
    allow_legacy_pt: bool = True
    max_concurrency: int = 2
    acquire_timeout_sec: float = 15.0
    max_queue_size: int = 8
    queue_timeout_s: float = 15.0
    retry_after_sec: int = 2
    max_output_tokens: int = 256
    max_prompt_chars: int = 4096
    max_prompt_tokens: int = 1024
    max_attention_tokens: int = 64
    auto_tune_enabled: bool = True
    compile_decode: bool = False
    quantization: str = "none"
    micro_batch_enabled: bool = False
    micro_batch_max_size: int = 8
    micro_batch_window_ms: float = 15.0
    tokenizer_path: str = ""
    hf_repo_id: str = "bach11/mini-gpt-vi"
    tokenizer_hf_filename: str = "tokenizer.json"
    cors_origins: list[str] = field(default_factory=lambda: ["*"])
    models: list[ModelEntryConfig] = field(default_factory=list)

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> ServingConfig:
        """Đọc ``configs/serving.yaml`` (nếu có) và áp dụng biến môi trường ghi đè."""
        raw: dict[str, Any] = {}
        cfg_path = Path(
            path or os.environ.get("MINIGPT_SERVING_CONFIG", "configs/serving.yaml")
        )
        if cfg_path.is_file():
            loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            if not isinstance(loaded, dict):
                raise TypeError(f"Cấu hình serving phải là dict, nhận được {type(loaded)!r}.")
            raw = loaded

        model_entries = [
            ModelEntryConfig(**entry)
            for entry in raw.get("models", [])
            if isinstance(entry, dict) and entry.get("enabled", True)
        ]

        device = os.environ.get("MINIGPT_DEVICE", str(raw.get("device", "cpu")))
        allow_pt_env = os.environ.get("MINIGPT_ALLOW_LEGACY_PT")
        allow_legacy_pt = (
            allow_pt_env.strip().lower() not in _ENV_FALSE
            if allow_pt_env is not None
            else bool(raw.get("allow_legacy_pt", True))
        )
        max_concurrency = int(
            os.environ.get("MINIGPT_MAX_CONCURRENCY", raw.get("max_concurrency", 2))
        )
        raw_acquire_timeout = float(raw.get("acquire_timeout_sec", 15.0))
        queue_timeout_s = float(
            os.environ.get(
                "MINIGPT_QUEUE_TIMEOUT_S",
                raw.get("queue_timeout_s", raw_acquire_timeout),
            )
        )
        max_queue_size = int(
            os.environ.get("MINIGPT_MAX_QUEUE_SIZE", raw.get("max_queue_size", 8))
        )
        retry_after_sec = int(
            os.environ.get("MINIGPT_RETRY_AFTER_SEC", raw.get("retry_after_sec", 2))
        )
        max_output_tokens = int(
            os.environ.get("MINIGPT_MAX_OUTPUT_TOKENS", raw.get("max_output_tokens", 256))
        )
        max_prompt_chars = int(
            os.environ.get("MINIGPT_MAX_PROMPT_CHARS", raw.get("max_prompt_chars", 4096))
        )
        max_prompt_tokens = int(
            os.environ.get("MINIGPT_MAX_PROMPT_TOKENS", raw.get("max_prompt_tokens", 1024))
        )
        max_attention_tokens = int(
            os.environ.get("MINIGPT_MAX_ATTENTION_TOKENS", raw.get("max_attention_tokens", 64))
        )
        auto_tune_env = os.environ.get("MINIGPT_AUTO_TUNE_ENABLED")
        auto_tune_enabled = (
            auto_tune_env.strip().lower() not in _ENV_FALSE
            if auto_tune_env is not None
            else bool(raw.get("auto_tune_enabled", True))
        )
        compile_env = os.environ.get("MINIGPT_COMPILE_DECODE")
        compile_decode = (
            compile_env.strip().lower() not in _ENV_FALSE
            if compile_env is not None
            else bool(raw.get("compile_decode", False))
        )
        quantization = (
            os.environ.get("MINIGPT_QUANTIZATION", str(raw.get("quantization", "none")))
            .strip()
            .lower()
        )
        mb_env = os.environ.get("MINIGPT_MICRO_BATCH_ENABLED")
        micro_batch_enabled = (
            mb_env.strip().lower() not in _ENV_FALSE
            if mb_env is not None
            else bool(raw.get("micro_batch_enabled", False))
        )
        micro_batch_max_size = int(
            os.environ.get(
                "MINIGPT_MICRO_BATCH_MAX_SIZE", raw.get("micro_batch_max_size", 8)
            )
        )
        micro_batch_window_ms = float(
            os.environ.get(
                "MINIGPT_MICRO_BATCH_WINDOW_MS", raw.get("micro_batch_window_ms", 15.0)
            )
        )

        cors_env = os.environ.get("MINIGPT_CORS_ORIGINS")
        cors_origins = (
            [o.strip() for o in cors_env.split(",") if o.strip()]
            if cors_env is not None
            else list(raw.get("cors_origins", ["*"]))
        )

        return cls(
            device=device,
            allow_legacy_pt=allow_legacy_pt,
            max_concurrency=max(1, max_concurrency),
            acquire_timeout_sec=queue_timeout_s,
            max_queue_size=max(0, max_queue_size),
            queue_timeout_s=max(0.05, queue_timeout_s),
            retry_after_sec=max(1, retry_after_sec),
            max_output_tokens=max(1, max_output_tokens),
            max_prompt_chars=max(16, max_prompt_chars),
            max_prompt_tokens=max(16, max_prompt_tokens),
            max_attention_tokens=max(4, max_attention_tokens),
            auto_tune_enabled=auto_tune_enabled,
            compile_decode=compile_decode,
            quantization=quantization,
            micro_batch_enabled=micro_batch_enabled,
            micro_batch_max_size=max(1, micro_batch_max_size),
            micro_batch_window_ms=max(0.0, micro_batch_window_ms),
            tokenizer_path=str(raw.get("tokenizer_path", "")),
            hf_repo_id=os.environ.get(
                "MINIGPT_HF_REPO", str(raw.get("hf_repo_id", "bach11/mini-gpt-vi"))
            ),
            tokenizer_hf_filename=str(raw.get("tokenizer_hf_filename", "tokenizer.json")),
            cors_origins=cors_origins,
            models=model_entries,
        )


def _resolve_device(device: str) -> str:
    """Chuyển ``auto`` sang ``cuda`` nếu khả dụng; báo lỗi rõ ràng nếu yêu cầu CUDA trên image CPU."""
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "MINIGPT_DEVICE='cuda' nhưng PyTorch hiện tại không có CUDA. "
            "Hãy build image API kèm --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu121 "
            "hoặc chuyển MINIGPT_DEVICE=cpu."
        )
    return device


def _resolve_file_or_hf(
    local_path: str,
    hf_repo_id: str,
    hf_filename: str,
    *,
    label: str,
) -> Path:
    """Tìm tệp/thư mục cục bộ; nếu chưa có và đã cấu hình HF Hub thì tải về cache."""
    if local_path:
        candidate = Path(local_path)
        if candidate.exists():
            return candidate
    if hf_repo_id and hf_filename:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise ImportError(
                "Cần cài 'huggingface_hub' để tải tài nguyên từ Hugging Face Hub."
            ) from exc
        if hf_filename.endswith(".safetensors") and "/" in hf_filename:
            prefix = hf_filename.rsplit("/", 1)[0]
            hf_hub_download(repo_id=hf_repo_id, filename=f"{prefix}/config.json")
            downloaded = hf_hub_download(repo_id=hf_repo_id, filename=hf_filename)
            return Path(downloaded).parent
        downloaded = hf_hub_download(repo_id=hf_repo_id, filename=hf_filename)
        return Path(downloaded)
    raise FileNotFoundError(
        f"Không tìm thấy {label} tại '{local_path}' và chưa cấu hình nguồn Hugging Face Hub."
    )


def format_chat_messages(
    messages: Sequence[dict[str, str] | Any],
    tokenizer: Tokenizer,
    max_prompt_tokens: int,
) -> tuple[str, list[int], bool]:
    """Định dạng hội thoại khớp ``src/train/sft_data.py`` và cắt bớt lịch sử cũ từ trái nếu vượt ngưỡng.

    Nếu tokenizer đã có token ``<|system|>`` thì dùng trực tiếp; nếu không, gộp chỉ dẫn
    hệ thống vào đầu lượt ``user`` đầu tiên để giữ tương thích checkpoint v1.
    """
    system_parts: list[str] = []
    convo: list[tuple[str, str]] = []
    for msg in messages:
        role = msg["role"] if isinstance(msg, dict) else msg.role
        content = (msg["content"] if isinstance(msg, dict) else msg.content).strip()
        if not content:
            continue
        if role == "system":
            system_parts.append(content)
        elif role in ("user", "assistant"):
            convo.append((role, content))

    if not convo and not system_parts:
        raise ValueError("Danh sách messages không chứa nội dung hợp lệ nào.")

    system_text = "\n".join(system_parts).strip()
    has_system_tok = tokenizer.token_to_id("<|system|>") is not None

    def _render(sys_txt: str, turns: Sequence[tuple[str, str]]) -> str:
        blocks: list[str] = []
        pending_sys = sys_txt
        if pending_sys and has_system_tok:
            blocks.append(f"<|system|>\n{pending_sys}")
            pending_sys = ""
        for idx, (role, content) in enumerate(turns):
            if role == "user":
                body = f"{pending_sys}\n\n{content}" if (pending_sys and idx == 0) else content
                pending_sys = ""
                blocks.append(f"{USER_TOKEN}\n{body}")
            else:
                blocks.append(f"{ASSISTANT_TOKEN}\n{content}{EOS_TOKEN}")
        if pending_sys:
            blocks.append(f"{USER_TOKEN}\n{pending_sys}")
        blocks.append(f"{ASSISTANT_TOKEN}\n")
        return "\n".join(blocks[:-1]) + ("\n" if blocks[:-1] else "") + blocks[-1]

    truncated = False
    active_turns = list(convo)
    prompt_str = _render(system_text, active_turns)
    prompt_ids: list[int] = tokenizer.encode(prompt_str).ids

    while len(prompt_ids) > max_prompt_tokens and len(active_turns) > 1:
        # Giữ nguyên lượt user cuối cùng, lược bỏ cặp hỏi-đáp cũ nhất bên trái
        if len(active_turns) >= 2 and active_turns[0][0] == "user" and active_turns[1][0] == "assistant":
            active_turns = active_turns[2:]
        else:
            active_turns = active_turns[1:]
        truncated = True
        prompt_str = _render(system_text, active_turns)
        prompt_ids = tokenizer.encode(prompt_str).ids

    if len(prompt_ids) > max_prompt_tokens:
        prompt_ids = prompt_ids[-max_prompt_tokens:]
        truncated = True

    if not prompt_ids:
        raise ValueError("Prompt sau khi mã hóa bị rỗng.")
    return prompt_str, prompt_ids, truncated


@dataclass
class _LoadedModel:
    """Trạng thái nội bộ của một mô hình đã nạp vào bộ nhớ."""

    meta: dict[str, Any]
    model: GPT


class InferenceEngine:
    """Bộ máy suy luận an toàn đa luồng cho Mini-GPT Tiếng Việt (hỗ trợ SSE streaming)."""

    def __init__(
        self,
        models: dict[str, _LoadedModel],
        tokenizer: Tokenizer,
        device: str = "cpu",
        max_concurrency: int = 2,
        acquire_timeout_sec: float = 15.0,
        *,
        max_queue_size: int = 8,
        queue_timeout_s: float | None = None,
        retry_after_sec: int = 2,
        max_output_tokens: int = 256,
        max_prompt_chars: int = 4096,
        max_prompt_tokens: int = 1024,
        max_attention_tokens: int = 64,
        auto_tune_enabled: bool = True,
        compile_decode: bool = False,
        quantization: str = "none",
        micro_batch_enabled: bool = False,
        micro_batch_max_size: int = 8,
        micro_batch_window_ms: float = 15.0,
    ) -> None:
        """Khởi tạo Engine với tập mô hình, hàng đợi giới hạn và ThreadPoolExecutor riêng."""
        if not models:
            raise ValueError("InferenceEngine cần ít nhất 1 mô hình được nạp.")
        self._models = models
        self._tokenizer = tokenizer
        self.device = device
        self._max_concurrency = max(1, int(max_concurrency))
        resolved_timeout = float(
            acquire_timeout_sec if queue_timeout_s is None else queue_timeout_s
        )
        self._acquire_timeout_sec = resolved_timeout
        self.max_output_tokens = max(1, int(max_output_tokens))
        self.max_prompt_chars = max(16, int(max_prompt_chars))
        self.max_prompt_tokens = max(16, int(max_prompt_tokens))
        self.max_attention_tokens = max(4, int(max_attention_tokens))
        self.auto_tune_enabled = bool(auto_tune_enabled)
        self.compile_decode = bool(compile_decode)
        self.quantization = str(quantization or "none")
        self.micro_batch_enabled = bool(micro_batch_enabled)
        self.micro_batch_max_size = max(1, int(micro_batch_max_size))
        self.micro_batch_window_ms = max(0.0, float(micro_batch_window_ms))

        gate_concurrency = (
            max(self._max_concurrency, self.micro_batch_max_size)
            if self.micro_batch_enabled
            else self._max_concurrency
        )
        self._gate = BoundedConcurrencyGate(
            max_concurrency=gate_concurrency,
            max_queue_size=max_queue_size,
            queue_timeout_s=resolved_timeout,
            retry_after_sec=retry_after_sec,
        )
        self._executor = ThreadPoolExecutor(
            max_workers=gate_concurrency,
            thread_name_prefix="minigpt-infer",
        )
        self.metrics = MetricsRegistry(
            allowed_models=set(models.keys()),
            queue_depth_fn=lambda: self._gate.queue_depth,
            active_requests_fn=lambda: self._gate.active_requests,
        )
        self._eos_token_id: int | None = tokenizer.token_to_id(EOS_TOKEN)
        self._pad_token_id: int = int(tokenizer.token_to_id("<|pad|>") or 0)
        self._microbatch_schedulers: dict[str, MicroBatchScheduler] = {}
        self._model_schedulers: dict[int, MicroBatchScheduler] = {}
        if self.micro_batch_enabled:
            for model_id, entry in models.items():
                sched = MicroBatchScheduler(
                    entry.model,
                    eos_token_id=self._eos_token_id,
                    pad_token_id=self._pad_token_id,
                    max_batch_size=self.micro_batch_max_size,
                    window_ms=self.micro_batch_window_ms,
                )
                self._microbatch_schedulers[model_id] = sched
                self._model_schedulers[id(entry.model)] = sched

    @property
    def executor(self) -> ThreadPoolExecutor:
        """Trả về ``ThreadPoolExecutor`` riêng biệt cho các tác vụ suy luận."""
        return self._executor

    @property
    def active_requests(self) -> int:
        """Số lượng yêu cầu suy luận đang thực thi."""
        return self._gate.active_requests

    @property
    def queue_depth(self) -> int:
        """Số lượng yêu cầu đang xếp hàng chờ slot."""
        return self._gate.queue_depth

    async def acquire_slot_async(self) -> None:
        """Xin slot thực thi bất đồng bộ từ ``BoundedConcurrencyGate``."""
        await self._gate.acquire_async()

    def acquire_slot_sync(self) -> None:
        """Xin slot thực thi đồng bộ từ ``BoundedConcurrencyGate``."""
        self._gate.acquire_sync()

    def release_slot(self) -> None:
        """Giải phóng slot thực thi."""
        self._gate.release()

    def microbatch_stats(self) -> dict[str, dict[str, int]]:
        """Trả về thống kê gom batch của các scheduler đang bật (phục vụ kiểm thử/đo đạc)."""
        return {mid: sched.stats() for mid, sched in self._microbatch_schedulers.items()}

    def shutdown(self, wait: bool = False) -> None:
        """Đóng ``MicroBatchScheduler`` và ``ThreadPoolExecutor`` khi ứng dụng kết thúc."""
        for sched in self._microbatch_schedulers.values():
            sched.shutdown(wait=False)
        self._executor.shutdown(wait=wait, cancel_futures=True)
        if wait:
            for sched in self._microbatch_schedulers.values():
                sched.shutdown(wait=True)

    @classmethod
    def from_in_memory(
        cls,
        models: dict[str, GPT],
        tokenizer: Tokenizer,
        device: str = "cpu",
        max_concurrency: int = 2,
        modes: dict[str, str] | None = None,
        *,
        max_queue_size: int = 8,
        queue_timeout_s: float = 15.0,
        retry_after_sec: int = 2,
        max_output_tokens: int = 256,
        max_prompt_chars: int = 4096,
        max_prompt_tokens: int = 1024,
        max_attention_tokens: int = 64,
        auto_tune_enabled: bool = True,
        compile_decode: bool = False,
        quantization: str = "none",
        micro_batch_enabled: bool = False,
        micro_batch_max_size: int = 8,
        micro_batch_window_ms: float = 15.0,
    ) -> InferenceEngine:
        """Tạo ``InferenceEngine`` trực tiếp từ các đối tượng ``GPT`` trong RAM (dùng cho test)."""
        loaded: dict[str, _LoadedModel] = {}
        mode_map = modes or {}
        for model_id, gpt_model in models.items():
            gpt_model.eval()
            gpt_model = gpt_model.to(device)
            if quantization not in ("", "none"):
                from serving.quantization import quantize_gpt_int8

                gpt_model = quantize_gpt_int8(gpt_model, mode=quantization, inplace=True)
            if compile_decode:
                gpt_model.configure_compile_decode(True)
            cfg = gpt_model.config
            default_mode = "completion" if "pretrain" in model_id else "chat"
            loaded[model_id] = _LoadedModel(
                model=gpt_model,
                meta={
                    "id": model_id,
                    "mode": mode_map.get(model_id, default_mode),
                    "arch": cfg.arch,
                    "block_size": cfg.block_size,
                    "vocab_size": cfg.vocab_size,
                    "n_layer": cfg.n_layer,
                    "n_head": cfg.n_head,
                    "n_embd": cfg.n_embd,
                    "n_params": gpt_model.count_parameters(),
                    "description": "",
                },
            )
        return cls(
            models=loaded,
            tokenizer=tokenizer,
            device=device,
            max_concurrency=max_concurrency,
            max_queue_size=max_queue_size,
            queue_timeout_s=queue_timeout_s,
            retry_after_sec=retry_after_sec,
            max_output_tokens=max_output_tokens,
            max_prompt_chars=max_prompt_chars,
            max_prompt_tokens=max_prompt_tokens,
            max_attention_tokens=max_attention_tokens,
            auto_tune_enabled=auto_tune_enabled,
            compile_decode=compile_decode,
            quantization=quantization,
            micro_batch_enabled=micro_batch_enabled,
            micro_batch_max_size=micro_batch_max_size,
            micro_batch_window_ms=micro_batch_window_ms,
        )

    @classmethod
    def from_config(cls, cfg: ServingConfig | None = None) -> InferenceEngine:
        """Nạp tokenizer và toàn bộ mô hình đã khai báo từ ``ServingConfig``."""
        resolved_cfg = cfg or ServingConfig.from_yaml()
        device = _resolve_device(resolved_cfg.device)
        tok_path = _resolve_file_or_hf(
            resolved_cfg.tokenizer_path,
            resolved_cfg.hf_repo_id,
            resolved_cfg.tokenizer_hf_filename,
            label="tokenizer.json",
        )
        tokenizer = Tokenizer.from_file(str(tok_path))

        loaded: dict[str, _LoadedModel] = {}
        for entry in resolved_cfg.models:
            if not entry.enabled:
                continue
            ckpt_path = _resolve_file_or_hf(
                entry.local_path,
                entry.hf_repo_id or resolved_cfg.hf_repo_id,
                entry.hf_filename,
                label=f"checkpoint cho '{entry.id}'",
            )
            model = load_gpt_from_checkpoint(
                ckpt_path,
                map_location=device,
                allow_unsafe_pickle=resolved_cfg.allow_legacy_pt,
            )
            model.eval()
            if resolved_cfg.quantization not in ("", "none"):
                from serving.quantization import quantize_gpt_int8

                model = quantize_gpt_int8(
                    model, mode=resolved_cfg.quantization, inplace=True
                )
            if resolved_cfg.compile_decode:
                model.configure_compile_decode(True)
            mcfg = model.config
            loaded[entry.id] = _LoadedModel(
                model=model,
                meta={
                    "id": entry.id,
                    "mode": entry.mode,
                    "arch": mcfg.arch,
                    "block_size": mcfg.block_size,
                    "vocab_size": mcfg.vocab_size,
                    "n_layer": mcfg.n_layer,
                    "n_head": mcfg.n_head,
                    "n_embd": mcfg.n_embd,
                    "n_params": model.count_parameters(),
                    "description": entry.description,
                },
            )
        return cls(
            models=loaded,
            tokenizer=tokenizer,
            device=device,
            max_concurrency=resolved_cfg.max_concurrency,
            acquire_timeout_sec=resolved_cfg.acquire_timeout_sec,
            max_queue_size=resolved_cfg.max_queue_size,
            queue_timeout_s=resolved_cfg.queue_timeout_s,
            retry_after_sec=resolved_cfg.retry_after_sec,
            max_output_tokens=resolved_cfg.max_output_tokens,
            max_prompt_chars=resolved_cfg.max_prompt_chars,
            max_prompt_tokens=resolved_cfg.max_prompt_tokens,
            max_attention_tokens=resolved_cfg.max_attention_tokens,
            auto_tune_enabled=resolved_cfg.auto_tune_enabled,
            compile_decode=resolved_cfg.compile_decode,
            quantization=resolved_cfg.quantization,
            micro_batch_enabled=resolved_cfg.micro_batch_enabled,
            micro_batch_max_size=resolved_cfg.micro_batch_max_size,
            micro_batch_window_ms=resolved_cfg.micro_batch_window_ms,
        )

    def validate_output_tokens(self, max_tokens: int) -> int:
        """Kiểm tra ``max_tokens`` không vượt trần ``max_output_tokens`` từ ``serving.yaml``."""
        val = int(max_tokens)
        if val < 1 or val > self.max_output_tokens:
            raise ValueError(
                f"Số token sinh yêu cầu ({val}) vượt ngưỡng hợp lệ [1, {self.max_output_tokens}]."
            )
        return val

    @property
    def model_ids(self) -> list[str]:
        """Danh sách tên các mô hình đang hoạt động."""
        return list(self._models.keys())

    def get_model(self, model_id: str) -> GPT:
        """Trả về thực thể ``GPT`` hoặc ném ``UnknownModelError`` nếu không tồn tại."""
        entry = self._models.get(model_id)
        if entry is None:
            raise UnknownModelError(
                f"Mô hình '{model_id}' không tồn tại. Khả dụng: {self.model_ids}."
            )
        return entry.model

    def list_models(self) -> list[dict[str, Any]]:
        """Trả danh sách metadata mô hình phục vụ ``GET /v1/models``."""
        return [dict(entry.meta) for entry in self._models.values()]

    def recommend_autotune_for_prompt(self, prompt: str, mode: str = "auto") -> dict[str, Any]:
        """Phân tích ý định câu prompt tiếng Việt và gợi ý bộ tham số giải mã sát ngữ nghĩa."""
        return recommend_autotune(prompt, mode=mode).to_dict()

    def _format_token_label(self, tid: int) -> str:
        """Giải mã nhãn an toàn cho từng token đơn lẻ kể cả khi cắt giữa chuỗi UTF-8."""
        piece = self._tokenizer.decode([int(tid)], skip_special_tokens=False)
        if "\ufffd" in piece or not piece:
            raw_tok = self._tokenizer.id_to_token(int(tid))
            return raw_tok if raw_tok is not None else f"#{tid}"
        return piece

    def _build_token_info(
        self,
        tid: int,
        prob: float,
        cands: Sequence[tuple[int, float]],
    ) -> dict[str, Any]:
        """Đóng gói ``TokenStepInfo`` cho phản hồi SSE token steering."""
        return {
            "token_id": int(tid),
            "token": self._format_token_label(int(tid)),
            "probability": round(float(prob), 6),
            "top_candidates": [
                {
                    "token_id": int(cid),
                    "token": self._format_token_label(int(cid)),
                    "probability": round(float(cprob), 6),
                    "is_eos": bool(self._eos_token_id is not None and int(cid) == self._eos_token_id),
                }
                for cid, cprob in cands
            ],
        }

    def validate_prefix_token_ids(
        self,
        model_id: str,
        prefix_token_ids: Sequence[Any],
        max_new_tokens: int,
    ) -> tuple[list[int], bool]:
        """Xác thực chặt ``prefix_token_ids`` (``0 <= id < vocab_size`` & ``len <= block_size``)."""
        self.validate_output_tokens(max_new_tokens)
        model = self.get_model(model_id)
        raw_list = list(prefix_token_ids)
        if not raw_list:
            raise ValueError("prefix_token_ids không được rỗng.")
        if len(raw_list) > model.config.block_size:
            raise ValueError(
                f"Độ dài prefix_token_ids ({len(raw_list)}) vượt quá block_size={model.config.block_size}."
            )
        vocab_size = int(model.config.vocab_size)
        validated: list[int] = []
        for raw_tid in raw_list:
            if isinstance(raw_tid, bool) or not isinstance(raw_tid, int):
                raise TypeError(
                    f"prefix_token_ids phải chứa số nguyên hợp lệ, nhận được {raw_tid!r}."
                )
            if raw_tid < 0 or raw_tid >= vocab_size:
                raise ValueError(
                    f"Token ID trong prefix_token_ids ({raw_tid}) ngoài phạm vi [0, {vocab_size - 1}]."
                )
            validated.append(int(raw_tid))
        return validated, False

    def encode_prompt_for_completion(
        self, model_id: str, prompt: str, max_new_tokens: int
    ) -> tuple[list[int], bool]:
        """Mã hóa prompt cho chế độ viết tiếp, kiểm tra trần và cắt trái theo ``block_size``."""
        self.validate_output_tokens(max_new_tokens)
        model = self.get_model(model_id)
        if len(prompt) > self.max_prompt_chars:
            raise ValueError(
                f"Độ dài prompt ({len(prompt)} ký tự) vượt trần {self.max_prompt_chars}."
            )
        ids: list[int] = self._tokenizer.encode(prompt).ids
        if not ids:
            raise ValueError("Prompt sau khi mã hóa bị rỗng.")
        if len(ids) > self.max_prompt_tokens:
            raise ValueError(
                f"Số token prompt ({len(ids)}) vượt trần {self.max_prompt_tokens}."
            )
        max_prompt = max(1, model.config.block_size - max(1, min(max_new_tokens, model.config.block_size // 2)))
        truncated = False
        if len(ids) > model.config.block_size:
            ids = ids[-max_prompt:]
            truncated = True
        return ids, truncated

    def encode_chat_prompt(
        self, model_id: str, messages: Sequence[dict[str, str] | Any], max_tokens: int
    ) -> tuple[str, list[int], bool]:
        """Kiểm tra giới hạn prompt hội thoại và định dạng trong ngưỡng an toàn ``block_size``."""
        self.validate_output_tokens(max_tokens)
        model = self.get_model(model_id)
        contents: list[str] = []
        total_chars = 0
        for msg in messages:
            content = (msg["content"] if isinstance(msg, dict) else msg.content).strip()
            if content:
                total_chars += len(content)
                contents.append(content)
        if total_chars > self.max_prompt_chars:
            raise ValueError(
                f"Tổng độ dài hội thoại ({total_chars} ký tự) vượt trần {self.max_prompt_chars}."
            )
        if contents:
            raw_tokens = len(self._tokenizer.encode("\n".join(contents)).ids)
            if raw_tokens > self.max_prompt_tokens:
                raise ValueError(
                    f"Tổng số token hội thoại ({raw_tokens}) vượt trần {self.max_prompt_tokens}."
                )
        reserve = max(1, min(int(max_tokens), max(1, model.config.block_size // 2)))
        max_prompt_tokens = max(1, model.config.block_size - reserve)
        return format_chat_messages(messages, self._tokenizer, max_prompt_tokens)

    def _stream_from_ids(
        self,
        model: GPT,
        prompt_ids: list[int],
        *,
        was_truncated: bool,
        max_new_tokens: int,
        temperature: float,
        top_k: int | None,
        top_p: float | None,
        min_p: float | None,
        repetition_penalty: float,
        no_repeat_ngram_size: int,
        penalize_prompt: bool,
        block_prompt_ngrams: bool,
        use_cache: bool,
        best_of: int = 1,
        source_prompt: str = "",
        candidate_category: str = "qa",
        return_token_probs: bool = False,
        top_logprobs: int = 5,
        stop_event: threading.Event | None = None,
        _slot_acquired: bool = False,
    ) -> Iterator[dict[str, Any]]:
        """Luồng sinh dùng chung cho cả ``stream_generate`` và ``stream_chat`` (hỗ trợ Best-of-N & Token Probs)."""
        if not _slot_acquired:
            self._gate.acquire_sync()

        t0 = time.perf_counter()
        first_token_at: float | None = None
        generated_count = 0
        finish_reason = "length"
        best_of_winner: dict[str, Any] | None = None
        decoder = IncrementalUTF8Decoder(self._tokenizer, skip_special_tokens=True)

        try:
            idx = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
            use_rerank = int(best_of) > 1 and float(temperature) > 0.0

            with torch.inference_mode():
                if not use_rerank:
                    step_iter: Iterator[tuple[int, float | None, list[tuple[int, float]] | None]]
                    scheduler = (
                        self._model_schedulers.get(id(model))
                        if (
                            self.micro_batch_enabled
                            and use_cache
                            and len(prompt_ids) + max_new_tokens <= model.config.block_size
                        )
                        else None
                    )
                    if scheduler is not None:
                        step_iter = scheduler.submit(
                            prompt_ids=prompt_ids,
                            max_new_tokens=max_new_tokens,
                            temperature=temperature,
                            top_k=top_k,
                            top_p=top_p,
                            min_p=min_p,
                            repetition_penalty=repetition_penalty,
                            no_repeat_ngram_size=no_repeat_ngram_size,
                            penalize_prompt=penalize_prompt,
                            block_prompt_ngrams=block_prompt_ngrams,
                            return_token_probs=return_token_probs,
                            top_logprobs=top_logprobs,
                            stop_event=stop_event,
                        )
                    elif return_token_probs:
                        step_iter = (
                            (tid, cprob, cands)
                            for tid, cprob, cands in model.generate_stream_with_probs(
                                idx,
                                max_new_tokens=max_new_tokens,
                                temperature=temperature,
                                top_k=top_k,
                                top_p=top_p,
                                eos_token_id=self._eos_token_id,
                                use_cache=use_cache,
                                repetition_penalty=repetition_penalty,
                                min_p=min_p,
                                no_repeat_ngram_size=no_repeat_ngram_size,
                                penalize_prompt=penalize_prompt,
                                block_prompt_ngrams=block_prompt_ngrams,
                                stop_event=stop_event,
                                yield_eos=True,
                                top_logprobs=top_logprobs,
                            )
                        )
                    else:
                        step_iter = (
                            (tid, None, None)
                            for tid in model.generate_stream(
                                idx,
                                max_new_tokens=max_new_tokens,
                                temperature=temperature,
                                top_k=top_k,
                                top_p=top_p,
                                eos_token_id=self._eos_token_id,
                                use_cache=use_cache,
                                repetition_penalty=repetition_penalty,
                                min_p=min_p,
                                no_repeat_ngram_size=no_repeat_ngram_size,
                                penalize_prompt=penalize_prompt,
                                block_prompt_ngrams=block_prompt_ngrams,
                                stop_event=stop_event,
                                yield_eos=True,
                            )
                        )

                    for token_id, cprob, cands in step_iter:
                        if stop_event is not None and stop_event.is_set():
                            finish_reason = "cancelled"
                            break
                        if self._eos_token_id is not None and token_id == self._eos_token_id:
                            finish_reason = "stop"
                            break
                        if first_token_at is None:
                            first_token_at = time.perf_counter()
                        generated_count += 1
                        delta = decoder.push(token_id)
                        tok_info = (
                            self._build_token_info(token_id, float(cprob or 0.0), cands or [])
                            if return_token_probs
                            else None
                        )
                        if delta or tok_info is not None:
                            yield {
                                "event": "delta",
                                "token_id": token_id,
                                "text": delta,
                                "completion_tokens": generated_count,
                                "token_info": tok_info,
                            }
                else:
                    n_cand = max(2, min(4, int(best_of)))
                    base_temp = float(temperature)
                    temp_multipliers = (0.85, 1.0, 1.15, 1.0)
                    rep_multipliers = (1.0, 1.0, 1.0, 1.04)
                    candidate_configs = [
                        {
                            "temperature": round(
                                max(0.15, min(1.5, base_temp * temp_multipliers[b])), 3
                            ),
                            "top_k": top_k,
                            "top_p": top_p,
                            "min_p": min_p,
                            "repetition_penalty": min(
                                2.0, float(repetition_penalty) * rep_multipliers[b]
                            ),
                            "no_repeat_ngram_size": no_repeat_ngram_size,
                            "penalize_prompt": penalize_prompt,
                            "block_prompt_ngrams": block_prompt_ngrams,
                        }
                        for b in range(n_cand)
                    ]
                    batch_out = model.generate_best_of_parallel(
                        idx=idx,
                        max_new_tokens=max_new_tokens,
                        candidate_configs=candidate_configs,
                        eos_token_id=self._eos_token_id,
                        use_cache=use_cache,
                        stop_event=stop_event,
                    )
                    if stop_event is not None and stop_event.is_set():
                        finish_reason = "cancelled"
                    else:
                        assert isinstance(batch_out, torch.Tensor)
                        best_score = float("-inf")
                        best_idx = 0
                        win_ids: list[int] = []
                        win_eos = False
                        p_len = len(prompt_ids)
                        for b in range(n_cand):
                            raw_new = batch_out[b, p_len:].tolist()
                            if self._eos_token_id is not None and self._eos_token_id in raw_new:
                                eos_idx = raw_new.index(self._eos_token_id)
                                clean_ids = raw_new[:eos_idx]
                                stopped = True
                            else:
                                clean_ids = raw_new
                                stopped = False
                            cand_text = self._tokenizer.decode(clean_ids, skip_special_tokens=True)
                            sc = score_candidate(
                                source_prompt,
                                cand_text,
                                stopped_by_eos=stopped,
                                category=candidate_category,
                            )
                            if sc > best_score:
                                best_score = sc
                                best_idx = b
                                win_ids = clean_ids
                                win_eos = stopped

                        best_of_winner = {
                            "candidate_index": best_idx + 1,
                            "total_candidates": n_cand,
                            "temperature": float(candidate_configs[best_idx]["temperature"]),
                            "score": round(float(best_score), 3),
                        }

                        step_token_infos: list[dict[str, Any] | None] = [None] * len(win_ids)
                        if return_token_probs and win_ids:
                            full_seq = (prompt_ids + win_ids)[-model.config.block_size :]
                            offset = len(full_seq) - len(win_ids)
                            full_t = torch.tensor([full_seq], dtype=torch.long, device=self.device)
                            win_logits, _ = model(full_t)  # type: ignore[misc]
                            win_temp = max(float(candidate_configs[best_idx]["temperature"]), 1e-4)
                            k_cand = min(top_logprobs, win_logits.size(-1))
                            for step_i, tid in enumerate(win_ids):
                                pos = offset + step_i - 1
                                if pos < 0:
                                    continue
                                probs_vec = torch.softmax(win_logits[0, pos] / win_temp, dim=-1)
                                top_v, top_i = torch.topk(probs_vec, k=k_cand, dim=-1)
                                cands = [
                                    (int(cv), float(pv))
                                    for cv, pv in zip(top_i.tolist(), top_v.tolist(), strict=True)
                                ]
                                step_token_infos[step_i] = self._build_token_info(
                                    int(tid), float(probs_vec[int(tid)].item()), cands
                                )

                        finish_reason = "stop" if win_eos else "length"
                        for step_i, tid in enumerate(win_ids):
                            if stop_event is not None and stop_event.is_set():
                                finish_reason = "cancelled"
                                break
                            if first_token_at is None:
                                first_token_at = time.perf_counter()
                            generated_count += 1
                            delta = decoder.push(int(tid))
                            tok_info = step_token_infos[step_i]
                            if delta or tok_info is not None:
                                yield {
                                    "event": "delta",
                                    "token_id": int(tid),
                                    "text": delta,
                                    "completion_tokens": generated_count,
                                    "token_info": tok_info,
                                }

            if stop_event is not None and stop_event.is_set() and finish_reason != "stop":
                finish_reason = "cancelled"

            tail = decoder.flush()
            if tail:
                yield {
                    "event": "delta",
                    "token_id": None,
                    "text": tail,
                    "completion_tokens": generated_count,
                    "token_info": None,
                }

            now = time.perf_counter()
            elapsed = max(now - t0, 1e-6)
            ttft_sec = max((first_token_at - t0), 0.0) if first_token_at is not None else elapsed
            tpot_sec = (
                max((now - (first_token_at or t0)), 0.0) / max(1, generated_count - 1)
                if generated_count > 1
                else None
            )
            tok_per_sec = round(generated_count / elapsed, 2)
            yield {
                "event": "done",
                "finish_reason": finish_reason,
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": generated_count,
                "total_tokens": len(prompt_ids) + generated_count,
                "prompt_truncated": was_truncated,
                "elapsed_sec": round(elapsed, 4),
                "tokens_per_sec": tok_per_sec,
                "ttft_sec": round(ttft_sec, 6),
                "tpot_sec": round(tpot_sec, 6) if tpot_sec is not None else None,
                "best_of_winner": best_of_winner,
                "prompt_token_ids": list(prompt_ids),
                "full_text": decoder.full_text,
            }
        finally:
            if not _slot_acquired:
                self._gate.release()

    def stream_generate(
        self,
        model_id: str,
        prompt: str,
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: int | None = 40,
        top_p: float | None = 0.9,
        min_p: float | None = None,
        repetition_penalty: float = 1.2,
        no_repeat_ngram_size: int = 3,
        penalize_prompt: bool = False,
        block_prompt_ngrams: bool = True,
        use_cache: bool = True,
        best_of: int = 1,
        candidate_category: str = "continuation",
        prefix_token_ids: Sequence[int] | None = None,
        return_token_probs: bool = False,
        top_logprobs: int = 5,
        stop_event: threading.Event | None = None,
        _slot_acquired: bool = False,
    ) -> Iterator[dict[str, Any]]:
        """Stream từng phần văn bản cho chế độ viết tiếp (hỗ trợ ``prefix_token_ids`` & ``return_token_probs``)."""
        model = self.get_model(model_id)
        if prefix_token_ids is not None:
            prompt_ids, was_truncated = self.validate_prefix_token_ids(
                model_id, prefix_token_ids, max_new_tokens
            )
        else:
            prompt_ids, was_truncated = self.encode_prompt_for_completion(
                model_id, prompt, max_new_tokens
            )
        return self._stream_from_ids(
            model,
            prompt_ids,
            was_truncated=was_truncated,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            penalize_prompt=penalize_prompt,
            block_prompt_ngrams=block_prompt_ngrams,
            use_cache=use_cache,
            best_of=best_of,
            source_prompt=prompt,
            candidate_category=candidate_category,
            return_token_probs=return_token_probs,
            top_logprobs=top_logprobs,
            stop_event=stop_event,
            _slot_acquired=_slot_acquired,
        )

    def stream_chat(
        self,
        model_id: str,
        messages: Sequence[dict[str, str] | Any],
        *,
        max_tokens: int = 128,
        temperature: float = 0.7,
        top_k: int | None = 40,
        top_p: float | None = 0.9,
        min_p: float | None = None,
        repetition_penalty: float = 1.2,
        no_repeat_ngram_size: int = 3,
        penalize_prompt: bool = False,
        use_cache: bool = True,
        best_of: int = 1,
        source_prompt: str = "",
        candidate_category: str = "qa",
        prefix_token_ids: Sequence[int] | None = None,
        return_token_probs: bool = False,
        top_logprobs: int = 5,
        stop_event: threading.Event | None = None,
        _slot_acquired: bool = False,
    ) -> Iterator[dict[str, Any]]:
        """Stream từng phần câu trả lời cho hội thoại chuẩn SFT (hỗ trợ ``prefix_token_ids`` & ``return_token_probs``)."""
        model = self.get_model(model_id)
        if prefix_token_ids is not None:
            prompt_ids, was_truncated = self.validate_prefix_token_ids(
                model_id, prefix_token_ids, max_tokens
            )
        else:
            _, prompt_ids, was_truncated = self.encode_chat_prompt(
                model_id, messages, max_tokens
            )
        return self._stream_from_ids(
            model,
            prompt_ids,
            was_truncated=was_truncated,
            max_new_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            penalize_prompt=penalize_prompt,
            block_prompt_ngrams=False,
            use_cache=use_cache,
            best_of=best_of,
            source_prompt=source_prompt,
            candidate_category=candidate_category,
            return_token_probs=return_token_probs,
            top_logprobs=top_logprobs,
            stop_event=stop_event,
            _slot_acquired=_slot_acquired,
        )

    def generate(self, model_id: str, prompt: str, **kwargs: Any) -> dict[str, Any]:
        """Sinh trọn vẹn câu trả lời cho ``/v1/generate`` (không streaming)."""
        done_payload: dict[str, Any] = {}
        chunks: list[str] = []
        for item in self.stream_generate(model_id, prompt, **kwargs):
            if item["event"] == "delta":
                chunks.append(item["text"])
            elif item["event"] == "done":
                done_payload = item
        done_payload["generated_text"] = "".join(chunks)
        return done_payload

    def chat(
        self, model_id: str, messages: Sequence[dict[str, str] | Any], **kwargs: Any
    ) -> dict[str, Any]:
        """Sinh trọn vẹn phản hồi cho ``/v1/chat/completions`` (không streaming)."""
        done_payload: dict[str, Any] = {}
        chunks: list[str] = []
        for item in self.stream_chat(model_id, messages, **kwargs):
            if item["event"] == "delta":
                chunks.append(item["text"])
            elif item["event"] == "done":
                done_payload = item
        done_payload["generated_text"] = "".join(chunks)
        return done_payload

    def prepare_inspect_inputs(
        self,
        model_id: str,
        text: str = "",
        *,
        apply_sft_template: bool = False,
        token_ids: Sequence[int] | None = None,
        append_token_id: int | None = None,
        prompt_len: int | None = None,
    ) -> tuple[GPT, list[int], int, bool]:
        """Xác thực mô hình, giới hạn độ dài và chuẩn hóa ``token_ids`` trước khi lấy slot."""
        model = self.get_model(model_id)
        if token_ids:
            ids = [int(t) for t in token_ids]
        else:
            raw = text.strip()
            if not raw:
                raise ValueError("Cần nhập text hoặc token_ids hợp lệ để soi token tiếp theo.")
            if len(text) > self.max_prompt_chars:
                raise ValueError(
                    f"Độ dài văn bản ({len(text)} ký tự) vượt trần {self.max_prompt_chars}."
                )
            if apply_sft_template and USER_TOKEN not in raw and ASSISTANT_TOKEN not in raw:
                formatted = f"{USER_TOKEN}\n{raw}\n{ASSISTANT_TOKEN}\n"
            else:
                formatted = text
            ids = [int(t) for t in self._tokenizer.encode(formatted).ids]

        if not ids:
            raise ValueError("Chuỗi đầu vào sau mã hóa bị rỗng.")
        if len(ids) > self.max_prompt_tokens:
            raise ValueError(
                f"Số token đầu vào ({len(ids)}) vượt trần {self.max_prompt_tokens}."
            )
        for tid in ids:
            if tid < 0 or tid >= model.config.vocab_size:
                raise ValueError(f"Token ID ngoài phạm vi vocab: {tid}.")

        base_prompt_len = len(ids) if prompt_len is None else max(1, min(int(prompt_len), len(ids)))

        if append_token_id is not None:
            app_id = int(append_token_id)
            if app_id < 0 or app_id >= model.config.vocab_size:
                raise ValueError(f"append_token_id ngoài phạm vi vocab: {app_id}.")
            ids.append(app_id)
            if len(ids) > self.max_prompt_tokens:
                raise ValueError(
                    f"Số token đầu vào ({len(ids)}) vượt trần {self.max_prompt_tokens}."
                )

        stopped_by_eos = (
            self._eos_token_id is not None
            and len(ids) > base_prompt_len
            and ids[-1] == self._eos_token_id
        )
        return model, ids, base_prompt_len, stopped_by_eos

    def inspect_next_tokens(
        self,
        model_id: str,
        text: str = "",
        *,
        top_n: int = 10,
        temperature: float = 0.8,
        top_k: int | None = 40,
        top_p: float | None = 0.9,
        min_p: float | None = None,
        repetition_penalty: float = 1.2,
        no_repeat_ngram_size: int = 3,
        penalize_prompt: bool = False,
        apply_sft_template: bool = False,
        token_ids: Sequence[int] | None = None,
        append_token_id: int | None = None,
        prompt_len: int | None = None,
        _slot_acquired: bool = False,
    ) -> dict[str, Any]:
        """Trả Top-N token ứng viên tiếp theo kèm trạng thái ghép từng bước."""
        model, ids, base_prompt_len, stopped_by_eos = self.prepare_inspect_inputs(
            model_id,
            text,
            apply_sft_template=apply_sft_template,
            token_ids=token_ids,
            append_token_id=append_token_id,
            prompt_len=prompt_len,
        )

        if not _slot_acquired:
            self._gate.acquire_sync()
        try:
            idx = torch.tensor([ids], dtype=torch.long, device=self.device)
            with torch.inference_mode():
                probs, indices = model.predict_next_token_probs(
                    idx,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    top_n=top_n,
                    repetition_penalty=repetition_penalty,
                    min_p=min_p,
                    no_repeat_ngram_size=no_repeat_ngram_size,
                    penalize_prompt=penalize_prompt,
                    prompt_len=base_prompt_len,
                )
            candidates = []
            for p_val, tid_val in zip(probs[0].tolist(), indices[0].tolist(), strict=True):
                tid_int = int(tid_val)
                candidates.append(
                    {
                        "token_id": tid_int,
                        "token": self._tokenizer.decode([tid_int], skip_special_tokens=False),
                        "probability": float(p_val),
                        "is_eos": bool(self._eos_token_id is not None and tid_int == self._eos_token_id),
                    }
                )
            decoded_text = self._tokenizer.decode(ids, skip_special_tokens=True)
            gen_ids = ids[base_prompt_len:]
            if self._eos_token_id is not None and self._eos_token_id in gen_ids:
                gen_ids = gen_ids[: gen_ids.index(self._eos_token_id)]
            generated_text = self._tokenizer.decode(gen_ids, skip_special_tokens=True)
            return {
                "model": model_id,
                "prompt_tokens": len(ids),
                "prompt_len": base_prompt_len,
                "token_ids": ids,
                "decoded_text": decoded_text,
                "generated_text": generated_text,
                "stopped_by_eos": stopped_by_eos,
                "candidates": candidates,
            }
        finally:
            if not _slot_acquired:
                self._gate.release()

    def prepare_attention_inputs(
        self,
        model_id: str,
        text: str = "",
        *,
        token_ids: Sequence[Any] | None = None,
        apply_sft_template: bool = False,
        layer: int | None = None,
        head: int | None = None,
    ) -> tuple[GPT, list[int]]:
        """Xác thực đầu vào cho ``POST /v1/inspect/attention`` với trần cứng ``max_attention_tokens``."""
        model, ids, _, _ = self.prepare_inspect_inputs(
            model_id,
            text,
            apply_sft_template=apply_sft_template,
            token_ids=token_ids,
        )
        att_cap = min(self.max_attention_tokens, int(model.config.block_size))
        if len(ids) > att_cap:
            raise ValueError(
                f"Đầu vào Attention có {len(ids)} token, vượt giới hạn an toàn {att_cap} token."
            )
        if layer is not None and not 0 <= int(layer) < model.config.n_layer:
            raise ValueError(
                f"layer={layer} ngoài phạm vi [0, {model.config.n_layer - 1}]."
            )
        if head is not None and not 0 <= int(head) < model.config.n_head:
            raise ValueError(
                f"head={head} ngoài phạm vi [0, {model.config.n_head - 1}]."
            )
        return model, ids

    def inspect_attention(
        self,
        model_id: str,
        text: str = "",
        *,
        token_ids: Sequence[Any] | None = None,
        apply_sft_template: bool = False,
        layer: int | None = None,
        head: int | None = None,
        _slot_acquired: bool = False,
    ) -> dict[str, Any]:
        """Trích xuất ma trận trọng số Self-Attention (đường eager riêng, không chạm SDPA serving)."""
        model, ids = self.prepare_attention_inputs(
            model_id,
            text,
            token_ids=token_ids,
            apply_sft_template=apply_sft_template,
            layer=layer,
            head=head,
        )
        if not _slot_acquired:
            self._gate.acquire_sync()
        try:
            res = extract_attention_for_tokens(
                model,
                self._tokenizer,
                ids,
                device=self.device,
                layer=layer,
                head=head,
            )
            return {"model": model_id, **res}
        finally:
            if not _slot_acquired:
                self._gate.release()
