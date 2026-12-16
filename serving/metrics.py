"""Bộ thu thập và xuất chỉ số Prometheus nội bộ (không phụ thuộc thư viện ngoài)."""

from __future__ import annotations

import math
import threading
from bisect import bisect_left
from collections.abc import Callable
from dataclasses import dataclass

PROMETHEUS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"

_ALLOWED_ENDPOINTS = frozenset(
    {
        "/v1/generate",
        "/v1/chat/completions",
        "/v1/inspect/next-tokens",
        "internal",
    }
)
_ALLOWED_REASONS = frozenset({"queue_full", "queue_timeout"})

_TTFT_BUCKETS: tuple[float, ...] = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
_TPOT_BUCKETS: tuple[float, ...] = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0)
_TOK_S_BUCKETS: tuple[float, ...] = (5.0, 10.0, 25.0, 50.0, 100.0, 150.0, 200.0, 300.0, 500.0)


def _escape_label_value(value: str) -> str:
    """Escape giá trị nhãn theo định dạng text exposition của Prometheus."""
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _format_labels(pairs: tuple[tuple[str, str], ...]) -> str:
    """Định dạng chuỗi nhãn ``{k="v",...}``."""
    if not pairs:
        return ""
    inner = ",".join(f'{k}="{_escape_label_value(v)}"' for k, v in pairs)
    return f"{{{inner}}}"


@dataclass
class _HistogramSeries:
    """Chuỗi đếm tích lũy theo bucket cho một tập nhãn cố định."""

    buckets: tuple[float, ...]
    counts: list[int]
    total_count: int = 0
    total_sum: float = 0.0

    @classmethod
    def create(cls, buckets: tuple[float, ...]) -> _HistogramSeries:
        return cls(buckets=buckets, counts=[0] * len(buckets))

    def observe(self, value: float) -> None:
        if not math.isfinite(value) or value < 0.0:
            return
        self.total_count += 1
        self.total_sum += float(value)
        start_idx = bisect_left(self.buckets, value)
        for idx in range(start_idx, len(self.buckets)):
            self.counts[idx] += 1


class MetricsRegistry:
    """Kho lưu chỉ số Prometheus an toàn đa luồng, không bao giờ gắn nội dung prompt vào nhãn."""

    def __init__(
        self,
        *,
        allowed_models: set[str] | frozenset[str] | None = None,
        queue_depth_fn: Callable[[], int] | None = None,
        active_requests_fn: Callable[[], int] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._allowed_models = frozenset(allowed_models) if allowed_models else None
        self._queue_depth_fn = queue_depth_fn or (lambda: 0)
        self._active_requests_fn = active_requests_fn or (lambda: 0)

        self._ttft: dict[tuple[str, str], _HistogramSeries] = {}
        self._tpot: dict[tuple[str, str], _HistogramSeries] = {}
        self._tok_s: dict[tuple[str, str], _HistogramSeries] = {}
        self._requests_total: dict[tuple[str, str], int] = {}
        self._rejected_total: dict[str, int] = {}

    def _safe_endpoint(self, endpoint: str) -> str:
        return endpoint if endpoint in _ALLOWED_ENDPOINTS else "unknown"

    def _safe_model(self, model_id: str) -> str:
        if self._allowed_models is not None:
            return model_id if model_id in self._allowed_models else "unknown"
        return model_id if len(model_id) <= 64 and model_id.isascii() else "unknown"

    def _safe_status(self, status: str | int) -> str:
        text = str(status).strip()
        if text.isdigit() and len(text) == 3:
            return text
        if text in {"cancelled", "error"}:
            return text
        return "other"

    def _safe_reason(self, reason: str) -> str:
        return reason if reason in _ALLOWED_REASONS else "other"

    def observe_inference(
        self,
        *,
        model: str,
        endpoint: str,
        ttft_sec: float | None = None,
        tpot_sec: float | None = None,
        tokens_per_sec: float | None = None,
    ) -> None:
        """Ghi nhận bộ ba hiệu năng TTFT, TPOT và tốc độ sinh token cho một lượt suy luận."""
        key = (self._safe_model(model), self._safe_endpoint(endpoint))
        with self._lock:
            if ttft_sec is not None:
                series = self._ttft.setdefault(key, _HistogramSeries.create(_TTFT_BUCKETS))
                series.observe(ttft_sec)
            if tpot_sec is not None and tpot_sec > 0.0:
                series = self._tpot.setdefault(key, _HistogramSeries.create(_TPOT_BUCKETS))
                series.observe(tpot_sec)
            if tokens_per_sec is not None and tokens_per_sec > 0.0:
                series = self._tok_s.setdefault(key, _HistogramSeries.create(_TOK_S_BUCKETS))
                series.observe(tokens_per_sec)

    def inc_request(self, endpoint: str, status: str | int) -> None:
        """Tăng bộ đếm tổng số yêu cầu theo ``(endpoint, status)``."""
        key = (self._safe_endpoint(endpoint), self._safe_status(status))
        with self._lock:
            self._requests_total[key] = self._requests_total.get(key, 0) + 1

    def inc_rejected(self, reason: str) -> None:
        """Tăng bộ đếm yêu cầu bị từ chối (``queue_full`` hoặc ``queue_timeout``)."""
        safe_reason = self._safe_reason(reason)
        with self._lock:
            self._rejected_total[safe_reason] = self._rejected_total.get(safe_reason, 0) + 1

    def _render_histogram(
        self,
        lines: list[str],
        name: str,
        help_text: str,
        store: dict[tuple[str, str], _HistogramSeries],
    ) -> None:
        lines.append(f"# HELP {name} {help_text}")
        lines.append(f"# TYPE {name} histogram")
        for (model_id, endpoint), series in sorted(store.items()):
            base_pairs = (("model", model_id), ("endpoint", endpoint))
            for bound, cnt in zip(series.buckets, series.counts, strict=True):
                lbl = _format_labels(base_pairs + (("le", f"{bound:g}"),))
                lines.append(f"{name}_bucket{lbl} {cnt}")
            inf_lbl = _format_labels(base_pairs + (("le", "+Inf"),))
            lines.append(f"{name}_bucket{inf_lbl} {series.total_count}")
            base_lbl = _format_labels(base_pairs)
            lines.append(f"{name}_sum{base_lbl} {series.total_sum:.6f}")
            lines.append(f"{name}_count{base_lbl} {series.total_count}")

    def render(self) -> str:
        """Xuất toàn bộ metric theo định dạng văn bản chuẩn Prometheus v0.0.4."""
        lines: list[str] = []
        queue_depth = int(self._queue_depth_fn())
        active_requests = int(self._active_requests_fn())

        lines.append("# HELP queue_depth Number of requests currently waiting in the bounded queue.")
        lines.append("# TYPE queue_depth gauge")
        lines.append(f"queue_depth {queue_depth}")

        lines.append("# HELP active_requests Number of inference requests currently executing.")
        lines.append("# TYPE active_requests gauge")
        lines.append(f"active_requests {active_requests}")

        with self._lock:
            self._render_histogram(
                lines,
                "ttft_seconds",
                "Time to first token in seconds.",
                self._ttft,
            )
            self._render_histogram(
                lines,
                "tpot_seconds",
                "Time per output token in seconds.",
                self._tpot,
            )
            self._render_histogram(
                lines,
                "tokens_per_second",
                "Generation throughput in tokens per second.",
                self._tok_s,
            )

            lines.append("# HELP requests_total Total serving requests handled by endpoint and status.")
            lines.append("# TYPE requests_total counter")
            for (endpoint, status), val in sorted(self._requests_total.items()):
                lbl = _format_labels((("endpoint", endpoint), ("status", status)))
                lines.append(f"requests_total{lbl} {val}")

            lines.append("# HELP requests_rejected_total Total requests rejected due to queue limits.")
            lines.append("# TYPE requests_rejected_total counter")
            for reason, val in sorted(self._rejected_total.items()):
                lbl = _format_labels((("reason", reason),))
                lines.append(f"requests_rejected_total{lbl} {val}")

        return "\n".join(lines) + "\n"
