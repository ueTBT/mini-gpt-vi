"""Bộ giải mã UTF-8 tăng dần cho Byte-level BPE khi streaming từng token tiếng Việt."""

from __future__ import annotations

from typing import Any

_REPLACEMENT_CHAR = "\ufffd"


class IncrementalUTF8Decoder:
    """Đệm các byte UTF-8 chưa hoàn chỉnh giữa nhiều token để không phát ký tự lỗi ````."""

    def __init__(self, tokenizer: Any, skip_special_tokens: bool = True) -> None:
        """Khởi tạo bộ giải mã gắn với thực thể ``tokenizers.Tokenizer``."""
        self._tokenizer = tokenizer
        self._skip_special_tokens = skip_special_tokens
        self._token_ids: list[int] = []
        self._emitted_text: str = ""

    def push(self, token_id: int) -> str:
        """Nạp thêm một ``token_id`` và trả về phần văn bản UTF-8 hoàn chỉnh mới phát sinh."""
        self._token_ids.append(int(token_id))
        decoded = self._tokenizer.decode(
            self._token_ids, skip_special_tokens=self._skip_special_tokens
        )
        safe = decoded.rstrip(_REPLACEMENT_CHAR)
        if len(safe) <= len(self._emitted_text):
            return ""
        delta = safe[len(self._emitted_text) :]
        self._emitted_text = safe
        return delta

    def flush(self) -> str:
        """Xả phần hậu tố còn lại khi kết thúc luồng sinh."""
        if not self._token_ids:
            return ""
        decoded = self._tokenizer.decode(
            self._token_ids, skip_special_tokens=self._skip_special_tokens
        )
        safe = decoded.rstrip(_REPLACEMENT_CHAR)
        if len(safe) <= len(self._emitted_text):
            return ""
        delta = safe[len(self._emitted_text) :]
        self._emitted_text = safe
        return delta

    @property
    def full_text(self) -> str:
        """Toàn bộ chuỗi văn bản đã giải mã hợp lệ cho đến hiện tại."""
        return self._emitted_text
