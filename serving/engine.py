"""Inference Engine tập trung cho Mini-GPT Tiếng Việt (tách khỏi tầng UI và HTTP)."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import yaml
from tokenizers import Tokenizer

from serving.autotune import recommend_autotune, score_candidate
from serving.streaming import IncrementalUTF8Decoder
from src.models.gpt import GPT, load_gpt_from_checkpoint
from src.tokenizer.bpe import ASSISTANT_TOKEN, EOS_TOKEN, USER_TOKEN

_ENV_FALSE = {"0", "false", "no", "off"}


class UnknownModelError(KeyError):
    """Ném ra khi yêu cầu ``model_id`` chưa được nạp trong InferenceEngine."""


class ConcurrencyLimitError(RuntimeError):
    """Ném ra khi hết hạn mức xử lý đồng thời (trả về HTTP 429)."""


@dataclass
class ModelEntryConfig:
    """Khai báo một mô hình trong ``configs/serving.yaml``."""

    id: str
    mode: str = "chat"
    local_path: str = ""
    hf_filename: str = ""
    description: str = ""
    enabled: bool = True


@dataclass
class ServingConfig:
    """Cấu hình toàn cục cho dịch vụ suy luận FastAPI."""

    device: str = "cpu"
    allow_legacy_pt: bool = True
    max_concurrency: int = 2
    acquire_timeout_sec: float = 15.0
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
            acquire_timeout_sec=float(raw.get("acquire_timeout_sec", 15.0)),
            tokenizer_path=str(raw.get("tokenizer_path", "")),
            hf_repo_id=os.environ.get(
                "MINIGPT_HF_REPO", str(raw.get("hf_repo_id", "bach11/mini-gpt-vi"))
            ),
            tokenizer_hf_filename=str(raw.get("tokenizer_hf_filename", "tokenizer.json")),
            cors_origins=cors_origins,
            models=model_entries,
        )


def _resolve_device(device: str) -> str:
    """Chuyển ``auto`` sang ``cuda`` nếu khả dụng, ngược lại dùng ``cpu``."""
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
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
    ) -> None:
        """Khởi tạo Engine với tập mô hình đã nạp sẵn và Semaphore giới hạn đồng thời."""
        if not models:
            raise ValueError("InferenceEngine cần ít nhất 1 mô hình được nạp.")
        self._models = models
        self._tokenizer = tokenizer
        self.device = device
        self._semaphore = threading.Semaphore(max(1, int(max_concurrency)))
        self._acquire_timeout_sec = float(acquire_timeout_sec)
        self._eos_token_id: int | None = tokenizer.token_to_id(EOS_TOKEN)

    @classmethod
    def from_in_memory(
        cls,
        models: dict[str, GPT],
        tokenizer: Tokenizer,
        device: str = "cpu",
        max_concurrency: int = 2,
        modes: dict[str, str] | None = None,
    ) -> InferenceEngine:
        """Tạo ``InferenceEngine`` trực tiếp từ các đối tượng ``GPT`` trong RAM (dùng cho test)."""
        loaded: dict[str, _LoadedModel] = {}
        mode_map = modes or {}
        for model_id, gpt_model in models.items():
            gpt_model.eval()
            cfg = gpt_model.config
            default_mode = "completion" if "pretrain" in model_id else "chat"
            loaded[model_id] = _LoadedModel(
                model=gpt_model.to(device),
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
                resolved_cfg.hf_repo_id,
                entry.hf_filename,
                label=f"checkpoint cho '{entry.id}'",
            )
            model = load_gpt_from_checkpoint(
                ckpt_path,
                map_location=device,
                allow_unsafe_pickle=resolved_cfg.allow_legacy_pt,
            )
            model.eval()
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
        )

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

    def encode_prompt_for_completion(
        self, model_id: str, prompt: str, max_new_tokens: int
    ) -> tuple[list[int], bool]:
        """Mã hóa prompt cho chế độ viết tiếp, cắt trái an toàn theo ``block_size``."""
        model = self.get_model(model_id)
        ids: list[int] = self._tokenizer.encode(prompt).ids
        if not ids:
            raise ValueError("Prompt sau khi mã hóa bị rỗng.")
        max_prompt = max(1, model.config.block_size - max(1, min(max_new_tokens, model.config.block_size // 2)))
        truncated = False
        if len(ids) > model.config.block_size:
            ids = ids[-max_prompt:]
            truncated = True
        return ids, truncated

    def encode_chat_prompt(
        self, model_id: str, messages: Sequence[dict[str, str] | Any], max_tokens: int
    ) -> tuple[str, list[int], bool]:
        """Định dạng & mã hóa hội thoại trong ngưỡng an toàn ``block_size``."""
        model = self.get_model(model_id)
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
        stop_event: threading.Event | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Luồng sinh dùng chung cho cả ``stream_generate`` và ``stream_chat`` (hỗ trợ Best-of-N)."""
        acquired = self._semaphore.acquire(timeout=self._acquire_timeout_sec)
        if not acquired:
            raise ConcurrencyLimitError(
                "Hệ thống đang xử lý quá số yêu cầu đồng thời cho phép. Vui lòng thử lại sau."
            )

        t0 = time.perf_counter()
        generated_count = 0
        finish_reason = "length"
        decoder = IncrementalUTF8Decoder(self._tokenizer, skip_special_tokens=True)

        try:
            idx = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
            use_rerank = int(best_of) > 1 and float(temperature) > 0.0

            with torch.inference_mode():
                if not use_rerank:
                    for token_id in model.generate_stream(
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
                    ):
                        if stop_event is not None and stop_event.is_set():
                            finish_reason = "cancelled"
                            break
                        if self._eos_token_id is not None and token_id == self._eos_token_id:
                            finish_reason = "stop"
                            break
                        generated_count += 1
                        delta = decoder.push(token_id)
                        if delta:
                            yield {
                                "event": "delta",
                                "token_id": token_id,
                                "text": delta,
                                "completion_tokens": generated_count,
                            }
                else:
                    n_cand = max(2, min(4, int(best_of)))
                    batch_out = model.generate(
                        idx=idx.expand(n_cand, -1),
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
                        return_step_stats=False,
                    )
                    assert isinstance(batch_out, torch.Tensor)
                    best_score = float("-inf")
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
                            win_ids = clean_ids
                            win_eos = stopped

                    finish_reason = "stop" if win_eos else "length"
                    for tid in win_ids:
                        if stop_event is not None and stop_event.is_set():
                            finish_reason = "cancelled"
                            break
                        generated_count += 1
                        delta = decoder.push(int(tid))
                        if delta:
                            yield {
                                "event": "delta",
                                "token_id": int(tid),
                                "text": delta,
                                "completion_tokens": generated_count,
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
                }

            elapsed = max(time.perf_counter() - t0, 1e-6)
            yield {
                "event": "done",
                "finish_reason": finish_reason,
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": generated_count,
                "total_tokens": len(prompt_ids) + generated_count,
                "prompt_truncated": was_truncated,
                "elapsed_sec": round(elapsed, 4),
                "tokens_per_sec": round(generated_count / elapsed, 2),
                "full_text": decoder.full_text,
            }
        finally:
            self._semaphore.release()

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
        stop_event: threading.Event | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Stream từng phần văn bản cho chế độ viết tiếp."""
        model = self.get_model(model_id)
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
            stop_event=stop_event,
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
        stop_event: threading.Event | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Stream từng phần câu trả lời cho hội thoại chuẩn SFT."""
        model = self.get_model(model_id)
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
            stop_event=stop_event,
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
    ) -> dict[str, Any]:
        """Trả Top-N token ứng viên tiếp theo kèm trạng thái ghép từng bước."""
        model = self.get_model(model_id)
        if token_ids:
            ids = [int(t) for t in token_ids]
        else:
            raw = text.strip()
            if not raw:
                raise ValueError("Cần nhập text hoặc token_ids hợp lệ để soi token tiếp theo.")
            if apply_sft_template and USER_TOKEN not in raw and ASSISTANT_TOKEN not in raw:
                formatted = f"{USER_TOKEN}\n{raw}\n{ASSISTANT_TOKEN}\n"
            else:
                formatted = text
            ids = [int(t) for t in self._tokenizer.encode(formatted).ids]

        if not ids:
            raise ValueError("Chuỗi đầu vào sau mã hóa bị rỗng.")
        for tid in ids:
            if tid < 0 or tid >= model.config.vocab_size:
                raise ValueError(f"Token ID ngoài phạm vi vocab: {tid}.")

        base_prompt_len = len(ids) if prompt_len is None else max(1, min(int(prompt_len), len(ids)))

        if append_token_id is not None:
            app_id = int(append_token_id)
            if app_id < 0 or app_id >= model.config.vocab_size:
                raise ValueError(f"append_token_id ngoài phạm vi vocab: {app_id}.")
            ids.append(app_id)

        stopped_by_eos = (
            self._eos_token_id is not None
            and len(ids) > base_prompt_len
            and ids[-1] == self._eos_token_id
        )

        acquired = self._semaphore.acquire(timeout=self._acquire_timeout_sec)
        if not acquired:
            raise ConcurrencyLimitError("Hệ thống đang bận, vui lòng thử lại.")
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
            self._semaphore.release()
