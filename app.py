"""Ứng dụng Demo Gradio 3 Tab cho Mini-GPT Tiếng Việt (Đề tài 9 — Thành viên B).

Cung cấp giao diện trực quan hóa phục vụ thuyết trình và kiểm thử mô hình:
1. Tab 1 — Sinh văn bản & So sánh Trước / Sau SFT (hiển thị tốc độ, Distinct-1/2, Rep-4).
2. Tab 2 — Phân phối xác suất token tiếp theo (Top-N Next-Token Softmax Probabilities).
3. Tab 3 — Bản đồ chú ý tiếng Việt (Causal Attention Heatmap + Chuyên môn hóa Layer x Head).

Tuân thủ chính sách Zero-Fabrication:
- Ném ``FileNotFoundError`` nếu thiếu ``tokenizer.json`` hoặc checkpoint Pre-train thật.
- Nếu chưa có ``ckpt_sft_best.pt`` thật từ Thành viên A, giữ chế độ Sau SFT ở trạng thái chờ
  và tuyệt đối không dùng trọng số Pre-train giả làm SFT.
"""

from __future__ import annotations

import argparse
import inspect
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Tránh xung đột hai bản sao libiomp5md.dll (MKL + PyTorch) khi vẽ matplotlib trên Windows
if sys.platform == "win32":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import gradio as gr
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import patches

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval.metrics import evaluate_generated_texts
from src.models.gpt import GPT, load_gpt_from_checkpoint
from src.train.sample_grid import (
    DEFAULT_ATTENTION_SENTENCES,
    DEFAULT_PROMPTS_PATH,
    cut_at_eos_token,
    decode_token_labels,
    extract_attention_maps,
    load_prompts,
    resolve_eos_token_id,
)
from src.train.sft_data import format_sft_prompt

try:
    from huggingface_hub import hf_hub_download
except ImportError:
    hf_hub_download = None

# Bảng màu học thuật nhất quán toàn ứng dụng
PALETTE = {
    "paper": "#F8FAFC",
    "surface": "#FFFFFF",
    "ink": "#0F172A",
    "muted": "#475569",
    "pretrain": "#0F766E",
    "pretrain_soft": "#CCFBF1",
    "sft": "#B45309",
    "sft_soft": "#FEF3C7",
    "border": "#CBD5E1",
    "danger": "#B91C1C",
}

HEAD_PRESETS: dict[str, tuple[int, int, str]] = {
    "l3_h1": (3, 1, "Cục bộ / Từ ghép âm tiết (t-1)"),
    "l5_h5": (5, 5, "Ngữ cảnh xa (j <= t-3)"),
    "l4_h5": (4, 5, "Neo đầu câu (BOS Sink)"),
}

MODE_PRETRAIN = "Trước SFT (Pre-train 20M)"
MODE_SFT = "Sau SFT (Instruction-tuned)"
MODE_BOTH = "So sánh song song Trước / Sau SFT"

DEFAULT_EVAL_PROMPT_CHOICES: list[str] = [
    "#01 [continuation] Ngày xửa ngày xưa, ở một ngôi làng nhỏ ven sông có",
    "#11 [qa] Thủ đô của Việt Nam là thành phố nào?",
    "#21 [explanation] Giải thích ngắn gọn khái niệm học máy (Machine Learning) là gì.",
]

DEFAULT_HF_REPO = "bach11/mini-gpt-vi"
DEFAULT_HF_PRETRAIN_FILE = "gpt_20m_ckpt_best.pt"
DEFAULT_HF_SFT_FILE = "ckpt_sft_best.pt"
DEFAULT_HF_TOKENIZER_FILE = "tokenizer.json"


def _configure_matplotlib() -> None:
    """Cấu hình font hỗ trợ tiếng Việt đầy đủ dấu và hiển thị sắc nét."""
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Segoe UI", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False


def _set_seed(seed: int) -> None:
    """Cố định seed ngẫu nhiên cho suy luận tái lập."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str = "auto") -> torch.device:
    """Xác định thiết bị chạy suy luận (``auto``, ``cpu`` hoặc ``cuda``)."""
    normalized = device_arg.strip().lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalized == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Đã yêu cầu thiết bị 'cuda' nhưng không có GPU khả dụng.")
        return torch.device("cuda")
    if normalized == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Thiết bị không hợp lệ '{device_arg}'. Chỉ hỗ trợ auto/cpu/cuda.")


def maybe_download_from_hf(repo_id: str | None, filename: str | None) -> Path | None:
    """Tải tệp thật từ Hugging Face Hub khi có cấu hình ``repo_id`` và ``filename``."""
    if not repo_id or not filename:
        return None
    if hf_hub_download is None:
        raise RuntimeError(
            "Chưa cài 'huggingface_hub'. Hãy chạy: pip install huggingface_hub"
        )
    downloaded = hf_hub_download(repo_id=repo_id.strip(), filename=filename.strip())
    return Path(downloaded)


def _candidate_tokenizer_paths(explicit: str | Path | None) -> list[Path]:
    env_val = os.environ.get("MINIGPT_TOKENIZER_PATH")
    raw = explicit if explicit is not None and str(explicit).strip() else env_val
    if raw:
        return [Path(raw).expanduser()]
    return [
        REPO_ROOT / "data" / "processed" / "bin_16k" / "tokenizer.json",
        REPO_ROOT.parent / "tokenizer.json",
        Path("/kaggle/input/datasets/nxb1102/mini-gpt-vi-data/tokenizer.json"),
        Path("/kaggle/input/mini-gpt-vi-data/tokenizer.json"),
    ]


def _candidate_pretrain_paths(explicit: str | Path | None) -> list[Path]:
    env_val = os.environ.get("MINIGPT_PRETRAIN_CKPT")
    raw = explicit if explicit is not None and str(explicit).strip() else env_val
    if raw:
        return [Path(raw).expanduser()]
    return [
        REPO_ROOT / "checkpoints" / "gpt_20m_main" / "ckpt_best.pt",
        REPO_ROOT.parent / "gpt_20m_ckpt_best.pt",
        Path("/kaggle/input/datasets/tbt326/mini-gpt-vi-checkpoint/gpt_20m_ckpt_best.pt"),
        Path("/kaggle/input/mini-gpt-vi-checkpoint/gpt_20m_ckpt_best.pt"),
    ]


def _candidate_sft_paths(explicit: str | Path | None) -> tuple[bool, list[Path]]:
    env_val = os.environ.get("MINIGPT_SFT_CKPT")
    raw = explicit if explicit is not None and str(explicit).strip() else env_val
    if raw:
        return True, [Path(raw).expanduser()]
    return False, [
        REPO_ROOT / "checkpoints" / "sft" / "ckpt_sft_best.pt",
        REPO_ROOT / "data" / "checkpoint" / "gpt_20M_checkpoint" / "ckpt_sft_best.pt",
        REPO_ROOT.parent / "ckpt_sft_best.pt",
        Path("/kaggle/input/datasets/nxb1102/mini-gpt-vi-sft/ckpt_sft_best.pt"),
    ]


def resolve_existing_path(
    candidates: list[Path],
    resource_label: str,
    hf_repo: str | None = None,
    hf_filename: str | None = None,
) -> Path:
    """Tìm tệp thật theo danh sách đường dẫn hoặc tải từ Hugging Face Hub; thiếu thì báo lỗi."""
    for path in candidates:
        if path.is_file():
            return path.resolve()

    downloaded = maybe_download_from_hf(hf_repo, hf_filename)
    if downloaded is not None and downloaded.is_file():
        return downloaded.resolve()

    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"Không tìm thấy {resource_label} (đã kiểm tra: {searched}). "
        "Theo quy tắc Zero-Fabrication, ứng dụng không tự tạo tệp/trọng số giả."
    )


def load_prompt_catalog(prompts_path: Path | None = None) -> list[dict[str, Any]]:
    """Nạp danh sách 50 prompt chuẩn từ ``src/eval/eval_prompts.json`` nếu có."""
    target = prompts_path if prompts_path is not None else (REPO_ROOT / DEFAULT_PROMPTS_PATH)
    if not target.is_file():
        return []
    return load_prompts(target)


def format_prompt_choice(item: dict[str, Any]) -> str:
    """Định dạng nhãn ngắn gọn cho Dropdown chọn prompt."""
    pid = int(item.get("id", 0))
    cat = str(item.get("category", "khác"))
    prompt = str(item.get("prompt", "")).strip()
    preview = prompt if len(prompt) <= 84 else f"{prompt[:81]}..."
    return f"#{pid:02d} [{cat}] {preview}"


def extract_prompt_text(choice: str | None, catalog: list[dict[str, Any]]) -> str:
    """Lấy nguyên văn câu prompt từ lựa chọn Dropdown."""
    if not choice:
        return ""
    for item in catalog:
        if format_prompt_choice(item) == choice:
            return str(item["prompt"])
    if "] " in choice:
        return choice.split("] ", 1)[1]
    return choice


def decode_single_candidate(
    tokenizer: Any,
    prompt_ids: list[int],
    cand_id: int,
    eos_token_id: int,
) -> str:
    """Giải mã một ứng viên token tiếp theo giữ đúng khoảng trắng và dấu tiếng Việt."""
    if cand_id == eos_token_id:
        return "<|endoftext|>"

    raw_tok = tokenizer.id_to_token(cand_id)
    if raw_tok in {"<|pad|>", "<|user|>", "<|assistant|>"}:
        return str(raw_tok)

    prev_text = tokenizer.decode(prompt_ids, skip_special_tokens=False)
    cur_text = tokenizer.decode([*prompt_ids, cand_id], skip_special_tokens=False)
    clean_prev = prev_text.rstrip("\ufffd")
    if cur_text.startswith(clean_prev):
        piece = cur_text[len(clean_prev) :]
    else:
        piece = tokenizer.decode([cand_id], skip_special_tokens=False)

    if "\ufffd" in piece or not piece:
        piece = str(raw_tok or cand_id).replace("Ġ", "·")
    else:
        piece = piece.replace(" ", "·").replace("\n", "↵").replace("\t", "⇥")
    return piece


def _read_checkpoint_summary(ckpt_path: Path, model: GPT) -> dict[str, Any]:
    """Trích xuất siêu dữ liệu gọn (step, val_loss, số tham số) từ checkpoint đã nạp."""
    info: dict[str, Any] = {
        "path": str(ckpt_path),
        "n_params": model.count_parameters(non_embedding=False),
        "n_layer": model.config.n_layer,
        "n_head": model.config.n_head,
        "n_embd": model.config.n_embd,
        "block_size": model.config.block_size,
        "vocab_size": model.config.vocab_size,
        "step": None,
        "val_loss": None,
        "tokens_seen": None,
    }
    try:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(payload, dict):
            for key in ("step", "global_step", "val_loss", "best_val_loss", "tokens_seen"):
                if payload.get(key) is not None:
                    val = payload[key]
                    if key == "global_step" and info["step"] is None:
                        info["step"] = int(val)
                    elif key == "best_val_loss" and info["val_loss"] is None:
                        info["val_loss"] = float(val)
                    elif key in info:
                        info[key] = val
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        info["metadata_warning"] = str(exc)
    return info


@dataclass
class GenerationResult:
    """Kết quả sinh văn bản và bộ đo định lượng cho một mô hình."""

    available: bool
    model_label: str
    generated_text: str
    formatted_input: str
    num_generated_tokens: int
    stopped_by_eos: bool
    latency_ms: float
    tokens_per_sec: float
    distinct_1: float
    distinct_2: float
    rep_4: float
    status_message: str


@dataclass
class NextTokenResult:
    """Kết quả phân tích phân phối xác suất Top-N token tiếp theo."""

    figure: plt.Figure
    rows: list[list[Any]]
    summary_markdown: str
    next_prompt_text: str


@dataclass
class AttentionResult:
    """Kết quả trực quan hóa Causal Self-Attention và thống kê định lượng."""

    figure: plt.Figure
    head_summary_markdown: str
    token_labels: list[str]
    head_metrics: dict[str, float]


@dataclass
class DemoEngine:
    """Động cơ suy luận hợp nhất cho 3 Tab Demo Gradio Mini-GPT Tiếng Việt."""

    tokenizer: Any
    pretrain_model: GPT
    pretrain_info: dict[str, Any]
    device: torch.device
    eos_token_id: int
    sft_model: GPT | None = None
    sft_info: dict[str, Any] = field(default_factory=dict)
    sft_wait_reason: str = ""
    prompts_catalog: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_paths(
        cls,
        pretrain_ckpt: str | Path | None = None,
        tokenizer_path: str | Path | None = None,
        sft_ckpt: str | Path | None = None,
        hf_repo: str | None = None,
        hf_pretrain_file: str | None = None,
        hf_sft_file: str | None = None,
        hf_tokenizer_file: str | None = None,
        prompts_path: Path | None = None,
        device_arg: str = "auto",
    ) -> DemoEngine:
        """Khởi tạo ``DemoEngine`` từ đường dẫn thật hoặc Hugging Face Hub."""
        device = resolve_device(device_arg)
        resolved_hf_repo = (
            hf_repo if hf_repo is not None else os.environ.get("MINIGPT_HF_REPO", "")
        ).strip() or None
        hf_tok_name = hf_tokenizer_file or (DEFAULT_HF_TOKENIZER_FILE if resolved_hf_repo else None)
        hf_pre_name = hf_pretrain_file or (DEFAULT_HF_PRETRAIN_FILE if resolved_hf_repo else None)
        hf_sft_name = hf_sft_file or (DEFAULT_HF_SFT_FILE if resolved_hf_repo else None)

        resolved_tok = resolve_existing_path(
            _candidate_tokenizer_paths(tokenizer_path),
            resource_label="tokenizer.json của Thành viên A",
            hf_repo=resolved_hf_repo,
            hf_filename=hf_tok_name,
        )
        resolved_pre = resolve_existing_path(
            _candidate_pretrain_paths(pretrain_ckpt),
            resource_label="checkpoint Pre-train Mini-GPT",
            hf_repo=resolved_hf_repo,
            hf_filename=hf_pre_name,
        )

        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(resolved_tok))
        tok_vocab = int(tokenizer.get_vocab_size())
        eos_id = resolve_eos_token_id(tokenizer)

        pre_model = load_gpt_from_checkpoint(resolved_pre, map_location=device)
        pre_model.eval()
        if int(pre_model.config.vocab_size) != tok_vocab:
            raise ValueError(
                f"Lệch vocab_size giữa tokenizer ({tok_vocab}) và model Pre-train "
                f"({pre_model.config.vocab_size})."
            )
        pre_info = _read_checkpoint_summary(resolved_pre, pre_model)

        engine = cls(
            tokenizer=tokenizer,
            pretrain_model=pre_model,
            pretrain_info=pre_info,
            device=device,
            eos_token_id=eos_id,
            prompts_catalog=load_prompt_catalog(prompts_path),
        )

        is_explicit_sft, sft_candidates = _candidate_sft_paths(sft_ckpt)
        if is_explicit_sft or hf_sft_name:
            resolved_sft = resolve_existing_path(
                sft_candidates,
                resource_label="checkpoint Sau SFT của Thành viên A",
                hf_repo=resolved_hf_repo,
                hf_filename=hf_sft_name,
            )
            ok, msg = engine.reload_sft_checkpoint(local_path=str(resolved_sft))
            if not ok:
                raise ValueError(msg)
        else:
            existing_sft = next((p.resolve() for p in sft_candidates if p.is_file()), None)
            if existing_sft is not None:
                ok, msg = engine.reload_sft_checkpoint(local_path=str(existing_sft))
                if not ok:
                    engine.sft_wait_reason = msg
            else:
                engine.sft_wait_reason = (
                    "Chế độ Sau SFT đang ở trạng thái chờ: chưa tìm thấy checkpoint "
                    "ckpt_sft_best.pt thật từ Thành viên A. Khi nhận link/tệp, hãy mở mục "
                    "'Nguồn checkpoint & Nạp trọng số SFT' ở cuối trang để nạp trực tiếp."
                )

        return engine

    def reload_sft_checkpoint(
        self,
        local_path: str = "",
        hf_repo: str = "",
        hf_filename: str = "ckpt_sft_best.pt",
    ) -> tuple[bool, str]:
        """Nạp checkpoint SFT thật từ máy cục bộ hoặc Hugging Face Hub (không giả mạo)."""
        target_path: Path | None = None
        cleaned_local = local_path.strip()
        cleaned_repo = hf_repo.strip()
        cleaned_file = hf_filename.strip() or "ckpt_sft_best.pt"

        try:
            if cleaned_local:
                candidate = Path(cleaned_local).expanduser()
                if not candidate.is_file():
                    raise FileNotFoundError(
                        f"Không tìm thấy tệp checkpoint SFT tại '{candidate}'."
                    )
                target_path = candidate.resolve()
            elif cleaned_repo:
                target_path = maybe_download_from_hf(cleaned_repo, cleaned_file)
                if target_path is None or not target_path.is_file():
                    raise FileNotFoundError(
                        f"Không tải được '{cleaned_file}' từ repo '{cleaned_repo}'."
                    )
            else:
                return (
                    False,
                    "Vui lòng nhập đường dẫn tệp ckpt_sft_best.pt hoặc HF Repo ID hợp lệ.",
                )

            loaded_sft = load_gpt_from_checkpoint(target_path, map_location=self.device)
            loaded_sft.eval()
            tok_vocab = int(self.tokenizer.get_vocab_size())
            if int(loaded_sft.config.vocab_size) != tok_vocab:
                raise ValueError(
                    f"Checkpoint SFT có vocab_size={loaded_sft.config.vocab_size}, "
                    f"không khớp tokenizer ({tok_vocab})."
                )
        except (FileNotFoundError, OSError, RuntimeError, TypeError, ValueError) as exc:
            self.sft_model = None
            self.sft_info = {}
            self.sft_wait_reason = str(exc)
            return False, f"Không nạp được checkpoint SFT: {exc}"

        self.sft_model = loaded_sft
        self.sft_info = _read_checkpoint_summary(target_path, loaded_sft)
        self.sft_wait_reason = ""
        n_m = self.sft_info["n_params"] / 1e6
        return True, f"Đã nạp thành công checkpoint SFT thật ({n_m:.2f}M tham số) từ {target_path.name}."

    def status_markdown(self) -> str:
        """Tạo tóm tắt trạng thái thực tế của hai mô hình và thiết bị chạy."""
        pre_m = self.pretrain_info["n_params"] / 1e6
        pre_step = self.pretrain_info.get("step")
        pre_val = self.pretrain_info.get("val_loss")
        pre_detail = f"**Trước SFT (Pre-train):** Sẵn sàng — `{pre_m:.2f}M` tham số"
        if pre_step is not None:
            pre_detail += f", step `{int(pre_step):,}`"
        if pre_val is not None:
            pre_detail += f", `val_loss = {float(pre_val):.4f}`"

        if self.sft_model is not None:
            sft_m = self.sft_info["n_params"] / 1e6
            sft_step = self.sft_info.get("step")
            sft_val = self.sft_info.get("val_loss")
            sft_detail = f"**Sau SFT:** Sẵn sàng — `{sft_m:.2f}M` tham số"
            if sft_step is not None:
                sft_detail += f", step `{int(sft_step):,}`"
            if sft_val is not None:
                sft_detail += f", `val_loss = {float(sft_val):.4f}`"
        else:
            sft_detail = (
                "**Sau SFT:** Đang chờ `ckpt_sft_best.pt` thật từ Thành viên A "
                "(Zero-Fabrication: không dùng trọng số giả)"
            )

        dev_label = str(self.device).upper()
        return f"{pre_detail}  |  {sft_detail}  |  **Thiết bị:** `{dev_label}`"

    def _select_model(self, model_kind: str) -> tuple[GPT | None, str]:
        normalized = model_kind.strip().lower()
        if normalized in {"pretrain", "pre", "trước sft", MODE_PRETRAIN.lower()}:
            return self.pretrain_model, MODE_PRETRAIN
        if normalized in {"sft", "post-sft", "sau sft", MODE_SFT.lower()}:
            return self.sft_model, MODE_SFT
        raise ValueError(f"Lựa chọn mô hình không hợp lệ: {model_kind!r}")

    def _prepare_prompt_text(
        self,
        prompt: str,
        model_kind: str,
        apply_sft_template: bool,
    ) -> str:
        cleaned = prompt.strip()
        if not cleaned:
            raise ValueError("Vui lòng nhập đoạn văn bản mở đầu tiếng Việt.")
        if model_kind == "sft" and apply_sft_template and "<|user|>" not in cleaned:
            return format_sft_prompt(cleaned)
        return cleaned

    def inspect_prompt_tokens(
        self,
        prompt: str,
        apply_sft_template: bool = True,
        max_preview_tokens: int = 32,
    ) -> str:
        """Phân tích trực quan số lượng token BPE, từng mảnh subword và khuôn SFT."""
        cleaned = prompt.strip()
        if not cleaned:
            return (
                "**BPE Token Inspector:** Chưa có văn bản đầu vào. "
                "Hãy nhập câu tiếng Việt hoặc chọn từ danh sách 50 prompt."
            )

        raw_ids = [int(tid) for tid in self.tokenizer.encode(cleaned).ids]
        if not raw_ids:
            return "**BPE Token Inspector:** Chuỗi chưa tách được token BPE nào."

        block_size = int(self.pretrain_model.config.block_size)
        preview_pieces = decode_token_labels(self.tokenizer, raw_ids[:max_preview_tokens])
        formatted_pieces = " | ".join(
            f"`{piece.replace('`', chr(39))}`" for piece in preview_pieces
        )
        remaining = len(raw_ids) - max_preview_tokens
        if remaining > 0:
            formatted_pieces += f" … *(+{remaining} token)*"
        trunc_warn = (
            f" *(cảnh báo: vượt `block_size={block_size}`, sẽ cắt ngữ cảnh về cuối)*"
            if len(raw_ids) > block_size
            else ""
        )
        line_tokens = (
            f"**BPE Token Inspector:** `{len(raw_ids)} / {block_size}` token{trunc_warn} "
            f"→ {formatted_pieces}"
        )

        if apply_sft_template:
            sft_formatted = self._prepare_prompt_text(cleaned, "sft", True)
            sft_ids = [int(tid) for tid in self.tokenizer.encode(sft_formatted).ids]
            sft_preview = sft_formatted.replace("\n", "↵")
            if len(sft_preview) > 110:
                sft_preview = f"{sft_preview[:107]}..."
            sft_preview = sft_preview.replace("`", "'")
            line_sft = f"**Khuôn SFT (`{len(sft_ids)}` token):** `{sft_preview}`"
        else:
            line_sft = (
                "**Khuôn SFT:** Đang tắt "
                "*(mô hình Sau SFT nhận nguyên văn prompt gốc)*"
            )
        return f"{line_tokens}\n\n{line_sft}"

    def generate_single(
        self,
        model_kind: str,
        prompt: str,
        max_new_tokens: int = 80,
        temperature: float = 0.8,
        top_k: int | None = 0,
        top_p: float = 0.9,
        seed: int = 42,
        apply_sft_template: bool = True,
        repetition_penalty: float = 1.0,
    ) -> GenerationResult:
        """Sinh tiếp văn bản cho một mô hình và trả kèm tốc độ, Distinct-n, Rep-4."""
        model, label = self._select_model(model_kind)
        if model is None:
            wait_text = self.sft_wait_reason or (
                "Chưa có checkpoint Sau SFT (ckpt_sft_best.pt) thật từ Thành viên A."
            )
            return GenerationResult(
                available=False,
                model_label=label,
                generated_text="",
                formatted_input="",
                num_generated_tokens=0,
                stopped_by_eos=False,
                latency_ms=0.0,
                tokens_per_sec=0.0,
                distinct_1=0.0,
                distinct_2=0.0,
                rep_4=0.0,
                status_message=wait_text,
            )

        norm_kind = "sft" if model is self.sft_model else "pretrain"
        formatted_input = self._prepare_prompt_text(prompt, norm_kind, apply_sft_template)
        prompt_ids = [int(tid) for tid in self.tokenizer.encode(formatted_input).ids]
        if not prompt_ids:
            raise ValueError("Không mã hóa được token nào từ văn bản đầu vào.")

        max_new = max(1, int(max_new_tokens))
        temp = float(temperature)
        resolved_k = int(top_k) if top_k is not None and int(top_k) > 0 else None
        resolved_p = None if temp <= 0.0 else float(top_p)
        rep_pen = float(repetition_penalty)

        _set_seed(int(seed))
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        t0 = time.perf_counter()
        out = model.generate(
            idx=idx,
            max_new_tokens=max_new,
            temperature=temp,
            top_k=resolved_k,
            top_p=resolved_p,
            eos_token_id=self.eos_token_id,
            use_cache=True,
            repetition_penalty=rep_pen,
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed_sec = max(time.perf_counter() - t0, 1e-6)

        raw_new_ids = out[0, len(prompt_ids) :].tolist()
        clean_new_ids, stopped_by_eos = cut_at_eos_token(raw_new_ids, self.eos_token_id)
        generated_text = self.tokenizer.decode(clean_new_ids, skip_special_tokens=True)
        if norm_kind == "sft" and apply_sft_template:
            generated_text = generated_text.strip()

        metrics = evaluate_generated_texts([generated_text])
        num_tokens = len(clean_new_ids)
        tok_per_sec = float(num_tokens / elapsed_sec) if num_tokens > 0 else 0.0
        eos_tag = "Đã dừng tại <|endoftext|>" if stopped_by_eos else f"Đủ {num_tokens} tokens"
        rp_tag = "" if math.isclose(rep_pen, 1.0, abs_tol=1e-6) else f" | RP: {rep_pen:.2f}"
        status_msg = (
            f"Tốc độ: {tok_per_sec:.1f} tok/s ({elapsed_sec * 1000:.0f} ms) | "
            f"{eos_tag}{rp_tag} | Distinct-1: {metrics['distinct_1']:.4f} | "
            f"Distinct-2: {metrics['distinct_2']:.4f} | Rep-4: {metrics['rep_4']:.4f}"
        )
        return GenerationResult(
            available=True,
            model_label=label,
            generated_text=generated_text,
            formatted_input=formatted_input,
            num_generated_tokens=num_tokens,
            stopped_by_eos=stopped_by_eos,
            latency_ms=round(elapsed_sec * 1000.0, 2),
            tokens_per_sec=round(tok_per_sec, 2),
            distinct_1=float(metrics["distinct_1"]),
            distinct_2=float(metrics["distinct_2"]),
            rep_4=float(metrics["rep_4"]),
            status_message=status_msg,
        )

    def compare_models(
        self,
        mode: str,
        prompt: str,
        max_new_tokens: int = 80,
        temperature: float = 0.8,
        top_k: int | None = 0,
        top_p: float = 0.9,
        seed: int = 42,
        apply_sft_template: bool = True,
        repetition_penalty: float = 1.0,
    ) -> tuple[GenerationResult | None, GenerationResult | None]:
        """Thực thi sinh văn bản cho chế độ Trước SFT, Sau SFT hoặc So sánh song song."""
        if not prompt.strip():
            raise ValueError("Vui lòng nhập đoạn văn bản mở đầu tiếng Việt.")

        run_pre = mode in {MODE_PRETRAIN, MODE_BOTH, "pretrain", "both"}
        run_sft = mode in {MODE_SFT, MODE_BOTH, "sft", "both"}

        pre_res = (
            self.generate_single(
                model_kind="pretrain",
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seed=seed,
                apply_sft_template=False,
                repetition_penalty=repetition_penalty,
            )
            if run_pre
            else None
        )
        sft_res = (
            self.generate_single(
                model_kind="sft",
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seed=seed,
                apply_sft_template=apply_sft_template,
                repetition_penalty=repetition_penalty,
            )
            if run_sft
            else None
        )
        return pre_res, sft_res

    def analyze_next_token(
        self,
        model_kind: str,
        prompt: str,
        temperature: float = 0.8,
        top_k: int | None = 0,
        top_p: float = 1.0,
        top_n: int = 10,
        apply_sft_template: bool = False,
        repetition_penalty: float = 1.0,
    ) -> NextTokenResult:
        """Tính phân phối Top-N token kế tiếp và vẽ biểu đồ xác suất ngang."""
        model, _ = self._select_model(model_kind)
        if model is None:
            raise FileNotFoundError(
                self.sft_wait_reason
                or "Chưa nạp checkpoint Sau SFT (ckpt_sft_best.pt) từ Thành viên A."
            )

        norm_kind = "sft" if model is self.sft_model else "pretrain"
        formatted_input = self._prepare_prompt_text(prompt, norm_kind, apply_sft_template)
        prompt_ids = [int(tid) for tid in self.tokenizer.encode(formatted_input).ids]
        if not prompt_ids:
            raise ValueError("Không mã hóa được token nào từ văn bản đầu vào.")

        temp = float(temperature)
        resolved_k = int(top_k) if top_k is not None and int(top_k) > 0 else None
        resolved_p = None if temp <= 0.0 else float(top_p)
        rep_pen = float(repetition_penalty)
        requested_n = max(1, min(int(top_n), model.config.vocab_size))

        idx = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        top_probs_t, top_ids_t = model.predict_next_token_probs(
            idx=idx,
            temperature=temp,
            top_k=resolved_k,
            top_p=resolved_p,
            top_n=requested_n,
            repetition_penalty=rep_pen,
        )
        top_probs = top_probs_t[0].detach().cpu().tolist()
        top_ids = top_ids_t[0].detach().cpu().tolist()

        rows: list[list[Any]] = []
        labels: list[str] = []
        probs_pct: list[float] = []
        cumulative = 0.0
        for rank, (tok_id, prob) in enumerate(zip(top_ids, top_probs), start=1):
            prob_f = float(prob)
            cumulative += prob_f
            tok_display = decode_single_candidate(
                self.tokenizer, prompt_ids, int(tok_id), self.eos_token_id
            )
            labels.append(f"{tok_display}  (#{int(tok_id)})")
            probs_pct.append(prob_f * 100.0)
            rows.append(
                [
                    rank,
                    tok_display,
                    int(tok_id),
                    round(prob_f * 100.0, 2),
                    round(cumulative * 100.0, 2),
                ]
            )

        _configure_matplotlib()
        fig_height = max(4.2, 0.42 * len(labels) + 1.5)
        fig, axis = plt.subplots(figsize=(10.2, fig_height))
        y_pos = np.arange(len(labels))
        bar_color = PALETTE["sft"] if norm_kind == "sft" else PALETTE["pretrain"]
        alphas = [max(0.32, 1.0 - 0.055 * idx_i) for idx_i in range(len(labels))]

        bars = axis.barh(y_pos, probs_pct, color=bar_color, height=0.66, edgecolor="none")
        for bar, alpha in zip(bars, alphas):
            bar.set_alpha(alpha)

        max_pct = max(probs_pct) if probs_pct else 1.0
        x_lim = min(108.0, max(12.0, max_pct * 1.24))
        axis.set_xlim(0.0, x_lim)
        axis.invert_yaxis()
        axis.set_yticks(y_pos, labels, fontsize=9.5)
        axis.set_xlabel("Xác suất Softmax (%)", fontsize=10, color=PALETTE["ink"])
        rp_desc = "" if math.isclose(rep_pen, 1.0, abs_tol=1e-6) else f", rp={rep_pen:.2f}"
        sampling_desc = (
            f"Greedy, T=0.0{rp_desc}"
            if temp <= 0.0
            else f"T={temp:.2f}, k={resolved_k or 'tắt'}, p={resolved_p:.2f}{rp_desc}"
        )
        short_model = "Sau SFT" if norm_kind == "sft" else "Pre-train 20M"
        axis.set_title(
            f"Top-{requested_n} token tiếp theo — {short_model} ({sampling_desc})",
            loc="left",
            fontsize=10.5,
            fontweight="bold",
            color=PALETTE["ink"],
            pad=10,
        )
        axis.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

        for y_val, pct_val in zip(y_pos, probs_pct):
            axis.text(
                pct_val + max_pct * 0.018,
                y_val,
                f"{pct_val:.2f}%",
                va="center",
                ha="left",
                fontsize=8.8,
                color=PALETTE["ink"],
            )
        fig.tight_layout()

        # Tính tổng khối lượng xác suất Top-N, giải thích đuôi 0.00% và gợi ý nối Top-1
        top1_id = int(top_ids[0])
        top1_tok = rows[0][1]
        top1_prob = probs_pct[0]
        sum_top_n = cumulative * 100.0
        used_len = min(len(prompt_ids), model.config.block_size)
        trunc_note = (
            f" *(cắt ngữ cảnh về {model.config.block_size} token cuối)*"
            if len(prompt_ids) > model.config.block_size
            else ""
        )

        if top1_id == self.eos_token_id:
            next_prompt = prompt.strip()
            eos_note = " — Top-1 là token kết thúc `<|endoftext|>`"
        else:
            keep_sft_tokens = apply_sft_template and norm_kind == "sft"
            next_prompt = self.tokenizer.decode(
                [*prompt_ids, top1_id], skip_special_tokens=not keep_sft_tokens
            )
            eos_note = ""

        zero_tail_count = sum(1 for prob_v in top_probs if float(prob_v) <= 1e-12)
        tail_note = ""
        if zero_tail_count > 0:
            if temp <= 0.0:
                tail_note = (
                    f"\n\n> **Giải thích:** Chế độ **Greedy (`T=0.0`)** dồn 100% xác suất vào "
                    f"token Top-1 nên `{zero_tail_count}` hạng còn lại có xác suất `0.00%`. "
                    f"Bấm **Softmax gốc (T=0.8, p=1.0)** để quan sát phân phối đầy đủ."
                )
            elif resolved_k is not None or (resolved_p is not None and resolved_p < 1.0):
                active_filters: list[str] = []
                if resolved_k is not None:
                    active_filters.append(f"`Top-k={resolved_k}`")
                if resolved_p is not None and resolved_p < 1.0:
                    active_filters.append(f"`Top-p={resolved_p:.2f}`")
                filter_desc = " + ".join(active_filters)
                tail_note = (
                    f"\n\n> **Giải thích:** Bộ lọc {filter_desc} đã cắt `{zero_tail_count}` ứng viên đuôi "
                    f"khỏi tập lấy mẫu nên các hạng đó hiển thị `0.00%`. Hãy đặt `Top-p = 1.0`, "
                    f"`Top-k = 0` hoặc bấm **Softmax gốc (T=0.8, p=1.0)** để xem phân phối chưa lọc."
                )

        summary_md = (
            f"**Ngữ cảnh hiện tại:** `{used_len}` token{trunc_note} | "
            f"**Token Top-1:** `{top1_tok}` (`{top1_prob:.2f}%`){eos_note} | "
            f"**Tổng xác suất Top-{requested_n}:** `{sum_top_n:.2f}%`"
            f"{tail_note}"
        )
        return NextTokenResult(
            figure=fig,
            rows=rows,
            summary_markdown=summary_md,
            next_prompt_text=next_prompt,
        )

    def analyze_attention(
        self,
        model_kind: str,
        text: str,
        layer_idx: int = 3,
        head_idx: int = 1,
        apply_sft_template: bool = False,
        max_display_tokens: int = 36,
    ) -> AttentionResult:
        """Trích xuất bản đồ nhiệt Attention cho một tầng/head và bản đồ chuyên môn hóa 48 head."""
        model, _ = self._select_model(model_kind)
        if model is None:
            raise FileNotFoundError(
                self.sft_wait_reason
                or "Chưa nạp checkpoint Sau SFT (ckpt_sft_best.pt) từ Thành viên A."
            )

        norm_kind = "sft" if model is self.sft_model else "pretrain"
        formatted = self._prepare_prompt_text(text, norm_kind, apply_sft_template)
        rec = extract_attention_maps(model, self.tokenizer, formatted, self.device)
        attn_tensor = rec["attn_tensor"]  # (n_layer, n_head, T, T)
        n_layer, n_head, seq_len, _ = attn_tensor.shape

        clamped_layer = max(0, min(int(layer_idx), n_layer - 1))
        clamped_head = max(0, min(int(head_idx), n_head - 1))

        # Cắt hiển thị vùng token cuối nếu câu quá dài để trục X/Y không bị đè chữ
        token_labels = list(rec["token_labels"])
        full_mat = attn_tensor[clamped_layer, clamped_head]
        display_start = max(0, seq_len - max(4, int(max_display_tokens)))
        vis_labels = token_labels[display_start:]
        vis_mat = full_mat[display_start:, display_start:]
        vis_len = len(vis_labels)
        upper_mask = np.triu(np.ones((vis_len, vis_len), dtype=bool), k=1)
        masked_mat = np.ma.array(vis_mat, mask=upper_mask)

        prev_grid = np.zeros((n_layer, n_head), dtype=float)
        selected_stat: dict[str, float] = {
            "prev_token_score": 0.0,
            "long_range_score": 0.0,
            "bos_anchor_score": 0.0,
            "self_token_score": 0.0,
            "entropy": 0.0,
        }
        for item in rec["head_stats"]:
            li, hi = int(item["layer"]), int(item["head"])
            prev_grid[li, hi] = float(item["prev_token_score"])
            if li == clamped_layer and hi == clamped_head:
                selected_stat = {
                    k: float(item[k])
                    for k in (
                        "prev_token_score",
                        "long_range_score",
                        "bos_anchor_score",
                        "self_token_score",
                        "entropy",
                    )
                }

        _configure_matplotlib()
        fig, (ax_map, ax_grid) = plt.subplots(
            1,
            2,
            figsize=(11.6, 5.2),
            gridspec_kw={"width_ratios": [1.55, 1.0]},
        )

        cmap = plt.get_cmap("YlGnBu").copy()
        cmap.set_bad(color="#F1F5F9")
        im_map = ax_map.imshow(
            masked_mat,
            cmap=cmap,
            vmin=0.0,
            vmax=max(0.45, min(1.0, float(vis_mat.max()) if vis_mat.size else 0.85)),
            aspect="equal",
            interpolation="nearest",
        )
        ticks = np.arange(vis_len)
        tick_fs = 8.6 if vis_len <= 18 else (7.0 if vis_len <= 28 else 6.0)
        ax_map.set_xticks(ticks, vis_labels, rotation=48, ha="right", fontsize=tick_fs)
        ax_map.set_yticks(ticks, vis_labels, fontsize=tick_fs)
        ax_map.set_xlabel("Key token (quá khứ)", fontsize=9.5, color=PALETTE["ink"])
        ax_map.set_ylabel("Query token (hiện tại)", fontsize=9.5, color=PALETTE["ink"])
        short_model = "Sau SFT" if norm_kind == "sft" else "Pre-train 20M"
        slice_note = f" ({vis_len}/{seq_len} cuối)" if display_start > 0 else ""
        ax_map.set_title(
            f"Causal Self-Attention L{clamped_layer}·H{clamped_head} ({short_model}){slice_note}",
            fontsize=10.2,
            fontweight="bold",
            color=PALETTE["ink"],
            pad=8,
        )
        fig.colorbar(im_map, ax=ax_map, fraction=0.044, pad=0.03)

        im_grid = ax_grid.imshow(
            prev_grid,
            cmap="Blues",
            vmin=0.0,
            vmax=max(0.35, float(prev_grid.max())),
            aspect="auto",
        )
        ax_grid.set_xticks(np.arange(n_head), [f"H{h}" for h in range(n_head)], fontsize=8.8)
        ax_grid.set_yticks(np.arange(n_layer), [f"L{layer}" for layer in range(n_layer)], fontsize=8.8)
        ax_grid.set_xlabel("Attention Head", fontsize=9.5)
        ax_grid.set_ylabel("Tầng Transformer", fontsize=9.5)
        ax_grid.set_title("Chuyên môn hóa ghép từ liền trước (t-1)", fontsize=10.2, fontweight="bold", pad=8)
        threshold = 0.58 * float(max(0.35, float(prev_grid.max())))
        for li in range(n_layer):
            for hi in range(n_head):
                val = prev_grid[li, hi]
                ax_grid.text(
                    hi,
                    li,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7.8,
                    color="white" if val >= threshold else PALETTE["ink"],
                )
        ax_grid.add_patch(
            patches.Rectangle(
                (clamped_head - 0.5, clamped_layer - 0.5),
                1.0,
                1.0,
                fill=False,
                edgecolor="#D97706",
                linewidth=2.3,
            )
        )
        fig.colorbar(im_grid, ax=ax_grid, fraction=0.046, pad=0.04)
        fig.tight_layout()

        role_desc = _describe_head_behavior(selected_stat)
        summary_md = (
            f"**Head `L{clamped_layer}·H{clamped_head}` ({seq_len} tokens):** {role_desc}\n\n"
            f"- Chú ý token liền trước `(t-1)`: **`{selected_stat['prev_token_score']:.4f}`**\n"
            f"- Chú ý ngữ cảnh xa `(j <= t-3)`: **`{selected_stat['long_range_score']:.4f}`**\n"
            f"- Neo đầu câu (`j = 0`, BOS): **`{selected_stat['bos_anchor_score']:.4f}`**\n"
            f"- Chú ý chính mình `(j = t)`: **`{selected_stat['self_token_score']:.4f}`**\n"
            f"- Entropy chuẩn hóa `H`: **`{selected_stat['entropy']:.4f}`**"
        )
        return AttentionResult(
            figure=fig,
            head_summary_markdown=summary_md,
            token_labels=token_labels,
            head_metrics=selected_stat,
        )


def _describe_head_behavior(stats: dict[str, float]) -> str:
    """Suy ra vai trò chú ý nổi bật từ các chỉ số định lượng của một head."""
    if stats["prev_token_score"] >= 0.45:
        return "Tập trung mạnh vào token liền trước `t-1` (ghép từ ghép / âm tiết tiếng Việt)."
    if stats["bos_anchor_score"] >= 0.55:
        return "Neo đầu câu (BOS Attention Sink), điều tiết khối lượng xác suất dư thừa."
    if stats["long_range_score"] >= 0.35:
        return "Truy xuất phụ thuộc xa (`j <= t-3`), kết nối chủ ngữ và thực từ phía trước."
    if math.isclose(stats["entropy"], 0.0, abs_tol=1e-6):
        return "Chuỗi có độ dài 1 token nên toàn bộ chú ý dồn vào vị trí khởi đầu."
    return "Phân phối chú ý hỗn hợp giữa ngữ cảnh gần và cấu trúc câu."


def _apply_preset_config(preset_name: str) -> tuple[float, int, float, float]:
    """Áp dụng 4 cấu hình sampling chuẩn cho Tab 1 (T, Top-k, Top-p, Repetition Penalty)."""
    presets: dict[str, tuple[float, int, float, float]] = {
        "greedy": (0.0, 0, 1.0, 1.0),
        "diverse": (1.0, 0, 0.95, 1.0),
        "anti_repeat": (0.8, 0, 0.9, 1.15),
        "balanced": (0.8, 0, 0.9, 1.0),
    }
    return presets.get(preset_name, presets["balanced"])


def _apply_prob_preset_config(preset_name: str) -> tuple[float, int, float, float]:
    """Áp dụng 3 cấu hình phân phối nhanh cho Tab 2 (T, Top-k, Top-p, Repetition Penalty)."""
    presets: dict[str, tuple[float, int, float, float]] = {
        "softmax_raw": (0.8, 0, 1.0, 1.0),
        "nucleus": (0.8, 0, 0.9, 1.0),
        "greedy": (0.0, 0, 1.0, 1.0),
    }
    return presets.get(preset_name, presets["softmax_raw"])


CUSTOM_CSS = """
.gradio-container {
    max-width: 1280px !important;
    margin: 0 auto !important;
    background: #F8FAFC !important;
    font-family: 'Be Vietnam Pro', 'Inter', 'Segoe UI', system-ui, sans-serif !important;
}
#mgpt-header {
    border-bottom: 1px solid #CBD5E1;
    padding: 8px 0 14px 0;
    margin-bottom: 10px;
}
#mgpt-header h1 {
    font-size: 1.55rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0 0 4px 0;
    letter-spacing: -0.01em;
}
#mgpt-header p {
    font-size: 0.95rem;
    color: #475569;
    margin: 0;
}
#mgpt-status-bar {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 8px;
    padding: 10px 14px;
    margin-bottom: 12px;
    font-size: 0.9rem;
    color: #0F172A;
}
.mgpt-col-pretrain {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-top: 3px solid #0F766E;
    border-radius: 8px;
    padding: 12px;
}
.mgpt-col-sft {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-top: 3px solid #B45309;
    border-radius: 8px;
    padding: 12px;
}
.mgpt-metrics-note {
    font-family: 'JetBrains Mono', 'Consolas', monospace;
    font-size: 0.84rem;
    color: #334155;
    padding-top: 6px;
}
.mgpt-token-inspector {
    background: #F1F5F9;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    padding: 8px 10px;
    margin: 4px 0 8px 0;
    font-size: 0.83rem;
    color: #1E293B;
    word-break: break-word;
    overflow-wrap: anywhere;
}
.gradio-slider [data-testid="block-info"] {
    word-break: keep-all;
}
"""


def _build_theme() -> gr.themes.Soft:
    return gr.themes.Soft(
        primary_hue=gr.themes.colors.teal,
        secondary_hue=gr.themes.colors.amber,
        neutral_hue=gr.themes.colors.slate,
    )


def build_demo(engine: DemoEngine) -> gr.Blocks:
    """Xây dựng giao diện Gradio 3 Tab cho Mini-GPT Tiếng Việt."""
    prompt_choices = (
        [format_prompt_choice(item) for item in engine.prompts_catalog]
        if engine.prompts_catalog
        else DEFAULT_EVAL_PROMPT_CHOICES
    )
    default_prompt = (
        str(engine.prompts_catalog[0]["prompt"])
        if engine.prompts_catalog
        else "Ngày xửa ngày xưa, ở một ngôi làng nhỏ ven sông có"
    )
    default_attn_sentence = DEFAULT_ATTENTION_SENTENCES[0]
    max_layers = max(1, engine.pretrain_model.config.n_layer)
    max_heads = max(1, engine.pretrain_model.config.n_head)

    blocks_params = inspect.signature(gr.Blocks.__init__).parameters
    blocks_kwargs: dict[str, Any] = {
        "title": "Mini-GPT Tiếng Việt — Demo 3 Tab",
        "analytics_enabled": False,
    }
    if "theme" in blocks_params:
        blocks_kwargs["theme"] = _build_theme()
    if "css" in blocks_params:
        blocks_kwargs["css"] = CUSTOM_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(
            """
            <div id="mgpt-header">
              <h1>Mini-GPT Tiếng Việt — Phòng thí nghiệm Mô hình Ngôn ngữ Tự hồi quy</h1>
              <p>Đề tài 9 (Decoder-only Transformer tự cài đặt bằng PyTorch thuần, 20.55M tham số, BPE 16.384 từ vựng)</p>
            </div>
            """
        )
        status_banner = gr.Markdown(
            value=engine.status_markdown(),
            elem_id="mgpt-status-bar",
        )

        with gr.Tabs(overflow_behavior="wrap"):
            # ==============================================================
            # TAB 1: SINH VĂN BẢN & SO SÁNH TRƯỚC / SAU SFT
            # ==============================================================
            with gr.Tab("1. Sinh văn bản & So sánh SFT", id="tab_generate"):
                with gr.Row():
                    with gr.Column(scale=5):
                        prompt_dropdown = gr.Dropdown(
                            choices=prompt_choices,
                            value=prompt_choices[0] if prompt_choices else None,
                            label="Chọn nhanh từ 50 prompt đánh giá chuẩn (eval_prompts.json)",
                            allow_custom_value=False,
                        )
                        prompt_box = gr.Textbox(
                            value=default_prompt,
                            lines=4,
                            max_lines=8,
                            label="Đoạn văn bản mở đầu (Prompt tiếng Việt)",
                            placeholder="Nhập câu mở đầu hoặc câu hỏi tiếng Việt...",
                        )
                        prompt_inspector_md = gr.Markdown(
                            value=engine.inspect_prompt_tokens(
                                default_prompt, apply_sft_template=True
                            ),
                            elem_classes=["mgpt-token-inspector"],
                        )
                        compare_mode = gr.Radio(
                            choices=[MODE_PRETRAIN, MODE_SFT, MODE_BOTH],
                            value=MODE_BOTH,
                            label="Chế độ chạy mô hình",
                        )
                    with gr.Column(scale=5):
                        gr.Markdown("**Thiết lập giải mã (Sampling)**")
                        with gr.Row():
                            preset_balanced_btn = gr.Button(
                                "Cân bằng (T=0.8, p=0.9)", size="sm"
                            )
                            preset_anti_repeat_btn = gr.Button(
                                "Chống lặp (rp=1.15)", size="sm"
                            )
                        with gr.Row():
                            preset_greedy_btn = gr.Button("Greedy (T=0.0)", size="sm")
                            preset_diverse_btn = gr.Button(
                                "Đa dạng (T=1.0, p=0.95)", size="sm"
                            )
                        with gr.Row():
                            temp_slider = gr.Slider(
                                minimum=0.0,
                                maximum=1.5,
                                step=0.05,
                                value=0.8,
                                min_width=110,
                                label="Temperature (0.0: Greedy)",
                            )
                            rep_penalty_slider = gr.Slider(
                                minimum=1.0,
                                maximum=1.5,
                                step=0.05,
                                value=1.0,
                                min_width=110,
                                label="Repetition Penalty (1.0: tắt)",
                            )
                        with gr.Row():
                            topk_slider = gr.Slider(
                                minimum=0,
                                maximum=200,
                                step=5,
                                value=0,
                                min_width=110,
                                label="Top-k (0: tắt)",
                            )
                            topp_slider = gr.Slider(
                                minimum=0.1,
                                maximum=1.0,
                                step=0.05,
                                value=0.9,
                                min_width=110,
                                label="Nucleus Top-p",
                            )
                        with gr.Row():
                            max_tokens_slider = gr.Slider(
                                minimum=8,
                                maximum=200,
                                step=4,
                                value=80,
                                min_width=110,
                                label="Max New Tokens",
                            )
                            seed_input = gr.Number(
                                value=42,
                                precision=0,
                                min_width=110,
                                label="Seed tái lập",
                            )
                        apply_sft_chk = gr.Checkbox(
                            value=True,
                            label="Bọc prompt theo khuôn <|user|>...<|assistant|> cho mô hình Sau SFT",
                        )
                        with gr.Row():
                            generate_btn = gr.Button(
                                "Sinh văn bản", variant="primary", size="lg", scale=3
                            )
                            random_seed_btn = gr.Button(
                                "Đổi seed ngẫu nhiên",
                                variant="secondary",
                                size="lg",
                                scale=2,
                            )

                with gr.Row():
                    with gr.Column(elem_classes=["mgpt-col-pretrain"]):
                        pre_output = gr.Textbox(
                            lines=8,
                            max_lines=16,
                            interactive=False,
                            label="Trước SFT — Mini-GPT 20M (Pre-train)",
                        )
                        pre_metrics = gr.Markdown(
                            value="Chưa chạy sinh văn bản.",
                            elem_classes=["mgpt-metrics-note"],
                        )
                    with gr.Column(elem_classes=["mgpt-col-sft"]):
                        sft_output = gr.Textbox(
                            lines=8,
                            max_lines=16,
                            interactive=False,
                            value=(
                                ""
                                if engine.sft_model is not None
                                else engine.sft_wait_reason
                            ),
                            label="Sau SFT — Mini-GPT 20M (Instruction-tuned)",
                        )
                        sft_metrics = gr.Markdown(
                            value=(
                                "Chưa chạy sinh văn bản."
                                if engine.sft_model is not None
                                else "Trạng thái chờ `ckpt_sft_best.pt` từ Thành viên A."
                            ),
                            elem_classes=["mgpt-metrics-note"],
                        )

            # ==============================================================
            # TAB 2: PHÂN PHỐI XÁC SUẤT TOKEN TIẾP THEO (TOP-10)
            # ==============================================================
            with gr.Tab("2. Xác suất Token Tiếp theo", id="tab_probs"):
                with gr.Row():
                    with gr.Column(scale=5):
                        prob_prompt_dropdown = gr.Dropdown(
                            choices=prompt_choices,
                            value=prompt_choices[0] if prompt_choices else None,
                            label="Chọn nhanh từ 50 prompt đánh giá chuẩn (eval_prompts.json)",
                            allow_custom_value=False,
                        )
                        prob_prompt_box = gr.Textbox(
                            value=default_prompt,
                            lines=3,
                            max_lines=6,
                            label="Chuỗi ngữ cảnh đầu vào",
                            placeholder="Nhập đoạn văn bản tiếng Việt để xem xác suất token kế tiếp...",
                        )
                        prob_inspector_md = gr.Markdown(
                            value=engine.inspect_prompt_tokens(
                                default_prompt, apply_sft_template=False
                            ),
                            elem_classes=["mgpt-token-inspector"],
                        )
                        prob_model_radio = gr.Radio(
                            choices=[MODE_PRETRAIN, MODE_SFT],
                            value=MODE_PRETRAIN,
                            label="Mô hình phân tích",
                        )
                        prob_sft_chk = gr.Checkbox(
                            value=False,
                            label="Bọc khuôn SFT (<|user|>/<|assistant|>)",
                        )
                    with gr.Column(scale=5):
                        gr.Markdown("**Thiết lập phân phối xác suất**")
                        with gr.Row():
                            prob_preset_raw_btn = gr.Button(
                                "Softmax gốc (T=0.8, p=1.0)", size="sm"
                            )
                            prob_preset_nucleus_btn = gr.Button(
                                "Lọc Nucleus (T=0.8, p=0.9)", size="sm"
                            )
                            prob_preset_greedy_btn = gr.Button(
                                "Greedy (T=0.0)", size="sm"
                            )
                        with gr.Row():
                            prob_temp_slider = gr.Slider(
                                minimum=0.0,
                                maximum=1.5,
                                step=0.05,
                                value=0.8,
                                min_width=110,
                                label="Temperature",
                            )
                            prob_rep_penalty_slider = gr.Slider(
                                minimum=1.0,
                                maximum=1.5,
                                step=0.05,
                                value=1.0,
                                min_width=110,
                                label="Repetition Penalty (1.0: tắt)",
                            )
                        with gr.Row():
                            prob_topk_slider = gr.Slider(
                                minimum=0,
                                maximum=200,
                                step=5,
                                value=0,
                                min_width=110,
                                label="Top-k (0: tắt)",
                            )
                            prob_topp_slider = gr.Slider(
                                minimum=0.1,
                                maximum=1.0,
                                step=0.05,
                                value=1.0,
                                min_width=110,
                                label="Top-p (1.0: tắt lọc)",
                            )
                        prob_topn_slider = gr.Slider(
                            minimum=5,
                            maximum=20,
                            step=1,
                            value=10,
                            min_width=110,
                            label="Số ứng viên Top-N",
                        )
                        with gr.Row():
                            analyze_prob_btn = gr.Button(
                                "Phân tích xác suất", variant="primary"
                            )
                            step_top1_btn = gr.Button(
                                "Nối token Top-1 và phân tích tiếp", variant="secondary"
                            )

                prob_summary_md = gr.Markdown(
                    value="Bấm **Phân tích xác suất** để hiển thị Top-10 token ứng viên kế tiếp."
                )
                prob_plot = gr.Plot(
                    format="png",
                    show_label=False,
                    label="Biểu đồ phân phối xác suất token tiếp theo",
                )
                prob_table = gr.Dataframe(
                    headers=["Hạng", "Token", "ID", "Xác suất (%)", "Tích lũy (%)"],
                    datatype=["number", "str", "number", "number", "number"],
                    interactive=False,
                    wrap=True,
                    column_widths=["12%", "32%", "16%", "20%", "20%"],
                    label="Bảng Top-N token ứng viên",
                )

            # ==============================================================
            # TAB 3: BẢN ĐỒ CHÚ Ý TIẾNG VIỆT (ATTENTION MAP)
            # ==============================================================
            with gr.Tab("3. Bản đồ Attention Tiếng Việt", id="tab_attention"):
                with gr.Row():
                    with gr.Column(scale=5):
                        attn_sample_dropdown = gr.Dropdown(
                            choices=list(DEFAULT_ATTENTION_SENTENCES),
                            value=default_attn_sentence,
                            label="Câu tiếng Việt mẫu (từ phân tích Tuần 5)",
                            allow_custom_value=False,
                        )
                        attn_text_box = gr.Textbox(
                            value=default_attn_sentence,
                            lines=3,
                            max_lines=6,
                            label="Câu tiếng Việt cần soi Attention Map",
                            placeholder="Nhập câu có từ ghép hoặc phụ thuộc xa để quan sát ma trận chú ý...",
                        )
                        attn_model_radio = gr.Radio(
                            choices=[MODE_PRETRAIN, MODE_SFT],
                            value=MODE_PRETRAIN,
                            label="Mô hình soi Attention",
                        )
                        attn_sft_chk = gr.Checkbox(
                            value=False,
                            label="Bọc khuôn SFT (<|user|>/<|assistant|>)",
                        )
                    with gr.Column(scale=5):
                        gr.Markdown("**Chọn tầng Transformer & Attention Head**")
                        with gr.Row():
                            attn_layer_slider = gr.Slider(
                                minimum=0,
                                maximum=max_layers - 1,
                                step=1,
                                value=min(3, max_layers - 1),
                                min_width=110,
                                label=f"Tầng Layer (0..{max_layers - 1})",
                            )
                            attn_head_slider = gr.Slider(
                                minimum=0,
                                maximum=max_heads - 1,
                                step=1,
                                value=min(1, max_heads - 1),
                                min_width=110,
                                label=f"Attention Head (0..{max_heads - 1})",
                            )
                        with gr.Row():
                            btn_head_local = gr.Button(
                                "L3·H1 (Từ ghép t-1)", size="sm"
                            )
                            btn_head_long = gr.Button(
                                "L5·H5 (Ngữ cảnh xa)", size="sm"
                            )
                            btn_head_bos = gr.Button(
                                "L4·H5 (Neo BOS)", size="sm"
                            )
                        attn_btn = gr.Button(
                            "Vẽ bản đồ chú ý", variant="primary", size="lg"
                        )

                attn_summary_md = gr.Markdown(
                    value="Bấm **Vẽ bản đồ chú ý** để trích xuất ma trận Causal Self-Attention."
                )
                attn_plot = gr.Plot(
                    format="png",
                    show_label=False,
                    label="Ma trận Causal Self-Attention và bản đồ chuyên môn hóa 48 Head",
                )

        # ==============================================================
        # ACCORDION NGUỒN CHECKPOINT & NẠP SFT THẬT (ZERO-FABRICATION)
        # ==============================================================
        def _format_ckpt_info_md(sft_path_label: str) -> str:
            return (
                f"- **Pre-train checkpoint:** `{engine.pretrain_info.get('path', '')}`\n"
                f"- **Tokenizer BPE:** `{engine.pretrain_info.get('vocab_size', '')}` từ vựng\n"
                f"- **SFT checkpoint:** `{sft_path_label}`\n"
                f"- **Kho Hugging Face Hub công khai:** [{DEFAULT_HF_REPO}](https://huggingface.co/{DEFAULT_HF_REPO})"
            )

        with gr.Accordion(
            "Nguồn checkpoint & Nạp trọng số SFT (Local / Hugging Face Hub)",
            open=False,
        ):
            ckpt_info_md = gr.Markdown(
                value=_format_ckpt_info_md(
                    str(
                        engine.sft_info.get(
                            "path", "Chưa nạp (đang chờ tệp thật từ Thành viên A)"
                        )
                    )
                )
            )
            with gr.Row():
                sft_local_input = gr.Textbox(
                    label="Đường dẫn cục bộ tới ckpt_sft_best.pt",
                    placeholder="Ví dụ: D:\\MINI_GPT\\ckpt_sft_best.pt",
                )
                sft_hf_repo_input = gr.Textbox(
                    value=DEFAULT_HF_REPO,
                    label="Hoặc Hugging Face Repo ID",
                    placeholder=f"Ví dụ: {DEFAULT_HF_REPO}",
                )
                sft_hf_file_input = gr.Textbox(
                    value=DEFAULT_HF_SFT_FILE,
                    label="Tên tệp trên HF Hub",
                )
            reload_sft_btn = gr.Button("Nạp checkpoint SFT", variant="secondary")
            reload_sft_msg = gr.Markdown(value="")

        # ==============================================================
        # GẮN SỰ KIỆN TƯƠNG TÁC
        # ==============================================================
        def _on_select_eval_prompt(
            choice: str, apply_sft_template: bool
        ) -> tuple[str, str]:
            text = extract_prompt_text(choice, engine.prompts_catalog)
            return text, engine.inspect_prompt_tokens(text, bool(apply_sft_template))

        prompt_dropdown.change(
            fn=_on_select_eval_prompt,
            inputs=[prompt_dropdown, apply_sft_chk],
            outputs=[prompt_box, prompt_inspector_md],
        )
        prompt_box.change(
            fn=lambda text, sft_flag: engine.inspect_prompt_tokens(text, bool(sft_flag)),
            inputs=[prompt_box, apply_sft_chk],
            outputs=[prompt_inspector_md],
        )
        apply_sft_chk.change(
            fn=lambda text, sft_flag: engine.inspect_prompt_tokens(text, bool(sft_flag)),
            inputs=[prompt_box, apply_sft_chk],
            outputs=[prompt_inspector_md],
        )

        preset_balanced_btn.click(
            fn=lambda: _apply_preset_config("balanced"),
            outputs=[temp_slider, topk_slider, topp_slider, rep_penalty_slider],
        )
        preset_anti_repeat_btn.click(
            fn=lambda: _apply_preset_config("anti_repeat"),
            outputs=[temp_slider, topk_slider, topp_slider, rep_penalty_slider],
        )
        preset_greedy_btn.click(
            fn=lambda: _apply_preset_config("greedy"),
            outputs=[temp_slider, topk_slider, topp_slider, rep_penalty_slider],
        )
        preset_diverse_btn.click(
            fn=lambda: _apply_preset_config("diverse"),
            outputs=[temp_slider, topk_slider, topp_slider, rep_penalty_slider],
        )
        random_seed_btn.click(
            fn=lambda: random.randint(1, 99999),
            outputs=[seed_input],
        )

        def _on_generate(
            mode: str,
            prompt: str,
            max_new_tokens: float,
            temperature: float,
            top_k: float,
            top_p: float,
            seed: float | None,
            apply_sft_template: bool,
            repetition_penalty: float,
        ) -> tuple[str, str, str, str]:
            try:
                pre_res, sft_res = engine.compare_models(
                    mode=mode,
                    prompt=prompt,
                    max_new_tokens=int(max_new_tokens),
                    temperature=float(temperature),
                    top_k=int(top_k),
                    top_p=float(top_p),
                    seed=int(seed) if seed is not None else 42,
                    apply_sft_template=bool(apply_sft_template),
                    repetition_penalty=float(repetition_penalty),
                )
            except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
                err_msg = f"Lỗi đầu vào: {exc}"
                return "", err_msg, "", err_msg

            if pre_res is None:
                pre_text = "Đang ẩn theo chế độ chỉ chạy Sau SFT."
                pre_meta = "Chọn 'Trước SFT' hoặc 'So sánh song song' để chạy mô hình Pre-train."
            else:
                pre_text = pre_res.generated_text
                pre_meta = pre_res.status_message

            if sft_res is None:
                sft_text = "Đang ẩn theo chế độ chỉ chạy Trước SFT."
                sft_meta = "Chọn 'Sau SFT' hoặc 'So sánh song song' để đối chiếu."
            elif not sft_res.available:
                sft_text = sft_res.status_message
                sft_meta = "Trạng thái chờ `ckpt_sft_best.pt` thật từ Thành viên A (Zero-Fabrication)."
            else:
                sft_text = sft_res.generated_text
                sft_meta = sft_res.status_message

            return pre_text, pre_meta, sft_text, sft_meta

        generate_btn.click(
            fn=_on_generate,
            inputs=[
                compare_mode,
                prompt_box,
                max_tokens_slider,
                temp_slider,
                topk_slider,
                topp_slider,
                seed_input,
                apply_sft_chk,
                rep_penalty_slider,
            ],
            outputs=[pre_output, pre_metrics, sft_output, sft_metrics],
        )

        prob_prompt_dropdown.change(
            fn=_on_select_eval_prompt,
            inputs=[prob_prompt_dropdown, prob_sft_chk],
            outputs=[prob_prompt_box, prob_inspector_md],
        )
        prob_prompt_box.change(
            fn=lambda text, sft_flag: engine.inspect_prompt_tokens(text, bool(sft_flag)),
            inputs=[prob_prompt_box, prob_sft_chk],
            outputs=[prob_inspector_md],
        )
        prob_sft_chk.change(
            fn=lambda text, sft_flag: engine.inspect_prompt_tokens(text, bool(sft_flag)),
            inputs=[prob_prompt_box, prob_sft_chk],
            outputs=[prob_inspector_md],
        )

        prob_preset_raw_btn.click(
            fn=lambda: _apply_prob_preset_config("softmax_raw"),
            outputs=[
                prob_temp_slider,
                prob_topk_slider,
                prob_topp_slider,
                prob_rep_penalty_slider,
            ],
        )
        prob_preset_nucleus_btn.click(
            fn=lambda: _apply_prob_preset_config("nucleus"),
            outputs=[
                prob_temp_slider,
                prob_topk_slider,
                prob_topp_slider,
                prob_rep_penalty_slider,
            ],
        )
        prob_preset_greedy_btn.click(
            fn=lambda: _apply_prob_preset_config("greedy"),
            outputs=[
                prob_temp_slider,
                prob_topk_slider,
                prob_topp_slider,
                prob_rep_penalty_slider,
            ],
        )

        def _on_analyze_probs(
            model_choice: str,
            prompt: str,
            temperature: float,
            top_k: float,
            top_p: float,
            top_n: float,
            apply_sft_template: bool,
            repetition_penalty: float,
        ) -> tuple[plt.Figure | None, list[list[Any]], str]:
            try:
                res = engine.analyze_next_token(
                    model_kind=model_choice,
                    prompt=prompt,
                    temperature=float(temperature),
                    top_k=int(top_k),
                    top_p=float(top_p),
                    top_n=int(top_n),
                    apply_sft_template=bool(apply_sft_template),
                    repetition_penalty=float(repetition_penalty),
                )
                return res.figure, res.rows, res.summary_markdown
            except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
                return None, [], f"**Thông báo:** {exc}"

        def _on_step_top1(
            model_choice: str,
            prompt: str,
            temperature: float,
            top_k: float,
            top_p: float,
            top_n: float,
            apply_sft_template: bool,
            repetition_penalty: float,
        ) -> tuple[str, str, plt.Figure | None, list[list[Any]], str]:
            try:
                step_res = engine.analyze_next_token(
                    model_kind=model_choice,
                    prompt=prompt,
                    temperature=float(temperature),
                    top_k=int(top_k),
                    top_p=float(top_p),
                    top_n=int(top_n),
                    apply_sft_template=bool(apply_sft_template),
                    repetition_penalty=float(repetition_penalty),
                )
                updated_prompt = step_res.next_prompt_text
                next_res = engine.analyze_next_token(
                    model_kind=model_choice,
                    prompt=updated_prompt,
                    temperature=float(temperature),
                    top_k=int(top_k),
                    top_p=float(top_p),
                    top_n=int(top_n),
                    apply_sft_template=bool(apply_sft_template),
                    repetition_penalty=float(repetition_penalty),
                )
                return (
                    updated_prompt,
                    engine.inspect_prompt_tokens(
                        updated_prompt, bool(apply_sft_template)
                    ),
                    next_res.figure,
                    next_res.rows,
                    next_res.summary_markdown,
                )
            except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
                return (
                    prompt,
                    engine.inspect_prompt_tokens(prompt, bool(apply_sft_template)),
                    None,
                    [],
                    f"**Thông báo:** {exc}",
                )

        analyze_prob_btn.click(
            fn=_on_analyze_probs,
            inputs=[
                prob_model_radio,
                prob_prompt_box,
                prob_temp_slider,
                prob_topk_slider,
                prob_topp_slider,
                prob_topn_slider,
                prob_sft_chk,
                prob_rep_penalty_slider,
            ],
            outputs=[prob_plot, prob_table, prob_summary_md],
        )

        step_top1_btn.click(
            fn=_on_step_top1,
            inputs=[
                prob_model_radio,
                prob_prompt_box,
                prob_temp_slider,
                prob_topk_slider,
                prob_topp_slider,
                prob_topn_slider,
                prob_sft_chk,
                prob_rep_penalty_slider,
            ],
            outputs=[
                prob_prompt_box,
                prob_inspector_md,
                prob_plot,
                prob_table,
                prob_summary_md,
            ],
        )

        attn_sample_dropdown.change(
            fn=lambda s: s or "",
            inputs=[attn_sample_dropdown],
            outputs=[attn_text_box],
        )

        def _on_draw_attention(
            model_choice: str,
            text: str,
            layer_idx: float,
            head_idx: float,
            apply_sft_template: bool,
        ) -> tuple[plt.Figure | None, str]:
            try:
                res = engine.analyze_attention(
                    model_kind=model_choice,
                    text=text,
                    layer_idx=int(layer_idx),
                    head_idx=int(head_idx),
                    apply_sft_template=bool(apply_sft_template),
                )
                return res.figure, res.head_summary_markdown
            except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
                return None, f"**Thông báo:** {exc}"

        def _select_head_and_draw(
            preset_key: str,
            model_choice: str,
            text: str,
            apply_sft_template: bool,
        ) -> tuple[int, int, plt.Figure | None, str]:
            layer_v, head_v, _ = HEAD_PRESETS[preset_key]
            layer_v = min(layer_v, max_layers - 1)
            head_v = min(head_v, max_heads - 1)
            fig, summary = _on_draw_attention(
                model_choice, text, layer_v, head_v, apply_sft_template
            )
            return layer_v, head_v, fig, summary

        attn_btn.click(
            fn=_on_draw_attention,
            inputs=[
                attn_model_radio,
                attn_text_box,
                attn_layer_slider,
                attn_head_slider,
                attn_sft_chk,
            ],
            outputs=[attn_plot, attn_summary_md],
        )

        btn_head_local.click(
            fn=lambda m, t, s: _select_head_and_draw("l3_h1", m, t, s),
            inputs=[attn_model_radio, attn_text_box, attn_sft_chk],
            outputs=[attn_layer_slider, attn_head_slider, attn_plot, attn_summary_md],
        )
        btn_head_long.click(
            fn=lambda m, t, s: _select_head_and_draw("l5_h5", m, t, s),
            inputs=[attn_model_radio, attn_text_box, attn_sft_chk],
            outputs=[attn_layer_slider, attn_head_slider, attn_plot, attn_summary_md],
        )
        btn_head_bos.click(
            fn=lambda m, t, s: _select_head_and_draw("l4_h5", m, t, s),
            inputs=[attn_model_radio, attn_text_box, attn_sft_chk],
            outputs=[attn_layer_slider, attn_head_slider, attn_plot, attn_summary_md],
        )

        def _on_reload_sft(
            local_path: str,
            hf_repo: str,
            hf_filename: str,
        ) -> tuple[str, str, str]:
            ok, msg = engine.reload_sft_checkpoint(
                local_path=local_path,
                hf_repo=hf_repo,
                hf_filename=hf_filename,
            )
            sft_path_str = (
                engine.sft_info.get("path", "Chưa nạp")
                if ok
                else "Chưa nạp (đang chờ tệp thật từ Thành viên A)"
            )
            info_md = _format_ckpt_info_md(str(sft_path_str))
            return engine.status_markdown(), info_md, msg

        reload_sft_btn.click(
            fn=_on_reload_sft,
            inputs=[sft_local_input, sft_hf_repo_input, sft_hf_file_input],
            outputs=[status_banner, ckpt_info_md, reload_sft_msg],
        )

    return demo


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Phân tích tham số dòng lệnh khởi chạy Demo Gradio."""
    parser = argparse.ArgumentParser(
        description="Demo Gradio 3 Tab cho Mini-GPT Tiếng Việt (Đề tài 9)."
    )
    parser.add_argument("--pretrain-ckpt", default=None, help="Đường dẫn checkpoint Pre-train.")
    parser.add_argument("--sft-ckpt", default=None, help="Đường dẫn checkpoint Sau SFT thật (tùy chọn).")
    parser.add_argument("--tokenizer", default=None, help="Đường dẫn tokenizer.json.")
    parser.add_argument(
        "--hf-repo",
        default=None,
        help=(
            f"Hugging Face Hub repo ID tùy chọn (VD: '{DEFAULT_HF_REPO}', hoặc đặt "
            "MINIGPT_HF_REPO). Khi bật sẽ tự mặc định tải gpt_20m_ckpt_best.pt, "
            "ckpt_sft_best.pt và tokenizer.json nếu chưa có sẵn cục bộ."
        ),
    )
    parser.add_argument(
        "--hf-pretrain-file",
        default=None,
        help=f"Tên file checkpoint Pre-train trên HF Hub (mặc định: {DEFAULT_HF_PRETRAIN_FILE} khi có --hf-repo).",
    )
    parser.add_argument(
        "--hf-sft-file",
        default=None,
        help=f"Tên file checkpoint SFT trên HF Hub (mặc định: {DEFAULT_HF_SFT_FILE} khi có --hf-repo).",
    )
    parser.add_argument(
        "--hf-tokenizer-file",
        default=None,
        help=f"Tên file tokenizer.json trên HF Hub (mặc định: {DEFAULT_HF_TOKENIZER_FILE} khi có --hf-repo).",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Thiết bị chạy.")
    parser.add_argument("--host", default="127.0.0.1", help="Địa chỉ bind server Gradio.")
    parser.add_argument("--port", type=int, default=7860, help="Cổng server Gradio.")
    parser.add_argument("--share", action="store_true", help="Tạo liên kết Gradio share công khai.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Khởi tạo ``DemoEngine`` từ checkpoint thật và mở server Gradio."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args(argv)

    engine = DemoEngine.from_paths(
        pretrain_ckpt=args.pretrain_ckpt,
        tokenizer_path=args.tokenizer,
        sft_ckpt=args.sft_ckpt,
        hf_repo=args.hf_repo,
        hf_pretrain_file=args.hf_pretrain_file,
        hf_sft_file=args.hf_sft_file,
        hf_tokenizer_file=args.hf_tokenizer_file,
        device_arg=args.device,
    )
    demo = build_demo(engine)

    launch_params = inspect.signature(gr.Blocks.launch).parameters
    launch_kwargs: dict[str, Any] = {
        "server_name": args.host,
        "server_port": args.port,
        "share": args.share,
    }
    if "theme" in launch_params:
        launch_kwargs["theme"] = _build_theme()
    if "css" in launch_params:
        launch_kwargs["css"] = CUSTOM_CSS

    demo.launch(**launch_kwargs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
