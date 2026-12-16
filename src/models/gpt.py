"""Kiến trúc mô hình ngôn ngữ Mini-GPT (Decoder-only Transformer) cho tiếng Việt.

Module này tự cài đặt hoàn chỉnh kiến trúc GPT theo phong cách GPT-2 (Pre-LayerNorm,
Causal Self-Attention, MLP với GELU và Weight Tying) chỉ sử dụng các khối nguyên thủy
của ``torch.nn`` và ``torch.nn.functional`` (không dùng ``nn.Transformer``).
"""

from __future__ import annotations

import json
import math
import os
import pickle
import threading
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml
from torch import nn

__all__ = [
    "GPT",
    "MLP",
    "CausalSelfAttention",
    "GPTConfig",
    "RMSNorm",
    "StaticKVCache",
    "SwiGLUMLP",
    "TransformerBlock",
    "apply_rope",
    "build_rope_cache",
    "load_gpt_from_checkpoint",
    "load_pretrained",
    "save_pretrained",
]

_ARCH_CHOICES = ("classic", "modern")
_NORM_CHOICES = ("layer", "rms")
_POS_EMB_CHOICES = ("learned", "rope")
_FFN_CHOICES = ("gelu", "swiglu")


@dataclass
class GPTConfig:
    """Cấu hình siêu tham số kiến trúc cho mô hình Mini-GPT.

    Attributes:
        vocab_size: Kích thước bộ từ vựng BPE (mặc định 16.384).
        block_size: Độ dài ngữ cảnh tối đa tính theo token (mặc định 256).
        n_layer: Số khối Transformer xếp chồng (mặc định 8 cho bản chính ~20M).
        n_head: Số attention head trong mỗi lớp Multi-Head Attention (mặc định 6).
        n_embd: Số chiều biểu diễn ẩn ``d_model`` (mặc định 384).
        dropout: Tỷ lệ dropout cho embedding, attention và residual (mặc định 0.1).
        bias: Có bật tham số bias cho Linear và LayerNorm hay không (mặc định False).
        norm_style: Vị trí đặt LayerNorm (``"pre"`` hoặc ``"post"`` cho ablation).
        tie_weights: Có chia sẻ trọng số giữa ``wte`` và ``lm_head`` hay không.
        scale_residual_init: Có thu nhỏ std khởi tạo các lớp chiếu residual theo
            ``0.02 / sqrt(2 * n_layer)`` (GPT-2) hay giữ ``0.02`` chuẩn.
        arch: ``"classic"`` (LayerNorm + GELU + Learned PE, tương thích checkpoint v1)
            hoặc ``"modern"`` (RMSNorm + RoPE + SwiGLU).
        rope_theta: Tần số cơ sở của RoPE (chỉ dùng khi ``arch="modern"``).
        ffn_hidden_size: Số chiều ẩn của FFN; ``0`` = tự động (``4d`` cho classic,
            ``8/3·d`` làm tròn lên bội 64 cho SwiGLU).
        use_sdpa: Dùng ``F.scaled_dot_product_attention`` khi không cần trả trọng số attention.
        norm_type: Ghi đè chuẩn hóa (``None`` theo ``arch``, hoặc ``"layer"`` / ``"rms"``).
        pos_emb_type: Ghi đè mã hóa vị trí (``None`` theo ``arch``, hoặc ``"learned"`` / ``"rope"``).
        ffn_type: Ghi đè FFN (``None`` theo ``arch``, hoặc ``"gelu"`` / ``"swiglu"``).
        qk_norm: Bật RMSNorm theo head trên Q và K trước khi tính attention (mặc định False).
        n_kv_heads: Số key/value head cho GQA (``None`` = MHA bằng ``n_head``).
    """

    vocab_size: int = 16384
    block_size: int = 256
    n_layer: int = 8
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.1
    bias: bool = False
    norm_style: str = "pre"
    tie_weights: bool = True
    scale_residual_init: bool = True
    arch: str = "classic"
    rope_theta: float = 10000.0
    ffn_hidden_size: int = 0
    use_sdpa: bool = True
    norm_type: str | None = None
    pos_emb_type: str | None = None
    ffn_type: str | None = None
    qk_norm: bool = False
    n_kv_heads: int | None = None

    @property
    def effective_norm_type(self) -> str:
        """Kiểu tầng chuẩn hóa thực tế sau khi xét ghi đè."""
        if self.norm_type is not None:
            return self.norm_type
        return "rms" if self.arch == "modern" else "layer"

    @property
    def effective_pos_emb_type(self) -> str:
        """Kiểu mã hóa vị trí thực tế sau khi xét ghi đè."""
        if self.pos_emb_type is not None:
            return self.pos_emb_type
        return "rope" if self.arch == "modern" else "learned"

    @property
    def effective_ffn_type(self) -> str:
        """Kiểu mạng FFN thực tế sau khi xét ghi đè."""
        if self.ffn_type is not None:
            return self.ffn_type
        return "swiglu" if self.arch == "modern" else "gelu"

    @property
    def effective_n_kv_heads(self) -> int:
        """Số head cho K/V (mặc định bằng ``n_head`` tức MHA chuẩn)."""
        return self.n_head if self.n_kv_heads is None else self.n_kv_heads

    @property
    def head_dim(self) -> int:
        """Số chiều của mỗi attention head."""
        return self.n_embd // self.n_head

    @property
    def ffn_dim(self) -> int:
        """Số chiều ẩn thực tế của FFN sau khi giải quyết giá trị tự động."""
        if self.ffn_hidden_size > 0:
            return self.ffn_hidden_size
        if self.effective_ffn_type == "swiglu":
            return int(math.ceil((8 * self.n_embd / 3) / 64) * 64)
        return 4 * self.n_embd

    def __post_init__(self) -> None:
        """Kiểm tra ràng buộc hợp lệ của các siêu tham số kiến trúc."""
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size phải lớn hơn 0, nhận được {self.vocab_size}.")
        if self.block_size <= 0:
            raise ValueError(f"block_size phải lớn hơn 0, nhận được {self.block_size}.")
        if self.n_layer <= 0:
            raise ValueError(f"n_layer phải lớn hơn 0, nhận được {self.n_layer}.")
        if self.n_head <= 0:
            raise ValueError(f"n_head phải lớn hơn 0, nhận được {self.n_head}.")
        if self.n_embd <= 0:
            raise ValueError(f"n_embd phải lớn hơn 0, nhận được {self.n_embd}.")
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) phải chia hết cho n_head ({self.n_head})."
            )
        if not 0.0 <= self.dropout <= 1.0:
            raise ValueError(
                f"dropout phải nằm trong đoạn [0.0, 1.0], nhận được {self.dropout}."
            )
        if self.norm_style not in ("pre", "post"):
            raise ValueError(
                f"norm_style phải là 'pre' hoặc 'post', nhận được '{self.norm_style}'."
            )
        if self.arch not in _ARCH_CHOICES:
            raise ValueError(f"arch phải là một trong {_ARCH_CHOICES}, nhận được '{self.arch}'.")
        if self.norm_type is not None and self.norm_type not in _NORM_CHOICES:
            raise ValueError(
                f"norm_type phải là None hoặc một trong {_NORM_CHOICES}, nhận được '{self.norm_type}'."
            )
        if self.pos_emb_type is not None and self.pos_emb_type not in _POS_EMB_CHOICES:
            raise ValueError(
                f"pos_emb_type phải là None hoặc một trong {_POS_EMB_CHOICES}, nhận được '{self.pos_emb_type}'."
            )
        if self.ffn_type is not None and self.ffn_type not in _FFN_CHOICES:
            raise ValueError(
                f"ffn_type phải là None hoặc một trong {_FFN_CHOICES}, nhận được '{self.ffn_type}'."
            )
        if self.n_kv_heads is not None:
            if self.n_kv_heads <= 0 or self.n_kv_heads > self.n_head:
                raise ValueError(
                    f"n_kv_heads phải nằm trong [1, n_head={self.n_head}], nhận được {self.n_kv_heads}."
                )
            if self.n_head % self.n_kv_heads != 0:
                raise ValueError(
                    f"n_head ({self.n_head}) phải chia hết cho n_kv_heads ({self.n_kv_heads}) khi bật GQA."
                )
        if self.effective_pos_emb_type == "rope" and self.head_dim % 2 != 0:
            raise ValueError(f"RoPE cần head_dim chẵn, nhận được head_dim={self.head_dim}.")
        if self.rope_theta <= 0:
            raise ValueError(f"rope_theta phải > 0, nhận được {self.rope_theta}.")
        if self.ffn_hidden_size < 0:
            raise ValueError(f"ffn_hidden_size phải >= 0, nhận được {self.ffn_hidden_size}.")

    @classmethod
    def from_yaml(cls, path: str | Path) -> GPTConfig:
        """Khởi tạo ``GPTConfig`` từ file YAML, tự bỏ qua các khóa metadata ngoài schema.

        Hỗ trợ cả YAML phẳng ở cấp gốc lẫn YAML lồng trong khóa ``model``.

        Args:
            path: Đường dẫn tới file YAML cấu hình.

        Returns:
            Thực thể ``GPTConfig`` đã kiểm tra ràng buộc.

        Raises:
            FileNotFoundError: Nếu file YAML không tồn tại.
            TypeError: Nếu nội dung YAML không phải dạng mapping/dict.
            ValueError: Nếu giá trị siêu tham số kiến trúc không hợp lệ.
        """
        yaml_path = Path(path)
        if not yaml_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file cấu hình YAML: {yaml_path}")

        with yaml_path.open("r", encoding="utf-8") as f:
            raw_data = yaml.safe_load(f)

        if raw_data is None:
            raw_data = {}
        if not isinstance(raw_data, dict):
            raise TypeError(
                f"Nội dung YAML phải là mapping/dict, nhận được {type(raw_data).__name__}."
            )

        valid_keys = {f.name for f in fields(cls)}
        if (
            "model" in raw_data
            and isinstance(raw_data["model"], dict)
            and not any(key in raw_data for key in valid_keys)
        ):
            raw_data = raw_data["model"]

        filtered_kwargs = {k: v for k, v in raw_data.items() if k in valid_keys}
        return cls(**filtered_kwargs)

    def to_dict(self) -> dict[str, Any]:
        """Chuyển cấu hình hiện tại thành dictionary thuần để lưu checkpoint hoặc log."""
        return asdict(self)


class RMSNorm(nn.Module):
    """Root-Mean-Square LayerNorm (Zhang & Sennrich, 2019): chỉ chuẩn hóa độ lớn, không trừ trung bình."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        """Khởi tạo trọng số tỷ lệ ``weight`` bằng 1."""
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Tính ``x / rms(x) * weight`` ở FP32 rồi trả về đúng dtype đầu vào."""
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.type_as(x) * self.weight


def _make_norm(config: GPTConfig) -> nn.Module:
    """Tạo tầng chuẩn hóa theo kiến trúc: LayerNorm (classic) hoặc RMSNorm (modern/ablation)."""
    if config.effective_norm_type == "rms":
        return RMSNorm(config.n_embd)
    return nn.LayerNorm(config.n_embd, bias=config.bias)


def build_rope_cache(
    seq_len: int, head_dim: int, theta: float = 10000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tính bảng ``cos``/``sin`` cho Rotary Position Embedding (Su et al., 2021).

    Returns:
        Tuple ``(cos, sin)``, mỗi tensor shape ``(seq_len, head_dim // 2)`` kiểu FP32.
    """
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Xoay cặp chiều ``(x1, x2)`` của ``x`` (B, H, T, hd) theo góc vị trí (kiểu GPT-NeoX)."""
    half = x.size(-1) // 2
    x1, x2 = x[..., :half], x[..., half:]
    cos = cos.to(x.dtype)
    sin = sin.to(x.dtype)
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


class StaticKVCache:
    """Bộ đệm KV-Cache tĩnh kích thước cố định cho suy luận ``eval()`` không cấp phát lại."""

    def __init__(
        self,
        *,
        batch_size: int,
        n_layers: int,
        n_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> None:
        self.batch_size = int(batch_size)
        self.n_layers = int(n_layers)
        self.n_kv_heads = int(n_kv_heads)
        self.max_seq_len = int(max_seq_len)
        self.head_dim = int(head_dim)
        self.dtype = dtype
        self.device = torch.device(device)
        self.seq_len = 0
        shape = (self.batch_size, self.n_kv_heads, self.max_seq_len, self.head_dim)
        self.k_caches: list[torch.Tensor] = [
            torch.zeros(shape, dtype=self.dtype, device=self.device)
            for _ in range(self.n_layers)
        ]
        self.v_caches: list[torch.Tensor] = [
            torch.zeros(shape, dtype=self.dtype, device=self.device)
            for _ in range(self.n_layers)
        ]
        self.key_positions = torch.arange(
            self.max_seq_len, dtype=torch.long, device=self.device
        ).view(1, 1, 1, -1)
        self.pos_arange = torch.arange(self.max_seq_len, dtype=torch.long, device=self.device)

    def reset(self) -> None:
        """Đưa bộ đệm về trạng thái rỗng ban đầu."""
        self.seq_len = 0
        for k_buf, v_buf in zip(self.k_caches, self.v_caches, strict=True):
            k_buf.zero_()
            v_buf.zero_()

    def update(
        self,
        layer_idx: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        cache_pos: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Ghi đè in-place theo ``cache_pos`` và trả về trọn bộ đệm tĩnh của tầng."""
        k_buf = self.k_caches[layer_idx]
        v_buf = self.v_caches[layer_idx]
        k_buf.index_copy_(2, cache_pos, k_new.to(k_buf.dtype))
        v_buf.index_copy_(2, cache_pos, v_new.to(v_buf.dtype))
        return k_buf, v_buf

    def expand_batch(
        self, new_batch_size: int, valid_len: int | None = None
    ) -> StaticKVCache:
        """Nhân bản bộ đệm từ ``batch=1`` (sau Prefill) sang ``new_batch_size`` cho Best-of-N."""
        if self.batch_size != 1:
            raise ValueError(
                f"expand_batch chỉ hỗ trợ nhân bản từ batch_size=1, nhận được {self.batch_size}."
            )
        expanded = StaticKVCache(
            batch_size=new_batch_size,
            n_layers=self.n_layers,
            n_kv_heads=self.n_kv_heads,
            max_seq_len=self.max_seq_len,
            head_dim=self.head_dim,
            dtype=self.dtype,
            device=self.device,
        )
        copy_len = self.seq_len if valid_len is None else int(valid_len)
        expanded.seq_len = copy_len
        if copy_len > 0:
            for layer_idx in range(self.n_layers):
                expanded.k_caches[layer_idx][:, :, :copy_len, :].copy_(
                    self.k_caches[layer_idx][:, :, :copy_len, :].expand(new_batch_size, -1, -1, -1)
                )
                expanded.v_caches[layer_idx][:, :, :copy_len, :].copy_(
                    self.v_caches[layer_idx][:, :, :copy_len, :].expand(new_batch_size, -1, -1, -1)
                )
        return expanded


class CausalSelfAttention(nn.Module):
    """Lớp Multi-Head Causal Self-Attention cài đặt tường minh từ ``torch.nn``.

    Sử dụng mặt nạ tam giác dưới cố định (``causal_mask``) để đảm bảo tại vị trí ``t``,
    mô hình chỉ chú ý tới các token ở vị trí ``<= t`` và không rò rỉ thông tin tương lai.
    Khi không cần trả trọng số attention, dùng ``F.scaled_dot_product_attention``
    (FlashAttention / Memory-Efficient kernel) để tiết kiệm bộ nhớ ``O(T^2)``.
    """

    def __init__(self, config: GPTConfig) -> None:
        """Khởi tạo các phép chiếu Q/K/V gộp (hỗ trợ GQA & QK-Norm), chiếu đầu ra và causal mask."""
        super().__init__()
        self.n_head = config.n_head
        self.n_kv_heads = config.effective_n_kv_heads
        self.n_rep = self.n_head // self.n_kv_heads
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.kv_dim = self.n_kv_heads * self.head_dim
        self.block_size = config.block_size
        self.use_sdpa = config.use_sdpa
        self.use_rope = config.effective_pos_emb_type == "rope"
        self.qk_norm = config.qk_norm

        # Chiếu gộp Q (n_embd), K (kv_dim), V (kv_dim) trong một phép nhân ma trận
        self.c_attn = nn.Linear(config.n_embd, config.n_embd + 2 * self.kv_dim, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # Đánh dấu phép chiếu residual để thu nhỏ std khởi tạo theo GPT-2: 0.02 / sqrt(2 * n_layer)
        self.c_proj._residual_proj = True

        self.q_norm: RMSNorm | None = RMSNorm(self.head_dim) if self.qk_norm else None
        self.k_norm: RMSNorm | None = RMSNorm(self.head_dim) if self.qk_norm else None

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Bộ đệm causal mask tam giác dưới kích thước (1, 1, block_size, block_size)
        causal_mask = torch.tril(
            torch.ones(config.block_size, config.block_size)
        ).view(1, 1, config.block_size, config.block_size)
        self.register_buffer("causal_mask", causal_mask)
        if self.use_rope:
            rope_cos, rope_sin = build_rope_cache(config.block_size, self.head_dim, config.rope_theta)
            # persistent=False: không ghi vào state_dict, luôn tính lại khi khởi tạo
            self.register_buffer("rope_cos", rope_cos, persistent=False)
            self.register_buffer("rope_sin", rope_sin, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        return_attn_weights: bool = False,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        static_cache: StaticKVCache | None = None,
        layer_idx: int = 0,
        cache_pos: torch.Tensor | None = None,
        static_attn_mask: torch.Tensor | None = None,
    ) -> (
        torch.Tensor
        | tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]
        | tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]
    ):
        """Tính Causal Self-Attention theo công thức Scaled Dot-Product Attention.

        Hỗ trợ GQA (``n_kv_heads``), QK-Norm tùy chọn, bộ đệm tĩnh (``StaticKVCache``)
        và KV-Cache động truyền thống khi suy luận.
        """
        B, T, C = x.size()  # x: (B, T, n_embd)

        # Tạo Q (n_embd), K (kv_dim), V (kv_dim)
        qkv = self.c_attn(x)
        q, k, v = qkv.split((self.n_embd, self.kv_dim, self.kv_dim), dim=2)

        # Tách multi-head: Q -> (B, n_head, T, head_dim); K/V -> (B, n_kv_heads, T, head_dim)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        if static_cache is not None:
            if cache_pos is None:
                raise ValueError("cache_pos là bắt buộc khi sử dụng StaticKVCache.")
            if self.use_rope:
                cos = self.rope_cos[cache_pos]
                sin = self.rope_sin[cache_pos]
                q = apply_rope(q, cos, sin)
                k = apply_rope(k, cos, sin)
            k, v = static_cache.update(layer_idx, k, v, cache_pos)
            k_att = k if self.n_rep == 1 else k.repeat_interleave(self.n_rep, dim=1)
            v_att = v if self.n_rep == 1 else v.repeat_interleave(self.n_rep, dim=1)

            if self.use_sdpa and not return_attn_weights:
                y = F.scaled_dot_product_attention(
                    q,
                    k_att,
                    v_att,
                    attn_mask=static_attn_mask,
                    dropout_p=0.0,
                    is_causal=False,
                )
                y = y.transpose(1, 2).contiguous().view(B, T, C)
                return self.resid_dropout(self.c_proj(y))

            att = (q @ k_att.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
            if static_attn_mask is not None:
                att = att.masked_fill(~static_attn_mask, float("-inf"))
            attn_weights = F.softmax(att, dim=-1)
            y = self.attn_dropout(attn_weights) @ v_att
            y = y.transpose(1, 2).contiguous().view(B, T, C)
            y = self.resid_dropout(self.c_proj(y))
            if return_attn_weights:
                return y, attn_weights
            return y

        past_len = past_kv[0].size(2) if past_kv is not None else 0
        if past_len + T > self.block_size:
            raise ValueError(
                f"Tổng độ dài ngữ cảnh T_kv={past_len + T} vượt quá block_size={self.block_size}."
            )

        if self.use_rope:
            # Xoay Q/K theo vị trí tuyệt đối [past_len, past_len + T); K trong cache đã được xoay sẵn
            cos = self.rope_cos[past_len : past_len + T]
            sin = self.rope_sin[past_len : past_len + T]
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat((past_k, k), dim=2)  # (B, n_kv_heads, past_len + T, head_dim)
            v = torch.cat((past_v, v), dim=2)

        T_kv = k.size(2)
        present_kv = (k, v)
        k_att = k if self.n_rep == 1 else k.repeat_interleave(self.n_rep, dim=1)
        v_att = v if self.n_rep == 1 else v.repeat_interleave(self.n_rep, dim=1)

        if self.use_sdpa and not return_attn_weights:
            # Căn mask đúng khi có KV-Cache: is_causal=True của PyTorch căn góc TRÊN-TRÁI,
            # nên chỉ dùng khi past_len == 0; prefill theo khúc (past_len > 0, T > 1) cần mask tường minh.
            attn_mask: torch.Tensor | None = None
            is_causal = False
            if T > 1 and past_len == 0:
                is_causal = True
            elif T > 1:
                attn_mask = self.causal_mask[:, :, past_len : past_len + T, :T_kv].bool()
            y = F.scaled_dot_product_attention(
                q,
                k_att,
                v_att,
                attn_mask=attn_mask,
                dropout_p=self.attn_dropout.p if self.training else 0.0,
                is_causal=is_causal,
            )
            y = y.transpose(1, 2).contiguous().view(B, T, C)
            y = self.resid_dropout(self.c_proj(y))
            if use_cache:
                return y, present_kv
            return y

        # Scaled dot-product scores: (B, n_head, T, head_dim) @ (B, n_head, head_dim, T_kv) -> (B, n_head, T, T_kv)
        att = (q @ k_att.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))

        # Che các vị trí tương lai (j > past_len + i) bằng -inf trước khi qua softmax
        mask = self.causal_mask[:, :, past_len : past_len + T, :T_kv]
        att = att.masked_fill(mask == 0, float("-inf"))

        # Phân phối xác suất attention theo chiều key: (B, n_head, T, T_kv)
        attn_weights = F.softmax(att, dim=-1)

        # Áp dụng dropout trên trọng số attention rồi nhân với V -> (B, n_head, T, head_dim)
        y = self.attn_dropout(attn_weights) @ v_att

        # Ghép các head lại: (B, n_head, T, head_dim) -> (B, T, n_embd)
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # Chiếu đầu ra và residual dropout -> (B, T, n_embd)
        y = self.resid_dropout(self.c_proj(y))

        if return_attn_weights and use_cache:
            return y, attn_weights, present_kv
        if return_attn_weights:
            return y, attn_weights
        if use_cache:
            return y, present_kv
        return y


class MLP(nn.Module):
    """Mạng Feed-Forward hai tầng với hàm kích hoạt phi tuyến GELU cho mỗi token."""

    def __init__(self, config: GPTConfig) -> None:
        """Khởi tạo mạng MLP với chiều ẩn ``config.ffn_dim`` (mặc định ``4 * n_embd``)."""
        super().__init__()
        hidden_dim = config.ffn_dim
        self.c_fc = nn.Linear(config.n_embd, hidden_dim, bias=config.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(hidden_dim, config.n_embd, bias=config.bias)
        # Đánh dấu phép chiếu residual để thu nhỏ std khởi tạo theo GPT-2
        self.c_proj._residual_proj = True
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Lan truyền xuôi qua mạng MLP theo từng vị trí token."""
        x = self.c_fc(x)     # (B, T, n_embd) -> (B, T, hidden_dim)
        x = self.gelu(x)     # (B, T, hidden_dim)
        x = self.c_proj(x)   # (B, T, hidden_dim) -> (B, T, n_embd)
        x = self.dropout(x)  # (B, T, n_embd)
        return x


class SwiGLUMLP(nn.Module):
    """Mạng Feed-Forward SwiGLU (Shazeer, 2020) cho kiến trúc ``arch="modern"``."""

    def __init__(self, config: GPTConfig) -> None:
        """Khởi tạo ba phép chiếu gate, up và down với chiều ẩn ``config.ffn_dim``."""
        super().__init__()
        hidden_dim = config.ffn_dim
        self.w_gate = nn.Linear(config.n_embd, hidden_dim, bias=config.bias)
        self.w_up = nn.Linear(config.n_embd, hidden_dim, bias=config.bias)
        self.w_down = nn.Linear(hidden_dim, config.n_embd, bias=config.bias)
        self.w_down._residual_proj = True
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Tính ``dropout(w_down(silu(w_gate(x)) * w_up(x)))``."""
        gated = F.silu(self.w_gate(x)) * self.w_up(x)
        return self.dropout(self.w_down(gated))


class TransformerBlock(nn.Module):
    """Một khối Decoder-only Transformer hỗ trợ Pre/Post-Norm và Classic/Modern."""

    def __init__(self, config: GPTConfig) -> None:
        """Khởi tạo hai nhánh chuẩn hóa + CausalSelfAttention và MLP/SwiGLU."""
        super().__init__()
        self.norm_style = config.norm_style
        self.ln_1 = _make_norm(config)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = _make_norm(config)
        self.mlp: nn.Module = (
            SwiGLUMLP(config) if config.effective_ffn_type == "swiglu" else MLP(config)
        )

    def forward(
        self,
        x: torch.Tensor,
        return_attn_weights: bool = False,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        static_cache: StaticKVCache | None = None,
        layer_idx: int = 0,
        cache_pos: torch.Tensor | None = None,
        static_attn_mask: torch.Tensor | None = None,
    ) -> (
        torch.Tensor
        | tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]
        | tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]
    ):
        """Thực hiện một bước biến đổi qua Causal Attention và MLP với kết nối phần dư."""
        attn_input = self.ln_1(x) if self.norm_style == "pre" else x
        attn_res = self.attn(
            attn_input,
            return_attn_weights=return_attn_weights,
            past_kv=past_kv,
            use_cache=use_cache,
            static_cache=static_cache,
            layer_idx=layer_idx,
            cache_pos=cache_pos,
            static_attn_mask=static_attn_mask,
        )

        attn_weights: torch.Tensor | None = None
        present_kv: tuple[torch.Tensor, torch.Tensor] | None = None
        use_legacy_cache = use_cache and static_cache is None
        if return_attn_weights and use_legacy_cache:
            attn_out, attn_weights, present_kv = attn_res  # type: ignore[misc]
        elif return_attn_weights:
            attn_out, attn_weights = attn_res  # type: ignore[misc]
        elif use_legacy_cache:
            attn_out, present_kv = attn_res  # type: ignore[misc]
        else:
            attn_out = attn_res  # type: ignore[assignment]

        if self.norm_style == "pre":
            x = x + attn_out
            x = x + self.mlp(self.ln_2(x))
        else:
            x = self.ln_1(x + attn_out)
            x = self.ln_2(x + self.mlp(x))

        if return_attn_weights and use_legacy_cache:
            assert attn_weights is not None and present_kv is not None
            return x, attn_weights, present_kv
        if return_attn_weights:
            assert attn_weights is not None
            return x, attn_weights
        if use_legacy_cache:
            assert present_kv is not None
            return x, present_kv
        return x


class GPT(nn.Module):
    """Mô hình ngôn ngữ Decoder-only Transformer (Mini-GPT) tự cài đặt từ đầu."""

    def __init__(self, config: GPTConfig) -> None:
        """Khởi tạo toàn bộ các tầng embedding, Transformer blocks, LM head và trọng số."""
        super().__init__()
        self.config = config

        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe: nn.Embedding | None = (
            nn.Embedding(config.block_size, config.n_embd)
            if config.effective_pos_emb_type == "learned"
            else None
        )
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layer)]
        )
        self.ln_f = _make_norm(config)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight Tying giữa ma trận token embedding và lớp dự đoán logits đầu ra (khi bật)
        if config.tie_weights:
            self.lm_head.weight = self.wte.weight

        # Khởi tạo trọng số theo chuẩn GPT-2
        self.apply(self._init_weights)
        self._compiled_decode_step: Callable[..., torch.Tensor] | None = None
        self._compile_status: str = "disabled"

    def configure_compile_decode(
        self,
        enabled: bool,
        *,
        mode: str = "reduce-overhead",
        backend: str = "inductor",
    ) -> str:
        """Bật/tắt ``torch.compile`` chỉ cho bước decode 1 token dùng Static KV-Cache."""
        if not enabled:
            self._compiled_decode_step = None
            self._compile_status = "disabled"
            return self._compile_status
        try:
            self._compiled_decode_step = torch.compile(
                self._decode_one_step_eager,
                mode=mode,
                backend=backend,
            )
            self._compile_status = f"enabled:{backend}:{mode}"
        except Exception as exc:  # noqa: BLE001
            self._compiled_decode_step = None
            self._compile_status = f"fallback_eager:{type(exc).__name__}"
        return self._compile_status

    def create_static_cache(
        self,
        batch_size: int,
        max_seq_len: int | None = None,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> StaticKVCache:
        """Khởi tạo ``StaticKVCache`` khớp cấu hình mô hình hiện tại."""
        resolved_max = (
            self.config.block_size
            if max_seq_len is None
            else min(int(max_seq_len), self.config.block_size)
        )
        ref_weight = self.wte.weight
        return StaticKVCache(
            batch_size=batch_size,
            n_layers=self.config.n_layer,
            n_kv_heads=self.config.effective_n_kv_heads,
            max_seq_len=max(1, resolved_max),
            head_dim=self.config.head_dim,
            dtype=dtype or ref_weight.dtype,
            device=device if device is not None else ref_weight.device,
        )

    def _init_weights(self, module: nn.Module) -> None:
        """Khởi tạo trọng số theo chuẩn GPT-2 (Radford et al., 2019).

        - Linear và Embedding: ``Normal(0, 0.02)``; bias của Linear bằng ``0``.
        - LayerNorm / RMSNorm: ``weight = 1``, ``bias = 0``.
        - Phép chiếu residual (``_residual_proj = True``): thu nhỏ ``std`` theo
          ``0.02 / sqrt(2 * n_layer)`` khi ``scale_residual_init=True``.
        """
        if isinstance(module, nn.Linear):
            std = 0.02
            if getattr(module, "_residual_proj", False) and self.config.scale_residual_init:
                std = 0.02 / math.sqrt(2 * self.config.n_layer)
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        return_attn_weights: bool = False,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
        static_cache: StaticKVCache | None = None,
        cache_pos: torch.Tensor | None = None,
    ) -> (
        tuple[torch.Tensor, torch.Tensor | None]
        | tuple[torch.Tensor, torch.Tensor | None, list[Any]]
        | tuple[torch.Tensor, torch.Tensor | None, list[torch.Tensor], list[tuple[torch.Tensor, torch.Tensor]]]
    ):
        """Lan truyền xuôi qua toàn bộ mô hình GPT, tính cross-entropy loss và tùy chọn KV-Cache."""
        if idx.dim() != 2:
            raise ValueError(
                f"idx phải là tensor 2 chiều (B, T), nhận được shape {tuple(idx.shape)}."
            )
        _, T = idx.size()
        if T < 1:
            raise ValueError(f"Độ dài chuỗi T={T} phải >= 1.")

        static_attn_mask: torch.Tensor | None = None
        if static_cache is not None:
            if self.training or torch.is_grad_enabled():
                raise RuntimeError(
                    "StaticKVCache chỉ được dùng trong chế độ eval() và inference_mode()/no_grad()."
                )
            if past_key_values is not None:
                raise ValueError("Không truyền đồng thời past_key_values và static_cache.")
            if cache_pos is None or cache_pos.dim() != 1 or cache_pos.size(0) != T:
                raise ValueError(
                    "cache_pos phải là tensor 1 chiều có độ dài khớp T khi dùng StaticKVCache."
                )
            query_positions = cache_pos.view(1, 1, T, 1)
            static_attn_mask = static_cache.key_positions <= query_positions
            past_len = 0
        else:
            past_len = 0
            if past_key_values is not None:
                if len(past_key_values) != len(self.blocks):
                    raise ValueError(
                        f"past_key_values phải có đúng {len(self.blocks)} tầng, "
                        f"nhận được {len(past_key_values)}."
                    )
                past_len = past_key_values[0][0].size(2)

            if past_len + T > self.config.block_size:
                raise ValueError(
                    f"Độ dài chuỗi tích lũy past_len + T = {past_len + T} vượt quá "
                    f"block_size={self.config.block_size}."
                )

        if targets is not None and targets.shape != idx.shape:
            raise ValueError(
                f"Shape của targets {tuple(targets.shape)} phải khớp idx {tuple(idx.shape)}."
            )

        tok_emb = self.wte(idx)  # (B, T, n_embd)
        if self.wpe is not None:
            if static_cache is not None and cache_pos is not None:
                pos_emb = self.wpe(cache_pos)
            else:
                # Tạo vector chỉ số vị trí [past_len, past_len + T) trên cùng thiết bị với idx
                pos = torch.arange(past_len, past_len + T, dtype=torch.long, device=idx.device)
                pos_emb = self.wpe(pos)  # (T, n_embd), tự broadcast theo chiều batch B
            x = self.drop(tok_emb + pos_emb)  # (B, T, n_embd)
        else:
            # arch="modern" dùng RoPE xoay Q/K bên trong Attention nên không cộng wpe
            x = self.drop(tok_emb)  # (B, T, n_embd)

        attn_weights_list: list[torch.Tensor] = []
        present_key_values: list[tuple[torch.Tensor, torch.Tensor]] = []
        use_legacy_cache = use_cache and static_cache is None
        for layer_idx, block in enumerate(self.blocks):
            layer_past = past_key_values[layer_idx] if past_key_values is not None else None
            block_out = block(
                x,
                return_attn_weights=return_attn_weights,
                past_kv=layer_past,
                use_cache=use_legacy_cache,
                static_cache=static_cache,
                layer_idx=layer_idx,
                cache_pos=cache_pos,
                static_attn_mask=static_attn_mask,
            )
            if return_attn_weights and use_legacy_cache:
                x, attn_weights, present_kv = block_out  # type: ignore[misc]
                attn_weights_list.append(attn_weights)
                present_key_values.append(present_kv)
            elif return_attn_weights:
                x, attn_weights = block_out  # type: ignore[misc]
                attn_weights_list.append(attn_weights)
            elif use_legacy_cache:
                x, present_kv = block_out  # type: ignore[misc]
                present_key_values.append(present_kv)
            else:
                x = block_out  # type: ignore[assignment]

        x = self.ln_f(x)          # (B, T, n_embd)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss: torch.Tensor | None = None
        if targets is not None:
            # Dùng reshape + ignore_index=-100 để hỗ trợ tensor không liên tục và prompt masking SFT
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )

        if return_attn_weights and use_legacy_cache:
            return logits, loss, attn_weights_list, present_key_values
        if return_attn_weights:
            return logits, loss, attn_weights_list
        if use_legacy_cache:
            return logits, loss, present_key_values
        return logits, loss

    def count_parameters(self, non_embedding: bool = False) -> int:
        """Đếm số tham số duy nhất của mô hình, khử trùng lặp qua ``p.data_ptr()``.

        Do ``lm_head.weight`` được gắn chung bộ nhớ với ``wte.weight`` (Weight Tying),
        nhóm trọng số này chỉ được tính đúng một lần.

        Args:
            non_embedding: Nếu ``True``, trừ đi số tham số của positional embedding
                (``wpe.weight.numel()``) theo quy ước của nanoGPT; giữ lại ``wte`` vì
                ma trận này đồng thời đóng vai trò lớp chiếu đầu ra ``lm_head``.

        Returns:
            Tổng số tham số duy nhất của mô hình.
        """
        seen_ptrs: set[int] = set()
        total_params = 0
        for param in self.parameters():
            ptr = param.data_ptr()
            if ptr not in seen_ptrs:
                seen_ptrs.add(ptr)
                total_params += param.numel()

        if non_embedding and self.wpe is not None:
            total_params -= self.wpe.weight.numel()

        return total_params

    @staticmethod
    def _validate_sampling_args(
        top_k: int | None,
        top_p: float | None,
        repetition_penalty: float = 1.0,
        min_p: float | None = None,
        no_repeat_ngram_size: int = 0,
    ) -> None:
        """Kiểm tra tính hợp lệ của tham số Top-k, Nucleus Top-p, Min-p, N-gram và Repetition Penalty."""
        if top_k is not None and top_k <= 0:
            raise ValueError(f"top_k phải lớn hơn 0, nhận được {top_k}.")
        if top_p is not None and not 0.0 < top_p <= 1.0:
            raise ValueError(
                f"top_p phải nằm trong nửa khoảng (0.0, 1.0], nhận được {top_p}."
            )
        if not math.isfinite(repetition_penalty) or repetition_penalty <= 0.0:
            raise ValueError(
                f"repetition_penalty phải lớn hơn 0, nhận được {repetition_penalty}."
            )
        if min_p is not None and (not math.isfinite(min_p) or not 0.0 <= min_p <= 1.0):
            raise ValueError(
                f"min_p phải nằm trong đoạn [0.0, 1.0], nhận được {min_p}."
            )
        if no_repeat_ngram_size < 0:
            raise ValueError(
                f"no_repeat_ngram_size phải >= 0, nhận được {no_repeat_ngram_size}."
            )

    @staticmethod
    def _apply_repetition_penalty(
        next_logits: torch.Tensor,
        seen_token_ids: torch.Tensor,
        repetition_penalty: float,
    ) -> torch.Tensor:
        """Áp dụng hình phạt lặp từ chuẩn CTRL (Keskar et al., 2019) lên logits bước kế tiếp.

        Với mỗi token đã xuất hiện trong cửa sổ ngữ cảnh, chia logit dương cho
        ``repetition_penalty`` và nhân logit không dương với ``repetition_penalty``.
        Khi ``repetition_penalty == 1.0``, hàm trả về tensor gốc không thay đổi.
        """
        if math.isclose(repetition_penalty, 1.0, rel_tol=0.0, abs_tol=1e-9):
            return next_logits

        penalized = next_logits.clone()
        vocab_size = penalized.size(-1)
        for batch_idx in range(penalized.size(0)):
            unique_ids = torch.unique(seen_token_ids[batch_idx])
            valid_ids = unique_ids[(unique_ids >= 0) & (unique_ids < vocab_size)]
            if valid_ids.numel() == 0:
                continue
            scores = penalized[batch_idx, valid_ids]
            adjusted = torch.where(
                scores > 0,
                scores / repetition_penalty,
                scores * repetition_penalty,
            )
            penalized[batch_idx, valid_ids] = adjusted.to(penalized.dtype)
        return penalized

    @staticmethod
    def _apply_no_repeat_ngram_blocking(
        next_logits: torch.Tensor,
        generated_ids: torch.Tensor,
        no_repeat_ngram_size: int,
    ) -> torch.Tensor:
        """Chặn lặp lại chính xác cụm ``no_repeat_ngram_size`` token trên phần đã sinh."""
        if no_repeat_ngram_size < 2 or generated_ids.size(1) < no_repeat_ngram_size - 1:
            return next_logits

        prefix_len = no_repeat_ngram_size - 1
        vocab_size = next_logits.size(-1)
        blocked: torch.Tensor | None = None

        for batch_idx in range(next_logits.size(0)):
            seq = generated_ids[batch_idx].tolist()
            prefix = tuple(seq[-prefix_len:])
            banned: set[int] = set()
            limit = len(seq) - no_repeat_ngram_size + 1
            for start in range(limit):
                if tuple(seq[start : start + prefix_len]) == prefix:
                    cand_id = int(seq[start + prefix_len])
                    if 0 <= cand_id < vocab_size:
                        banned.add(cand_id)

            if not banned or len(banned) >= vocab_size:
                continue

            row = next_logits[batch_idx]
            finite_mask = torch.isfinite(row)
            ban_tensor = torch.tensor(sorted(banned), dtype=torch.long, device=row.device)
            remaining_mask = finite_mask.clone()
            remaining_mask[ban_tensor] = False
            if not remaining_mask.any():
                continue

            if blocked is None:
                blocked = next_logits.clone()
            blocked[batch_idx, ban_tensor] = float("-inf")

        return blocked if blocked is not None else next_logits

    @staticmethod
    def _filter_sampling_logits(
        next_logits: torch.Tensor,
        temperature: float | torch.Tensor,
        top_k: int | None,
        top_p: float | None,
        min_p: float | None = None,
    ) -> torch.Tensor:
        """Áp dụng Temperature scaling, lọc Min-p, Top-k và Nucleus Top-p trên logits."""
        scaled_logits = next_logits / temperature

        if min_p is not None and min_p > 0.0:
            probs = F.softmax(scaled_logits, dim=-1)
            max_probs = probs.max(dim=-1, keepdim=True).values
            remove_mask = probs < (max_probs * min_p)
            top1_idx = probs.argmax(dim=-1, keepdim=True)
            remove_mask.scatter_(1, top1_idx, False)
            scaled_logits = scaled_logits.masked_fill(remove_mask, float("-inf"))

        if top_k is not None:
            k = min(top_k, scaled_logits.size(-1))
            top_k_values, _ = torch.topk(scaled_logits, k, dim=-1)
            kth_threshold = top_k_values[:, [-1]]  # (B, 1)
            scaled_logits = scaled_logits.masked_fill(
                scaled_logits < kth_threshold, float("-inf")
            )

        if top_p is not None and top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(
                scaled_logits, descending=True, dim=-1
            )
            sorted_probs = F.softmax(sorted_logits, dim=-1)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

            # Loại các token làm tổng tích lũy vượt quá top_p, nhưng luôn giữ token đầu
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = False

            indices_to_remove = torch.zeros_like(
                sorted_indices_to_remove, dtype=torch.bool
            )
            indices_to_remove.scatter_(1, sorted_indices, sorted_indices_to_remove)
            scaled_logits = scaled_logits.masked_fill(indices_to_remove, float("-inf"))

        return scaled_logits

    @torch.no_grad()
    def predict_next_token_probs(
        self,
        idx: torch.Tensor,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        top_n: int = 10,
        repetition_penalty: float = 1.0,
        min_p: float | None = None,
        no_repeat_ngram_size: int = 0,
        penalize_prompt: bool = True,
        prompt_len: int | None = None,
        block_prompt_ngrams: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Trả về Top-N token ứng viên tiếp theo và xác suất sau lọc sampling.

        Hàm phục vụ Tab trực quan hóa phân phối xác suất token tiếp theo trong Demo Gradio.

        Args:
            idx: Chuỗi token đầu vào có shape ``(B, T)`` với ``T >= 1``.
            temperature: Nhiệt độ softmax (``<= 0`` tương ứng phân phối one-hot greedy).
            top_k: Tham số lọc Top-k tùy chọn.
            top_p: Tham số lọc Nucleus Top-p tùy chọn.
            top_n: Số lượng ứng viên xác suất cao nhất cần trả về.
            repetition_penalty: Hệ số phạt lặp token chuẩn CTRL (``1.0`` = tắt).
            min_p: Ngưỡng lọc Min-p theo tỷ lệ xác suất đỉnh (``None`` hoặc ``0.0`` = tắt).
            no_repeat_ngram_size: Chặn lặp lại cụm N token liên tiếp (``0`` = tắt).
            penalize_prompt: Phạt cả prompt gốc hay chỉ phạt phần mới sinh sau ``prompt_len``.
            prompt_len: Độ dài phần prompt gốc (tính theo token) để tách phần mới sinh.
            block_prompt_ngrams: Có chặn N-gram lặp tính từ cả phần prompt gốc hay không.

        Returns:
            Tuple ``(top_probs, top_indices)``, mỗi tensor có shape ``(B, min(top_n, V))``
            được sắp xếp giảm dần theo xác suất.
        """
        if idx.dim() != 2 or idx.size(1) == 0:
            raise ValueError(
                f"idx phải là tensor 2 chiều (B, T) với T >= 1, nhận được {tuple(idx.shape)}."
            )
        if top_n <= 0:
            raise ValueError(f"top_n phải lớn hơn 0, nhận được {top_n}.")
        self._validate_sampling_args(
            top_k,
            top_p,
            repetition_penalty,
            min_p=min_p,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )

        was_training = self.training
        self.eval()
        try:
            idx_cond = (
                idx
                if idx.size(1) <= self.config.block_size
                else idx[:, -self.config.block_size :]
            )
            logits, _ = self(idx_cond)
            next_logits = self._adjust_next_logits(
                logits[:, -1, :],
                seq=idx,
                prompt_len=idx.size(1) if prompt_len is None else prompt_len,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=no_repeat_ngram_size,
                penalize_prompt=penalize_prompt,
                block_prompt_ngrams=block_prompt_ngrams,
            )

            if temperature <= 0.0:
                probs = torch.zeros_like(next_logits)
                top1 = torch.argmax(next_logits, dim=-1, keepdim=True)
                probs.scatter_(1, top1, 1.0)
            else:
                filtered_logits = self._filter_sampling_logits(
                    next_logits, temperature, top_k, top_p, min_p=min_p
                )
                probs = F.softmax(filtered_logits, dim=-1)

            k = min(top_n, probs.size(-1))
            top_probs, top_indices = torch.topk(probs, k=k, dim=-1)
            return top_probs, top_indices
        finally:
            self.train(was_training)

    def _prefill_step(
        self,
        idx: torch.Tensor,
        static_cache: StaticKVCache,
        cache_pos: torch.Tensor,
    ) -> torch.Tensor:
        """Chạy Prefill toàn bộ prompt một lần và điền sẵn ``StaticKVCache``."""
        logits, _ = self(idx, static_cache=static_cache, cache_pos=cache_pos)  # type: ignore[misc]
        static_cache.seq_len = int(cache_pos[-1].item()) + 1
        return logits

    def _decode_one_step_eager(
        self,
        token_idx: torch.Tensor,
        static_cache: StaticKVCache,
        cache_pos: torch.Tensor,
    ) -> torch.Tensor:
        """Bước decode 1 token chuẩn eager dùng ``StaticKVCache`` (đích biên dịch cho ``torch.compile``)."""
        logits, _ = self(token_idx, static_cache=static_cache, cache_pos=cache_pos)  # type: ignore[misc]
        return logits

    def _decode_one_step(
        self,
        token_idx: torch.Tensor,
        static_cache: StaticKVCache,
        cache_pos: torch.Tensor,
    ) -> torch.Tensor:
        """Thực thi bước decode 1 token qua bản compiled (nếu bật) hoặc eager an toàn."""
        if self._compiled_decode_step is not None:
            try:
                logits = self._compiled_decode_step(token_idx, static_cache, cache_pos)
                static_cache.seq_len += 1
                return logits
            except Exception as exc:  # noqa: BLE001
                self._compiled_decode_step = None
                self._compile_status = f"fallback_eager:{type(exc).__name__}"
        logits = self._decode_one_step_eager(token_idx, static_cache, cache_pos)
        static_cache.seq_len += 1
        return logits

    def _forward_decode_step(
        self,
        seq: torch.Tensor,
        past_key_values: StaticKVCache | list[tuple[torch.Tensor, torch.Tensor]] | None,
        use_cache: bool,
    ) -> tuple[torch.Tensor, StaticKVCache | list[tuple[torch.Tensor, torch.Tensor]] | None]:
        """Chạy một bước forward dùng ``StaticKVCache`` (hoặc legacy cache) và cửa sổ trượt khi vượt."""
        if use_cache and isinstance(past_key_values, StaticKVCache):
            cur_len = int(seq.size(1))
            if cur_len <= past_key_values.max_seq_len <= self.config.block_size:
                if past_key_values.seq_len == 0:
                    pos = past_key_values.pos_arange[:cur_len]
                    return self._prefill_step(seq, past_key_values, pos), past_key_values
                pos = past_key_values.pos_arange[cur_len - 1 : cur_len]
                return self._decode_one_step(seq[:, -1:], past_key_values, pos), past_key_values
        elif use_cache and seq.size(1) <= self.config.block_size:
            if past_key_values is None:
                logits, _, next_past = self(seq, use_cache=True)  # type: ignore[misc]
            else:
                logits, _, next_past = self(  # type: ignore[misc]
                    seq[:, -1:],
                    past_key_values=past_key_values,
                    use_cache=True,
                )
            return logits, next_past

        idx_cond = (
            seq if seq.size(1) <= self.config.block_size else seq[:, -self.config.block_size :]
        )
        logits, _ = self(idx_cond)  # type: ignore[misc]
        return logits, None

    def _adjust_next_logits(
        self,
        raw_next_logits: torch.Tensor,
        seq: torch.Tensor,
        prompt_len: int,
        repetition_penalty: float,
        no_repeat_ngram_size: int,
        penalize_prompt: bool,
        block_prompt_ngrams: bool,
    ) -> torch.Tensor:
        """Áp dụng Repetition Penalty (CTRL) và N-gram blocking dùng chung cho generate/stream."""
        safe_prompt_len = max(0, int(prompt_len))
        if penalize_prompt:
            seen_window = (
                seq
                if seq.size(1) <= self.config.block_size
                else seq[:, -self.config.block_size :]
            )
            next_logits = self._apply_repetition_penalty(
                raw_next_logits, seen_window, repetition_penalty
            )
        else:
            gen_tokens = seq[:, safe_prompt_len:]
            if gen_tokens.size(1) == 0:
                next_logits = raw_next_logits
            else:
                seen_window = (
                    gen_tokens
                    if gen_tokens.size(1) <= self.config.block_size
                    else gen_tokens[:, -self.config.block_size :]
                )
                next_logits = self._apply_repetition_penalty(
                    raw_next_logits, seen_window, repetition_penalty
                )

        if no_repeat_ngram_size >= 2:
            if block_prompt_ngrams:
                ngram_source = (
                    seq
                    if seq.size(1) <= self.config.block_size
                    else seq[:, -self.config.block_size :]
                )
            else:
                ngram_source = seq[:, safe_prompt_len:]
            if ngram_source.size(1) >= no_repeat_ngram_size - 1:
                next_logits = self._apply_no_repeat_ngram_blocking(
                    next_logits, ngram_source, no_repeat_ngram_size
                )
        return next_logits

    def _sample_next_token(
        self,
        next_logits: torch.Tensor,
        temperature: float | torch.Tensor,
        top_k: int | None,
        top_p: float | None,
        min_p: float | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Lấy mẫu token tiếp theo từ ``next_logits`` đã lọc (trả ``probs=None`` khi Greedy)."""
        if not isinstance(temperature, torch.Tensor) and temperature <= 0.0:
            return torch.argmax(next_logits, dim=-1, keepdim=True), None
        scaled_logits = self._filter_sampling_logits(
            next_logits, temperature, top_k, top_p, min_p=min_p
        )
        probs = F.softmax(scaled_logits, dim=-1)
        return torch.multinomial(probs, num_samples=1), probs

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        eos_token_id: int | None = None,
        use_cache: bool = True,
        repetition_penalty: float = 1.0,
        min_p: float | None = None,
        no_repeat_ngram_size: int = 0,
        penalize_prompt: bool = True,
        block_prompt_ngrams: bool = False,
        return_step_stats: bool = False,
        stop_event: threading.Event | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[dict[str, Any]]]:
        """Sinh tiếp chuỗi token theo cơ chế tự hồi quy (autoregressive decoding).

        Tự động lưu và khôi phục chế độ ``self.training`` ban đầu sau khi sinh xong.
        Hỗ trợ Greedy decoding (``temperature <= 0``), Temperature scaling, Min-p, Top-k,
        Nucleus Top-p (Holtzman et al., 2020), Repetition Penalty chuẩn CTRL, chặn lặp
        N-gram (``no_repeat_ngram_size``), trả kèm xác suất từng bước và tăng tốc bằng
        KV-Cache (``use_cache=True``) trong ngưỡng ``block_size`` rồi chuyển sang cửa
        sổ trượt để giữ tương đương toán học.

        Args:
            idx: Chuỗi token mồi (prompt) ban đầu có shape ``(B, T)``.
            max_new_tokens: Số token tối đa cần sinh thêm (``>= 0``).
            temperature: Hệ số nhiệt độ softmax. Nếu ``<= 0``, chuyển sang Greedy
                decoding (chọn argmax) không chia cho 0.
            top_k: Nếu khác ``None``, chỉ giữ lại ``top_k`` token có logit cao nhất.
            top_p: Nếu khác ``None`` và ``< 1.0``, giữ lại tập token nhỏ nhất có tổng
                xác suất tích lũy đạt ngưỡng ``top_p`` (Nucleus sampling).
            eos_token_id: Nếu khác ``None``, giữ nguyên ``eos_token_id`` cho các dòng
                đã hoàn tất và dừng sớm khi mọi chuỗi trong batch đều kết thúc.
            use_cache: Bật KV-Cache trong giới hạn ``block_size`` để tăng tốc suy luận.
            repetition_penalty: Hệ số phạt lặp token chuẩn CTRL (``1.0`` = tắt).
            min_p: Ngưỡng lọc Min-p giữ token có ``p >= min_p * max_p`` (``None`` = tắt).
            no_repeat_ngram_size: Chặn lặp lại chính xác cụm N token trong phần đã sinh
                (``>= 2`` để bật, ``0`` = tắt).
            penalize_prompt: Có áp dụng ``repetition_penalty`` lên cả token prompt hay
                chỉ phạt phần token mới sinh (``False`` tránh bóp nghẹt từ khóa câu hỏi).
            block_prompt_ngrams: Nếu ``True``, xét lặp N-gram trên cả phần prompt gốc
                (hữu ích cho câu viết tiếp để không lặp lại đuôi prompt).
            return_step_stats: Nếu ``True``, trả tuple ``(out, step_stats)`` ghi lại
                xác suất token được chọn và Top-1 ở từng bước của dòng đầu tiên.

        Returns:
            Tensor chuỗi token đã nối thêm ``(B, T + k)``, hoặc tuple ``(out, step_stats)``
            khi ``return_step_stats=True``.

        Raises:
            ValueError: Nếu ``idx`` không hợp lệ hoặc tham số sampling ngoài miền cho phép.
        """
        if idx.dim() != 2 or idx.size(1) == 0:
            raise ValueError(
                f"idx phải là tensor 2 chiều (B, T) với T >= 1, nhận được {tuple(idx.shape)}."
            )
        if max_new_tokens < 0:
            raise ValueError(
                f"max_new_tokens phải >= 0, nhận được {max_new_tokens}."
            )
        self._validate_sampling_args(
            top_k,
            top_p,
            repetition_penalty,
            min_p=min_p,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )

        out = idx.clone()
        if max_new_tokens == 0:
            return (out, []) if return_step_stats else out

        was_training = self.training
        self.eval()
        step_stats: list[dict[str, Any]] = []
        try:
            batch_size = out.size(0)
            prompt_len = out.size(1)
            finished = torch.zeros(batch_size, dtype=torch.bool, device=out.device)
            past_key_values: StaticKVCache | list[tuple[torch.Tensor, torch.Tensor]] | None = None
            if use_cache and prompt_len <= self.config.block_size:
                alloc_len = (
                    self.config.block_size
                    if self._compiled_decode_step is not None
                    else min(prompt_len + max_new_tokens, self.config.block_size)
                )
                past_key_values = self.create_static_cache(
                    batch_size=batch_size,
                    max_seq_len=alloc_len,
                    device=out.device,
                )

            for _ in range(max_new_tokens):
                if stop_event is not None and stop_event.is_set():
                    break
                logits, past_key_values = self._forward_decode_step(out, past_key_values, use_cache)
                next_logits = self._adjust_next_logits(
                    logits[:, -1, :],
                    seq=out,
                    prompt_len=prompt_len,
                    repetition_penalty=repetition_penalty,
                    no_repeat_ngram_size=no_repeat_ngram_size,
                    penalize_prompt=penalize_prompt,
                    block_prompt_ngrams=block_prompt_ngrams,
                )
                idx_next, probs = self._sample_next_token(
                    next_logits, temperature, top_k, top_p, min_p
                )

                if return_step_stats and not bool(finished[0].item()):
                    chosen_id = int(idx_next[0, 0].item())
                    if probs is None:
                        chosen_prob = 1.0
                        top1_id = chosen_id
                        top1_prob = 1.0
                    else:
                        chosen_prob = float(probs[0, chosen_id].item())
                        top1_val, top1_idx = probs[0].max(dim=-1)
                        top1_id = int(top1_idx.item())
                        top1_prob = float(top1_val.item())
                    step_stats.append(
                        {
                            "step": len(step_stats) + 1,
                            "chosen_id": chosen_id,
                            "chosen_prob": chosen_prob,
                            "top1_id": top1_id,
                            "top1_prob": top1_prob,
                        }
                    )

                if eos_token_id is not None and finished.any():
                    idx_next = torch.where(
                        finished.unsqueeze(-1),
                        torch.full_like(idx_next, eos_token_id),
                        idx_next,
                    )

                out = torch.cat((out, idx_next), dim=1)  # (B, T_cur + 1)

                if eos_token_id is not None:
                    finished = finished | (idx_next.squeeze(-1) == eos_token_id)
                    if finished.all():
                        break
        finally:
            self.train(was_training)

        return (out, step_stats) if return_step_stats else out

    @torch.no_grad()
    def generate_stream(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        eos_token_id: int | None = None,
        use_cache: bool = True,
        repetition_penalty: float = 1.0,
        min_p: float | None = None,
        no_repeat_ngram_size: int = 0,
        penalize_prompt: bool = True,
        block_prompt_ngrams: bool = False,
        stop_event: threading.Event | None = None,
        yield_eos: bool = False,
    ) -> Iterator[int]:
        """Generator ``yield`` từng ``token_id`` khi suy luận tự hồi quy (hỗ trợ KV-Cache và hủy)."""
        if idx.dim() != 2 or idx.size(0) != 1 or idx.size(1) == 0:
            raise ValueError(
                f"generate_stream yêu cầu idx có shape (1, T) với T >= 1, nhận được {tuple(idx.shape)}."
            )
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens phải >= 0, nhận được {max_new_tokens}.")
        self._validate_sampling_args(
            top_k,
            top_p,
            repetition_penalty,
            min_p=min_p,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )
        if max_new_tokens == 0:
            return

        out = idx.clone()
        prompt_len = out.size(1)
        was_training = self.training
        self.eval()
        past_key_values: StaticKVCache | list[tuple[torch.Tensor, torch.Tensor]] | None = None
        if use_cache and prompt_len <= self.config.block_size:
            alloc_len = (
                self.config.block_size
                if self._compiled_decode_step is not None
                else min(prompt_len + max_new_tokens, self.config.block_size)
            )
            past_key_values = self.create_static_cache(
                batch_size=1,
                max_seq_len=alloc_len,
                device=out.device,
            )
        try:
            for _ in range(max_new_tokens):
                if stop_event is not None and stop_event.is_set():
                    break
                logits, past_key_values = self._forward_decode_step(out, past_key_values, use_cache)
                next_logits = self._adjust_next_logits(
                    logits[:, -1, :],
                    seq=out,
                    prompt_len=prompt_len,
                    repetition_penalty=repetition_penalty,
                    no_repeat_ngram_size=no_repeat_ngram_size,
                    penalize_prompt=penalize_prompt,
                    block_prompt_ngrams=block_prompt_ngrams,
                )
                idx_next, _ = self._sample_next_token(
                    next_logits, temperature, top_k, top_p, min_p
                )
                token_id = int(idx_next[0, 0].item())
                out = torch.cat((out, idx_next), dim=1)

                if eos_token_id is not None and token_id == eos_token_id:
                    if yield_eos:
                        yield token_id
                    break
                yield token_id
        finally:
            self.train(was_training)

    @torch.no_grad()
    def generate_stream_with_probs(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        eos_token_id: int | None = None,
        use_cache: bool = True,
        repetition_penalty: float = 1.0,
        min_p: float | None = None,
        no_repeat_ngram_size: int = 0,
        penalize_prompt: bool = True,
        block_prompt_ngrams: bool = False,
        stop_event: threading.Event | None = None,
        yield_eos: bool = False,
        top_logprobs: int = 5,
    ) -> Iterator[tuple[int, float, list[tuple[int, float]]]]:
        """Tương tự ``generate_stream`` nhưng trả kèm ``(token_id, chosen_prob, top_candidates)`` từng bước."""
        if idx.dim() != 2 or idx.size(0) != 1 or idx.size(1) == 0:
            raise ValueError(
                f"generate_stream_with_probs yêu cầu idx shape (1, T) với T >= 1, nhận được {tuple(idx.shape)}."
            )
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens phải >= 0, nhận được {max_new_tokens}.")
        if top_logprobs <= 0:
            raise ValueError(f"top_logprobs phải > 0, nhận được {top_logprobs}.")
        self._validate_sampling_args(
            top_k,
            top_p,
            repetition_penalty,
            min_p=min_p,
            no_repeat_ngram_size=no_repeat_ngram_size,
        )
        if max_new_tokens == 0:
            return

        out = idx.clone()
        prompt_len = out.size(1)
        was_training = self.training
        self.eval()
        past_key_values: StaticKVCache | list[tuple[torch.Tensor, torch.Tensor]] | None = None
        if use_cache and prompt_len <= self.config.block_size:
            alloc_len = (
                self.config.block_size
                if self._compiled_decode_step is not None
                else min(prompt_len + max_new_tokens, self.config.block_size)
            )
            past_key_values = self.create_static_cache(
                batch_size=1,
                max_seq_len=alloc_len,
                device=out.device,
            )
        try:
            for _ in range(max_new_tokens):
                if stop_event is not None and stop_event.is_set():
                    break
                logits, past_key_values = self._forward_decode_step(out, past_key_values, use_cache)
                next_logits = self._adjust_next_logits(
                    logits[:, -1, :],
                    seq=out,
                    prompt_len=prompt_len,
                    repetition_penalty=repetition_penalty,
                    no_repeat_ngram_size=no_repeat_ngram_size,
                    penalize_prompt=penalize_prompt,
                    block_prompt_ngrams=block_prompt_ngrams,
                )
                idx_next, probs = self._sample_next_token(
                    next_logits, temperature, top_k, top_p, min_p
                )
                token_id = int(idx_next[0, 0].item())
                prob_vec = probs[0] if probs is not None else F.softmax(next_logits[0], dim=-1)
                chosen_prob = float(prob_vec[token_id].item())
                k_cand = min(top_logprobs, prob_vec.size(-1))
                top_vals, top_idx = torch.topk(prob_vec, k=k_cand, dim=-1)
                cands = [
                    (int(tid_v), float(p_v))
                    for tid_v, p_v in zip(top_idx.tolist(), top_vals.tolist(), strict=True)
                ]
                out = torch.cat((out, idx_next), dim=1)

                if eos_token_id is not None and token_id == eos_token_id:
                    if yield_eos:
                        yield token_id, chosen_prob, cands
                    break
                yield token_id, chosen_prob, cands
        finally:
            self.train(was_training)

    @torch.no_grad()
    def generate_best_of_parallel(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        candidate_configs: Sequence[dict[str, Any]],
        *,
        eos_token_id: int | None = None,
        use_cache: bool = True,
        stop_event: threading.Event | None = None,
    ) -> torch.Tensor:
        """Sinh song song nhiều ứng viên Best-of-N bằng đúng 1 lần Prefill dùng chung.

        Mỗi ứng viên có thể mang bộ siêu tham số sampling và mặt nạ kết thúc ``EOS``
        riêng biệt, đồng thời chia sẻ trạng thái ``StaticKVCache`` sau bước Prefill ``batch=1``.
        """
        if idx.dim() != 2 or idx.size(0) != 1 or idx.size(1) == 0:
            raise ValueError(
                f"generate_best_of_parallel yêu cầu idx shape (1, T) với T >= 1, nhận {tuple(idx.shape)}."
            )
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens phải >= 0, nhận được {max_new_tokens}.")
        n_cand = len(candidate_configs)
        if n_cand < 1:
            raise ValueError("candidate_configs cần ít nhất 1 cấu hình ứng viên.")
        for cfg_item in candidate_configs:
            self._validate_sampling_args(
                cfg_item.get("top_k"),
                cfg_item.get("top_p"),
                float(cfg_item.get("repetition_penalty", 1.0)),
                min_p=cfg_item.get("min_p"),
                no_repeat_ngram_size=int(cfg_item.get("no_repeat_ngram_size", 0)),
            )

        out = idx.expand(n_cand, -1).clone()
        if max_new_tokens == 0 or (stop_event is not None and stop_event.is_set()):
            return out

        was_training = self.training
        self.eval()
        try:
            prompt_len = int(idx.size(1))
            finished = torch.zeros(n_cand, dtype=torch.bool, device=out.device)
            batch_cache: StaticKVCache | None = None

            # Bước 0: Prefill duy nhất trên batch=1 rồi nhân bản StaticKVCache sang n_cand
            if use_cache and prompt_len <= self.config.block_size:
                alloc_len = (
                    self.config.block_size
                    if self._compiled_decode_step is not None
                    else min(prompt_len + max_new_tokens, self.config.block_size)
                )
                prefill_cache = self.create_static_cache(
                    batch_size=1,
                    max_seq_len=alloc_len,
                    device=out.device,
                )
                pos0 = torch.arange(prompt_len, dtype=torch.long, device=out.device)
                logits_0 = self._prefill_step(idx, prefill_cache, pos0)
                batch_cache = prefill_cache.expand_batch(n_cand, valid_len=prompt_len)
            else:
                idx_cond = (
                    idx if prompt_len <= self.config.block_size else idx[:, -self.config.block_size :]
                )
                logits_0, _ = self(idx_cond)  # type: ignore[misc]

            cur_logits = logits_0[:, -1:, :].repeat(n_cand, 1, 1)

            shared_specs = {
                (
                    float(c.get("repetition_penalty", 1.0)),
                    int(c.get("no_repeat_ngram_size", 0)),
                    bool(c.get("penalize_prompt", True)),
                    bool(c.get("block_prompt_ngrams", False)),
                    c.get("top_k"),
                    c.get("top_p"),
                    c.get("min_p"),
                )
                for c in candidate_configs
            }
            temps_list = [float(c.get("temperature", 1.0)) for c in candidate_configs]
            all_greedy = all(t <= 0.0 for t in temps_list)
            all_sample = all(t > 0.0 for t in temps_list)
            can_vectorize = len(shared_specs) == 1 and (all_greedy or all_sample)
            if can_vectorize:
                v_rep, v_ngram, v_pen_p, v_blk_p, v_topk, v_topp, v_minp = next(iter(shared_specs))
                vec_temps: float | torch.Tensor = (
                    0.0
                    if all_greedy
                    else torch.tensor(temps_list, dtype=logits_0.dtype, device=out.device).unsqueeze(-1)
                )

            for step_idx in range(max_new_tokens):
                if stop_event is not None and stop_event.is_set():
                    break
                if step_idx > 0:
                    cur_logits, next_cache = self._forward_decode_step(out, batch_cache, use_cache)
                    batch_cache = next_cache if isinstance(next_cache, StaticKVCache) else None

                raw_last = cur_logits[:, -1, :]
                if can_vectorize:
                    adj_batch = self._adjust_next_logits(
                        raw_last,
                        seq=out,
                        prompt_len=prompt_len,
                        repetition_penalty=v_rep,
                        no_repeat_ngram_size=v_ngram,
                        penalize_prompt=v_pen_p,
                        block_prompt_ngrams=v_blk_p,
                    )
                    idx_next, _ = self._sample_next_token(
                        adj_batch, vec_temps, v_topk, v_topp, v_minp
                    )
                    if eos_token_id is not None and finished.any():
                        idx_next = torch.where(
                            finished.unsqueeze(-1),
                            torch.full_like(idx_next, eos_token_id),
                            idx_next,
                        )
                else:
                    row_next: list[torch.Tensor] = []
                    for b, ccfg in enumerate(candidate_configs):
                        if eos_token_id is not None and bool(finished[b].item()):
                            row_next.append(
                                torch.full((1, 1), eos_token_id, dtype=torch.long, device=out.device)
                            )
                            continue
                        adj_b = self._adjust_next_logits(
                            raw_last[b : b + 1],
                            seq=out[b : b + 1],
                            prompt_len=prompt_len,
                            repetition_penalty=float(ccfg.get("repetition_penalty", 1.0)),
                            no_repeat_ngram_size=int(ccfg.get("no_repeat_ngram_size", 0)),
                            penalize_prompt=bool(ccfg.get("penalize_prompt", True)),
                            block_prompt_ngrams=bool(ccfg.get("block_prompt_ngrams", False)),
                        )
                        tok_b, _ = self._sample_next_token(
                            adj_b,
                            float(ccfg.get("temperature", 1.0)),
                            ccfg.get("top_k"),
                            ccfg.get("top_p"),
                            ccfg.get("min_p"),
                        )
                        row_next.append(tok_b)
                    idx_next = torch.cat(row_next, dim=0)

                out = torch.cat((out, idx_next), dim=1)

                if eos_token_id is not None:
                    finished = finished | (idx_next.squeeze(-1) == eos_token_id)
                    if finished.all():
                        break
        finally:
            self.train(was_training)

        return out


_STANDARD_HEADS_BY_EMBD = {
    64: 2,
    128: 4,
    192: 6,
    256: 8,
    384: 6,
    512: 8,
}


def _strip_checkpoint_prefixes(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Gỡ bỏ tiền tố ``module.`` và ``_orig_mod.`` ở mọi cấp trong ``state_dict``."""
    cleaned: dict[str, Any] = {}
    for key, value in state_dict.items():
        new_key = key
        while new_key.startswith(("module.", "_orig_mod.")):
            if new_key.startswith("module."):
                new_key = new_key[len("module.") :]
            elif new_key.startswith("_orig_mod."):
                new_key = new_key[len("_orig_mod.") :]
        cleaned[new_key] = value
    return cleaned


def _coerce_gpt_config(raw_cfg: GPTConfig | dict[str, Any]) -> GPTConfig:
    """Chuẩn hóa ``GPTConfig`` từ dict checkpoint (hỗ trợ ánh xạ ``d_model`` -> ``n_embd``)."""
    if isinstance(raw_cfg, GPTConfig):
        return raw_cfg
    normalized = dict(raw_cfg)
    if "d_model" in normalized and "n_embd" not in normalized:
        normalized["n_embd"] = normalized["d_model"]
    valid_keys = {f.name for f in fields(GPTConfig)}
    filtered = {k: v for k, v in normalized.items() if k in valid_keys}
    return GPTConfig(**filtered)


def _infer_config_from_state_dict(state_dict: dict[str, Any]) -> GPTConfig:
    """Suy luận ``GPTConfig`` trực tiếp từ kích thước tensor trong ``state_dict`` (hỗ trợ classic, modern, GQA, QK-Norm)."""
    if "wte.weight" not in state_dict:
        raise ValueError("Checkpoint thiếu 'wte.weight' nên không thể suy luận GPTConfig.")
    vocab_size, n_embd = (int(dim) for dim in state_dict["wte.weight"].shape)

    has_wpe = "wpe.weight" in state_dict
    has_swiglu = "blocks.0.mlp.w_gate.weight" in state_dict
    is_modern = (not has_wpe) and has_swiglu
    arch = "modern" if is_modern else "classic"

    if has_wpe:
        block_size = int(state_dict["wpe.weight"].shape[0])
    elif "blocks.0.attn.causal_mask" in state_dict:
        block_size = int(state_dict["blocks.0.attn.causal_mask"].shape[-1])
    else:
        block_size = 512

    block_indices = [
        int(parts[1])
        for key in state_dict
        if (parts := key.split("."))
        and len(parts) >= 4
        and parts[0] == "blocks"
        and parts[1].isdigit()
        and parts[2] == "attn"
    ]
    if not block_indices:
        raise ValueError("Không xác định được n_layer từ state_dict GPT.")
    n_layer = max(block_indices) + 1

    bias = (
        ("blocks.0.attn.c_attn.bias" in state_dict)
        if is_modern
        else ("blocks.0.ln_1.bias" in state_dict)
    )
    ffn_hidden_size = 0
    if has_swiglu:
        ffn_hidden_size = int(state_dict["blocks.0.mlp.w_gate.weight"].shape[0])
    tie_weights = ("lm_head.weight" not in state_dict) or torch.equal(
        state_dict["lm_head.weight"], state_dict["wte.weight"]
    )

    qk_norm = "blocks.0.attn.q_norm.weight" in state_dict
    if qk_norm:
        inferred_hd = int(state_dict["blocks.0.attn.q_norm.weight"].shape[0])
        if inferred_hd > 0 and n_embd % inferred_hd == 0:
            n_head = n_embd // inferred_hd
        else:
            n_head = 1
    elif n_embd in _STANDARD_HEADS_BY_EMBD:
        n_head = _STANDARD_HEADS_BY_EMBD[n_embd]
    elif n_embd % 64 == 0:
        n_head = max(1, n_embd // 64)
    elif n_embd % 32 == 0:
        n_head = max(1, n_embd // 32)
    else:
        n_head = 1

    n_kv_heads: int | None = None
    if "blocks.0.attn.c_attn.weight" in state_dict:
        head_dim = n_embd // n_head
        c_attn_out = int(state_dict["blocks.0.attn.c_attn.weight"].shape[0])
        kv_total = c_attn_out - n_embd
        if head_dim > 0 and kv_total > 0 and kv_total % (2 * head_dim) == 0:
            inferred_kv = kv_total // (2 * head_dim)
            if inferred_kv != n_head:
                n_kv_heads = inferred_kv

    pos_emb_type: str | None = None
    ffn_type: str | None = None
    if arch == "classic" and not has_wpe:
        pos_emb_type = "rope"
    if arch == "classic" and has_swiglu:
        ffn_type = "swiglu"

    return GPTConfig(
        vocab_size=vocab_size,
        block_size=block_size,
        n_layer=n_layer,
        n_head=n_head,
        n_embd=n_embd,
        bias=bias,
        tie_weights=tie_weights,
        arch=arch,
        ffn_hidden_size=ffn_hidden_size,
        pos_emb_type=pos_emb_type,
        ffn_type=ffn_type,
        qk_norm=qk_norm,
        n_kv_heads=n_kv_heads,
    )


def save_pretrained(
    model: GPT,
    output_dir: str | Path,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Xuất mô hình ``GPT`` ra ``model.safetensors`` (an toàn, không pickle) + ``config.json``.

    Xử lý đúng Weight Tying bằng cách không ghi trùng tensor ``lm_head.weight`` nếu cùng bộ nhớ với ``wte.weight``.
    """
    try:
        from safetensors.torch import save_file as save_safetensors_file
    except ImportError as exc:
        raise ImportError("Cần cài 'safetensors' để xuất mô hình an toàn.") from exc

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    raw_sd = _strip_checkpoint_prefixes(model.state_dict())
    skip_lm_head = (
        model.config.tie_weights
        and "wte.weight" in raw_sd
        and "lm_head.weight" in raw_sd
        and raw_sd["lm_head.weight"].data_ptr() == raw_sd["wte.weight"].data_ptr()
    )

    tensors_to_save: dict[str, torch.Tensor] = {}
    seen_ptrs: set[int] = set()
    for key, tensor in raw_sd.items():
        if skip_lm_head and key == "lm_head.weight":
            continue
        t_cpu = tensor.detach().cpu().contiguous()
        if t_cpu.data_ptr() in seen_ptrs:
            t_cpu = t_cpu.clone()
        seen_ptrs.add(t_cpu.data_ptr())
        tensors_to_save[key] = t_cpu

    weights_tmp = out_path / "model.safetensors.tmp"
    weights_final = out_path / "model.safetensors"
    save_safetensors_file(tensors_to_save, str(weights_tmp), metadata={"format": "pt"})
    os.replace(weights_tmp, weights_final)

    cfg_payload = model.config.to_dict()
    cfg_payload["model_type"] = "mini-gpt-vi"
    if extra_metadata is not None:
        cfg_payload["metadata"] = extra_metadata

    cfg_tmp = out_path / "config.json.tmp"
    cfg_final = out_path / "config.json"
    cfg_tmp.write_text(json.dumps(cfg_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(cfg_tmp, cfg_final)
    return out_path


def load_pretrained(
    model_dir: str | Path,
    map_location: str | torch.device = "cpu",
) -> GPT:
    """Nạp mô hình ``GPT`` từ thư mục hoặc tệp ``.safetensors`` (100% không dùng pickle)."""
    try:
        from safetensors.torch import load_file as load_safetensors_file
    except ImportError as exc:
        raise ImportError("Cần cài 'safetensors' để nạp mô hình safetensors.") from exc

    target = Path(model_dir)
    if target.is_dir():
        weights_file = target / "model.safetensors"
        cfg_file = target / "config.json"
    elif target.is_file():
        weights_file = target
        cfg_file = target.parent / "config.json"
    else:
        raise FileNotFoundError(f"Không tìm thấy thư mục/tệp safetensors: {target}")

    if not weights_file.is_file():
        raise FileNotFoundError(f"Thiếu tệp trọng số safetensors: {weights_file}")

    raw_sd = load_safetensors_file(str(weights_file), device=str(map_location))
    state_dict = _strip_checkpoint_prefixes(raw_sd)

    if cfg_file.is_file():
        cfg_data = json.loads(cfg_file.read_text(encoding="utf-8"))
        resolved_cfg = _coerce_gpt_config(cfg_data)
    else:
        resolved_cfg = _infer_config_from_state_dict(state_dict)

    if resolved_cfg.tie_weights and "lm_head.weight" not in state_dict and "wte.weight" in state_dict:
        state_dict["lm_head.weight"] = state_dict["wte.weight"]

    model = GPT(resolved_cfg)
    model.load_state_dict(state_dict, strict=True)
    if resolved_cfg.tie_weights:
        model.lm_head.weight = model.wte.weight
    return model.to(map_location)


def load_gpt_from_checkpoint(
    checkpoint_path: str | Path | None = None,
    map_location: str | torch.device = "cpu",
    config: GPTConfig | dict[str, Any] | None = None,
    allow_unsafe_pickle: bool = True,
) -> GPT:
    """Khởi tạo và nạp trọng số ``GPT`` từ ``safetensors`` hoặc checkpoint ``.pt`` Pre-train/SFT.

    Tương thích trực tiếp với hợp đồng ``--model-import src.models.gpt:load_gpt_from_checkpoint``
    trong ``src/train/sft.py`` của Thành viên A (gọi ``factory(checkpoint_path=..., map_location=...)``).
    """
    if checkpoint_path is None:
        resolved_cfg = _coerce_gpt_config(config) if config is not None else GPTConfig()
        return GPT(resolved_cfg).to(map_location)

    ckpt_file = Path(checkpoint_path)
    if ckpt_file.is_dir() or ckpt_file.suffix.lower() == ".safetensors":
        return load_pretrained(ckpt_file, map_location=map_location)
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint GPT: {ckpt_file}")

    try:
        payload = torch.load(ckpt_file, map_location=map_location, weights_only=True)
    except (pickle.UnpicklingError, RuntimeError, TypeError, ValueError) as exc:
        if not allow_unsafe_pickle:
            raise PermissionError(
                f"Từ chối nạp tệp .pt chứa đối tượng pickle không an toàn ({ckpt_file}). "
                "Hãy chuyển đổi sang safetensors bằng `python -m serving.export_safetensors`."
            ) from exc
        payload = torch.load(ckpt_file, map_location=map_location, weights_only=False)

    if not isinstance(payload, dict):
        raise TypeError(
            f"Định dạng checkpoint không hợp lệ (kỳ vọng dict, nhận được {type(payload)!r})."
        )

    raw_sd: dict[str, Any] | None = None
    for key in ("model_state_dict", "model", "state_dict"):
        candidate = payload.get(key)
        if isinstance(candidate, dict):
            raw_sd = candidate
            break
    if raw_sd is None:
        if payload and all(isinstance(v, torch.Tensor) for v in payload.values()):
            raw_sd = payload
        else:
            raise ValueError(
                "Không tìm thấy 'model_state_dict', 'model' hoặc 'state_dict' trong checkpoint."
            )

    state_dict = _strip_checkpoint_prefixes(raw_sd)

    resolved_cfg: GPTConfig | None = None
    if config is not None:
        resolved_cfg = _coerce_gpt_config(config)
    else:
        for cfg_key in ("config", "model_config"):
            cfg_candidate = payload.get(cfg_key)
            if isinstance(cfg_candidate, dict) and any(
                arch_k in cfg_candidate for arch_k in ("n_layer", "n_embd", "d_model")
            ):
                resolved_cfg = _coerce_gpt_config(cfg_candidate)
                break
        if resolved_cfg is None:
            resolved_cfg = _infer_config_from_state_dict(state_dict)

    model = GPT(resolved_cfg)
    model.load_state_dict(state_dict, strict=True)
    return model.to(map_location)
