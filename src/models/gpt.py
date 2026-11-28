"""Kiến trúc mô hình ngôn ngữ Mini-GPT (Decoder-only Transformer) cho tiếng Việt.

Module này tự cài đặt hoàn chỉnh kiến trúc GPT theo phong cách GPT-2 (Pre-LayerNorm,
Causal Self-Attention, MLP với GELU và Weight Tying) chỉ sử dụng các khối nguyên thủy
của ``torch.nn`` và ``torch.nn.functional`` (không dùng ``nn.Transformer``).
"""

from __future__ import annotations

import math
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
    "TransformerBlock",
]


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
    """

    vocab_size: int = 16384
    block_size: int = 256
    n_layer: int = 8
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.1
    bias: bool = False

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


class CausalSelfAttention(nn.Module):
    """Lớp Multi-Head Causal Self-Attention cài đặt tường minh từ ``torch.nn``.

    Sử dụng mặt nạ tam giác dưới cố định (``causal_mask``) để đảm bảo tại vị trí ``t``,
    mô hình chỉ chú ý tới các token ở vị trí ``<= t`` và không rò rỉ thông tin tương lai.
    """

    def __init__(self, config: GPTConfig) -> None:
        """Khởi tạo các phép chiếu Q/K/V gộp, chiếu đầu ra và bộ đệm causal mask."""
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.block_size = config.block_size

        # Chiếu gộp Q, K, V trong một phép nhân ma trận để tối ưu băng thông bộ nhớ
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # Đánh dấu phép chiếu residual để thu nhỏ std khởi tạo theo GPT-2: 0.02 / sqrt(2 * n_layer)
        self.c_proj._residual_proj = True

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Bộ đệm causal mask tam giác dưới kích thước (1, 1, block_size, block_size)
        causal_mask = torch.tril(
            torch.ones(config.block_size, config.block_size)
        ).view(1, 1, config.block_size, config.block_size)
        self.register_buffer("causal_mask", causal_mask)

    def forward(
        self,
        x: torch.Tensor,
        return_attn_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Tính Causal Self-Attention theo công thức Scaled Dot-Product Attention.

        Args:
            x: Tensor đầu vào có shape ``(B, T, C)`` với ``C = n_embd``.
            return_attn_weights: Nếu ``True``, trả về thêm ma trận phân phối attention
                sau softmax có shape ``(B, n_head, T, T)`` phục vụ phân tích báo cáo ACL.

        Returns:
            Tensor đầu ra có shape ``(B, T, C)``, hoặc tuple ``(y, attn_weights)`` khi
            ``return_attn_weights=True``.

        Raises:
            ValueError: Nếu độ dài chuỗi ``T`` vượt quá ``block_size``.
        """
        B, T, C = x.size()  # x: (B, T, n_embd)
        if T > self.block_size:
            raise ValueError(
                f"Độ dài chuỗi T={T} vượt quá block_size={self.block_size}."
            )

        # Tạo Q, K, V: (B, T, n_embd) -> (B, T, 3 * n_embd) -> 3 * (B, T, n_embd)
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)

        # Tách multi-head: (B, T, n_embd) -> (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # Scaled dot-product scores: (B, n_head, T, head_dim) @ (B, n_head, head_dim, T) -> (B, n_head, T, T)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))

        # Che các vị trí tương lai (j > i) bằng -inf trước khi qua softmax
        att = att.masked_fill(self.causal_mask[:, :, :T, :T] == 0, float("-inf"))

        # Phân phối xác suất attention theo chiều key: (B, n_head, T, T)
        attn_weights = F.softmax(att, dim=-1)

        # Áp dụng dropout trên trọng số attention rồi nhân với V -> (B, n_head, T, head_dim)
        y = self.attn_dropout(attn_weights) @ v

        # Ghép các head lại: (B, n_head, T, head_dim) -> (B, T, n_embd)
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # Chiếu đầu ra và residual dropout -> (B, T, n_embd)
        y = self.resid_dropout(self.c_proj(y))

        if return_attn_weights:
            return y, attn_weights
        return y


class MLP(nn.Module):
    """Mạng Feed-Forward hai tầng với hàm kích hoạt phi tuyến GELU cho mỗi token."""

    def __init__(self, config: GPTConfig) -> None:
        """Khởi tạo mạng MLP mở rộng 4 lần chiều ẩn (``n_embd -> 4 * n_embd -> n_embd``)."""
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        # Đánh dấu phép chiếu residual để thu nhỏ std khởi tạo theo GPT-2
        self.c_proj._residual_proj = True
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Lan truyền xuôi qua mạng MLP theo từng vị trí token.

        Args:
            x: Tensor đầu vào có shape ``(B, T, n_embd)``.

        Returns:
            Tensor đầu ra có shape ``(B, T, n_embd)``.
        """
        x = self.c_fc(x)     # (B, T, n_embd) -> (B, T, 4 * n_embd)
        x = self.gelu(x)     # (B, T, 4 * n_embd)
        x = self.c_proj(x)   # (B, T, 4 * n_embd) -> (B, T, n_embd)
        x = self.dropout(x)  # (B, T, n_embd)
        return x


class TransformerBlock(nn.Module):
    """Một khối Decoder-only Transformer theo kiến trúc Pre-LayerNorm."""

    def __init__(self, config: GPTConfig) -> None:
        """Khởi tạo hai nhánh Pre-LayerNorm + CausalSelfAttention và MLP."""
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(
        self,
        x: torch.Tensor,
        return_attn_weights: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Thực hiện một bước biến đổi qua Causal Attention và MLP với kết nối phần dư.

        Args:
            x: Tensor ẩn đầu vào có shape ``(B, T, n_embd)``.
            return_attn_weights: Nếu ``True``, trả về thêm ma trận attention của block.

        Returns:
            Tensor ẩn đầu ra có shape ``(B, T, n_embd)``, hoặc tuple ``(x, attn_weights)``
            khi ``return_attn_weights=True``.
        """
        if return_attn_weights:
            attn_out, attn_weights = self.attn(
                self.ln_1(x), return_attn_weights=True
            )  # attn_out: (B, T, n_embd), attn_weights: (B, n_head, T, T)
            x = x + attn_out
            x = x + self.mlp(self.ln_2(x))
            return x, attn_weights

        x = x + self.attn(self.ln_1(x))  # (B, T, n_embd)
        x = x + self.mlp(self.ln_2(x))   # (B, T, n_embd)
        return x


class GPT(nn.Module):
    """Mô hình ngôn ngữ Decoder-only Transformer (Mini-GPT) tự cài đặt từ đầu."""

    def __init__(self, config: GPTConfig) -> None:
        """Khởi tạo toàn bộ các tầng embedding, Transformer blocks, LM head và trọng số."""
        super().__init__()
        self.config = config

        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layer)]
        )
        self.ln_f = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight Tying giữa ma trận token embedding và lớp dự đoán logits đầu ra
        self.lm_head.weight = self.wte.weight

        # Khởi tạo trọng số theo chuẩn GPT-2
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        """Khởi tạo trọng số theo chuẩn GPT-2 (Radford et al., 2019).

        - Linear và Embedding: ``Normal(0, 0.02)``; bias của Linear bằng ``0``.
        - LayerNorm: ``weight = 1``, ``bias = 0``.
        - Phép chiếu residual (``_residual_proj = True``): thu nhỏ ``std`` theo
          ``0.02 / sqrt(2 * n_layer)`` để ổn định phương sai qua các lớp sâu.
        """
        if isinstance(module, nn.Linear):
            std = 0.02
            if getattr(module, "_residual_proj", False):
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

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        return_attn_weights: bool = False,
    ) -> (
        tuple[torch.Tensor, torch.Tensor | None]
        | tuple[torch.Tensor, torch.Tensor | None, list[torch.Tensor]]
    ):
        """Lan truyền xuôi qua toàn bộ mô hình GPT và tính cross-entropy loss nếu có nhãn.

        Args:
            idx: Tensor chỉ số token đầu vào có shape ``(B, T)``, kiểu số nguyên.
            targets: Tensor chỉ số token đích có shape ``(B, T)`` hoặc ``None``. Hỗ trợ
                giá trị ``-100`` để bỏ qua các token prompt trong quá trình SFT.
            return_attn_weights: Nếu ``True``, trả về thêm danh sách ma trận attention
                của tất cả ``n_layer`` khối Transformer.

        Returns:
            - Mặc định (``return_attn_weights=False``): ``(logits, loss)``, với ``logits``
              có shape ``(B, T, vocab_size)`` và ``loss`` là scalar tensor hoặc ``None``.
            - Khi ``return_attn_weights=True``: ``(logits, loss, attn_weights)``, trong đó
              ``attn_weights`` là danh sách dài ``n_layer`` gồm các tensor ``(B, n_head, T, T)``.

        Raises:
            ValueError: Nếu số chiều của ``idx`` khác 2, ``T`` không nằm trong
                ``[1, block_size]``, hoặc shape của ``targets`` không khớp ``idx``.
        """
        if idx.dim() != 2:
            raise ValueError(
                f"idx phải là tensor 2 chiều (B, T), nhận được shape {tuple(idx.shape)}."
            )
        _, T = idx.size()
        if not 1 <= T <= self.config.block_size:
            raise ValueError(
                f"Độ dài chuỗi T={T} phải nằm trong đoạn [1, {self.config.block_size}]."
            )
        if targets is not None and targets.shape != idx.shape:
            raise ValueError(
                f"Shape của targets {tuple(targets.shape)} phải khớp idx {tuple(idx.shape)}."
            )

        # Tạo vector chỉ số vị trí (T,) trên cùng thiết bị với idx
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)

        tok_emb = self.wte(idx)  # (B, T, n_embd)
        pos_emb = self.wpe(pos)  # (T, n_embd), tự broadcast theo chiều batch B
        x = self.drop(tok_emb + pos_emb)  # (B, T, n_embd)

        attn_weights_list: list[torch.Tensor] = []
        for block in self.blocks:
            if return_attn_weights:
                x, attn_weights = block(x, return_attn_weights=True)
                attn_weights_list.append(attn_weights)
            else:
                x = block(x)

        x = self.ln_f(x)          # (B, T, n_embd)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss: torch.Tensor | None = None
        if targets is not None:
            # Dùng ignore_index=-100 để tương thích trực tiếp với prompt masking trong SFT
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-100,
            )

        if return_attn_weights:
            return logits, loss, attn_weights_list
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

        if non_embedding:
            total_params -= self.wpe.weight.numel()

        return total_params

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        """Sinh tiếp chuỗi token theo cơ chế tự hồi quy (autoregressive decoding).

        Tự động lưu và khôi phục chế độ ``self.training`` ban đầu sau khi sinh xong.
        Hỗ trợ Greedy decoding (``temperature <= 0``), Temperature scaling, Top-k
        sampling và Nucleus Top-p sampling (Holtzman et al., 2020).

        Args:
            idx: Chuỗi token mồi (prompt) ban đầu có shape ``(B, T)``.
            max_new_tokens: Số token tối đa cần sinh thêm (``>= 0``).
            temperature: Hệ số nhiệt độ softmax. Nếu ``<= 0``, chuyển sang Greedy
                decoding (chọn argmax) không chia cho 0.
            top_k: Nếu khác ``None``, chỉ giữ lại ``top_k`` token có logit cao nhất.
            top_p: Nếu khác ``None`` và ``< 1.0``, giữ lại tập token nhỏ nhất có tổng
                xác suất tích lũy đạt ngưỡng ``top_p`` (Nucleus sampling).
            eos_token_id: Nếu khác ``None``, dừng sớm khi mọi chuỗi trong batch đều
                đã sinh ra token kết thúc ``eos_token_id``.

        Returns:
            Tensor chuỗi token đã nối thêm có shape ``(B, T + k)`` với ``k <= max_new_tokens``.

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
        if top_k is not None and top_k <= 0:
            raise ValueError(f"top_k phải lớn hơn 0, nhận được {top_k}.")
        if top_p is not None and not 0.0 < top_p <= 1.0:
            raise ValueError(
                f"top_p phải nằm trong nửa khoảng (0.0, 1.0], nhận được {top_p}."
            )

        out = idx.clone()
        if max_new_tokens == 0:
            return out

        was_training = self.training
        self.eval()
        try:
            batch_size = out.size(0)
            finished = torch.zeros(batch_size, dtype=torch.bool, device=out.device)

            for _ in range(max_new_tokens):
                # Cắt ngữ cảnh về tối đa block_size token gần nhất
                idx_cond = (
                    out
                    if out.size(1) <= self.config.block_size
                    else out[:, -self.config.block_size :]
                )

                logits, _ = self(idx_cond)
                next_logits = logits[:, -1, :]  # (B, vocab_size)

                if temperature <= 0.0:
                    idx_next = torch.argmax(next_logits, dim=-1, keepdim=True)  # (B, 1)
                else:
                    scaled_logits = next_logits / temperature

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
                        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[
                            ..., :-1
                        ].clone()
                        sorted_indices_to_remove[..., 0] = False

                        indices_to_remove = torch.zeros_like(
                            sorted_indices_to_remove, dtype=torch.bool
                        )
                        indices_to_remove.scatter_(
                            1, sorted_indices, sorted_indices_to_remove
                        )
                        scaled_logits = scaled_logits.masked_fill(
                            indices_to_remove, float("-inf")
                        )

                    probs = F.softmax(scaled_logits, dim=-1)
                    idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)

                out = torch.cat((out, idx_next), dim=1)  # (B, T_cur + 1)

                if eos_token_id is not None:
                    finished = finished | (idx_next.squeeze(-1) == eos_token_id)
                    if finished.all():
                        break
        finally:
            self.train(was_training)

        return out
