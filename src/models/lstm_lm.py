##Mô hình ngôn ngữ LSTM hai tầng dùng PyTorch cho Mini-GPT tiếng Việt.

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LSTMLM(nn.Module):
    ##Mô hình ngôn ngữ hồi quy tự động dựa trên LSTM hai tầng.

    def __init__(
        self,
        vocab_size: int = 16384,
        embed_dim: int = 512,
        hidden_dim: int = 512,
        num_layers: int = 2,
        dropout: float = 0.2,
        tie_weights: bool = True,
    ) -> None:
        ##Khởi tạo mô hình LSTM.
        ##
        ##        Args:
        ##            vocab_size: Số lượng ID token trong từ điển.
        ##            embed_dim: Kích thước vector embedding.
        ##            hidden_dim: Kích thước trạng thái ẩn của LSTM.
        ##            num_layers: Số tầng LSTM xếp chồng.
        ##            dropout: Tỷ lệ dropout dùng sau embedding và sau LSTM.
        ##            tie_weights: Chia sẻ trọng số embedding với đầu ra nếu là True.
        ##
        ##        Raises:
        ##            ValueError: Nếu tham số kích thước hoặc dropout không hợp lệ, hoặc
        ##                bật weight tying khi hai kích thước không bằng nhau.
        ##
        super().__init__()
        if vocab_size <= 0:
            raise ValueError("vocab_size phải lớn hơn 0")
        if embed_dim <= 0 or hidden_dim <= 0:
            raise ValueError("embed_dim và hidden_dim phải lớn hơn 0")
        if num_layers <= 0:
            raise ValueError("num_layers phải lớn hơn 0")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout phải nằm trong khoảng [0, 1)")
        if tie_weights and embed_dim != hidden_dim:
            raise ValueError("embed_dim phải bằng hidden_dim khi bật tie_weights")

        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.tie_weights = tie_weights

        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.embedding_dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.lstm_dropout = nn.Dropout(dropout)
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)

        self._initialize_weights()
        if tie_weights:
            self.lm_head.weight = self.embedding.weight

    def _initialize_weights(self) -> None:
        ##Khởi tạo trọng số nhỏ để loss ban đầu gần logarit kích thước từ điển.
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
        for parameter in self.lstm.parameters():
            if parameter.ndim >= 2:
                nn.init.xavier_uniform_(parameter)
            else:
                nn.init.zeros_(parameter)

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        hidden: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]:
        ##Tính logits, loss tùy chọn và trạng thái ẩn cho một chuỗi token.
        ##
        ##        Args:
        ##            idx: Tensor ID token hình dạng ``(B, T)`` và kiểu ``torch.long``.
        ##            targets: Tensor mục tiêu hình dạng ``(B, T)``; giá trị ``-100`` bị
        ##                bỏ qua khi tính cross-entropy.
        ##            hidden: Trạng thái đầu vào ``(h_n, c_n)`` hoặc None.
        ##
        ##        Returns:
        ##            Bộ ``(logits, loss, hidden)`` với logits hình dạng
        ##            ``(B, T, vocab_size)``.
        ##
        if idx.ndim != 2:
            raise ValueError("idx phải có hình dạng (B, T)")
        if idx.dtype != torch.long:
            raise TypeError("idx phải có kiểu torch.long")
        if targets is not None and targets.shape != idx.shape:
            raise ValueError("targets phải có cùng hình dạng với idx")

        embedded = self.embedding_dropout(self.embedding(idx))
        output, hidden = self.lstm(embedded, hidden)
        logits = self.lm_head(self.lstm_dropout(output))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
        return logits, loss, hidden

    def count_parameters(self) -> int:
        ##Đếm số tham số có thể huấn luyện, không đếm phần bị trùng.
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)

    @staticmethod
    def _apply_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
        ##Loại các token ngoài tập nucleus có xác suất tích lũy đủ lớn.
        if not 0.0 < top_p <= 1.0:
            raise ValueError("top_p phải nằm trong khoảng (0, 1]")
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        sorted_probabilities = F.softmax(sorted_logits, dim=-1)
        cumulative_probabilities = torch.cumsum(sorted_probabilities, dim=-1)
        remove = cumulative_probabilities > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        mask = torch.zeros_like(remove).scatter(-1, sorted_indices, remove)
        return logits.masked_fill(mask, float("-inf"))

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 50,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
    ) -> torch.Tensor:
        ##Sinh tự hồi quy token mới bằng greedy hoặc sampling.
        ##
        ##        Args:
        ##            idx: Chuỗi token ban đầu hình dạng ``(B, T)``.
        ##            max_new_tokens: Số token tối đa cần sinh thêm.
        ##            temperature: Nhiệt độ; giá trị không dương sẽ dùng argmax.
        ##            top_k: Chỉ giữ lại nhiều nhất ``top_k`` token có logit cao nhất.
        ##            top_p: Chỉ giữ tập token nhỏ nhất có xác suất tích lũy đạt ``top_p``.
        ##
        ##        Returns:
        ##            Tensor gồm prompt ban đầu và các token mới, hình dạng
        ##            ``(B, T + max_new_tokens)``.
        ##
        if idx.ndim != 2 or idx.dtype != torch.long:
            raise ValueError("idx phải là tensor torch.long hình dạng (B, T)")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens không được âm")
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k phải lớn hơn 0")
        if top_p is not None and not 0.0 < top_p <= 1.0:
            raise ValueError("top_p phải nằm trong khoảng (0, 1]")
        if idx.size(1) == 0 and max_new_tokens > 0:
            raise ValueError("idx phải có ít nhất một token để sinh tiếp")

        was_training = self.training
        self.eval()
        result = idx.clone()
        hidden = None
        if result.size(1) > 0:
            _, _, hidden = self(result)

        for _ in range(max_new_tokens):
            last_token = result[:, -1:]
            logits, _, hidden = self(last_token, hidden=hidden)
            next_logits = logits[:, -1, :]

            if temperature > 0.0:
                next_logits = next_logits / temperature
                if top_k is not None:
                    k = min(top_k, self.vocab_size)
                    threshold = torch.topk(next_logits, k, dim=-1).values[:, -1].unsqueeze(-1)
                    next_logits = next_logits.masked_fill(next_logits < threshold, float("-inf"))
                if top_p is not None:
                    next_logits = self._apply_top_p(next_logits, top_p)
                probabilities = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probabilities, num_samples=1)
            else:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)

            result = torch.cat((result, next_token), dim=1)

        if was_training:
            self.train()
        return result


if __name__ == "__main__":
    ##Tự kiểm tra nhanh kích thước, loss và khả năng sinh token.
    torch.manual_seed(0)
    model = LSTMLM()
    print("Trainable parameters:", model.count_parameters())
    print("Expected loss near:", math.log(model.vocab_size))

    x = torch.randint(0, model.vocab_size, (2, 32), dtype=torch.long)
    y = torch.randint(0, model.vocab_size, (2, 32), dtype=torch.long)
    logits, loss, hidden = model(x, y)

    assert logits.shape == (2, 32, model.vocab_size)
    assert loss is not None
    assert hidden[0].shape == (model.num_layers, 2, model.hidden_dim)
    print("Initial loss:", loss.item())

    generated = model.generate(x, max_new_tokens=10, temperature=0.8, top_k=40, top_p=0.9)
    assert generated.shape == (2, 42)
    print("Generated shape:", tuple(generated.shape))
    print("Self-test: PASS")
