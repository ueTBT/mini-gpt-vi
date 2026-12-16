"""Bộ tối ưu hóa Muon (MomentUm Orthogonalized by Newton-Schulz) kết hợp AdamW phụ trợ.

Quy tắc tách nhóm tham số bắt buộc (GĐ3.5):
- **Muon** chỉ áp dụng cho các ma trận trọng số 2D bên trong các khối ẩn (``blocks.*``).
- **AdamW** xử lý toàn bộ phần còn lại: ``wte``, ``wpe``, ``lm_head`` và các vector 1D (Norm/bias).
"""

from __future__ import annotations

import math
from typing import Any

import torch

from src.models.gpt import GPT


def zeropower_via_newtonschulz5(grad: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Trực giao hóa ma trận gradient 2D bằng 5 bước Newton-Schulz bậc 5.

    Dùng FP32 trên CPU và GPU cũ (như Kaggle T4 không có bf16 Tensor Core) để
    giữ ổn định số học và tránh mô phỏng chậm.
    """
    if grad.ndim != 2:
        raise ValueError(f"Newton-Schulz yêu cầu tensor 2D, nhận được shape {tuple(grad.shape)}.")

    a, b, c = (3.4445, -4.7750, 2.0315)
    compute_dtype = torch.float32
    if grad.device.type == "cuda" and torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(grad.device)
        if major >= 8:
            compute_dtype = torch.bfloat16

    x = grad.to(dtype=compute_dtype)
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T

    x = x / (x.norm() + 1e-7)
    for _ in range(max(1, steps)):
        gram = x @ x.T
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x

    if transposed:
        x = x.T
    return x.to(dtype=grad.dtype)


class MuonWithAuxAdam(torch.optim.Optimizer):
    """Optimizer đơn hợp nhất Muon (ma trận ẩn 2D) và AdamW (embedding/head/norm).

    Tương thích trực tiếp với ``torch.amp.GradScaler``, DDP và chuẩn ``state_dict``.
    """

    def __init__(
        self,
        params: list[dict[str, Any]],
        lr: float = 6e-4,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
    ) -> None:
        defaults: dict[str, Any] = {
            "lr": lr,
            "lr_mult": 1.0,
            "use_muon": False,
            "momentum": momentum,
            "nesterov": nesterov,
            "ns_steps": ns_steps,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Any = None) -> torch.Tensor | None:
        """Thực hiện một bước cập nhật trọng số cho cả nhóm Muon và AdamW."""
        loss: torch.Tensor | None = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group.get("weight_decay", 0.0))
            if group.get("use_muon", False):
                momentum = float(group.get("momentum", 0.95))
                nesterov = bool(group.get("nesterov", True))
                ns_steps = int(group.get("ns_steps", 5))
                for param in group["params"]:
                    grad = param.grad
                    if grad is None or param.ndim != 2:
                        continue
                    state = self.state[param]
                    buf = state.get("momentum_buffer")
                    if buf is None:
                        buf = torch.zeros_like(grad)
                        state["momentum_buffer"] = buf
                    buf.mul_(momentum).add_(grad)
                    update_in = grad.add(buf, alpha=momentum) if nesterov else buf
                    orth = zeropower_via_newtonschulz5(update_in, steps=ns_steps)
                    scale = math.sqrt(max(1.0, float(param.size(0)) / float(param.size(1))))
                    if wd > 0.0:
                        param.mul_(1.0 - lr * wd)
                    param.add_(orth, alpha=-lr * scale)
            else:
                beta1, beta2 = group.get("betas", (0.9, 0.95))
                eps = float(group.get("eps", 1e-8))
                for param in group["params"]:
                    grad = param.grad
                    if grad is None:
                        continue
                    state = self.state[param]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(param)
                        state["exp_avg_sq"] = torch.zeros_like(param)
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    state["step"] = int(state["step"]) + 1
                    step_t = state["step"]

                    if wd > 0.0:
                        param.mul_(1.0 - lr * wd)
                    exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                    bias_corr1 = 1.0 - (beta1**step_t)
                    bias_corr2 = 1.0 - (beta2**step_t)
                    step_size = lr / bias_corr1
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bias_corr2)).add_(eps)
                    param.addcdiv_(exp_avg, denom, value=-step_size)

        return loss


def configure_muon_optimizer(
    model: GPT,
    *,
    lr: float,
    muon_lr: float = 0.02,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
    momentum: float = 0.95,
) -> MuonWithAuxAdam:
    """Tạo ``MuonWithAuxAdam`` phân tách nghiêm ngặt ma trận 2D tầng ẩn vs Embedding/LM Head/Norm."""
    seen_ptrs: set[int] = set()
    muon_params: list[torch.nn.Parameter] = []
    adam_decay_params: list[torch.nn.Parameter] = []
    adam_nodecay_params: list[torch.nn.Parameter] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        ptr = param.data_ptr()
        if ptr in seen_ptrs:
            continue
        seen_ptrs.add(ptr)

        if name.startswith("blocks.") and param.dim() == 2:
            muon_params.append(param)
        elif param.dim() >= 2:
            adam_decay_params.append(param)
        else:
            adam_nodecay_params.append(param)

    lr_mult = float(muon_lr) / max(float(lr), 1e-12)
    param_groups = [
        {
            "params": muon_params,
            "use_muon": True,
            "lr": float(muon_lr),
            "lr_mult": lr_mult,
            "weight_decay": float(weight_decay),
            "momentum": float(momentum),
            "nesterov": True,
            "ns_steps": 5,
        },
        {
            "params": adam_decay_params,
            "use_muon": False,
            "lr": float(lr),
            "lr_mult": 1.0,
            "weight_decay": float(weight_decay),
            "betas": betas,
            "eps": 1e-8,
        },
        {
            "params": adam_nodecay_params,
            "use_muon": False,
            "lr": float(lr),
            "lr_mult": 1.0,
            "weight_decay": 0.0,
            "betas": betas,
            "eps": 1e-8,
        },
    ]
    return MuonWithAuxAdam(param_groups, lr=float(lr), betas=betas, weight_decay=float(weight_decay))
