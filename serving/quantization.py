"""Tiện ích lượng tử hóa INT8 CPU qua ``torchao`` cho Mini-GPT Tiếng Việt (tùy chọn, mặc định tắt)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import torch
from torch import nn

from src.models.gpt import GPT, GPTConfig

SUPPORTED_QUANT_MODES: tuple[str, ...] = ("none", "int8_dynamic", "int8_weight_only")


def _transformer_linear_only(mod: nn.Module, fqn: str) -> bool:
    """Chỉ lượng tử hóa các tầng Linear bên trong khối Transformer, giữ nguyên ``lm_head``/``wte``."""
    return isinstance(mod, nn.Linear) and fqn != "lm_head"


def quantize_gpt_int8(
    model: GPT,
    *,
    mode: str = "int8_weight_only",
    inplace: bool = False,
) -> GPT:
    """Áp dụng lượng tử hóa INT8 bằng ``torchao`` cho mô hình GPT ở chế độ ``eval()``.

    Giữ nguyên ``wte`` và ``lm_head`` ở FP32 để bảo toàn Weight Tying và giảm suy hao perplexity.
    """
    norm_mode = (mode or "none").strip().lower()
    if norm_mode == "none":
        return model if inplace else copy.deepcopy(model).eval()
    if norm_mode not in SUPPORTED_QUANT_MODES:
        raise ValueError(
            f"Chế độ quantization '{mode}' không hợp lệ. Hỗ trợ: {SUPPORTED_QUANT_MODES}."
        )

    try:
        from torchao.quantization import (
            Int8DynamicActivationInt8WeightConfig,
            Int8WeightOnlyConfig,
            quantize_,
        )
    except ImportError as exc:
        raise ImportError(
            "Cần cài đặt 'torchao==0.18.0' để dùng lượng tử hóa INT8 CPU "
            "(pip install 'mini-gpt-vi[quant]')."
        ) from exc

    target = model if inplace else copy.deepcopy(model)
    target.eval()
    qcfg = (
        Int8DynamicActivationInt8WeightConfig()
        if norm_mode == "int8_dynamic"
        else Int8WeightOnlyConfig()
    )
    quantize_(target, qcfg, filter_fn=_transformer_linear_only)
    return target


def save_quantized_int8(
    model: GPT,
    output_dir: str | Path,
    *,
    mode: str,
) -> Path:
    """Lưu trạng thái mô hình INT8 (``model_int8.pt`` + ``config.json``) vào thư mục đích."""
    import torchao

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(model.config.to_dict())
    meta["quantization_mode"] = mode
    meta["torchao_version"] = str(getattr(torchao, "__version__", "unknown"))
    (out_dir / "config.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    torch.save(model.state_dict(), out_dir / "model_int8.pt")
    return out_dir


def load_quantized_int8(
    model_dir: str | Path,
    *,
    map_location: str = "cpu",
) -> tuple[GPT, dict[str, Any]]:
    """Nạp lại mô hình INT8 đã xuất bởi ``save_quantized_int8``."""
    src_dir = Path(model_dir)
    cfg_path = src_dir / "config.json"
    weights_path = src_dir / "model_int8.pt"
    if not cfg_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(
            f"Thiếu config.json hoặc model_int8.pt trong thư mục '{src_dir}'."
        )

    meta = json.loads(cfg_path.read_text(encoding="utf-8"))
    mode = str(meta.get("quantization_mode", "int8_weight_only"))
    valid_keys = {f.name for f in GPTConfig.__dataclass_fields__.values()}
    gpt_cfg = GPTConfig(**{k: v for k, v in meta.items() if k in valid_keys})
    model = GPT(gpt_cfg).to(map_location).eval()
    model = quantize_gpt_int8(model, mode=mode, inplace=True)
    state_dict = torch.load(weights_path, map_location=map_location, weights_only=False)
    model.load_state_dict(state_dict, assign=True)
    model.eval()
    return model, meta
