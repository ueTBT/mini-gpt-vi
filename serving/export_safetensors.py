"""CLI chuyển đổi checkpoint ``.pt`` sang định dạng an toàn ``model.safetensors`` + ``config.json``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import torch

from src.models.gpt import load_gpt_from_checkpoint, load_pretrained, save_pretrained


def export_checkpoint_to_safetensors(
    checkpoint_path: Path,
    output_dir: Path,
    verify: bool = True,
) -> Path:
    """Nạp checkpoint ``.pt``, xuất ra ``safetensors`` và kiểm chứng logits khớp 0.0."""
    model = load_gpt_from_checkpoint(
        checkpoint_path, map_location="cpu", allow_unsafe_pickle=True
    )
    model.eval()
    exported = save_pretrained(
        model,
        output_dir,
        extra_metadata={"source_checkpoint": checkpoint_path.name},
    )

    if verify:
        reloaded = load_pretrained(exported, map_location="cpu")
        reloaded.eval()
        probe = torch.randint(0, model.config.vocab_size, (1, min(16, model.config.block_size)))
        with torch.no_grad():
            logits_src, _ = model(probe)
            logits_dst, _ = reloaded(probe)
            max_diff = float((logits_src - logits_dst).abs().max().item())
        if max_diff > 1e-6:
            raise RuntimeError(
                f"Kiểm chứng export thất bại: max_abs_diff={max_diff} > 1e-6."
            )
    return exported


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Phân tích tham số dòng lệnh cho ``serving.export_safetensors``."""
    parser = argparse.ArgumentParser(
        description="Chuyển đổi checkpoint Mini-GPT (.pt) sang model.safetensors + config.json."
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="Đường dẫn file .pt nguồn.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Thư mục lưu model.safetensors.")
    parser.add_argument(
        "--no-verify", action="store_true", help="Bỏ qua bước kiểm tra đối chiếu logits sau khi lưu."
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Điểm vào CLI."""
    args = parse_args(argv)
    out = export_checkpoint_to_safetensors(
        args.checkpoint,
        args.output_dir,
        verify=not args.no_verify,
    )
    print(f"[Export] Thành công: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
