"""Tiện ích trích xuất & thống kê Attention Map thuần PyTorch/NumPy cho FastAPI Serving.

Tách biệt khỏi ``src/train/sample_grid.py`` để không kéo phụ thuộc ``matplotlib``
vào Docker image ``mini-gpt-vi-api`` gọn nhẹ.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from src.models.gpt import GPT


def decode_token_labels(tokenizer: Any, token_ids: Sequence[int]) -> list[str]:
    """Giải mã nhãn từng token tiếng Việt bằng sai phân tiền tố UTF-8 (tránh vỡ dấu)."""
    labels: list[str] = []
    prev_text = ""
    ids_list = [int(tid) for tid in token_ids]
    for idx, tid in enumerate(ids_list):
        cur_text = tokenizer.decode(ids_list[: idx + 1], skip_special_tokens=False)
        clean_prev = prev_text.rstrip("\ufffd")
        if cur_text.startswith(clean_prev):
            piece = cur_text[len(clean_prev) :]
        else:
            piece = tokenizer.decode([tid], skip_special_tokens=False)

        if "\ufffd" in piece or not piece:
            raw_tok = tokenizer.id_to_token(tid) or str(tid)
            piece = raw_tok.replace("Ġ", "·")
        else:
            piece = piece.replace(" ", "·").replace("\n", "↵")
        labels.append(piece)
        prev_text = cur_text
    return labels


def compute_head_metrics(attn_matrix: np.ndarray) -> dict[str, float]:
    """Tính các chỉ số định lượng cho một ma trận causal attention ``(T, T)``."""
    seq_len = int(attn_matrix.shape[0])
    if seq_len <= 1:
        val0 = float(attn_matrix[0, 0]) if seq_len == 1 else 0.0
        return {
            "entropy": 0.0,
            "prev_token_score": 0.0,
            "self_token_score": round(val0, 4),
            "bos_anchor_score": round(val0, 4),
            "long_range_score": 0.0,
        }

    entropies: list[float] = []
    prev_scores: list[float] = []
    bos_scores: list[float] = []
    long_scores: list[float] = []
    self_scores = [float(attn_matrix[t, t]) for t in range(seq_len)]

    for t in range(1, seq_len):
        row = np.clip(attn_matrix[t, : t + 1], 1e-12, 1.0)
        ent = -float(np.sum(row * np.log(row))) / math.log(t + 1)
        entropies.append(ent)
        prev_scores.append(float(attn_matrix[t, t - 1]))
        bos_scores.append(float(attn_matrix[t, 0]))
        if t >= 3:
            long_scores.append(float(np.sum(attn_matrix[t, 1 : t - 2])))

    return {
        "entropy": round(float(np.mean(entropies)), 4),
        "prev_token_score": round(float(np.mean(prev_scores)), 4),
        "self_token_score": round(float(np.mean(self_scores)), 4),
        "bos_anchor_score": round(float(np.mean(bos_scores)), 4),
        "long_range_score": round(float(np.mean(long_scores)) if long_scores else 0.0, 4),
    }


def select_representative_heads(head_stats: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Chọn tự động tối đa 3 head đại diện dựa trên số liệu định lượng."""
    if not head_stats:
        return []

    max_layer = max(int(item["layer"]) for item in head_stats)
    selected: list[dict[str, Any]] = []
    used_pairs: set[tuple[int, int]] = set()

    prev_best = max(head_stats, key=lambda x: (x["prev_token_score"], -x["layer"]))
    used_pairs.add((int(prev_best["layer"]), int(prev_best["head"])))
    selected.append({**prev_best, "role": "Cục bộ / Từ ghép (t-1)"})

    remaining = [h for h in head_stats if (int(h["layer"]), int(h["head"])) not in used_pairs]
    if remaining:
        long_best = max(remaining, key=lambda x: (x["long_range_score"], -x["entropy"]))
        used_pairs.add((int(long_best["layer"]), int(long_best["head"])))
        selected.append({**long_best, "role": "Ngữ cảnh xa (j <= t-3)"})

    remaining = [h for h in head_stats if (int(h["layer"]), int(h["head"])) not in used_pairs]
    deep_pool = [h for h in remaining if int(h["layer"]) >= max(1, (max_layer + 1) // 2)]
    candidate_pool = deep_pool or remaining
    if candidate_pool:
        deep_best = min(candidate_pool, key=lambda x: (x["entropy"], -x["layer"]))
        used_pairs.add((int(deep_best["layer"]), int(deep_best["head"])))
        deep_role = (
            "Neo đầu câu (BOS Sink)"
            if float(deep_best.get("bos_anchor_score", 0.0)) >= 0.6
            else "Tầng sâu tập trung"
        )
        selected.append({**deep_best, "role": deep_role})

    return selected


def extract_attention_for_tokens(
    model: GPT,
    tokenizer: Any,
    token_ids: Sequence[int],
    device: str | torch.device,
    *,
    layer: int | None = None,
    head: int | None = None,
) -> dict[str, Any]:
    """Chạy eager ``model(idx, return_attn_weights=True)`` trả về ma trận Attention (T, T) & stats."""
    ids = [int(tid) for tid in token_ids]
    idx = torch.tensor([ids], dtype=torch.long, device=device)

    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            _, _, attn_weights = model(idx, return_attn_weights=True)  # type: ignore[misc]
    finally:
        model.train(was_training)

    stacked = torch.stack([w[0].detach().cpu().float() for w in attn_weights], dim=0).numpy()
    n_layer, n_head, _, _ = stacked.shape

    head_stats: list[dict[str, Any]] = []
    for l_idx in range(n_layer):
        for h_idx in range(n_head):
            metrics = compute_head_metrics(stacked[l_idx, h_idx])
            head_stats.append({"layer": l_idx, "head": h_idx, **metrics})

    representative = select_representative_heads(head_stats)
    sel_layer = int(representative[0]["layer"]) if layer is None and representative else int(layer or 0)
    sel_head = int(representative[0]["head"]) if head is None and representative else int(head or 0)
    if not 0 <= sel_layer < n_layer:
        raise ValueError(f"layer={sel_layer} ngoài phạm vi hợp lệ [0, {n_layer - 1}].")
    if not 0 <= sel_head < n_head:
        raise ValueError(f"head={sel_head} ngoài phạm vi hợp lệ [0, {n_head - 1}].")

    matrix = np.round(stacked[sel_layer, sel_head], 4).tolist()
    token_labels = decode_token_labels(tokenizer, ids)
    return {
        "n_layer": n_layer,
        "n_head": n_head,
        "selected_layer": sel_layer,
        "selected_head": sel_head,
        "token_ids": ids,
        "token_labels": token_labels,
        "matrix": matrix,
        "representative_heads": representative,
        "head_stats": head_stats,
    }
