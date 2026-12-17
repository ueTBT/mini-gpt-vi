"""Bộ kiểm thử GĐ5 (CPU): Micro-batching left-padded parity, stream HTTP engine & xác minh quyết định."""

from __future__ import annotations

import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serving.engine import InferenceEngine, ServingConfig
from serving.microbatch import batched_greedy_decode_left_padded
from src.models.gpt import GPT, GPTConfig
from tests.test_v2_system import _train_tiny_vi_tokenizer


@pytest.mark.parametrize("arch", ["classic", "modern"])
def test_batched_left_padded_greedy_parity_with_sequential_generate(arch: str) -> None:
    """Mục GĐ5.2: Giải mã micro-batch left-padded khớp 100% ``model.generate`` lệch độ dài."""
    torch.manual_seed(11)
    cfg = GPTConfig(
        vocab_size=96,
        block_size=40,
        n_layer=2,
        n_head=4,
        n_kv_heads=2 if arch == "modern" else None,
        qk_norm=(arch == "modern"),
        n_embd=32,
        dropout=0.0,
        bias=False,
        arch=arch,
    )
    model = GPT(cfg).eval()
    # Chọn các prompt cố tình lệch độ dài rõ rệt (3, 7, 11 token)
    prompts = [
        [3, 12, 25],
        [4, 15, 22, 31, 45, 9, 18],
        [5, 8, 13, 21, 34, 55, 67, 71, 80, 14, 29],
    ]
    eos_id = 2

    batched_seqs, total_gen = batched_greedy_decode_left_padded(
        model,
        prompts,
        pad_token_id=0,
        eos_token_id=eos_id,
        max_new_tokens=10,
    )
    assert len(batched_seqs) == len(prompts)
    assert total_gen >= len(prompts)

    with torch.inference_mode():
        for prompt, batched_out in zip(prompts, batched_seqs, strict=True):
            seq_out = (
                model.generate(
                    torch.tensor([prompt], dtype=torch.long),
                    max_new_tokens=10,
                    temperature=0.0,
                    eos_token_id=eos_id,
                    use_cache=True,
                )[0]
                .tolist()
            )
            assert batched_out == seq_out


def test_engine_microbatch_coalesces_concurrent_requests_and_preserves_utf8_and_cancel(
    tmp_path: Path,
) -> None:
    """Mục GĐ5.2: Gom batch thật khi có nhiều client, khớp greedy, bảo toàn UTF-8 & hủy sạch."""
    tok = _train_tiny_vi_tokenizer(tmp_path / "tok.json", vocab_size=256)
    torch.manual_seed(29)
    model = GPT(
        GPTConfig(
            vocab_size=256,
            block_size=48,
            n_layer=2,
            n_head=4,
            n_embd=32,
            dropout=0.0,
            arch="modern",
        )
    ).eval()

    eng_seq = InferenceEngine.from_in_memory(
        models={"mini-gpt-vi-sft": model},
        tokenizer=tok,  # type: ignore[arg-type]
        max_concurrency=2,
        auto_tune_enabled=False,
        micro_batch_enabled=False,
    )
    eng_mb = InferenceEngine.from_in_memory(
        models={"mini-gpt-vi-sft": model},
        tokenizer=tok,  # type: ignore[arg-type]
        max_concurrency=2,
        auto_tune_enabled=False,
        micro_batch_enabled=True,
        micro_batch_max_size=4,
        micro_batch_window_ms=60.0,
    )

    prompts = [
        "Thủ đô Việt Nam",
        "Trí tuệ nhân tạo đang phát triển nhanh chóng ở Việt Nam.",
        "Hôm nay trời đẹp",
        "Kể ngắn gọn lợi ích đọc sách mỗi ngày giúp mở rộng kiến thức.",
    ]

    try:
        seq_outputs: list[str] = []
        for p in prompts:
            events = list(
                eng_seq.stream_chat(
                    "mini-gpt-vi-sft",
                    [{"role": "user", "content": p}],
                    max_tokens=10,
                    temperature=0.0,
                    return_token_probs=True,
                    top_logprobs=3,
                )
            )
            seq_outputs.append(events[-1]["full_text"])

        def _call_mb(p: str) -> tuple[str, list[dict[str, object]]]:
            evts = list(
                eng_mb.stream_chat(
                    "mini-gpt-vi-sft",
                    [{"role": "user", "content": p}],
                    max_tokens=10,
                    temperature=0.0,
                    return_token_probs=True,
                    top_logprobs=3,
                )
            )
            deltas = [e for e in evts if e["event"] == "delta"]
            assert all("\ufffd" not in str(e["text"]) for e in deltas)
            assert all(e["token_info"] is not None for e in deltas if e["token_id"] is not None)
            return str(evts[-1]["full_text"]), evts

        with ThreadPoolExecutor(max_workers=4) as pool:
            mb_results = list(pool.map(_call_mb, prompts))

        mb_outputs = [item[0] for item in mb_results]
        assert mb_outputs == seq_outputs
        stats = eng_mb.microbatch_stats()["mini-gpt-vi-sft"]
        assert stats["coalesced_batches"] >= 1
        assert stats["batched_requests_total"] == len(prompts)

        # Kiểm tra hủy 1 request giữa batch không làm lỗi request cùng batch
        cancel_ev = threading.Event()
        barrier = threading.Barrier(2, timeout=5.0)

        def _cancelled_worker() -> dict[str, object]:
            barrier.wait()
            evts: list[dict[str, object]] = []
            for evt in eng_mb.stream_chat(
                "mini-gpt-vi-sft",
                [{"role": "user", "content": prompts[0]}],
                max_tokens=12,
                temperature=0.0,
                stop_event=cancel_ev,
            ):
                evts.append(evt)
                if evt["event"] == "delta":
                    cancel_ev.set()
            return evts[-1]

        def _normal_worker() -> dict[str, object]:
            barrier.wait()
            evts = list(
                eng_mb.stream_chat(
                    "mini-gpt-vi-sft",
                    [{"role": "user", "content": prompts[1]}],
                    max_tokens=10,
                    temperature=0.0,
                )
            )
            return evts[-1]

        with ThreadPoolExecutor(max_workers=2) as pool:
            f_cancel = pool.submit(_cancelled_worker)
            f_norm = pool.submit(_normal_worker)
            res_cancel = f_cancel.result(timeout=10.0)
            res_norm = f_norm.result(timeout=10.0)

        assert res_cancel["finish_reason"] == "cancelled"
        assert res_norm["finish_reason"] in ("stop", "length")
        assert res_norm["full_text"] == seq_outputs[1]
    finally:
        eng_seq.shutdown(wait=True)
        eng_mb.shutdown(wait=True)


def test_serving_yaml_keeps_micro_batch_disabled_by_default_and_decisions_exist() -> None:
    """Ràng buộc mặc định tắt Micro-batching & đầy đủ 6 hạng mục quyết định GĐ5."""
    cfg = ServingConfig.from_yaml(REPO_ROOT / "configs" / "serving.yaml")
    assert cfg.micro_batch_enabled is False
    assert cfg.micro_batch_max_size >= 2
    assert cfg.micro_batch_window_ms > 0.0

    decisions_file = REPO_ROOT / "docs" / "upgrade" / "decisions.md"
    triggers_file = REPO_ROOT / "docs" / "upgrade" / "gd5_triggers.json"
    assert decisions_file.is_file()
    assert triggers_file.is_file()

    md_text = decisions_file.read_text(encoding="utf-8")
    for expected_term in (
        "Prefix Cache",
        "Micro-batching",
        "YaRN",
        "ONNX INT8",
        "GGUF",
        "Rust",
        "Triển khai",
        "Không triển khai",
    ):
        assert expected_term in md_text

    payload = json.loads(triggers_file.read_text(encoding="utf-8"))
    assert payload["micro_batching"]["triggered"] is True
    assert payload["micro_batching"]["e2e_http_8_clients_with_microbatch"]["exact_greedy_text_parity"] is True
    assert payload["prefix_cache"]["triggered"] is False


def test_serving_yaml_v2_models_and_hf_safetensors_subdir_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Xác minh cấu hình v2 (trantrung2435/mini-gpt-vi) & tải cặp config.json + model.safetensors."""
    import huggingface_hub

    from serving.engine import _resolve_file_or_hf

    cfg = ServingConfig.from_yaml(REPO_ROOT / "configs" / "serving.yaml")
    by_id = {m.id: m for m in cfg.models}
    assert by_id["mini-gpt-vi-pretrain-modern"].enabled is True
    assert by_id["mini-gpt-vi-pretrain-modern"].hf_repo_id == "trantrung2435/mini-gpt-vi"
    assert by_id["mini-gpt-vi-sft-modern"].enabled is True
    assert by_id["mini-gpt-vi-sft-modern"].hf_repo_id == "trantrung2435/mini-gpt-vi"

    snap_dir = tmp_path / "hf_snap" / "export_sft_modern_t512"
    snap_dir.mkdir(parents=True)
    (snap_dir / "config.json").write_text("{}", encoding="utf-8")
    (snap_dir / "model.safetensors").write_bytes(b"st")

    seen: list[tuple[str, str]] = []

    def _fake_dl(*, repo_id: str, filename: str) -> str:
        seen.append((repo_id, filename))
        return str(tmp_path / "hf_snap" / filename)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_dl)
    resolved = _resolve_file_or_hf(
        "non_existent_local_dir",
        "trantrung2435/mini-gpt-vi",
        "export_sft_modern_t512/model.safetensors",
        label="v2 sft",
    )
    assert resolved == snap_dir
    assert seen == [
        ("trantrung2435/mini-gpt-vi", "export_sft_modern_t512/config.json"),
        ("trantrung2435/mini-gpt-vi", "export_sft_modern_t512/model.safetensors"),
    ]
