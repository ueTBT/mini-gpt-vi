"""Bộ kiểm thử GĐ2 (CPU): Static KV-Cache, torch.compile, Best-of-3 song song chia sẻ Prefill và INT8 torchao."""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from scripts.quantize_int8 import _evaluate_test_bin_perplexity
from serving.engine import InferenceEngine, ServingConfig
from serving.quantization import (
    load_quantized_int8,
    quantize_gpt_int8,
    save_quantized_int8,
)
from src.models.gpt import GPT, GPTConfig, StaticKVCache, load_pretrained, save_pretrained
from tests.test_v2_system import _train_tiny_vi_tokenizer


def _make_model(arch: str, *, block_size: int = 16, n_layer: int = 2, n_embd: int = 32) -> GPT:
    torch.manual_seed(17)
    cfg = GPTConfig(
        vocab_size=96,
        block_size=block_size,
        n_layer=n_layer,
        n_head=4,
        n_embd=n_embd,
        dropout=0.0,
        bias=False,
        arch=arch,
        use_sdpa=True,
    )
    model = GPT(cfg)
    model.eval()
    return model


@pytest.mark.parametrize("arch", ["classic", "modern"])
@pytest.mark.parametrize("batch_size", [1, 3])
def test_static_kv_cache_parity_and_boundary(arch: str, batch_size: int) -> None:
    """Mục 2.1: StaticKVCache khớp <= 1e-5 với không cache cho v1/v2, batch=1/3, biên block_size và bảo vệ autograd."""
    block_size = 16
    model = _make_model(arch, block_size=block_size)
    seq = torch.randint(0, model.config.vocab_size, (batch_size, block_size))

    # Bảo vệ autograd / train()
    model.train()
    bad_cache = model.create_static_cache(batch_size, max_seq_len=block_size)
    with pytest.raises(RuntimeError, match="eval"), torch.no_grad():
        model(seq[:, :4], static_cache=bad_cache, cache_pos=torch.arange(4))

    model.eval()
    with pytest.raises(RuntimeError, match="eval"), torch.enable_grad():
        model(seq[:, :4], static_cache=bad_cache, cache_pos=torch.arange(4))

    # Đối chiếu từng bước từ prefill len=5 đến đúng biên block_size=16
    cache = model.create_static_cache(batch_size, max_seq_len=block_size)
    assert isinstance(cache, StaticKVCache)
    with torch.inference_mode():
        prefill_len = 5
        pos_pre = torch.arange(prefill_len, dtype=torch.long)
        logits_pre, _ = model(seq[:, :prefill_len], static_cache=cache, cache_pos=pos_pre)
        ref_pre, _ = model(seq[:, :prefill_len], use_cache=False)
        assert float((logits_pre - ref_pre).abs().max().item()) <= 1e-5

        for step in range(prefill_len, block_size):
            pos_t = torch.tensor([step], dtype=torch.long)
            logits_step, _ = model(
                seq[:, step : step + 1], static_cache=cache, cache_pos=pos_t
            )
            ref_step, _ = model(seq[:, : step + 1], use_cache=False)
            diff = float((logits_step[:, -1, :] - ref_step[:, -1, :]).abs().max().item())
            assert diff <= 1e-5

    # Sinh chuỗi vượt qua biên block_size=16 (sang cửa sổ trượt tới tổng len=21)
    torch.manual_seed(99)
    prompt = seq[:, :5]
    with torch.inference_mode():
        out_cached = model.generate(prompt, max_new_tokens=16, temperature=0.0, use_cache=True)
        out_uncached = model.generate(prompt, max_new_tokens=16, temperature=0.0, use_cache=False)
    assert torch.equal(out_cached, out_uncached)
    assert out_cached.size(1) == 21


def test_compile_decode_flag_default_off_and_safe_fallback() -> None:
    """Mục 2.2: ``compile_decode`` mặc định tắt, hỗ trợ biên dịch bước decode và fallback an toàn."""
    cfg = ServingConfig.from_yaml(Path(__file__).resolve().parents[1] / "configs" / "serving.yaml")
    assert cfg.compile_decode is False
    assert cfg.quantization == "none"

    model = _make_model("modern", block_size=24)
    prompt = torch.randint(0, model.config.vocab_size, (1, 6))
    ref_out = model.generate(prompt, max_new_tokens=8, temperature=0.0, use_cache=True)

    status = model.configure_compile_decode(True, backend="eager")
    assert status.startswith("enabled:eager")
    comp_out = model.generate(prompt, max_new_tokens=8, temperature=0.0, use_cache=True)
    assert torch.equal(comp_out, ref_out)

    # Giả lập backend torch.compile ném lỗi lúc runtime -> fallback sang eager không văng lỗi
    def _broken_compiled(*_args: Any, **_kwargs: Any) -> torch.Tensor:
        raise RuntimeError("simulated compiler failure")

    model._compiled_decode_step = _broken_compiled
    fallback_out = model.generate(prompt, max_new_tokens=8, temperature=0.0, use_cache=True)
    assert model._compile_status.startswith("fallback_eager:")
    assert torch.equal(fallback_out, ref_out)


def test_best_of_3_parallel_shared_prefill_greedy_eos_and_speedup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mục 2.3: Prefill đúng 1 lần, greedy khớp tuần tự, xử lý EOS lệch bước và nhanh hơn tuần tự."""
    model = _make_model("modern", block_size=64, n_layer=4, n_embd=128)
    idx = torch.randint(2, model.config.vocab_size, (1, 10))
    cand_cfgs = [
        {"temperature": 0.0, "repetition_penalty": 1.0, "no_repeat_ngram_size": 0},
        {"temperature": 0.0, "repetition_penalty": 1.15, "no_repeat_ngram_size": 2, "penalize_prompt": False},
        {"temperature": 0.0, "repetition_penalty": 1.25, "no_repeat_ngram_size": 3, "penalize_prompt": True},
    ]

    # 1. Đếm số lần Prefill == 1 và kiểm tra parity greedy từng nhánh với generate tuần tự
    seq_outs = [
        model.generate(
            idx,
            max_new_tokens=10,
            temperature=float(c["temperature"]),
            repetition_penalty=float(c["repetition_penalty"]),
            no_repeat_ngram_size=int(c["no_repeat_ngram_size"]),
            penalize_prompt=bool(c.get("penalize_prompt", True)),
            use_cache=True,
        )
        for c in cand_cfgs
    ]

    prefill_calls = 0
    orig_prefill = model._prefill_step

    def _counted_prefill(x: Any, sc: Any, pos: Any) -> torch.Tensor:
        nonlocal prefill_calls
        prefill_calls += 1
        return orig_prefill(x, sc, pos)

    monkeypatch.setattr(model, "_prefill_step", _counted_prefill)
    par_out = model.generate_best_of_parallel(
        idx, max_new_tokens=10, candidate_configs=cand_cfgs, use_cache=True
    )
    assert prefill_calls == 1
    assert par_out.shape == (3, 20)
    for b in range(3):
        assert torch.equal(par_out[b], seq_outs[b][0])

    # 2. Xử lý đúng khi 3 nhánh gặp EOS tại các bước khác nhau (bước 2, bước 5 và không EOS)
    monkeypatch.undo()
    eos_id = 1
    step_holder = {"decode_call": 0}

    def _eos_hook(_mod: Any, _inp: Any, out_logits: torch.Tensor) -> torch.Tensor:
        step = step_holder["decode_call"]
        step_holder["decode_call"] += 1
        modified = out_logits.clone()
        modified[..., eos_id] = -1e9
        if modified.size(0) == 3:
            if step == 2:
                modified[0, -1, eos_id] = 1e6
            elif step == 5:
                modified[1, -1, eos_id] = 1e6
        return modified

    handle = model.lm_head.register_forward_hook(_eos_hook)
    try:
        eos_out = model.generate_best_of_parallel(
            idx,
            max_new_tokens=8,
            candidate_configs=[{"temperature": 0.0}] * 3,
            eos_token_id=eos_id,
            use_cache=True,
        )
    finally:
        handle.remove()

    gen_rows = eos_out[:, idx.size(1) :].tolist()
    assert gen_rows[0][2:] == [eos_id] * (len(gen_rows[0]) - 2)
    assert eos_id not in gen_rows[1][:5]
    assert gen_rows[1][5:] == [eos_id] * (len(gen_rows[1]) - 5)
    assert eos_id not in gen_rows[2]

    # 3. Kiểm tra stop_event cắt sớm generate_best_of_parallel
    stop_ev = threading.Event()
    stop_ev.set()
    cancelled_out = model.generate_best_of_parallel(
        idx, max_new_tokens=8, candidate_configs=[{"temperature": 0.0}] * 3, stop_event=stop_ev
    )
    assert cancelled_out.size(1) == idx.size(1)

    # 4. Đo tổng độ trễ Best-of-3 song song thấp hơn 3 lượt tuần tự
    long_prompt = torch.randint(2, model.config.vocab_size, (1, 32))
    _ = model.generate_best_of_parallel(
        long_prompt, max_new_tokens=16, candidate_configs=[{"temperature": 0.0}] * 3, use_cache=True
    )
    t_par = []
    t_seq = []
    for _ in range(3):
        t0 = time.perf_counter()
        _ = model.generate_best_of_parallel(
            long_prompt, max_new_tokens=16, candidate_configs=[{"temperature": 0.0}] * 3, use_cache=True
        )
        t_par.append(time.perf_counter() - t0)

        t1 = time.perf_counter()
        for _cand in range(3):
            _ = model.generate(long_prompt, max_new_tokens=16, temperature=0.0, use_cache=True)
        t_seq.append(time.perf_counter() - t1)
    assert min(t_par) < min(t_seq)


def test_safetensors_fp32_parity_and_int8_quantization_cpu(tmp_path: Path) -> None:
    """Mục 2.4: Safetensors FP32 parity <= 1e-6 và lượng tử hóa INT8 torchao chạy sạch trên CPU."""
    pytest.importorskip("torchao")

    model = _make_model("modern", block_size=32, n_layer=2, n_embd=64)
    st_dir = tmp_path / "fp32_st"
    save_pretrained(model, st_dir)
    reloaded_fp32 = load_pretrained(st_dir, map_location="cpu").eval()
    probe = torch.randint(0, model.config.vocab_size, (1, 16))
    with torch.inference_mode():
        logits_fp32, _ = model(probe)
        logits_st, _ = reloaded_fp32(probe)
        assert float((logits_fp32 - logits_st).abs().max().item()) <= 1e-6

    q_model = quantize_gpt_int8(model, mode="int8_weight_only", inplace=False)
    assert q_model.lm_head.weight.data_ptr() == q_model.wte.weight.data_ptr()

    q_dir = tmp_path / "int8_out"
    save_quantized_int8(q_model, q_dir, mode="int8_weight_only")
    reloaded_q, meta = load_quantized_int8(q_dir, map_location="cpu")
    assert meta["quantization_mode"] == "int8_weight_only"

    with torch.inference_mode():
        lq1, _ = q_model(probe)
        lq2, _ = reloaded_q(probe)
        assert float((lq1 - lq2).abs().max().item()) <= 1e-6
        gen = reloaded_q.generate(probe[:, :4], max_new_tokens=6, temperature=0.0, use_cache=True)
    assert gen.shape == (1, 10)

    # Kiểm chứng helper tính perplexity .bin hoạt động đúng trên dữ liệu nhị phân hợp lệ
    bin_path = tmp_path / "sample.bin"
    arr = np.random.default_rng(42).integers(0, model.config.vocab_size, size=128, dtype=np.uint16)
    arr.tofile(bin_path)
    ppl = _evaluate_test_bin_perplexity(reloaded_q, bin_path, max_batches=2, batch_size=2)
    assert math.isfinite(ppl) and ppl > 1.0

    # Kiểm chứng InferenceEngine hỗ trợ tùy chọn quantization="int8_weight_only"
    tok = _train_tiny_vi_tokenizer(tmp_path / "tok.json", vocab_size=96)
    eng = InferenceEngine.from_in_memory(
        models={"mini-gpt-vi-sft": _make_model("modern", block_size=32, n_layer=2, n_embd=64)},
        tokenizer=tok,  # type: ignore[arg-type]
        quantization="int8_weight_only",
    )
    try:
        res = eng.chat(
            "mini-gpt-vi-sft",
            [{"role": "user", "content": "Xin chào"}],
            max_tokens=4,
            temperature=0.0,
        )
        assert res["completion_tokens"] >= 1
    finally:
        eng.shutdown(wait=True)
