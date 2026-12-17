"""Bộ kiểm thử xác minh toàn diện cho hệ thống Mini-GPT Tiếng Việt v2 (M1-M5)."""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from tokenizers import AddedToken
from tokenizers.trainers import BpeTrainer

from serving.api import create_app
from serving.autotune import recommend_autotune, score_candidate
from serving.docker_tasks import (
    collect_experiment_summary,
    compute_code_fingerprint,
    init_models,
)
from serving.engine import InferenceEngine
from serving.export_safetensors import export_checkpoint_to_safetensors
from serving.streaming import IncrementalUTF8Decoder
from src.models.gpt import (
    GPT,
    GPTConfig,
    load_gpt_from_checkpoint,
    load_pretrained,
    save_pretrained,
)
from src.tokenizer.bpe import EOS_TOKEN_ID, SPECIAL_TOKENS, build_base_bpe_tokenizer
from src.train.train_lm import save_checkpoint_atomic
from src.train.train_lm import train as train_lm_entry

_TINY_VIETNAMESE_CORPUS = [
    "Trí tuệ nhân tạo đang thay đổi cách con người làm việc và học tập mỗi ngày.",
    "Thủ đô của Việt Nam là Hà Nội với lịch sử nghìn năm văn hiến.",
    "Ngôn ngữ tiếng Việt giàu thanh điệu và có nhiều từ ghép hai âm tiết.",
    "Mô hình ngôn ngữ nhỏ cần kiến trúc gọn nhẹ như RMSNorm, RoPE và SwiGLU.",
    "Vịnh Hạ Long là di sản thiên nhiên thế giới nổi tiếng tại Quảng Ninh.",
    "<|user|>\nGiải thích ngắn gọn mạng nơ-ron nhân tạo.\n<|assistant|>\nMạng nơ-ron học biểu diễn từ dữ liệu qua lan truyền ngược.<|endoftext|>",
    "<|user|>\nThủ đô Việt Nam là đâu?\n<|assistant|>\nThủ đô của Việt Nam là thành phố Hà Nội.<|endoftext|>",
]


def _train_tiny_vi_tokenizer(save_path: Path, vocab_size: int = 256) -> object:
    """Huấn luyện tokenizer Byte-level BPE nhỏ trên câu tiếng Việt trong ``tmp_path``."""
    tokenizer = build_base_bpe_tokenizer()
    special_list = [*SPECIAL_TOKENS, "<|system|>"]
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=1,
        special_tokens=special_list,
    )
    tokenizer.train_from_iterator(_TINY_VIETNAMESE_CORPUS * 8, trainer=trainer)
    tokenizer.add_special_tokens(
        [AddedToken(tok, special=True, normalized=False) for tok in special_list]
    )
    tokenizer.save(str(save_path))
    return tokenizer


def _tiny_cfg(arch: str = "modern", *, use_sdpa: bool = True, tie_weights: bool = True) -> GPTConfig:
    """Cấu hình GPT nhỏ gọn chạy nhanh trên CPU."""
    return GPTConfig(
        vocab_size=256,
        block_size=48,
        n_layer=2,
        n_head=4,
        n_embd=32,
        dropout=0.0,
        bias=False,
        tie_weights=tie_weights,
        arch=arch,
        use_sdpa=use_sdpa,
    )


@pytest.mark.parametrize("arch", ["classic", "modern"])
def test_modern_arch_shape_causal_mask_and_sdpa_parity(arch: str) -> None:
    """Xác minh bất biến tương lai, gradient=0 ở tương lai và tương đương SDPA với tính tay."""
    torch.manual_seed(42)
    model_sdpa = GPT(_tiny_cfg(arch=arch, use_sdpa=True))
    model_manual = GPT(_tiny_cfg(arch=arch, use_sdpa=False))
    model_manual.load_state_dict(model_sdpa.state_dict())
    model_sdpa.eval()
    model_manual.eval()

    x = torch.randint(0, 256, (2, 16))
    x_mut = x.clone()
    x_mut[:, 10:] = torch.randint(0, 256, (2, 6))

    with torch.no_grad():
        logits_sdpa, _ = model_sdpa(x)
        logits_mut, _ = model_sdpa(x_mut)
        logits_man, _, attn_list = model_sdpa(x, return_attn_weights=True)
        logits_no_sdpa, _ = model_manual(x)

    assert logits_sdpa.shape == (2, 16, 256)
    # Thay đổi token từ vị trí >= 10 không làm đổi logits ở 0..9
    assert float((logits_sdpa[:, :10] - logits_mut[:, :10]).abs().max().item()) == 0.0
    # Đường SDPA khớp đường tính tay và đường fallback return_attn_weights
    assert float((logits_sdpa - logits_no_sdpa).abs().max().item()) < 1e-5
    assert float((logits_sdpa - logits_man).abs().max().item()) < 1e-5
    assert len(attn_list) == 2
    assert torch.allclose(attn_list[0].sum(dim=-1), torch.ones(2, 4, 16), atol=1e-5)

    # Kiểm tra gradient w.r.t. token tương lai == 0 tại vị trí t=5
    model_sdpa.train()
    emb = model_sdpa.wte(x).detach().clone().requires_grad_(True)
    pos_added = emb if model_sdpa.wpe is None else emb + model_sdpa.wpe(torch.arange(16))
    h = pos_added
    for blk in model_sdpa.blocks:
        h = blk(h)
    out_logits = model_sdpa.lm_head(model_sdpa.ln_f(h))
    out_logits[:, 5, :].sum().backward()
    assert emb.grad is not None
    assert float(emb.grad[:, 6:, :].abs().max().item()) == 0.0


def test_modern_20m_yaml_budget_matches_classic() -> None:
    """Kiểm tra configs/gpt_20m_modern.yaml nạp đúng và giữ ngân sách tham số ~20.4M."""
    yaml_path = Path(__file__).resolve().parents[1] / "configs" / "gpt_20m_modern.yaml"
    cfg = GPTConfig.from_yaml(yaml_path)
    assert cfg.arch == "modern"
    assert cfg.block_size == 512
    assert cfg.ffn_dim == 1024
    model = GPT(cfg)
    assert model.wpe is None
    n_params = model.count_parameters()
    assert 20_000_000 <= n_params <= 21_000_000


@pytest.mark.parametrize("arch", ["classic", "modern"])
def test_kv_cache_equivalence_classic_modern_and_chunked_prefill(arch: str) -> None:
    """Kiểm chứng KV-Cache khớp tuyệt đối với forward đầy đủ, kể cả prefill theo khúc với SDPA."""
    torch.manual_seed(7)
    model = GPT(_tiny_cfg(arch=arch, use_sdpa=True))
    model.eval()
    seq = torch.randint(0, 256, (2, 15))

    with torch.no_grad():
        full_logits, _ = model(seq)

        # 1. Prefill theo từng token
        logits_0, _, past = model(seq[:, :8], use_cache=True)
        step_logits = [logits_0]
        for pos in range(8, 15):
            step_l, _, past = model(seq[:, pos : pos + 1], past_key_values=past, use_cache=True)
            step_logits.append(step_l)
        cat_step = torch.cat(step_logits, dim=1)
        assert float((full_logits - cat_step).abs().max().item()) < 1e-4

        # 2. Chunked prefill (past_len > 0 và T > 1): bẫy is_causal=True của SDPA
        p_logits_1, _, chunk_past = model(seq[:, :6], use_cache=True)
        p_logits_2, _, chunk_past = model(seq[:, 6:11], past_key_values=chunk_past, use_cache=True)
        p_logits_3, _, _ = model(seq[:, 11:], past_key_values=chunk_past, use_cache=True)
        cat_chunk = torch.cat([p_logits_1, p_logits_2, p_logits_3], dim=1)
        assert float((full_logits - cat_chunk).abs().max().item()) < 1e-4


def test_modern_overfit_single_batch() -> None:
    """Mô hình modern (RMSNorm + RoPE + SwiGLU + SDPA) phải học thuộc 1 batch về loss < 0.05."""
    torch.manual_seed(123)
    cfg = GPTConfig(
        vocab_size=64,
        block_size=16,
        n_layer=2,
        n_head=4,
        n_embd=32,
        dropout=0.0,
        bias=False,
        arch="modern",
        use_sdpa=True,
    )
    model = GPT(cfg)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=0.0)

    x = torch.randint(4, 64, (2, 16))
    x[0, 0] = 4
    x[1, 0] = 5
    y = torch.roll(x, shifts=-1, dims=1)
    y[:, -1] = 1

    initial_loss: float | None = None
    final_loss = float("inf")
    for _ in range(150):
        opt.zero_grad(set_to_none=True)
        _, loss = model(x, targets=y)
        assert loss is not None
        if initial_loss is None:
            initial_loss = float(loss.item())
        loss.backward()
        opt.step()
        final_loss = float(loss.item())
        if final_loss < 0.02:
            break

    assert initial_loss is not None
    assert final_loss < initial_loss
    assert final_loss < 0.05


@pytest.mark.parametrize("arch", ["classic", "modern"])
def test_safetensors_save_load_weight_tying_and_security(tmp_path: Path, arch: str) -> None:
    """Xác minh save/load safetensors giữ Weight Tying, khớp logits 0.0 và chặn pickle mất an toàn."""
    torch.manual_seed(99)
    model = GPT(_tiny_cfg(arch=arch, tie_weights=True))
    model.eval()
    probe = torch.randint(0, 256, (1, 12))
    with torch.no_grad():
        ref_logits, _ = model(probe)

    out_dir = tmp_path / f"export_{arch}"
    save_pretrained(model, out_dir, extra_metadata={"arch_test": arch})
    assert (out_dir / "model.safetensors").is_file()
    assert (out_dir / "config.json").is_file()

    reloaded = load_pretrained(out_dir, map_location="cpu")
    reloaded.eval()
    assert reloaded.lm_head.weight.data_ptr() == reloaded.wte.weight.data_ptr()
    with torch.no_grad():
        got_logits, _ = reloaded(probe)
    assert float((ref_logits - got_logits).abs().max().item()) == 0.0

    # Kiểm tra CLI chuyển .pt -> safetensors và từ chối pickle không an toàn khi allow_unsafe_pickle=False
    pt_path = tmp_path / f"legacy_{arch}.pt"
    save_checkpoint_atomic(
        pt_path,
        {
            "config": model.config.to_dict(),
            "model_state_dict": model.state_dict(),
            "metadata_path": tmp_path,  # pathlib.Path kích hoạt UnpicklingError dưới weights_only=True
        },
    )
    with pytest.raises(PermissionError):
        load_gpt_from_checkpoint(pt_path, allow_unsafe_pickle=False)

    converted_dir = export_checkpoint_to_safetensors(pt_path, tmp_path / f"cli_{arch}", verify=True)
    safe_loaded = load_gpt_from_checkpoint(converted_dir, allow_unsafe_pickle=False)
    safe_loaded.eval()
    with torch.no_grad():
        conv_logits, _ = safe_loaded(probe)
    assert float((ref_logits - conv_logits).abs().max().item()) == 0.0


def test_generate_stream_parity_abort_and_vietnamese_utf8_decoder(tmp_path: Path) -> None:
    """Xác minh generate_stream khớp generate, hủy tức thì và giải mã UTF-8 không vỡ dấu tiếng Việt."""
    torch.manual_seed(11)
    model = GPT(_tiny_cfg(arch="modern"))
    model.eval()
    prompt = torch.randint(4, 200, (1, 8))

    # Parity với temperature=0.8 + top_p=0.9 cùng seed
    torch.manual_seed(2026)
    batch_out = model.generate(
        prompt, max_new_tokens=16, temperature=0.8, top_k=20, top_p=0.9, eos_token_id=1
    )
    expected_new = batch_out[0, 8:].tolist()
    if 1 in expected_new:
        expected_new = expected_new[: expected_new.index(1)]

    torch.manual_seed(2026)
    streamed = list(
        model.generate_stream(
            prompt, max_new_tokens=16, temperature=0.8, top_k=20, top_p=0.9, eos_token_id=1
        )
    )
    assert streamed == expected_new

    # Hủy giữa chừng qua stop_event
    stop_evt = threading.Event()
    collected: list[int] = []
    for tok in model.generate_stream(prompt, max_new_tokens=20, temperature=0.0, stop_event=stop_evt):
        collected.append(tok)
        if len(collected) == 3:
            stop_evt.set()
    assert len(collected) == 3

    # Kiểm tra IncrementalUTF8Decoder không phát '\ufffd' trên tokenizer thật & kịch bản cắt byte UTF-8
    tok_path = tmp_path / "tok.json"
    tokenizer = _train_tiny_vi_tokenizer(tok_path, vocab_size=256)
    sample = "Tiếng Việt: trí tuệ nhân tạo, nghệ thuật, buổi chiều Hà Nội"
    ids = tokenizer.encode(sample).ids
    dec = IncrementalUTF8Decoder(tokenizer)
    chunks: list[str] = []
    for tid in ids:
        delta = dec.push(tid)
        assert "\ufffd" not in delta
        chunks.append(delta)
    chunks.append(dec.flush())
    assert "\ufffd" not in dec.full_text
    assert "".join(chunks) == tokenizer.decode(ids, skip_special_tokens=True)

    # Giả lập byte UTF-8 bị xẻ đôi giữa hai token
    class _SplitByteTokenizerStub:
        def __init__(self) -> None:
            self._table = {10: b"tr", 11: b"\xe1\xbb", 12: b"\x87u"}

        def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
            raw = b"".join(self._table[i] for i in token_ids)
            return raw.decode("utf-8", errors="replace")

    stub_dec = IncrementalUTF8Decoder(_SplitByteTokenizerStub())
    assert stub_dec.push(10) == "tr"
    assert stub_dec.push(11) == ""  # Đệm giữ 2 byte đầu của chữ 'ệ', không phát '\ufffd'
    assert stub_dec.push(12) == "ệu"
    assert stub_dec.flush() == ""


def test_end_to_end_smoke_train_export_stream_and_fastapi_sse(tmp_path: Path) -> None:
    """Smoke test trọn vòng: dữ liệu -> train 6 bước + Golden Prompts -> export safetensors -> FastAPI SSE."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    tok_path = data_dir / "tokenizer.json"
    tokenizer = _train_tiny_vi_tokenizer(tok_path, vocab_size=256)

    rng = np.random.default_rng(42)
    for split, length in (("train.bin", 600), ("val.bin", 160), ("test.bin", 160)):
        arr = rng.integers(4, 256, size=length, dtype=np.uint16)
        arr.tofile(data_dir / split)
    (data_dir / "meta.json").write_text(
        json.dumps({"vocab_size": 256, "dtype": "uint16", "splits": {"test": {"num_chars": 500}}}),
        encoding="utf-8",
    )

    cfg_path = tmp_path / "tiny_modern.yaml"
    cfg_path.write_text(
        "vocab_size: 256\nblock_size: 32\nn_layer: 2\nn_head: 4\nn_embd: 32\narch: modern\nuse_sdpa: true\n",
        encoding="utf-8",
    )
    golden_path = tmp_path / "golden.json"
    golden_path.write_text(json.dumps(["Trí tuệ nhân tạo", "Thủ đô của Việt Nam"]), encoding="utf-8")

    out_dir = tmp_path / "ckpt"
    log_dir = tmp_path / "logs"

    summary = train_lm_entry(
        [
            "--config",
            str(cfg_path),
            "--data_dir",
            str(data_dir),
            "--out_dir",
            str(out_dir),
            "--log_dir",
            str(log_dir),
            "--run_name",
            "smoke-v2",
            "--batch_size",
            "4",
            "--grad_accum_steps",
            "1",
            "--max_steps",
            "6",
            "--eval_interval",
            "3",
            "--eval_iters",
            "2",
            "--log_interval",
            "3",
            "--save_interval",
            "3",
            "--sample_interval",
            "3",
            "--sample_max_new_tokens",
            "8",
            "--golden_prompts_file",
            str(golden_path),
            "--no_tensorboard",
            "--export_safetensors",
        ]
    )

    golden_jsonl = log_dir / "golden_samples.jsonl"
    assert golden_jsonl.is_file()
    golden_lines = [json.loads(ln) for ln in golden_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert [row["step"] for row in golden_lines] == [3, 6]
    assert "mean_rep4_greedy" in golden_lines[-1]
    assert "mean_distinct2_balanced" in golden_lines[-1]

    export_dir = Path(summary["export_dir"])
    assert (export_dir / "model.safetensors").is_file()
    assert (export_dir / "config.json").is_file()

    # Nạp bằng safetensors + chạy API FastAPI SSE
    sft_model = load_pretrained(export_dir, map_location="cpu")
    pre_model = load_pretrained(export_dir, map_location="cpu")
    engine = InferenceEngine.from_in_memory(
        {"mini-gpt-vi-sft": sft_model, "mini-gpt-vi-pretrain": pre_model},
        tokenizer=tokenizer,  # type: ignore[arg-type]
        device="cpu",
    )
    app = create_app(engine=engine, serve_static=True)

    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_models = client.get("/v1/models")
        assert r_models.status_code == 200
        assert {m["id"] for m in r_models.json()["data"]} == {
            "mini-gpt-vi-sft",
            "mini-gpt-vi-pretrain",
        }

        r_web = client.get("/")
        assert r_web.status_code == 200
        assert "Mini-GPT Tiếng Việt" in r_web.text
        assert "fonts.googleapis.com" not in r_web.text
        bundle_match = re.search(r'src=["\']\.?(/assets/[^"\']+\.js)["\']', r_web.text)
        css_match = re.search(r'href=["\']\.?(/assets/[^"\']+\.css)["\']', r_web.text)
        assert bundle_match is not None and css_match is not None
        r_js = client.get(bundle_match.group(1))
        assert r_js.status_code == 200
        assert "toggle-history" in r_js.text
        assert "dashboard.html" in r_js.text
        assert client.get(css_match.group(1)).status_code == 200
        r_dash = client.get("/dashboard.html")
        assert r_dash.status_code == 200
        assert "fonts.googleapis.com" not in r_dash.text
        assert client.get("/dashboard.js").status_code == 200
        assert client.get("/dashboard.css").status_code == 200

        # Non-stream generate
        r_gen = client.post(
            "/v1/generate",
            json={
                "model": "mini-gpt-vi-pretrain",
                "prompt": "Trí tuệ nhân tạo",
                "max_new_tokens": 6,
                "temperature": 0.0,
                "stream": False,
            },
        )
        assert r_gen.status_code == 200
        assert r_gen.json()["usage"]["completion_tokens"] >= 1

        # Stream generate SSE
        with client.stream(
            "POST",
            "/v1/generate",
            json={
                "model": "mini-gpt-vi-pretrain",
                "prompt": "Thủ đô",
                "max_new_tokens": 6,
                "temperature": 0.8,
                "stream": True,
            },
        ) as resp_gen_sse:
            assert resp_gen_sse.status_code == 200
            body_gen = "".join(resp_gen_sse.iter_text())
            assert "data: [DONE]" in body_gen

        # Chat completion (non-stream + lịch sử dài vượt block_size -> tự cắt trái)
        long_history = [
            {"role": "system", "content": "Trả lời ngắn gọn."},
            *[{"role": "user" if i % 2 == 0 else "assistant", "content": "Việt Nam Hà Nội văn hiến lịch sử."} for i in range(10)],
            {"role": "user", "content": "Thủ đô là đâu?"},
        ]
        r_chat = client.post(
            "/v1/chat/completions",
            json={
                "model": "mini-gpt-vi-sft",
                "messages": long_history,
                "max_tokens": 6,
                "temperature": 0.8,
                "stream": False,
            },
        )
        assert r_chat.status_code == 200
        chat_json = r_chat.json()
        assert chat_json["object"] == "chat.completion"
        assert chat_json["usage"]["prompt_truncated"] is True

        # Chat completion SSE stream
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "mini-gpt-vi-sft",
                "messages": [{"role": "user", "content": "Xin chào"}],
                "max_tokens": 6,
                "temperature": 0.8,
                "stream": True,
            },
        ) as resp_chat_sse:
            assert resp_chat_sse.status_code == 200
            lines = [ln for ln in resp_chat_sse.iter_lines() if ln.startswith("data:")]
            assert lines[-1] == "data: [DONE]"
            first_chunk = json.loads(lines[0].removeprefix("data:").strip())
            assert first_chunk["object"] == "chat.completion.chunk"

        # Auto-Tune endpoint (QA vs explanation vs continuation)
        at_qa = client.post("/v1/autotune", json={"prompt": "Thủ đô của Việt Nam là gì?", "mode": "auto"})
        assert at_qa.status_code == 200
        assert at_qa.json()["category"] == "qa"
        assert at_qa.json()["temperature"] == pytest.approx(0.35)

        at_exp = client.post("/v1/autotune", json={"prompt": "Giải thích khái niệm trí tuệ nhân tạo.", "mode": "auto"})
        assert at_exp.status_code == 200
        assert at_exp.json()["category"] == "explanation"

        at_cont = client.post("/v1/autotune", json={"prompt": "Hà Nội vào mùa thu", "mode": "completion"})
        assert at_cont.status_code == 200
        assert at_cont.json()["category"] == "continuation"
        assert at_cont.json()["block_prompt_ngrams"] is True

        # Chat completion với Auto-Tune + Best-of-2 reranking (non-stream & SSE)
        r_chat_at = client.post(
            "/v1/chat/completions",
            json={
                "model": "mini-gpt-vi-sft",
                "messages": [{"role": "user", "content": "Thủ đô của Việt Nam là gì?"}],
                "auto_tune": True,
                "best_of": 2,
                "stream": False,
            },
        )
        assert r_chat_at.status_code == 200
        assert r_chat_at.json()["auto_tune"]["category"] == "qa"

        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "mini-gpt-vi-sft",
                "messages": [{"role": "user", "content": "Giải thích ngắn gọn học máy."}],
                "auto_tune": True,
                "best_of": 2,
                "stream": True,
            },
        ) as resp_at_sse:
            assert resp_at_sse.status_code == 200
            at_lines = [ln for ln in resp_at_sse.iter_lines() if ln.startswith("data:")]
            assert at_lines[-1] == "data: [DONE]"
            last_chunk = json.loads(at_lines[-2].removeprefix("data:").strip())
            assert last_chunk["auto_tune"]["category"] == "explanation"

        # Inspect next tokens & ghép từng bước liên tiếp
        r_insp = client.post(
            "/v1/inspect/next-tokens",
            json={"model": "mini-gpt-vi-sft", "text": "Thủ đô", "top_n": 5, "apply_sft_template": True},
        )
        assert r_insp.status_code == 200
        insp_data = r_insp.json()
        cands = insp_data["candidates"]
        assert len(cands) == 5
        assert sum(c["probability"] for c in cands) <= 1.0 + 1e-4

        next_tid = next((c["token_id"] for c in cands if not c["is_eos"]), cands[0]["token_id"])
        r_step2 = client.post(
            "/v1/inspect/next-tokens",
            json={
                "model": "mini-gpt-vi-sft",
                "token_ids": insp_data["token_ids"],
                "append_token_id": next_tid,
                "prompt_len": insp_data["prompt_len"],
                "top_n": 5,
            },
        )
        assert r_step2.status_code == 200
        step2_data = r_step2.json()
        assert step2_data["prompt_tokens"] == insp_data["prompt_tokens"] + 1
        assert step2_data["token_ids"][-1] == next_tid
        assert step2_data["prompt_len"] == insp_data["prompt_len"]

        r_insp_raw = client.post(
            "/v1/inspect/next-tokens",
            json={
                "model": "mini-gpt-vi-sft",
                "text": "Thủ đô của Việt Nam là",
                "top_n": 5,
                "temperature": 1.0,
                "min_p": None,
                "top_k": None,
                "top_p": 1.0,
                "repetition_penalty": 1.15,
                "no_repeat_ngram_size": 3,
                "penalize_prompt": False,
                "apply_sft_template": False,
            },
        )
        assert r_insp_raw.status_code == 200
        raw_cands = r_insp_raw.json()["candidates"]
        assert len(raw_cands) == 5
        assert sum(1 for c in raw_cands if c["probability"] > 0.0) >= 2

        # Unknown model -> 404
        r_404 = client.post(
            "/v1/generate",
            json={"model": "khong-ton-tai", "prompt": "Xin chào", "max_new_tokens": 4},
        )
        assert r_404.status_code == 404
        assert EOS_TOKEN_ID == 1


def test_autotune_explanation_profile_and_filler_scoring() -> None:
    """Xác minh cấu hình explanation mới và điểm phạt cho câu mẫu Alpaca/dấu nháy lỗi."""
    prompt = "Giải thích ngắn gọn khái niệm mạng nơ-ron nhân tạo."
    prof = recommend_autotune(prompt, mode="chat")
    assert prof.category == "explanation"
    assert prof.temperature == pytest.approx(0.65)
    assert prof.min_p == pytest.approx(0.06)
    assert prof.top_k == 50
    assert prof.repetition_penalty == pytest.approx(1.22)

    clean_answer = (
        "Mạng nơ-ron nhân tạo là mô hình học máy mô phỏng các nút kết nối để học biểu diễn từ dữ liệu."
    )
    filler_answer = (
        "Để giải thích ngắn gọn về các vấn đề và giao tiếp, bạn có thể sử dụng phương thức "
        "`mắc-ron nhân tạo để truyền đạt thông tin chi tiết về các sự kiện hoặc dự án."
    )
    clean_score = score_candidate(prompt, clean_answer, stopped_by_eos=True, category="explanation")
    filler_score = score_candidate(prompt, filler_answer, stopped_by_eos=True, category="explanation")
    assert clean_score > filler_score


def test_docker_tasks_fingerprint_experiment_summary_and_init_skip(tmp_path: Path) -> None:
    """Xác minh fingerprint ổn định, tổng hợp bảng results/ và fast-path bỏ qua init-models."""
    repo_root = Path(__file__).resolve().parents[1]
    fp1 = compute_code_fingerprint(repo_root)
    fp2 = compute_code_fingerprint(repo_root)
    assert len(fp1) == 16
    assert fp1 == fp2

    summary = collect_experiment_summary(repo_root)
    assert summary["experiment_log_rows"] == 44
    assert len(summary["baselines_vs_gpt"]) == 4
    assert len(summary["scaling_law_8pt"]) == 8
    assert len(summary["ablation_3seed"]) == 4
    assert summary["scaling_fit_backbone_k3"]["r2"] > 0.99

    sft_dir = tmp_path / "export_sft"
    pre_dir = tmp_path / "export_pretrain"
    sft_dir.mkdir(parents=True)
    pre_dir.mkdir(parents=True)
    for target in (
        sft_dir / "model.safetensors",
        sft_dir / "config.json",
        sft_dir / "tokenizer.json",
        pre_dir / "model.safetensors",
        pre_dir / "config.json",
    ):
        target.write_text("cached", encoding="utf-8")
    (tmp_path / ".ready.json").write_text(json.dumps({"status": "ready"}), encoding="utf-8")

    res = init_models(repo_id="unused/repo", models_dir=tmp_path, force_export=False)
    assert res["status"] == "ready"
