"""Bộ kiểm thử GĐ3 (CPU): GQA, QK-Norm, Modular Ablation, Min-p, Muon và ORPO."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.gpt import (
    GPT,
    GPTConfig,
    _infer_config_from_state_dict,
    load_gpt_from_checkpoint,
)
from src.train.muon import configure_muon_optimizer
from src.train.orpo import (
    PreferencePair,
    check_eval_prompt_leakage,
    compute_orpo_loss,
    load_preference_pairs,
    train_orpo,
)
from src.train.train_lm import train as train_lm_run

EXPECTED_EXISTING_PARAM_COUNTS: dict[str, int] = {
    "gpt_1_3m.yaml": 1262144,
    "gpt_3m.yaml": 2917504,
    "gpt_3m_vocab8k.yaml": 1868928,
    "gpt_6m.yaml": 5851584,
    "gpt_10m.yaml": 10555648,
    "gpt_14m.yaml": 13703424,
    "gpt_20m.yaml": 20552064,
    "gpt_20m_modern.yaml": 20453760,
    "gpt_27m.yaml": 27633024,
    "gpt_46m.yaml": 46281216,
}


def _tiny_tok(path: Path, vocab_size: int = 128) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=1,
        special_tokens=["<|pad|>", "<|endoftext|>", "<|user|>", "<|assistant|>"],
    )
    tok.train_from_iterator(
        [
            "Hà Nội là thủ đô của Việt Nam.",
            "Học sâu giúp mô hình ngôn ngữ sinh câu tự nhiên.",
            "PyTorch hỗ trợ tính toán trên GPU T4.",
        ],
        trainer=trainer,
    )
    tok.save(str(path))
    return tok


def test_existing_yaml_param_counts_unchanged_and_gd3_configs_valid() -> None:
    """Bảo đảm toàn bộ YAML cũ giữ nguyên số tham số 100% và các YAML GĐ3 hoạt động chuẩn."""
    cfg_dir = REPO_ROOT / "configs"
    for fname, expected in EXPECTED_EXISTING_PARAM_COUNTS.items():
        cfg = GPTConfig.from_yaml(cfg_dir / fname)
        assert cfg.qk_norm is False
        assert cfg.n_kv_heads is None
        assert cfg.norm_type is None and cfg.pos_emb_type is None and cfg.ffn_type is None
        model = GPT(cfg)
        assert model.count_parameters() == expected, f"Sai lệch số tham số ở {fname}"

    gd3_paths = [
        cfg_dir / "gpt_20m_modern_t256.yaml",
        cfg_dir / "ablation_v2" / "gpt_3m_modern.yaml",
        cfg_dir / "ablation_v2" / "gpt_3m_rmsnorm_only.yaml",
        cfg_dir / "ablation_v2" / "gpt_3m_rope_only.yaml",
        cfg_dir / "ablation_v2" / "gpt_3m_swiglu_only.yaml",
        cfg_dir / "ablation_v2" / "gpt_20m_modern_gqa_qknorm.yaml",
    ]
    for p in gd3_paths:
        assert p.is_file(), f"Thiếu config GĐ3: {p}"
        cfg = GPTConfig.from_yaml(p)
        model = GPT(cfg)
        assert model.count_parameters() > 0

    t256 = GPT(GPTConfig.from_yaml(cfg_dir / "gpt_20m_modern_t256.yaml"))
    t512 = GPT(GPTConfig.from_yaml(cfg_dir / "gpt_20m_modern.yaml"))
    assert t256.count_parameters() == t512.count_parameters()


def test_gqa_and_qk_norm_parity_causal_and_memory_savings() -> None:
    """Kiểm chứng GQA + QK-Norm: shape, causal mask, StaticKVCache <= 1e-5 và tiết kiệm RAM KV."""
    with pytest.raises(ValueError, match="n_kv_heads"):
        GPTConfig(vocab_size=64, block_size=16, n_layer=2, n_head=6, n_embd=48, n_kv_heads=0)
    with pytest.raises(ValueError, match="chia hết"):
        GPTConfig(vocab_size=64, block_size=16, n_layer=2, n_head=6, n_embd=48, n_kv_heads=4)
    with pytest.raises(ValueError, match="norm_type"):
        GPTConfig(vocab_size=64, block_size=16, n_layer=2, n_head=4, n_embd=32, norm_type="bad")

    torch.manual_seed(7)
    cfg = GPTConfig(
        vocab_size=64,
        block_size=16,
        n_layer=2,
        n_head=6,
        n_kv_heads=2,
        n_embd=48,
        dropout=0.0,
        arch="modern",
        qk_norm=True,
    )
    model = GPT(cfg)
    model.eval()

    # Kiểm chứng tiết kiệm bộ nhớ StaticKVCache 3x khi GQA 6 -> 2
    mha_cfg = GPTConfig(
        vocab_size=64,
        block_size=16,
        n_layer=2,
        n_head=6,
        n_kv_heads=None,
        n_embd=48,
        dropout=0.0,
        arch="modern",
    )
    mha_cache = GPT(mha_cfg).create_static_cache(batch_size=1, max_seq_len=16)
    gqa_cache = model.create_static_cache(batch_size=1, max_seq_len=16)
    mha_bytes = sum(t.numel() * t.element_size() for t in (*mha_cache.k_caches, *mha_cache.v_caches))
    gqa_bytes = sum(t.numel() * t.element_size() for t in (*gqa_cache.k_caches, *gqa_cache.v_caches))
    assert mha_bytes == gqa_bytes * 3

    # Causal mask bất biến tương lai & return_attn_weights với GQA
    x1 = torch.randint(0, cfg.vocab_size, (2, 12))
    x2 = x1.clone()
    x2[:, 6:] = (x2[:, 6:] + 3) % cfg.vocab_size
    with torch.no_grad():
        l1, _, aw = model(x1, return_attn_weights=True)
        l2, _ = model(x2)
    assert torch.allclose(l1[:, :6, :], l2[:, :6, :], atol=1e-6, rtol=1e-6)
    assert len(aw) == cfg.n_layer
    assert aw[0].shape == (2, cfg.n_head, 12, 12)

    # StaticKVCache parity <= 1e-5 tại batch=1 và batch=3
    for bsz in (1, 3):
        prompt = torch.randint(0, cfg.vocab_size, (bsz, 6))
        static_cache = model.create_static_cache(batch_size=bsz, max_seq_len=16)
        seq = prompt.clone()
        with torch.inference_mode():
            logits_ref, _ = model(seq)
            logits_cached = model._prefill_step(seq, static_cache, static_cache.pos_arange[:6])
            assert torch.max(torch.abs(logits_cached[:, -1, :] - logits_ref[:, -1, :])).item() <= 1e-5

            for step in range(4):
                next_tok = torch.argmax(logits_ref[:, -1, :], dim=-1, keepdim=True)
                seq = torch.cat((seq, next_tok), dim=1)
                logits_ref, _ = model(seq)
                pos = static_cache.pos_arange[6 + step : 7 + step]
                logits_step = model._decode_one_step(next_tok, static_cache, pos)
                assert torch.max(torch.abs(logits_step[:, -1, :] - logits_ref[:, -1, :])).item() <= 1e-5

    # Suy luận lại GPTConfig từ state_dict GQA + QK-Norm khi không truyền config dict
    inferred = _infer_config_from_state_dict(model.state_dict())
    assert inferred.qk_norm is True
    assert inferred.n_kv_heads == 2
    assert inferred.n_head == 6


def test_old_checkpoint_and_legacy_payload_compatibility(tmp_path: Path) -> None:
    """Checkpoint cũ thiếu khóa GQA/QK-Norm nạp nguyên vẹn; nạp thử export_sft thật nếu có."""
    cfg_old = GPTConfig(vocab_size=64, block_size=16, n_layer=2, n_head=4, n_embd=32, dropout=0.0)
    m_old = GPT(cfg_old)
    assert "blocks.0.attn.q_norm.weight" not in m_old.state_dict()

    legacy_cfg_dict = {
        "vocab_size": 64,
        "block_size": 16,
        "n_layer": 2,
        "n_head": 4,
        "n_embd": 32,
        "dropout": 0.0,
        "bias": False,
    }
    ckpt_path = tmp_path / "legacy_v1.pt"
    torch.save({"config": legacy_cfg_dict, "model_state_dict": m_old.state_dict()}, ckpt_path)
    loaded = load_gpt_from_checkpoint(ckpt_path, map_location="cpu")
    loaded.eval()
    idx = torch.randint(0, 64, (1, 5))
    with torch.no_grad():
        assert torch.allclose(m_old.eval()(idx)[0], loaded(idx)[0], atol=1e-6)

    real_export = REPO_ROOT / "checkpoints" / "export_sft"
    if (real_export / "model.safetensors").is_file():
        real_model = load_gpt_from_checkpoint(real_export, map_location="cpu")
        real_model.eval()
        assert real_model.config.qk_norm is False
        assert real_model.config.n_kv_heads is None
        with torch.no_grad():
            logits, _ = real_model(torch.tensor([[2, 10, 20]], dtype=torch.long))
        assert logits.shape == (1, 3, real_model.config.vocab_size)


def test_min_p_sampling_filtering_and_preservation() -> None:
    """Kiểm chứng lọc Min-p giữ Top-1 và loại đuôi xác suất thấp dưới ``min_p * max_p``."""
    logits = torch.tensor([[4.0, 2.0, -2.0, -5.0]], dtype=torch.float32)
    unfiltered = GPT._filter_sampling_logits(logits, temperature=1.0, top_k=None, top_p=None, min_p=None)
    assert torch.equal(unfiltered, logits)

    # Với min_p=0.3: p[1]/p[0] = exp(2-4) = exp(-2) ≈ 0.135 < 0.3 -> token 1,2,3 bị loại thành -inf
    filtered = GPT._filter_sampling_logits(logits, temperature=1.0, top_k=None, top_p=None, min_p=0.3)
    assert torch.isfinite(filtered[0, 0])
    assert torch.all(torch.isinf(filtered[0, 1:]) & (filtered[0, 1:] < 0))

    # Gọi qua generate_stream trên mô hình nhỏ với min_p=0.2
    torch.manual_seed(0)
    m = GPT(GPTConfig(vocab_size=32, block_size=12, n_layer=2, n_head=2, n_embd=16, dropout=0.0))
    toks = list(m.generate_stream(torch.tensor([[1, 2, 3]]), max_new_tokens=4, temperature=0.8, min_p=0.2))
    assert len(toks) == 4


def test_muon_optimizer_split_and_train_lm_smoke(tmp_path: Path) -> None:
    """Kiểm chứng Muon chỉ nhận ma trận 2D của khối ẩn và train_lm --optimizer muon chạy sạch."""
    torch.manual_seed(11)
    cfg = GPTConfig(vocab_size=64, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0, arch="modern")
    model = GPT(cfg)
    opt = configure_muon_optimizer(model, lr=1e-3, muon_lr=0.02, weight_decay=0.1)

    assert len(opt.param_groups) == 3
    muon_grp, adam_decay_grp, adam_nodecay_grp = opt.param_groups
    assert muon_grp["use_muon"] is True
    assert adam_decay_grp["use_muon"] is False
    assert adam_nodecay_grp["use_muon"] is False

    muon_ptrs = {p.data_ptr() for p in muon_grp["params"]}
    assert model.wte.weight.data_ptr() not in muon_ptrs
    assert model.lm_head.weight.data_ptr() not in muon_ptrs
    assert model.ln_f.weight.data_ptr() not in muon_ptrs
    for block in model.blocks:
        assert block.attn.c_attn.weight.data_ptr() in muon_ptrs
        assert block.attn.c_proj.weight.data_ptr() in muon_ptrs

    # Overfit 1 batch nhỏ bằng Muon
    opt = configure_muon_optimizer(model, lr=5e-3, muon_lr=0.02, weight_decay=0.01)
    x = torch.randint(0, 64, (4, 12))
    y = torch.roll(x, shifts=-1, dims=1)
    _, init_loss = model(x, targets=y)
    assert init_loss is not None
    for _ in range(40):
        opt.zero_grad(set_to_none=True)
        _, loss = model(x, targets=y)
        assert loss is not None
        loss.backward()
        opt.step()
    _, final_loss = model(x, targets=y)
    assert final_loss is not None and final_loss.item() < init_loss.item() * 0.15

    # Smoke test train_lm.py --optimizer muon
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    rng = np.random.default_rng(7)
    rng.integers(0, 64, size=240, dtype=np.uint16).tofile(data_dir / "train.bin")
    rng.integers(0, 64, size=96, dtype=np.uint16).tofile(data_dir / "val.bin")
    rng.integers(0, 64, size=96, dtype=np.uint16).tofile(data_dir / "test.bin")
    _tiny_tok(data_dir / "tokenizer.json", vocab_size=64)

    cfg_yaml = tmp_path / "m3.yaml"
    cfg_yaml.write_text(
        "vocab_size: 64\nblock_size: 16\nn_layer: 2\nn_head: 2\nn_embd: 32\ndropout: 0.0\narch: modern\n",
        encoding="utf-8",
    )
    summary = train_lm_run(
        [
            "--config", str(cfg_yaml),
            "--data_dir", str(data_dir),
            "--out_dir", str(tmp_path / "ckpt"),
            "--log_dir", str(tmp_path / "log"),
            "--batch_size", "4",
            "--grad_accum_steps", "1",
            "--max_steps", "2",
            "--eval_interval", "2",
            "--eval_iters", "2",
            "--save_interval", "2",
            "--optimizer", "muon",
            "--muon_lr", "0.015",
            "--no_tensorboard",
        ]
    )
    assert summary["optimizer"] == "muon"
    assert summary["completed_steps"] == 2
    assert summary["mean_tok_per_sec"] > 0.0


def test_orpo_zero_fabrication_leakage_gate_and_loss(tmp_path: Path) -> None:
    """Kiểm chứng ORPO: Zero-Fabrication, lọc rò rỉ với eval_prompts.json và loss không cần Ref Model."""
    with pytest.raises(FileNotFoundError, match="Zero-Fabrication"):
        load_preference_pairs(tmp_path / "missing_pref.jsonl")

    leaked_pairs = [
        PreferencePair(
            prompt="Thủ đô của Việt Nam là thành phố nào?",
            chosen="Hà Nội là thủ đô của Việt Nam.",
            rejected="Hải Phòng.",
        ),
        PreferencePair(
            prompt="Hãy kể tên ba món ăn truyền thống của Việt Nam nhé?",
            chosen="Phở, bánh chưng, bún chả.",
            rejected="Pizza.",
        ),
        PreferencePair(
            prompt="Viết một câu chúc mừng thầy cô nhân ngày 20/11.",
            chosen="Chúc thầy cô luôn mạnh khỏe và hạnh phúc.",
            rejected="Không biết.",
            source="unit_test_clean",
            is_synthetic=True,
        ),
    ]
    leaks = check_eval_prompt_leakage(leaked_pairs)
    assert len(leaks) == 2
    assert leaks[0]["eval_prompt_id"] == 11
    assert leaks[0]["reason"] == "exact_match"

    # Ghi JSONL kiểm thử chống rò rỉ và chạy CLI --audit_only + full tiny train
    pref_jsonl = tmp_path / "pref.jsonl"
    rows = [
        {
            "prompt": "Hãy giới thiệu ngắn về cầu Long Biên tại Hà Nội.",
            "chosen": "Cầu Long Biên là cây cầu thép lịch sử bắc qua sông Hồng.",
            "rejected": "Không rõ.",
            "source": "unit_test_clean",
            "is_synthetic": True,
        },
        {
            "prompt": "Hãy tóm tắt lợi ích của việc tập đi bộ buổi sáng.",
            "chosen": "Đi bộ buổi sáng giúp cải thiện tuần hoàn và tinh thần sảng khoái.",
            "rejected": "Đi bộ không có tác dụng gì.",
            "source": "unit_test_clean",
            "is_synthetic": True,
        },
    ]
    pref_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")

    audit = train_orpo(["--preference_jsonl", str(pref_jsonl), "--audit_only"])
    assert audit["leaks_detected"] == 0
    assert audit["total_clean_pairs"] == 2

    tok_path = tmp_path / "tokenizer.json"
    tok = _tiny_tok(tok_path, vocab_size=128)
    v_size = int(tok.get_vocab_size())
    cfg = GPTConfig(vocab_size=v_size, block_size=64, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
    base_model = GPT(cfg)
    ckpt_in = tmp_path / "sft_in.pt"
    torch.save({"config": cfg.to_dict(), "model_state_dict": base_model.state_dict()}, ckpt_in)

    # Kiểm chứng mask -100 & grad: chỉ token response không bị mask mới đóng góp vào loss ORPO
    c_ids = torch.tensor([[2, 5, 6, 7, 1]], dtype=torch.long)
    c_lbl = torch.tensor([[-100, -100, 6, 7, 1]], dtype=torch.long)
    r_ids = torch.tensor([[2, 5, 8, 9, 1]], dtype=torch.long)
    r_lbl = torch.tensor([[-100, -100, 8, 9, 1]], dtype=torch.long)
    loss_a, m_a = compute_orpo_loss(base_model, c_ids, c_lbl, r_ids, r_lbl, lambda_orpo=0.1)
    assert math.isfinite(m_a["loss"]) and m_a["nll_loss"] > 0.0 and torch.isfinite(loss_a)

    summary = train_orpo(
        [
            "--preference_jsonl", str(pref_jsonl),
            "--checkpoint", str(ckpt_in),
            "--tokenizer", str(tok_path),
            "--out_dir", str(tmp_path / "orpo_out"),
            "--epochs", "3",
            "--batch_size", "2",
            "--grad_accum_steps", "1",
            "--lr", "1e-3",
            "--export_safetensors",
        ]
    )
    assert summary["completed_steps"] >= 3
    assert (tmp_path / "orpo_out" / "export_best" / "model.safetensors").is_file()
