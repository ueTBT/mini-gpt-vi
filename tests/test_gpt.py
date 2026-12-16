"""Bộ kiểm thử đơn vị (CPU) cho kiến trúc Mini-GPT trong ``src/models/gpt.py``.

Kiểm chứng toàn diện mặt nạ nhân quả (causal mask & không rò rỉ gradient tương lai),
loss khởi tạo ``ln(vocab_size)``, khả năng overfit 1 batch nhỏ, weight tying & đếm
tham số trên 5 cấu hình YAML (3M–27M), hợp đồng SFT ``ignore_index=-100``, và các chế
độ sinh chuỗi ``generate`` (greedy, temperature, top-k, top-p, eos_token_id).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.gpt import GPT, GPTConfig, load_gpt_from_checkpoint


def _make_tiny_config(**overrides: object) -> GPTConfig:
    """Tạo cấu hình GPT thu gọn chạy nhanh và tất định trên CPU."""
    defaults: dict[str, object] = {
        "vocab_size": 64,
        "block_size": 16,
        "n_layer": 2,
        "n_head": 2,
        "n_embd": 32,
        "dropout": 0.0,
        "bias": False,
    }
    defaults.update(overrides)
    return GPTConfig(**defaults)  # type: ignore[arg-type]


def test_causal_mask() -> None:
    """Kiểm chứng tính nhân quả: bất biến tương lai, gradient=0 ở vị trí > t và causal_mask."""
    torch.manual_seed(42)
    config = _make_tiny_config(dropout=0.1)
    model = GPT(config)
    model.eval()

    batch_size, seq_len, split_t = 2, 16, 7
    x1 = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    x2 = x1.clone()
    x2[:, split_t + 1 :] = (x2[:, split_t + 1 :] + 1) % config.vocab_size

    # 1. Bất biến lan truyền xuôi: thay đổi token ở [t+1..T-1] không đổi logits[:, :t+1, :]
    with torch.no_grad():
        logits1, _ = model(x1)
        logits2, _ = model(x2)

    assert torch.allclose(
        logits1[:, : split_t + 1, :],
        logits2[:, : split_t + 1, :],
        atol=1e-6,
        rtol=1e-6,
    ), "Logits tại các vị trí <= t bị thay đổi bởi token tương lai > t!"
    assert not torch.allclose(
        logits1[:, split_t + 1 :, :],
        logits2[:, split_t + 1 :, :],
        atol=1e-4,
    ), "Logits ở các vị trí > t phải khác nhau khi token tương lai thay đổi."

    # 2. Không rò rỉ gradient tương lai: loss tại vị trí t cho gradient = 0 trên embedding > t
    targets_t = torch.full((batch_size, seq_len), -100, dtype=torch.long)
    targets_t[:, split_t] = torch.randint(0, config.vocab_size, (batch_size,))

    captured: dict[str, torch.Tensor] = {}

    def _capture_emb_hook(
        _module: torch.nn.Module,
        _inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        output.retain_grad()
        captured["emb"] = output

    hook_handle = model.drop.register_forward_hook(_capture_emb_hook)
    try:
        model.zero_grad(set_to_none=True)
        _, loss_t = model(x1, targets=targets_t)
        assert loss_t is not None
        loss_t.backward()

        emb_grad = captured["emb"].grad
        assert emb_grad is not None
        assert torch.equal(
            emb_grad[:, split_t + 1 :, :],
            torch.zeros_like(emb_grad[:, split_t + 1 :, :]),
        ), "Phát hiện rò rỉ gradient về các vị trí token tương lai > t!"
        assert emb_grad[:, : split_t + 1, :].abs().sum().item() > 0.0
    finally:
        hook_handle.remove()

    with torch.no_grad():
        _, loss_t_x2 = model(x2, targets=targets_t)
    assert loss_t_x2 is not None
    assert torch.allclose(loss_t.detach(), loss_t_x2, atol=1e-6, rtol=1e-6)

    # 3. Kiểm tra buffer causal_mask tam giác dưới và return_attn_weights=True
    expected_mask = torch.tril(
        torch.ones(config.block_size, config.block_size)
    ).view(1, 1, config.block_size, config.block_size)
    for block in model.blocks:
        assert torch.equal(block.attn.causal_mask, expected_mask)

    with torch.no_grad():
        _, _, attn_weights = model(x1, return_attn_weights=True)

    assert isinstance(attn_weights, list)
    assert len(attn_weights) == config.n_layer
    upper_tri = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1)
    for layer_weights in attn_weights:
        assert layer_weights.shape == (batch_size, config.n_head, seq_len, seq_len)
        assert torch.equal(
            layer_weights[:, :, upper_tri],
            torch.zeros_like(layer_weights[:, :, upper_tri]),
        ), "Xác suất attention phía trên đường chéo chính phải bằng 0 tuyệt đối!"
        assert torch.all(layer_weights >= 0.0)
        assert torch.allclose(
            layer_weights.sum(dim=-1),
            torch.ones(batch_size, config.n_head, seq_len),
            atol=1e-6,
        )


def test_init_loss() -> None:
    """Kiểm chứng cross-entropy khởi tạo với vocab=16384 nằm quanh ln(16384) (~9.7041)."""
    torch.manual_seed(42)
    config = GPTConfig(
        vocab_size=16384,
        block_size=32,
        n_layer=2,
        n_head=2,
        n_embd=64,
        dropout=0.0,
        bias=False,
    )
    model = GPT(config)
    model.eval()

    idx = torch.randint(0, config.vocab_size, (4, 32))
    targets = torch.randint(0, config.vocab_size, (4, 32))

    with torch.no_grad():
        logits, loss = model(idx, targets=targets)

    expected_loss = math.log(16384)
    assert logits.shape == (4, 32, 16384)
    assert loss is not None and torch.isfinite(loss)
    assert abs(loss.item() - expected_loss) < 0.15, (
        f"Init loss {loss.item():.4f} lệch quá xa ln(16384)={expected_loss:.4f}"
    )


def test_overfit_single_batch() -> None:
    """Kiểm chứng khả năng học thuộc (overfit) 1 batch nhỏ cố định xuống loss < 0.05."""
    torch.manual_seed(42)
    config = _make_tiny_config(vocab_size=64, block_size=16, dropout=0.0)
    model = GPT(config)
    model.train()

    idx = torch.randint(0, config.vocab_size, (2, 16))
    targets = torch.randint(0, config.vocab_size, (2, 16))
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=0.0)

    initial_loss: float | None = None
    final_loss = float("inf")
    for _ in range(150):
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(idx, targets=targets)
        assert loss is not None
        if initial_loss is None:
            initial_loss = loss.item()
        loss.backward()
        optimizer.step()
        final_loss = loss.item()
        if final_loss < 0.02:
            break

    assert initial_loss is not None
    assert final_loss < initial_loss
    assert final_loss < 0.05, f"Model không overfit được batch đơn: loss={final_loss:.4f}"


def test_param_count() -> None:
    """Kiểm chứng Weight Tying và count_parameters() không đếm trùng lm_head.weight."""
    config = _make_tiny_config(vocab_size=128, block_size=32)
    model = GPT(config)

    # Weight tying bắt buộc giữa wte và lm_head
    assert model.lm_head.weight is model.wte.weight
    assert model.lm_head.weight.data_ptr() == model.wte.weight.data_ptr()

    seen_ptrs: set[int] = set()
    manual_unique = 0
    for param in model.parameters():
        ptr = param.data_ptr()
        if ptr not in seen_ptrs:
            seen_ptrs.add(ptr)
            manual_unique += param.numel()

    total_with_duplicates = sum(
        p.numel() for _, p in model.named_parameters(remove_duplicate=False)
    )
    assert model.count_parameters(non_embedding=False) == manual_unique
    assert model.count_parameters(non_embedding=False) == (
        total_with_duplicates - model.lm_head.weight.numel()
    )
    assert model.count_parameters(non_embedding=True) == (
        manual_unique - model.wpe.weight.numel()
    )


@pytest.mark.parametrize(
    ("yaml_name", "min_params", "max_params", "n_layer", "n_head", "n_embd"),
    [
        ("gpt_1_3m.yaml", 1_250_000, 1_280_000, 4, 2, 64),
        ("gpt_3m.yaml", 2_850_000, 2_980_000, 4, 4, 128),
        ("gpt_6m.yaml", 5_800_000, 5_920_000, 6, 6, 192),
        ("gpt_10m.yaml", 10_500_000, 10_620_000, 8, 8, 256),
        ("gpt_14m.yaml", 13_680_000, 13_730_000, 12, 8, 256),
        ("gpt_20m.yaml", 20_500_000, 20_620_000, 8, 6, 384),
        ("gpt_27m.yaml", 27_580_000, 27_700_000, 12, 6, 384),
        ("gpt_46m.yaml", 46_250_000, 46_320_000, 12, 8, 512),
    ],
)
def test_param_count_yaml_configs(
    yaml_name: str,
    min_params: int,
    max_params: int,
    n_layer: int,
    n_head: int,
    n_embd: int,
) -> None:
    """Kiểm chứng nạp các file YAML Scaling Law (1.3M–46M), khởi tạo GPT và khớp khoảng tham số."""
    config = GPTConfig.from_yaml(CONFIGS_DIR / yaml_name)
    assert config.vocab_size == 16384
    assert config.block_size == 256
    assert config.n_layer == n_layer
    assert config.n_head == n_head
    assert config.n_embd == n_embd

    model = GPT(config)
    assert model.lm_head.weight is model.wte.weight

    total_params = model.count_parameters(non_embedding=False)
    non_emb_params = model.count_parameters(non_embedding=True)
    assert min_params <= total_params <= max_params, (
        f"{yaml_name}: total_params={total_params:,} ngoài khoảng [{min_params:,}, {max_params:,}]"
    )
    assert non_emb_params == total_params - model.wpe.weight.numel()


def test_sft_ignore_index() -> None:
    """Kiểm chứng hợp đồng SFT với Thành viên A: bỏ qua token prompt gán nhãn -100."""
    torch.manual_seed(42)
    config = _make_tiny_config(vocab_size=64, block_size=16, dropout=0.0)
    model = GPT(config)
    model.eval()

    batch_size, seq_len = 2, 10
    idx = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    targets = torch.full((batch_size, seq_len), -100, dtype=torch.long)
    targets[0, 4:] = torch.randint(0, config.vocab_size, (seq_len - 4,))
    targets[1, 7:] = torch.randint(0, config.vocab_size, (seq_len - 7,))

    model.zero_grad(set_to_none=True)
    logits, loss = model(idx, targets=targets)
    assert loss is not None and torch.isfinite(loss)

    # So khớp loss với phép cắt thủ công chỉ giữ các vị trí != -100
    flat_logits = logits.view(-1, config.vocab_size)
    flat_targets = targets.view(-1)
    valid_mask = flat_targets != -100
    manual_loss = F.cross_entropy(flat_logits[valid_mask], flat_targets[valid_mask])
    assert torch.allclose(loss, manual_loss, atol=1e-6, rtol=1e-6)

    # Xác minh gradient trên logits tại vị trí prompt (-100) bằng 0 tuyệt đối
    logits.retain_grad()
    loss.backward()
    assert logits.grad is not None
    assert torch.equal(
        logits.grad[targets == -100],
        torch.zeros_like(logits.grad[targets == -100]),
    )
    assert logits.grad[targets != -100].abs().sum().item() > 0.0

    # Một mẫu trong batch toàn -100, mẫu còn lại có answer hợp lệ -> loss vẫn hữu hạn
    partial_targets = torch.full((batch_size, seq_len), -100, dtype=torch.long)
    partial_targets[0, 5:] = targets[0, 5:]
    with torch.no_grad():
        partial_logits, partial_loss = model(idx, targets=partial_targets)
    expected_partial = F.cross_entropy(
        partial_logits[0, 5:, :],
        partial_targets[0, 5:],
    )
    assert partial_loss is not None and torch.isfinite(partial_loss)
    assert torch.allclose(partial_loss, expected_partial, atol=1e-6, rtol=1e-6)

    # Trường hợp biên toàn bộ batch đều là -100 (chuẩn F.cross_entropy trả về NaN)
    all_ignored = torch.full((batch_size, seq_len), -100, dtype=torch.long)
    with torch.no_grad():
        _, all_ignored_loss = model(idx, targets=all_ignored)
    assert all_ignored_loss is not None
    assert torch.isnan(all_ignored_loss)


def test_generate_sampling() -> None:
    """Kiểm chứng generate(): giữ mode train/eval, cắt block_size, greedy, temp, top-k, top-p, eos."""
    torch.manual_seed(42)
    config = _make_tiny_config(vocab_size=64, block_size=12, dropout=0.1)
    model = GPT(config)

    prompt = torch.randint(0, config.vocab_size, (2, 5))

    # 1. Bảo toàn chế độ self.training (train / eval) kể cả max_new_tokens=0
    model.train()
    out_zero = model.generate(prompt, max_new_tokens=0)
    assert model.training is True
    assert torch.equal(out_zero, prompt)
    assert out_zero is not prompt

    _ = model.generate(prompt, max_new_tokens=3, temperature=0.0)
    assert model.training is True

    model.eval()
    _ = model.generate(prompt, max_new_tokens=3, temperature=0.0)
    assert model.training is False

    # 2. Tự cắt ngữ cảnh khi T > block_size
    long_prompt = torch.randint(0, config.vocab_size, (2, config.block_size + 5))
    out_long = model.generate(long_prompt, max_new_tokens=4, temperature=0.0)
    assert out_long.shape == (2, config.block_size + 5 + 4)
    assert torch.equal(out_long[:, : long_prompt.size(1)], long_prompt)

    # 3. Greedy decoding (temperature=0.0): tất định và khớp argmax từng bước
    greedy_1 = model.generate(prompt, max_new_tokens=5, temperature=0.0)
    greedy_2 = model.generate(prompt, max_new_tokens=5, temperature=0.0)
    assert torch.equal(greedy_1, greedy_2)
    with torch.no_grad():
        step_logits, _ = model(prompt)
    expected_first = torch.argmax(step_logits[:, -1, :], dim=-1)
    assert torch.equal(greedy_1[:, prompt.size(1)], expected_first)

    # 4. Temperature scaling (thấp & cao) cho token hợp lệ trong [0, vocab_size)
    torch.manual_seed(7)
    out_low_t = model.generate(prompt, max_new_tokens=4, temperature=0.2)
    torch.manual_seed(7)
    out_high_t = model.generate(prompt, max_new_tokens=4, temperature=1.5)
    for out_t in (out_low_t, out_high_t):
        assert out_t.shape == (2, prompt.size(1) + 4)
        assert torch.all((out_t >= 0) & (out_t < config.vocab_size))

    # 5. Top-k chỉ cho phép chọn token thuộc k logit cao nhất
    single_prompt = prompt[:1]
    with torch.no_grad():
        logits_single, _ = model(single_prompt)
    next_logits = logits_single[0, -1, :]
    top_k = 5
    allowed_topk = set(torch.topk(next_logits, k=top_k).indices.tolist())

    torch.manual_seed(123)
    batch_copies = single_prompt.repeat(24, 1)
    out_topk = model.generate(
        batch_copies, max_new_tokens=1, temperature=1.0, top_k=top_k
    )
    sampled_topk = out_topk[:, -1].tolist()
    assert set(sampled_topk).issubset(allowed_topk), (
        f"Top-k={top_k} sinh ra token ngoài tập ứng viên: {set(sampled_topk) - allowed_topk}"
    )

    # 6. Top-p=1.0 không lỗi và Top-p=0.8 chỉ chọn trong tập nucleus nhỏ nhất
    out_p1 = model.generate(single_prompt, max_new_tokens=4, temperature=1.0, top_p=1.0)
    assert out_p1.shape == (1, single_prompt.size(1) + 4)

    sorted_probs, sorted_indices = torch.sort(
        F.softmax(next_logits, dim=-1), descending=True
    )
    cum_probs = torch.cumsum(sorted_probs, dim=-1)
    keep_mask = torch.ones_like(cum_probs, dtype=torch.bool)
    keep_mask[1:] = cum_probs[:-1] <= 0.8
    allowed_topp = set(sorted_indices[keep_mask].tolist())

    torch.manual_seed(456)
    out_p08 = model.generate(
        batch_copies, max_new_tokens=1, temperature=1.0, top_p=0.8
    )
    sampled_topp = out_p08[:, -1].tolist()
    assert set(sampled_topp).issubset(allowed_topp), (
        f"Top-p=0.8 sinh ra token ngoài nucleus: {set(sampled_topp) - allowed_topp}"
    )

    # 6b. Kết hợp đồng thời top_k + top_p (đúng cấu hình lưới sampling)
    out_combined = model.generate(
        prompt, max_new_tokens=4, temperature=0.8, top_k=8, top_p=0.9
    )
    assert out_combined.shape == (2, prompt.size(1) + 4)
    assert torch.all((out_combined >= 0) & (out_combined < config.vocab_size))

    # 7. Dừng sớm khi sinh ra eos_token_id
    eos_id = int(expected_first[0].item())
    out_eos = model.generate(
        single_prompt, max_new_tokens=10, temperature=0.0, eos_token_id=eos_id
    )
    assert out_eos.shape == (1, single_prompt.size(1) + 1)
    assert int(out_eos[0, -1].item()) == eos_id


def test_gpt_config_and_validation(tmp_path: Path) -> None:
    """Kiểm tra kiểm soát lỗi tham số GPTConfig, nạp YAML lồng khóa và kiểm tra biên."""
    with pytest.raises(ValueError, match="chia hết"):
        GPTConfig(n_embd=30, n_head=4)

    with pytest.raises(ValueError, match="dropout"):
        GPTConfig(dropout=1.5)

    with pytest.raises(FileNotFoundError):
        GPTConfig.from_yaml(tmp_path / "missing.yaml")

    nested_yaml = tmp_path / "nested.yaml"
    nested_yaml.write_text(
        "model_name: custom\nmodel:\n  vocab_size: 100\n  block_size: 16\n"
        "  n_layer: 2\n  n_head: 2\n  n_embd: 32\n  extra_key: ignored\n",
        encoding="utf-8",
    )
    cfg = GPTConfig.from_yaml(nested_yaml)
    assert cfg.vocab_size == 100
    assert cfg.to_dict()["n_embd"] == 32

    model = GPT(cfg)
    with pytest.raises(ValueError, match="2 chiều"):
        model(torch.tensor([1, 2, 3]))
    with pytest.raises(ValueError, match="block_size"):
        model(torch.randint(0, 100, (1, cfg.block_size + 1)))
    with pytest.raises(ValueError, match="top_p"):
        model.generate(torch.randint(0, 100, (1, 4)), max_new_tokens=1, top_p=0.0)


def test_ablation_config_flags() -> None:
    """Kiểm chứng 3 cờ Micro-Ablation: norm_style, tie_weights và scale_residual_init."""
    with pytest.raises(ValueError, match="norm_style"):
        _make_tiny_config(norm_style="invalid")

    torch.manual_seed(42)
    cfg_pre = _make_tiny_config(norm_style="pre", tie_weights=True, scale_residual_init=True)
    model_pre = GPT(cfg_pre)
    model_pre.eval()

    torch.manual_seed(42)
    cfg_post = _make_tiny_config(norm_style="post", tie_weights=True, scale_residual_init=True)
    model_post = GPT(cfg_post)
    model_post.eval()

    x1 = torch.randint(0, cfg_post.vocab_size, (2, 12))
    x2 = x1.clone()
    x2[:, 6:] = (x2[:, 6:] + 3) % cfg_post.vocab_size
    targets = torch.randint(0, cfg_post.vocab_size, (2, 12))

    # Post-LN vẫn phải bảo toàn tính nhân quả và cho phép backward bình thường
    logits_post1, loss_post, attn_post = model_post(x1, targets=targets, return_attn_weights=True)
    assert loss_post is not None and torch.isfinite(loss_post)
    loss_post.backward()
    with torch.no_grad():
        logits_post2, _ = model_post(x2)
        logits_pre1, _ = model_pre(x1)
    assert torch.allclose(logits_post1[:, :6, :].detach(), logits_post2[:, :6, :], atol=1e-6)
    assert not torch.allclose(logits_post1.detach(), logits_pre1, atol=1e-4)
    upper_tri = torch.triu(torch.ones(12, 12, dtype=torch.bool), diagonal=1)
    assert torch.equal(attn_post[0][:, :, upper_tri], torch.zeros_like(attn_post[0][:, :, upper_tri]))

    # Tắt tie_weights tăng số tham số đúng bằng vocab_size * n_embd
    cfg_untied = _make_tiny_config(tie_weights=False)
    model_untied = GPT(cfg_untied)
    assert model_untied.lm_head.weight is not model_untied.wte.weight
    assert model_untied.count_parameters() == (
        model_pre.count_parameters() + cfg_untied.vocab_size * cfg_untied.n_embd
    )

    # Tắt scale_residual_init giữ std khởi tạo lớp c_proj ở ~0.02 thay vì 0.02 / sqrt(2L)
    cfg_unscaled = _make_tiny_config(
        vocab_size=256, n_layer=8, n_head=4, n_embd=128, scale_residual_init=False
    )
    cfg_scaled = _make_tiny_config(
        vocab_size=256, n_layer=8, n_head=4, n_embd=128, scale_residual_init=True
    )
    torch.manual_seed(7)
    m_unscaled = GPT(cfg_unscaled)
    torch.manual_seed(7)
    m_scaled = GPT(cfg_scaled)
    std_unscaled = m_unscaled.blocks[0].attn.c_proj.weight.std().item()
    std_scaled = m_scaled.blocks[0].attn.c_proj.weight.std().item()
    assert std_unscaled > std_scaled * 2.5


def test_kv_cache_equivalence() -> None:
    """Kiểm chứng KV-Cache khớp tuyệt đối với không cache cả trong lẫn ngoài block_size."""
    torch.manual_seed(42)
    config = _make_tiny_config(vocab_size=64, block_size=12, n_layer=3, n_head=2, n_embd=32, dropout=0.0)
    model = GPT(config)
    model.eval()

    # 1. Đối chiếu logits từng bước forward(..., past_key_values=..., use_cache=True)
    seq = torch.randint(0, config.vocab_size, (2, 9))
    with torch.no_grad():
        full_logits, _ = model(seq)
        prefill_logits, _, cache = model(seq[:, :5], use_cache=True)
        assert torch.allclose(full_logits[:, :5, :], prefill_logits, atol=1e-5, rtol=1e-5)
        for pos_idx in range(5, seq.size(1)):
            step_logits, _, cache = model(
                seq[:, pos_idx : pos_idx + 1], past_key_values=cache, use_cache=True
            )
            assert torch.allclose(
                full_logits[:, pos_idx : pos_idx + 1, :], step_logits, atol=1e-5, rtol=1e-5
            )

    # 2. Sinh trong phạm vi block_size (5 + 6 = 11 <= 12)
    prompt_short = torch.randint(0, config.vocab_size, (2, 5))
    out_cached_short = model.generate(prompt_short, max_new_tokens=6, temperature=0.0, use_cache=True)
    out_nocache_short = model.generate(prompt_short, max_new_tokens=6, temperature=0.0, use_cache=False)
    assert torch.equal(out_cached_short, out_nocache_short)

    # 3. Sinh vượt ranh giới block_size (5 + 12 = 17 > 12 -> kích hoạt chuyển cửa sổ trượt)
    out_cached_cross = model.generate(prompt_short, max_new_tokens=12, temperature=0.0, use_cache=True)
    out_nocache_cross = model.generate(prompt_short, max_new_tokens=12, temperature=0.0, use_cache=False)
    assert torch.equal(out_cached_cross, out_nocache_cross)

    # 4. Prompt ban đầu dài >= block_size
    prompt_long = torch.randint(0, config.vocab_size, (2, config.block_size))
    out_cached_long = model.generate(prompt_long, max_new_tokens=5, temperature=0.0, use_cache=True)
    out_nocache_long = model.generate(prompt_long, max_new_tokens=5, temperature=0.0, use_cache=False)
    assert torch.equal(out_cached_long, out_nocache_long)

    # 5. Kiểm tra lỗi truyền past_key_values sai số tầng
    with pytest.raises(ValueError, match="tầng"):
        model(seq[:, :1], past_key_values=cache[:1], use_cache=True)


def test_predict_next_token_probs() -> None:
    """Kiểm chứng predict_next_token_probs() cho Tab trực quan phân phối xác suất Demo."""
    torch.manual_seed(42)
    config = _make_tiny_config(vocab_size=64, block_size=12, dropout=0.1)
    model = GPT(config)
    prompt = torch.randint(0, config.vocab_size, (2, 15))  # Dài hơn block_size để test cắt ngữ cảnh

    model.train()
    top_probs, top_indices = model.predict_next_token_probs(
        prompt, temperature=0.8, top_k=12, top_p=0.9, top_n=10
    )
    assert model.training is True
    assert top_probs.shape == (2, 10)
    assert top_indices.shape == (2, 10)
    assert torch.all(top_probs[:, :-1] >= top_probs[:, 1:])
    assert torch.all(top_probs >= 0.0)
    assert torch.all(top_probs.sum(dim=-1) <= 1.0 + 1e-5)

    # Greedy (temperature=0.0) dồn xác suất 1.0 vào ứng viên đầu tiên
    greedy_probs, greedy_indices = model.predict_next_token_probs(prompt, temperature=0.0, top_n=5)
    assert torch.allclose(greedy_probs[:, 0], torch.ones(2))
    assert torch.allclose(greedy_probs[:, 1:], torch.zeros(2, 4))
    assert torch.equal(
        greedy_indices[:, 0],
        model.generate(prompt, max_new_tokens=1, temperature=0.0)[:, -1],
    )


def test_load_gpt_from_checkpoint_for_sft(tmp_path: Path) -> None:
    """Kiểm chứng load_gpt_from_checkpoint tương thích trực tiếp với hợp đồng SFT của A."""
    torch.manual_seed(42)
    cfg = _make_tiny_config(vocab_size=64, block_size=16, n_layer=2, n_head=4, n_embd=128, dropout=0.0)
    src_model = GPT(cfg)
    src_model.eval()
    sample_idx = torch.randint(0, cfg.vocab_size, (2, 8))
    with torch.no_grad():
        expected_logits, _ = src_model(sample_idx)

    # Case 1: Checkpoint Pre-train của B kèm vỏ module._orig_mod.
    prefixed_sd = {f"module._orig_mod.{k}": v for k, v in src_model.state_dict().items()}
    ckpt_b = tmp_path / "ckpt_best.pt"
    torch.save({"config": cfg.to_dict(), "model_state_dict": prefixed_sd}, ckpt_b)

    loaded_b = load_gpt_from_checkpoint(checkpoint_path=ckpt_b, map_location=torch.device("cpu"))
    loaded_b.eval()
    assert loaded_b.config == cfg
    with torch.no_grad():
        logits_b, _ = loaded_b(sample_idx)
    assert torch.allclose(logits_b, expected_logits, atol=1e-6, rtol=1e-6)

    # Case 2: Checkpoint SFT resume của A (model_config chỉ lưu model_import -> tự suy luận config)
    ckpt_sft = tmp_path / "ckpt_sft_last.pt"
    torch.save(
        {
            "model_config": {"model_import": "src.models.gpt:load_gpt_from_checkpoint"},
            "model_state_dict": src_model.state_dict(),
        },
        ckpt_sft,
    )
    loaded_sft = load_gpt_from_checkpoint(
        checkpoint_path=ckpt_sft, map_location=torch.device("cpu")
    )
    loaded_sft.eval()
    assert loaded_sft.config.n_layer == 2
    assert loaded_sft.config.n_head == 4
    assert loaded_sft.config.n_embd == 128
    with torch.no_grad():
        logits_sft, _ = loaded_sft(sample_idx)
    assert torch.allclose(logits_sft, expected_logits, atol=1e-6, rtol=1e-6)

    # Case 3: Đường dẫn không tồn tại phải ném FileNotFoundError
    with pytest.raises(FileNotFoundError, match="Không tìm thấy checkpoint"):
        load_gpt_from_checkpoint(checkpoint_path=tmp_path / "missing.pt")


def test_repetition_penalty_in_generate_and_probs() -> None:
    """Kiểm chứng CTRL repetition_penalty trên _apply_repetition_penalty, probs và generate."""
    # 1. Công thức CTRL trực tiếp với logit dương/âm và token chưa xuất hiện
    logits = torch.tensor([[2.0, -2.0, 3.5]], dtype=torch.float32)
    seen = torch.tensor([[0, 1, 0]], dtype=torch.long)
    unchanged = GPT._apply_repetition_penalty(logits, seen, repetition_penalty=1.0)
    assert torch.equal(unchanged, logits)

    penalized = GPT._apply_repetition_penalty(logits, seen, repetition_penalty=2.0)
    assert math.isclose(float(penalized[0, 0]), 1.0, abs_tol=1e-6)
    assert math.isclose(float(penalized[0, 1]), -4.0, abs_tol=1e-6)
    assert math.isclose(float(penalized[0, 2]), 3.5, abs_tol=1e-6)

    # 2. Thiết lập mô hình nhỏ tất định trên CPU
    torch.manual_seed(42)
    config = _make_tiny_config(vocab_size=32, block_size=10, dropout=0.0)
    model = GPT(config)
    model.eval()
    prompt = torch.randint(0, config.vocab_size, (2, 5))

    # repetition_penalty=1.0 khớp tuyệt đối hành vi mặc định
    assert torch.equal(
        model.generate(prompt, max_new_tokens=6, temperature=0.0),
        model.generate(prompt, max_new_tokens=6, temperature=0.0, repetition_penalty=1.0),
    )
    p_def, i_def = model.predict_next_token_probs(prompt, temperature=0.8, top_n=8)
    p_one, i_one = model.predict_next_token_probs(
        prompt, temperature=0.8, top_n=8, repetition_penalty=1.0
    )
    assert torch.allclose(p_def, p_one, atol=1e-6)
    assert torch.equal(i_def, i_one)

    # 3. repetition_penalty > 1.0 làm giảm tổng khối lượng xác suất trên tập token đã xuất hiện
    single_prompt = prompt[:1]
    base_probs, base_ids = model.predict_next_token_probs(
        single_prompt, temperature=1.0, top_n=config.vocab_size
    )
    pen_probs, pen_ids = model.predict_next_token_probs(
        single_prompt, temperature=1.0, top_n=config.vocab_size, repetition_penalty=1.5
    )
    seen_set = set(single_prompt[0].tolist())
    base_map = {int(tid): float(pr) for tid, pr in zip(base_ids[0].tolist(), base_probs[0].tolist(), strict=True)}
    pen_map = {int(tid): float(pr) for tid, pr in zip(pen_ids[0].tolist(), pen_probs[0].tolist(), strict=True)}
    base_seen_mass = sum(base_map[tok_id] for tok_id in seen_set)
    pen_seen_mass = sum(pen_map[tok_id] for tok_id in seen_set)
    assert pen_seen_mass < base_seen_mass

    # 4. Tương đương KV-Cache khi bật repetition_penalty cả trong lẫn ngoài block_size
    out_cached = model.generate(
        prompt, max_new_tokens=8, temperature=0.0, use_cache=True, repetition_penalty=1.25
    )
    out_nocache = model.generate(
        prompt, max_new_tokens=8, temperature=0.0, use_cache=False, repetition_penalty=1.25
    )
    assert torch.equal(out_cached, out_nocache)

    _, top1_rp = model.predict_next_token_probs(
        prompt, temperature=0.0, top_n=1, repetition_penalty=1.25
    )
    assert torch.equal(out_cached[:, prompt.size(1)], top1_rp[:, 0])

    # 5. Tham số không hợp lệ phải ném ValueError
    with pytest.raises(ValueError, match="repetition_penalty"):
        model.generate(prompt, max_new_tokens=1, repetition_penalty=0.0)
    with pytest.raises(ValueError, match="repetition_penalty"):
        model.predict_next_token_probs(prompt, repetition_penalty=float("nan"))


def test_decoding_enhancements_prompt_exempt_ngram_min_p_and_batch_eos() -> None:
    """Kiểm chứng penalize_prompt=False, no_repeat_ngram_size, min_p và giữ EOS theo batch."""
    torch.manual_seed(7)
    config = _make_tiny_config(vocab_size=32, block_size=16, dropout=0.0)
    model = GPT(config)
    model.eval()
    prompt = torch.randint(0, config.vocab_size, (2, 6))

    # 1. penalize_prompt=False không phạt từ trong prompt ở bước 0 (khớp logit gốc không phạt)
    _, unpenalized_step0 = model.predict_next_token_probs(
        prompt, temperature=0.0, top_n=1, repetition_penalty=1.0
    )
    out_gen_only = model.generate(
        prompt,
        max_new_tokens=6,
        temperature=0.0,
        use_cache=True,
        repetition_penalty=1.5,
        penalize_prompt=False,
    )
    out_gen_only_nocache = model.generate(
        prompt,
        max_new_tokens=6,
        temperature=0.0,
        use_cache=False,
        repetition_penalty=1.5,
        penalize_prompt=False,
    )
    assert torch.equal(out_gen_only[:, prompt.size(1)], unpenalized_step0[:, 0])
    assert torch.equal(out_gen_only, out_gen_only_nocache)

    # 2. no_repeat_ngram_size chặn lặp N-gram trên phần mới sinh và giữ tương đương KV-Cache
    for ng in (2, 3):
        out_ng_cache = model.generate(
            prompt,
            max_new_tokens=14,
            temperature=0.0,
            use_cache=True,
            no_repeat_ngram_size=ng,
        )
        out_ng_nocache = model.generate(
            prompt,
            max_new_tokens=14,
            temperature=0.0,
            use_cache=False,
            no_repeat_ngram_size=ng,
        )
        assert torch.equal(out_ng_cache, out_ng_nocache)
        for row_idx in range(out_ng_cache.size(0)):
            gen_seq = out_ng_cache[row_idx, prompt.size(1) :].tolist()
            ngrams = [tuple(gen_seq[i : i + ng]) for i in range(len(gen_seq) - ng + 1)]
            assert len(ngrams) == len(set(ngrams))

    # 3. min_p lọc đuôi xác suất thấp, luôn giữ Top-1 và khớp predict_next_token_probs
    probs_minp, _ids_minp = model.predict_next_token_probs(
        prompt, temperature=0.8, top_n=config.vocab_size, min_p=0.5
    )
    assert torch.allclose(probs_minp.sum(dim=-1), torch.ones(2), atol=1e-5)
    assert torch.all(probs_minp[:, 0] > 0.0)
    assert int((probs_minp[0] > 0.0).sum().item()) <= config.vocab_size

    torch.manual_seed(123)
    out_minp_cache = model.generate(
        prompt, max_new_tokens=6, temperature=0.8, min_p=0.2, use_cache=True
    )
    torch.manual_seed(123)
    out_minp_nocache = model.generate(
        prompt, max_new_tokens=6, temperature=0.8, min_p=0.2, use_cache=False
    )
    assert torch.equal(out_minp_cache, out_minp_nocache)

    # Kiểm tra đầu vào không hợp lệ cho min_p và no_repeat_ngram_size
    with pytest.raises(ValueError, match="min_p"):
        model.generate(prompt, max_new_tokens=1, min_p=1.2)
    with pytest.raises(ValueError, match="min_p"):
        model.predict_next_token_probs(prompt, min_p=-0.1)
    with pytest.raises(ValueError, match="no_repeat_ngram_size"):
        model.generate(prompt, max_new_tokens=1, no_repeat_ngram_size=-1)

    # 4. Batch > 1 với EOS: dòng đã chạm EOS giữ nguyên eos_token_id thay vì sinh token rác
    class _FixedBatchEOSGPT(GPT):
        def forward(self, idx, targets=None, past_key_values=None, use_cache=False):  # type: ignore[override]
            batch, seq_len = idx.shape
            step_logits = torch.zeros(
                (batch, 1 if use_cache and past_key_values is not None else seq_len, self.config.vocab_size),
                dtype=torch.float32,
                device=idx.device,
            )
            # Dòng 0 luôn chọn token 1 (EOS) ở mọi bước; dòng 1 chọn token 2 trước, rồi mới chọn EOS (1)
            step_logits[0, -1, 1] = 10.0
            if int(idx[1, -1].item()) == 2:
                step_logits[1, -1, 1] = 10.0
            else:
                step_logits[1, -1, 2] = 10.0
            new_cache = [(torch.zeros(1), torch.zeros(1))] if use_cache else None
            return (step_logits, None, new_cache) if use_cache else (step_logits, None)

    stub = _FixedBatchEOSGPT(config)
    batch_prompt = torch.tensor([[4, 5], [4, 5]], dtype=torch.long)
    batch_out = stub.generate(
        batch_prompt, max_new_tokens=5, temperature=0.0, eos_token_id=1, use_cache=False
    )
    assert batch_out[0, 2:].tolist() == [1, 1]
    assert batch_out[1, 2:].tolist() == [2, 1]


def test_step_stats_parity_and_prompt_boundary_ngram_blocking() -> None:
    """Kiểm chứng return_step_stats khớp predict_next_token_probs và block_prompt_ngrams chặn lặp ranh giới prompt."""
    torch.manual_seed(11)
    config = _make_tiny_config(vocab_size=32, block_size=16, dropout=0.0)
    model = GPT(config)
    model.eval()

    prompt = torch.tensor([[2, 5, 7, 9, 11]], dtype=torch.long)

    # 1. return_step_stats=True trên cả sampling và greedy khớp xác suất predict_next_token_probs
    torch.manual_seed(99)
    gen_res = model.generate(
        prompt,
        max_new_tokens=5,
        temperature=0.75,
        top_k=12,
        top_p=0.9,
        min_p=0.05,
        repetition_penalty=1.15,
        no_repeat_ngram_size=3,
        penalize_prompt=False,
        block_prompt_ngrams=True,
        use_cache=True,
        return_step_stats=True,
    )
    assert isinstance(gen_res, tuple)
    out_s, stats_s = gen_res
    assert len(stats_s) == 5

    torch.manual_seed(99)
    out_nocache, stats_nocache = model.generate(
        prompt,
        max_new_tokens=5,
        temperature=0.75,
        top_k=12,
        top_p=0.9,
        min_p=0.05,
        repetition_penalty=1.15,
        no_repeat_ngram_size=3,
        penalize_prompt=False,
        block_prompt_ngrams=True,
        use_cache=False,
        return_step_stats=True,
    )
    assert torch.equal(out_s, out_nocache)
    assert len(stats_s) == len(stats_nocache)
    for st_c, st_nc in zip(stats_s, stats_nocache, strict=True):
        assert int(st_c["step"]) == int(st_nc["step"])
        assert int(st_c["chosen_id"]) == int(st_nc["chosen_id"])
        assert int(st_c["top1_id"]) == int(st_nc["top1_id"])
        assert math.isclose(float(st_c["chosen_prob"]), float(st_nc["chosen_prob"]), abs_tol=1e-5)
        assert math.isclose(float(st_c["top1_prob"]), float(st_nc["top1_prob"]), abs_tol=1e-5)

    prompt_len = prompt.size(1)
    for idx_step, st in enumerate(stats_s):
        cur_prefix = out_s[:, : prompt_len + idx_step]
        probs_ref, ids_ref = model.predict_next_token_probs(
            cur_prefix,
            temperature=0.75,
            top_k=12,
            top_p=0.9,
            min_p=0.05,
            top_n=config.vocab_size,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
            penalize_prompt=False,
            prompt_len=prompt_len,
            block_prompt_ngrams=True,
        )
        prob_map = {
            int(tid): float(pr)
            for tid, pr in zip(ids_ref[0].tolist(), probs_ref[0].tolist(), strict=True)
        }
        assert int(st["top1_id"]) == int(ids_ref[0, 0].item())
        assert math.isclose(float(st["top1_prob"]), float(probs_ref[0, 0].item()), abs_tol=1e-5)
        assert math.isclose(float(st["chosen_prob"]), prob_map[int(st["chosen_id"])], abs_tol=1e-5)

    # 2. block_prompt_ngrams=True chặn lặp cụm 3-gram xuất hiện trong prompt
    class _RepeatPromptTailGPT(GPT):
        def forward(self, idx, targets=None, past_key_values=None, use_cache=False):  # type: ignore[override]
            batch, seq_len = idx.shape
            logits = torch.zeros((batch, seq_len, self.config.vocab_size), device=idx.device)
            # Khi 2 token cuối là [5, 7], luôn ưu tiên cao nhất cho 9 để lặp [5, 7, 9]
            if idx[0, -2:].tolist() == [5, 7]:
                logits[:, -1, 9] = 10.0
                logits[:, -1, 10] = 5.0
            else:
                logits[:, -1, 5] = 10.0
            new_cache = [(torch.zeros(1), torch.zeros(1))] if use_cache else None
            return (logits, None, new_cache) if use_cache else (logits, None)

    ng_stub = _RepeatPromptTailGPT(config)
    tail_prompt = torch.tensor([[5, 7, 9, 5, 7]], dtype=torch.long)
    blocked_out = ng_stub.generate(
        tail_prompt,
        max_new_tokens=1,
        temperature=0.0,
        no_repeat_ngram_size=3,
        block_prompt_ngrams=True,
        use_cache=False,
    )
    assert int(blocked_out[0, -1].item()) == 10

    unblocked_probs, unblocked_ids = ng_stub.predict_next_token_probs(
        tail_prompt,
        temperature=0.0,
        top_n=2,
        no_repeat_ngram_size=3,
        prompt_len=tail_prompt.size(1),
        block_prompt_ngrams=True,
    )
    assert int(unblocked_ids[0, 0].item()) == 10
    assert math.isclose(float(unblocked_probs[0, 0].item()), 1.0, abs_tol=1e-5)


