"""Bộ kiểm thử đơn vị (CPU) cho ứng dụng Demo Gradio 3 Tab trong ``app.py``.

Kiểm chứng Data Gate chống bịa nguồn (``FileNotFoundError`` khi thiếu tokenizer hoặc
checkpoint Pre-train; giữ ``sft_model = None`` khi thiếu SFT của Thành viên A),
tính tất định theo seed, bọc prompt khuôn SFT, phân phối Top-N token tiếp theo,
trích xuất bản đồ nhiệt Attention kèm xử lý biên và khởi tạo giao diện ``gr.Blocks``.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import gradio as gr
import matplotlib.figure
import matplotlib.pyplot as plt
import pytest
import torch
from tokenizers import (
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    trainers,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import app as demo_app
from src.models.gpt import GPT, GPTConfig


def _create_tiny_bpe_tokenizer(tokenizer_path: Path, vocab_size: int = 320) -> Tokenizer:
    """Tạo BPE Tokenizer thu gọn trong ``tmp_path`` hỗ trợ 4 special token chuẩn."""
    corpus = [
        "Trí tuệ nhân tạo đang thay đổi cách con người làm việc.",
        "Thủ đô của Việt Nam là thành phố nào?",
        "Các bạn sinh viên tình nguyện vẫn có mặt từ sớm để hỗ trợ thí sinh.",
        "Ngày xửa ngày xưa, ở một ngôi làng nhỏ ven sông có người nông dân chăm chỉ.",
        "Học máy và mạng nơ-ron giúp mô hình ngôn ngữ sinh văn bản tự nhiên hơn.",
    ]
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=1,
        special_tokens=["<|pad|>", "<|endoftext|>", "<|user|>", "<|assistant|>"],
    )
    tok.train_from_iterator(corpus, trainer=trainer)
    tok.save(str(tokenizer_path))
    return tok


def _save_tiny_checkpoint(
    ckpt_path: Path,
    vocab_size: int,
    block_size: int = 32,
    seed: int = 123,
) -> GPTConfig:
    """Lưu checkpoint GPT thu gọn trên ``tmp_path`` với ``model_state_dict`` sạch."""
    torch.manual_seed(seed)
    cfg = GPTConfig(
        vocab_size=vocab_size,
        block_size=block_size,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
        bias=False,
    )
    model = GPT(cfg)
    torch.save(
        {
            "config": cfg.to_dict(),
            "model_state_dict": model.state_dict(),
            "step": 25,
            "tokens_seen": 2048,
            "train_loss": 5.1,
            "val_loss": 4.9,
        },
        ckpt_path,
    )
    return cfg


def _build_tiny_engine_fixtures(
    base_dir: Path,
    with_sft: bool = False,
) -> tuple[Path, Path, Path | None]:
    """Chuẩn bị tokenizer và 1 hoặc 2 checkpoint GPT thu gọn khác trọng số nhau."""
    tok_path = base_dir / "tokenizer.json"
    tok = _create_tiny_bpe_tokenizer(tok_path)
    vocab_size = int(tok.get_vocab_size())

    pre_ckpt = base_dir / "pretrain_ckpt.pt"
    _save_tiny_checkpoint(pre_ckpt, vocab_size=vocab_size, block_size=32, seed=11)

    sft_ckpt: Path | None = None
    if with_sft:
        sft_ckpt = base_dir / "sft_ckpt.pt"
        _save_tiny_checkpoint(sft_ckpt, vocab_size=vocab_size, block_size=32, seed=99)

    return pre_ckpt, tok_path, sft_ckpt


def test_data_gate_missing_files_raises(tmp_path: Path) -> None:
    """Kiểm chứng Data Gate ném FileNotFoundError khi thiếu tokenizer, pretrain hoặc SFT chỉ định."""
    pre_ckpt, tok_path, _ = _build_tiny_engine_fixtures(tmp_path, with_sft=False)

    with pytest.raises(FileNotFoundError, match="tokenizer"):
        demo_app.DemoEngine.from_paths(
            pretrain_ckpt=pre_ckpt,
            tokenizer_path=tmp_path / "missing_tokenizer.json",
            device_arg="cpu",
        )

    with pytest.raises(FileNotFoundError, match="Pre-train"):
        demo_app.DemoEngine.from_paths(
            pretrain_ckpt=tmp_path / "missing_pretrain.pt",
            tokenizer_path=tok_path,
            device_arg="cpu",
        )

    with pytest.raises(FileNotFoundError, match="Sau SFT"):
        demo_app.DemoEngine.from_paths(
            pretrain_ckpt=pre_ckpt,
            tokenizer_path=tok_path,
            sft_ckpt=tmp_path / "missing_sft.pt",
            device_arg="cpu",
        )


def test_sft_missing_never_fabricates_weights(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kiểm chứng khi chưa có ckpt_sft_best.pt thật thì sft_model=None và chế độ SFT báo chờ."""
    monkeypatch.setattr(
        demo_app,
        "_candidate_sft_paths",
        lambda _explicit=None: (False, [tmp_path / "absent_sft.pt"]),
    )
    pre_ckpt, tok_path, _ = _build_tiny_engine_fixtures(tmp_path, with_sft=False)

    engine = demo_app.DemoEngine.from_paths(
        pretrain_ckpt=pre_ckpt,
        tokenizer_path=tok_path,
        sft_ckpt=None,
        device_arg="cpu",
    )
    assert engine.sft_model is None
    assert "Đang chờ `ckpt_sft_best.pt`" in engine.status_markdown()

    pre_res, sft_res = engine.compare_models(
        mode=demo_app.MODE_BOTH,
        prompt="Ngày xửa ngày xưa, ở một ngôi làng nhỏ",
        max_new_tokens=8,
        temperature=0.8,
        top_k=0,
        top_p=0.9,
        seed=42,
    )
    assert pre_res is not None and pre_res.available is True
    assert pre_res.num_generated_tokens > 0
    assert sft_res is not None and sft_res.available is False
    assert sft_res.generated_text == ""
    assert "ckpt_sft_best.pt" in sft_res.status_message

    with pytest.raises(FileNotFoundError, match="Sau SFT"):
        engine.analyze_next_token(
            model_kind=demo_app.MODE_SFT,
            prompt="Thủ đô của Việt Nam là",
        )


def test_generation_deterministic_and_sft_template(tmp_path: Path) -> None:
    """Kiểm chứng sinh văn bản tất định theo seed, nạp SFT thật và bọc prompt chuẩn A."""
    pre_ckpt, tok_path, sft_ckpt = _build_tiny_engine_fixtures(tmp_path, with_sft=True)
    assert sft_ckpt is not None

    engine = demo_app.DemoEngine.from_paths(
        pretrain_ckpt=pre_ckpt,
        tokenizer_path=tok_path,
        sft_ckpt=None,
        device_arg="cpu",
    )
    ok, load_msg = engine.reload_sft_checkpoint(local_path=str(sft_ckpt))
    assert ok is True
    assert "Đã nạp thành công" in load_msg
    assert engine.sft_model is not None

    run1 = engine.generate_single(
        model_kind="pretrain",
        prompt="Trí tuệ nhân tạo đang thay đổi",
        max_new_tokens=10,
        temperature=0.8,
        top_k=20,
        top_p=0.9,
        seed=42,
    )
    run2 = engine.generate_single(
        model_kind="pretrain",
        prompt="Trí tuệ nhân tạo đang thay đổi",
        max_new_tokens=10,
        temperature=0.8,
        top_k=20,
        top_p=0.9,
        seed=42,
    )
    assert run1.generated_text == run2.generated_text
    assert 0.0 <= run1.distinct_1 <= 1.0
    assert 0.0 <= run1.distinct_2 <= 1.0
    assert 0.0 <= run1.rep_4 <= 1.0

    pre_cmp, sft_cmp = engine.compare_models(
        mode=demo_app.MODE_BOTH,
        prompt="Thủ đô của Việt Nam là thành phố nào?",
        max_new_tokens=8,
        temperature=0.0,
        seed=42,
        apply_sft_template=True,
    )
    assert pre_cmp is not None and sft_cmp is not None
    assert pre_cmp.available and sft_cmp.available
    assert "<|user|>" not in pre_cmp.formatted_input
    assert sft_cmp.formatted_input.startswith("<|user|>\n")
    assert sft_cmp.formatted_input.endswith("\n<|assistant|>\n")


def test_next_token_probs_and_plot(tmp_path: Path) -> None:
    """Kiểm chứng Top-N token tiếp theo cho cả sampling và greedy T=0.0."""
    pre_ckpt, tok_path, _ = _build_tiny_engine_fixtures(tmp_path, with_sft=False)
    engine = demo_app.DemoEngine.from_paths(
        pretrain_ckpt=pre_ckpt,
        tokenizer_path=tok_path,
        device_arg="cpu",
    )

    res_sample = engine.analyze_next_token(
        model_kind="pretrain",
        prompt="Trí tuệ nhân tạo đang",
        temperature=0.8,
        top_k=0,
        top_p=0.9,
        top_n=10,
    )
    try:
        assert isinstance(res_sample.figure, matplotlib.figure.Figure)
        assert len(res_sample.rows) == 10
        probs = [float(r[3]) for r in res_sample.rows]
        assert probs == sorted(probs, reverse=True)
        assert all(0.0 <= p <= 100.0 for p in probs)
        assert "Top-10" in res_sample.summary_markdown
        assert res_sample.next_prompt_text.startswith("Trí tuệ nhân tạo đang")
    finally:
        plt.close(res_sample.figure)

    res_greedy = engine.analyze_next_token(
        model_kind="pretrain",
        prompt="Trí tuệ nhân tạo đang",
        temperature=0.0,
        top_n=5,
    )
    try:
        assert len(res_greedy.rows) == 5
        assert math.isclose(float(res_greedy.rows[0][3]), 100.0, abs_tol=1e-2)
        assert math.isclose(float(res_greedy.rows[1][3]), 0.0, abs_tol=1e-2)
    finally:
        plt.close(res_greedy.figure)


def test_attention_heatmap_and_head_stats(tmp_path: Path) -> None:
    """Kiểm chứng bản đồ nhiệt Attention, chỉ số định lượng và kẹp chỉ số layer/head biên."""
    pre_ckpt, tok_path, _ = _build_tiny_engine_fixtures(tmp_path, with_sft=False)
    engine = demo_app.DemoEngine.from_paths(
        pretrain_ckpt=pre_ckpt,
        tokenizer_path=tok_path,
        device_arg="cpu",
    )

    # Kẹp an toàn khi layer/head vượt quá mô hình thu gọn và cắt hiển thị với max_display_tokens nhỏ
    long_sentence = " ".join(["Trí tuệ nhân tạo tiếng Việt"] * 12)
    attn_res = engine.analyze_attention(
        model_kind="pretrain",
        text=long_sentence,
        layer_idx=99,
        head_idx=99,
        max_display_tokens=10,
    )
    try:
        assert isinstance(attn_res.figure, matplotlib.figure.Figure)
        assert "Head `L1·H1`" in attn_res.head_summary_markdown
        assert len(attn_res.token_labels) <= engine.pretrain_model.config.block_size
        assert set(attn_res.head_metrics.keys()) == {
            "prev_token_score",
            "long_range_score",
            "bos_anchor_score",
            "self_token_score",
            "entropy",
        }
        assert all(0.0 <= v <= 1.0 + 1e-5 for v in attn_res.head_metrics.values())
    finally:
        plt.close(attn_res.figure)


def test_build_demo_creates_gradio_blocks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kiểm chứng build_demo dựng trọn vẹn gr.Blocks 3 Tab trên phiên bản Gradio hiện tại."""
    monkeypatch.setattr(
        demo_app,
        "_candidate_sft_paths",
        lambda _explicit=None: (False, [tmp_path / "absent_sft.pt"]),
    )
    pre_ckpt, tok_path, _ = _build_tiny_engine_fixtures(tmp_path, with_sft=False)
    engine = demo_app.DemoEngine.from_paths(
        pretrain_ckpt=pre_ckpt,
        tokenizer_path=tok_path,
        sft_ckpt=None,
        device_arg="cpu",
    )

    blocks = demo_app.build_demo(engine)
    try:
        assert isinstance(blocks, gr.Blocks)
        assert "Mini-GPT Tiếng Việt" in blocks.title
    finally:
        blocks.close()


def test_demo_enhancements_rep_penalty_inspector_and_zero_tail_note(
    tmp_path: Path,
) -> None:
    """Kiểm chứng 4 nâng cấp: repetition_penalty, Token Inspector, Top-p=1.0 và ghi chú đuôi 0%."""
    pre_ckpt, tok_path, _ = _build_tiny_engine_fixtures(tmp_path, with_sft=False)
    engine = demo_app.DemoEngine.from_paths(
        pretrain_ckpt=pre_ckpt,
        tokenizer_path=tok_path,
        device_arg="cpu",
    )

    # 1. BPE Token Inspector khi rỗng, bật khuôn SFT và tắt khuôn SFT
    empty_md = engine.inspect_prompt_tokens("   ", apply_sft_template=True)
    assert "Chưa có văn bản đầu vào" in empty_md

    sft_md = engine.inspect_prompt_tokens("Trí tuệ nhân tạo", apply_sft_template=True)
    assert "BPE Token Inspector" in sft_md
    assert "<|user|>↵Trí tuệ nhân tạo↵<|assistant|>↵" in sft_md

    raw_md = engine.inspect_prompt_tokens("Trí tuệ nhân tạo", apply_sft_template=False)
    assert "Đang tắt" in raw_md

    # 2. Sinh văn bản với repetition_penalty hiển thị RP trong metrics
    gen_rp = engine.generate_single(
        model_kind="pretrain",
        prompt="Trí tuệ nhân tạo đang",
        max_new_tokens=8,
        temperature=0.0,
        seed=42,
        repetition_penalty=1.25,
    )
    assert gen_rp.available is True
    assert "RP: 1.25" in gen_rp.status_message

    # 3. Analyze next token mặc định top_p=1.0 không cắt đuôi và hỗ trợ repetition_penalty
    res_unfiltered = engine.analyze_next_token(
        model_kind="pretrain",
        prompt="Trí tuệ nhân tạo đang",
        temperature=1.0,
        top_n=10,
        repetition_penalty=1.5,
    )
    try:
        assert "Giải thích:" not in res_unfiltered.summary_markdown
        assert all(float(r[3]) > 0.0 for r in res_unfiltered.rows)
    finally:
        plt.close(res_unfiltered.figure)

    # 4. Khi lọc Top-k=3 + Top-p=0.9 hoặc Greedy T=0.0 tạo hạng 0.00%, summary phải có Giải thích
    res_clipped = engine.analyze_next_token(
        model_kind="pretrain",
        prompt="Trí tuệ nhân tạo đang",
        temperature=0.8,
        top_k=3,
        top_p=0.9,
        top_n=10,
    )
    try:
        assert any(float(r[3]) == 0.0 for r in res_clipped.rows)
        assert "Giải thích:" in res_clipped.summary_markdown
        assert "Top-k=3" in res_clipped.summary_markdown
        assert "Top-p=0.90" in res_clipped.summary_markdown
    finally:
        plt.close(res_clipped.figure)

    res_greedy = engine.analyze_next_token(
        model_kind="pretrain",
        prompt="Trí tuệ nhân tạo đang",
        temperature=0.0,
        top_n=5,
    )
    try:
        assert "Giải thích:" in res_greedy.summary_markdown
        assert "Greedy" in res_greedy.summary_markdown
    finally:
        plt.close(res_greedy.figure)

    # 5. Helper preset cho Tab 1 và Tab 2 trả về đúng cấu hình chuẩn
    assert demo_app._apply_preset_config("anti_repeat") == (0.8, 0, 0.9, 1.15)
    assert demo_app._apply_prob_preset_config("softmax_raw") == (0.8, 0, 1.0, 1.0)
    assert demo_app._apply_prob_preset_config("nucleus") == (0.8, 0, 0.9, 1.0)

    # 6. Nối token Top-1 ở chế độ SFT + Bọc khuôn phải giữ thẻ <|user|>...<|assistant|>
    sft_ckpt = tmp_path / "sft_step_ckpt.pt"
    _save_tiny_checkpoint(
        sft_ckpt, vocab_size=int(engine.tokenizer.get_vocab_size()), block_size=32, seed=99
    )
    ok_sft, _ = engine.reload_sft_checkpoint(local_path=str(sft_ckpt))
    assert ok_sft is True
    step_sft = engine.analyze_next_token(
        model_kind="sft",
        prompt="Thủ đô của Việt Nam là thành phố nào?",
        temperature=0.8,
        top_n=5,
        apply_sft_template=True,
    )
    try:
        if "<|endoftext|>" not in step_sft.summary_markdown:
            assert step_sft.next_prompt_text.startswith("<|user|>")
            assert "<|assistant|>" in step_sft.next_prompt_text
    finally:
        plt.close(step_sft.figure)


def test_hf_repo_auto_resolves_all_three_default_filenames(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kiểm chứng --hf-repo tự mặc định đủ tokenizer.json, gpt_20m_ckpt_best.pt và ckpt_sft_best.pt."""
    fixture_dir = tmp_path / "hf_fixtures"
    fixture_dir.mkdir(parents=True, exist_ok=True)
    pre_ckpt, tok_path, sft_ckpt = _build_tiny_engine_fixtures(fixture_dir, with_sft=True)
    assert sft_ckpt is not None

    for env_key in (
        "MINIGPT_TOKENIZER_PATH",
        "MINIGPT_PRETRAIN_CKPT",
        "MINIGPT_SFT_CKPT",
        "MINIGPT_HF_REPO",
    ):
        monkeypatch.delenv(env_key, raising=False)

    monkeypatch.setattr(
        demo_app,
        "_candidate_tokenizer_paths",
        lambda _explicit=None: [tmp_path / "absent_tokenizer.json"],
    )
    monkeypatch.setattr(
        demo_app,
        "_candidate_pretrain_paths",
        lambda _explicit=None: [tmp_path / "absent_pretrain.pt"],
    )
    monkeypatch.setattr(
        demo_app,
        "_candidate_sft_paths",
        lambda _explicit=None: (False, [tmp_path / "absent_sft.pt"]),
    )

    recorded_calls: list[tuple[str | None, str | None]] = []
    mapping: dict[str, Path] = {
        demo_app.DEFAULT_HF_TOKENIZER_FILE: tok_path,
        demo_app.DEFAULT_HF_PRETRAIN_FILE: pre_ckpt,
        demo_app.DEFAULT_HF_SFT_FILE: sft_ckpt,
    }

    def _fake_hf_download(repo_id: str | None, filename: str | None) -> Path | None:
        recorded_calls.append((repo_id, filename))
        if filename is not None and filename in mapping:
            return mapping[filename]
        return None

    monkeypatch.setattr(demo_app, "maybe_download_from_hf", _fake_hf_download)

    engine = demo_app.DemoEngine.from_paths(
        hf_repo=demo_app.DEFAULT_HF_REPO,
        device_arg="cpu",
    )
    assert recorded_calls == [
        (demo_app.DEFAULT_HF_REPO, demo_app.DEFAULT_HF_TOKENIZER_FILE),
        (demo_app.DEFAULT_HF_REPO, demo_app.DEFAULT_HF_PRETRAIN_FILE),
        (demo_app.DEFAULT_HF_REPO, demo_app.DEFAULT_HF_SFT_FILE),
    ]
    assert engine.pretrain_model is not None
    assert engine.sft_model is not None
    assert "Sau SFT:** Sẵn sàng" in engine.status_markdown()


def test_auto_tune_profiles_and_demo_audit_fixes(tmp_path: Path) -> None:
    """Kiểm chứng Auto-Tune 5 dạng câu hỏi và các bản vá F3/F4/F5 trên app.py."""
    pre_ckpt, tok_path, sft_ckpt = _build_tiny_engine_fixtures(tmp_path, with_sft=True)
    engine = demo_app.DemoEngine.from_paths(
        pretrain_ckpt=pre_ckpt,
        tokenizer_path=tok_path,
        sft_ckpt=sft_ckpt,
        device_arg="cpu",
    )

    # 1. Auto-Tune phân loại chuẩn 5 dạng câu hỏi (kể cả câu người dùng tự gõ ngoài catalog)
    cases = [
        ("Thủ đô của Việt Nam là thành phố nào?", "qa", True),
        ("Nước nào đông dân nhất thế giới?", "qa", True),
        ("Giải thích ngắn gọn mạng nơ-ron nhân tạo là gì.", "explanation", True),
        ("Viết một đoạn văn ngắn về mùa thu Hà Nội.", "writing", True),
        ("Tóm tắt đoạn văn sau thành một ý chính: Trời hôm nay rất đẹp.", "summarization_reasoning", True),
        ("Ngày xửa ngày xưa, ở một ngôi làng nhỏ ven sông có", "continuation", False),
    ]
    for prompt_text, expected_cat, expected_sft in cases:
        profile = demo_app.recommend_decoding_profile(prompt_text, engine.prompts_catalog)
        assert profile.category == expected_cat
        assert profile.apply_sft_template is expected_sft
        assert profile.penalize_prompt is False
        banner = demo_app.format_auto_tune_markdown(profile, enabled=True)
        assert profile.label in banner
        assert "Auto-Tune (Đang bật)" in banner

    manual_banner = demo_app.format_auto_tune_markdown(
        demo_app.AUTO_DECODE_PROFILES["qa"], enabled=False
    )
    assert "Auto-Tune (Đang tắt" in manual_banner

    # 2. Fix F3: Chuyển radio sang Sau SFT mặc định bật khuôn SFT; Pre-train thì tắt
    assert demo_app._default_sft_template_for_model(demo_app.MODE_SFT) is True
    assert demo_app._default_sft_template_for_model(demo_app.MODE_PRETRAIN) is False

    # 3. Fix F4.1: Chuỗi đã có thẻ <|user|>/<|assistant|> phải giữ nguyên ký tự xuống dòng cuối
    sft_raw_prompt = "<|user|>\nXin chào bạn\n<|assistant|>\n"
    prepared = engine._prepare_prompt_text(sft_raw_prompt, "sft", True)
    assert prepared == sft_raw_prompt
    assert prepared.endswith("<|assistant|>\n")

    # 4. Fix F4.2: analyze_next_token(..., create_figure=False) không rò rỉ figure matplotlib
    figs_before = len(plt.get_fignums())
    res_no_fig = engine.analyze_next_token(
        model_kind="sft",
        prompt="Thủ đô của Việt Nam là thành phố nào?",
        temperature=0.8,
        apply_sft_template=True,
        create_figure=False,
    )
    assert res_no_fig.figure is None
    assert len(plt.get_fignums()) == figs_before
    assert len(res_no_fig.rows) == 10

    # 5. generate_single với min_p + no_repeat_ngram_size + penalize_prompt=False hiển thị đầy đủ metrics
    res_auto = engine.generate_single(
        model_kind="sft",
        prompt="Thủ đô của Việt Nam là thành phố nào?",
        max_new_tokens=10,
        temperature=0.35,
        top_k=30,
        top_p=0.85,
        min_p=0.08,
        repetition_penalty=1.12,
        no_repeat_ngram_size=3,
        penalize_prompt=False,
        apply_sft_template=True,
        seed=42,
    )
    assert res_auto.available is True
    assert "RP: 1.12" in res_auto.status_message
    assert "Min-p: 0.08" in res_auto.status_message
    assert "No-Repeat: 3-gram" in res_auto.status_message


def test_tab2_prob_auto_tune_and_pretrain_diagnostic(tmp_path: Path) -> None:
    """Kiểm chứng Auto-Tune Tab 2, làm sạch inspector Pre-train, lọc min_p và chẩn đoán."""
    pre_ckpt, tok_path, sft_ckpt = _build_tiny_engine_fixtures(tmp_path, with_sft=True)
    engine = demo_app.DemoEngine.from_paths(
        pretrain_ckpt=pre_ckpt,
        tokenizer_path=tok_path,
        sft_ckpt=sft_ckpt,
        device_arg="cpu",
    )

    # 1. recommend_prob_config chọn Sau SFT + T thấp cho câu hỏi; Pre-train + T=0.6 cho viết tiếp
    qa_cfg = demo_app.recommend_prob_config(
        "Sông nào dài nhất ở Việt Nam?",
        engine.prompts_catalog,
        sft_available=True,
    )
    assert qa_cfg.model_choice == demo_app.MODE_SFT
    assert qa_cfg.apply_sft_template is True
    assert qa_cfg.temperature == pytest.approx(0.35)

    cont_cfg = demo_app.recommend_prob_config(
        "Ngày xửa ngày xưa, ở một ngôi làng nhỏ ven sông có",
        engine.prompts_catalog,
        sft_available=True,
    )
    assert cont_cfg.model_choice == demo_app.MODE_PRETRAIN
    assert cont_cfg.apply_sft_template is False
    assert cont_cfg.temperature == pytest.approx(0.60)

    # Multi-step <|user|>...<|assistant|> giữ nguyên chế độ SFT và nhiệt độ QA
    step_cfg = demo_app.recommend_prob_config(
        "<|user|>\nThủ đô của Việt Nam là thành phố nào?\n<|assistant|>\nThủ",
        engine.prompts_catalog,
        sft_available=True,
    )
    assert step_cfg.model_choice == demo_app.MODE_SFT
    assert step_cfg.apply_sft_template is True
    assert step_cfg.temperature == pytest.approx(0.35)

    # Fallback an toàn khi thiếu SFT
    no_sft_cfg = demo_app.recommend_prob_config(
        "Sông nào dài nhất ở Việt Nam?",
        engine.prompts_catalog,
        sft_available=False,
    )
    assert no_sft_cfg.model_choice == demo_app.MODE_PRETRAIN
    assert no_sft_cfg.apply_sft_template is False

    # 2. BPE Token Inspector không hiển thị nhầm khuôn SFT khi chọn Trước SFT
    pre_inspector = engine.inspect_prompt_tokens(
        "Sông nào dài nhất ở Việt Nam?",
        apply_sft_template=True,
        model_kind=demo_app.MODE_PRETRAIN,
    )
    assert "Không áp dụng cho mô hình" in pre_inspector

    # 3. analyze_next_token hỗ trợ lọc min_p và hiển thị chú thích cắt đuôi khi có hạng 0.00%
    res_minp = engine.analyze_next_token(
        model_kind=demo_app.MODE_SFT,
        prompt="Thủ đô của Việt Nam là thành phố nào?",
        temperature=0.1,
        top_k=0,
        top_p=1.0,
        min_p=0.5,
        top_n=20,
        apply_sft_template=True,
    )
    try:
        assert math.isclose(sum(float(r[3]) for r in res_minp.rows), 100.0, abs_tol=1.0)
        assert float(res_minp.rows[0][3]) > 0.0
        if any(float(r[3]) == 0.0 for r in res_minp.rows):
            assert "Min-p=0.50" in res_minp.summary_markdown
    finally:
        if res_minp.figure is not None:
            plt.close(res_minp.figure)

    # 4. build_demo dựng trọn vẹn gr.Blocks mới (cả Auto-Tune Tab 1 và Tab 2)
    blocks = demo_app.build_demo(engine)
    try:
        assert isinstance(blocks, gr.Blocks)
    finally:
        blocks.close()


def test_tab1_tab2_unified_probs_styles_newline_and_undo(tmp_path: Path) -> None:
    """Kiểm chứng phong cách giải mã Tab 1, thống kê xác suất sinh, giữ \\n và Undo/Reset Tab 2."""
    pre_ckpt, tok_path, sft_ckpt = _build_tiny_engine_fixtures(tmp_path, with_sft=True)
    engine = demo_app.DemoEngine.from_paths(
        pretrain_ckpt=pre_ckpt,
        tokenizer_path=tok_path,
        sft_ckpt=sft_ckpt,
        device_arg="cpu",
    )

    # 1. resolve_decoding_profile hỗ trợ 5 phong cách và giữ đúng khuôn SFT theo loại prompt
    qa_prompt = "Thủ đô của Việt Nam là thành phố nào?"
    cont_prompt = "Việc đọc sách mỗi ngày giúp mở rộng kiến thức và"
    for style in demo_app.STYLE_CHOICES:
        qa_prof = demo_app.resolve_decoding_profile(qa_prompt, style=style, catalog=engine.prompts_catalog)
        cont_prof = demo_app.resolve_decoding_profile(cont_prompt, style=style, catalog=engine.prompts_catalog)
        assert qa_prof.apply_sft_template is True
        assert cont_prof.apply_sft_template is False
        assert cont_prof.block_prompt_ngrams is True
        if style == demo_app.STYLE_PRECISE:
            assert qa_prof.temperature == pytest.approx(0.15)
            assert qa_prof.min_p == pytest.approx(0.15)

    # 2. Tab 1 generate_single xuất step_prob_rows, avg_chosen_prob_pct khớp analyze_next_token bước 1
    gen_res = engine.generate_single(
        model_kind=demo_app.MODE_PRETRAIN,
        prompt="Trí tuệ nhân tạo đang",
        max_new_tokens=6,
        temperature=0.75,
        top_k=30,
        top_p=0.9,
        min_p=0.05,
        repetition_penalty=1.18,
        no_repeat_ngram_size=3,
        penalize_prompt=False,
        block_prompt_ngrams=True,
        apply_sft_template=False,
        seed=42,
    )
    assert gen_res.available is True
    assert len(gen_res.step_prob_rows) >= 1
    assert "P(TB):" in gen_res.status_message
    assert "Bước 1" in gen_res.first_step_summary

    step1_check = engine.analyze_next_token(
        model_kind=demo_app.MODE_PRETRAIN,
        prompt="Trí tuệ nhân tạo đang",
        temperature=0.75,
        top_k=30,
        top_p=0.9,
        min_p=0.05,
        top_n=10,
        repetition_penalty=1.18,
        no_repeat_ngram_size=3,
        penalize_prompt=False,
        block_prompt_ngrams=True,
        create_figure=False,
    )
    assert gen_res.step_prob_rows[0][3] == step1_check.top1_label
    assert math.isclose(float(gen_res.step_prob_rows[0][4]), step1_check.top1_prob_pct, abs_tol=0.02)

    # 3. Regression test: _prepare_prompt_text phải giữ '\n' cuối dòng cho Pre-train (tránh lặp vô hạn ↵)
    nl_prompt = "Việc đọc sách mỗi ngày.\n"
    assert engine._prepare_prompt_text(nl_prompt, "pretrain", False) == nl_prompt
    nl_ids = engine.tokenizer.encode(nl_prompt).ids
    override_res = engine.analyze_next_token(
        model_kind=demo_app.MODE_PRETRAIN,
        prompt=nl_prompt,
        temperature=0.60,
        top_n=5,
        prompt_ids_override=nl_ids,
        prompt_prefix_len=len(nl_ids) - 1,
        repetition_penalty=1.15,
        no_repeat_ngram_size=3,
        penalize_prompt=False,
        block_prompt_ngrams=True,
        create_figure=False,
    )
    assert override_res.prompt_ids == nl_ids

    # 4. Chuỗi lịch sử Tab 2 + Lùi 1 bước (Undo) hoạt động nhất quán
    history = [
        {"step": 1, "id": 10, "label": "·các", "prob_pct": 18.5},
        {"step": 2, "id": 20, "label": "·bạn", "prob_pct": 42.0},
    ]
    trace_md = demo_app.format_prob_trace_markdown(
        engine.tokenizer,
        cont_prompt,
        [10, 20],
        history,
        engine.eos_token_id,
        stopped_by_eos=False,
    )
    assert "Lịch sử nối Top-1 (`2` bước)" in trace_md
    assert "`·các` (18.50%)" in trace_md

    state = {
        "base_prompt": cont_prompt,
        "base_ids": [1, 2, 3],
        "stepped_ids": [10, 20],
        "history": history,
        "model_choice": demo_app.MODE_PRETRAIN,
        "apply_sft_template": False,
    }
    popped, prev_ids = demo_app.step_chain_pop_undo(state)
    assert prev_ids == [1, 2, 3, 10]
    assert len(popped["history"]) == 1
    assert popped["stepped_ids"] == [10]

