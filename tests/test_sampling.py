"""Bộ kiểm thử đơn vị (CPU) cho lưới Sampling và Attention Map trong ``src/train/sample_grid.py``.

Kiểm chứng cấu hình 12 điểm tách biến (One-Factor-at-a-Time), Data Gate chống bịa
nguồn (``FileNotFoundError`` & kiểm tra ``vocab_size``), tính tất định với seed cố định,
tương đương KV-Cache khi sinh, schema JSON/CSV khớp ``metrics.py`` & ``human_eval.py``,
và trực quan hóa Attention Map tiếng Việt.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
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

from src.analysis.human_eval import read_samples
from src.eval.metrics import evaluate_generated_texts
from src.models.gpt import GPT, GPTConfig
from src.train.sample_grid import (
    SAMPLE_CSV_COLUMNS,
    SAMPLING_GRID_CONFIGS,
    SUMMARY_CSV_COLUMNS,
    SamplingConfig,
    cut_at_eos_token,
    decode_token_labels,
    extract_attention_maps,
    generate_single_prompt,
    plot_attention_maps,
    plot_sampling_grid_summary,
    resolve_eos_token_id,
    run_attention_analysis,
    run_sampling_grid,
    select_representative_heads,
    validate_inputs,
)
from src.train.sample_grid import (
    main as sample_grid_main,
)


def _create_tiny_bpe_tokenizer(tokenizer_path: Path, vocab_size: int = 320) -> Tokenizer:
    """Huấn luyện một BPE Tokenizer thu gọn trong ``tmp_path`` hỗ trợ dấu tiếng Việt."""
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


def _create_tiny_sampling_fixtures(
    base_dir: Path,
    vocab_size: int = 320,
    block_size: int = 32,
) -> tuple[Path, Path, Path, Tokenizer, GPTConfig]:
    """Tạo checkpoint GPT thu gọn, tokenizer thật thu gọn và 3 prompt trong ``tmp_path``."""
    tokenizer_path = base_dir / "tokenizer.json"
    tok = _create_tiny_bpe_tokenizer(tokenizer_path, vocab_size=vocab_size)
    actual_vocab = int(tok.get_vocab_size())

    torch.manual_seed(123)
    cfg = GPTConfig(
        vocab_size=actual_vocab,
        block_size=block_size,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
        bias=False,
    )
    model = GPT(cfg)
    ckpt_path = base_dir / "ckpt_best.pt"
    torch.save(
        {
            "config": cfg.to_dict(),
            "model_state_dict": model.state_dict(),
            "step": 10,
            "tokens_seen": 1024,
            "train_loss": 5.0,
            "val_loss": 5.1,
        },
        ckpt_path,
    )

    prompts_path = base_dir / "prompts.json"
    prompts = [
        {"id": 1, "category": "continuation", "prompt": "Trí tuệ nhân tạo đang thay đổi"},
        {"id": 2, "category": "qa", "prompt": "Thủ đô của Việt Nam là"},
        {"id": 3, "category": "writing", "prompt": "Các bạn sinh viên tình nguyện"},
    ]
    prompts_path.write_text(json.dumps(prompts, ensure_ascii=False, indent=2), encoding="utf-8")
    return ckpt_path, tokenizer_path, prompts_path, tok, cfg


def test_sampling_grid_config_specification() -> None:
    """Kiểm chứng lưới Sampling có đủ 12 điểm tách biến (One-Factor-at-a-Time)."""
    assert len(SAMPLING_GRID_CONFIGS) == 12
    names = [cfg.config_name for cfg in SAMPLING_GRID_CONFIGS]
    assert len(set(names)) == 12

    by_group: dict[str, list[SamplingConfig]] = {}
    for cfg in SAMPLING_GRID_CONFIGS:
        by_group.setdefault(cfg.group, []).append(cfg)

    assert len(by_group["greedy"]) == 1
    assert by_group["greedy"][0].temperature == 0.0

    assert [c.temperature for c in by_group["temperature"]] == [0.5, 0.8, 1.0, 1.2]
    assert all(c.top_k is None and c.top_p == 1.0 for c in by_group["temperature"])

    assert [c.top_k for c in by_group["top_k"]] == [10, 40, 100]
    assert all(c.temperature == 1.0 and c.top_p == 1.0 for c in by_group["top_k"])

    assert [c.top_p for c in by_group["top_p"]] == [0.8, 0.9, 0.95]
    assert all(c.temperature == 1.0 and c.top_k is None for c in by_group["top_p"])

    assert len(by_group["practical_combo"]) == 1
    combo = by_group["practical_combo"][0]
    assert combo.config_name == "combo_t0.8_p0.9"
    assert combo.temperature == 0.8 and combo.top_k is None and combo.top_p == 0.9


def test_data_gate_missing_files_and_vocab_mismatch(tmp_path: Path) -> None:
    """Kiểm chứng Data Gate ném FileNotFoundError khi thiếu tệp và ValueError khi lệch vocab."""
    ckpt_path, tokenizer_path, prompts_path, _, cfg = _create_tiny_sampling_fixtures(tmp_path)

    with pytest.raises(FileNotFoundError, match="checkpoint"):
        validate_inputs(tmp_path / "missing.pt", tokenizer_path, prompts_path)
    with pytest.raises(FileNotFoundError, match="tokenizer"):
        validate_inputs(ckpt_path, tmp_path / "missing_tok.json", prompts_path)
    with pytest.raises(FileNotFoundError, match="prompt"):
        validate_inputs(ckpt_path, tokenizer_path, tmp_path / "missing_prompts.json")

    # Tạo checkpoint lệch vocab_size -> bắt buộc chặn bằng ValueError
    bad_cfg = GPTConfig(
        vocab_size=cfg.vocab_size + 16,
        block_size=cfg.block_size,
        n_layer=cfg.n_layer,
        n_head=cfg.n_head,
        n_embd=cfg.n_embd,
        dropout=0.0,
    )
    bad_ckpt = tmp_path / "bad_vocab.pt"
    torch.save({"config": bad_cfg.to_dict(), "model_state_dict": GPT(bad_cfg).state_dict()}, bad_ckpt)

    with pytest.raises(ValueError, match="từ vựng"):
        run_sampling_grid(
            ckpt_path=bad_ckpt,
            tokenizer_path=tokenizer_path,
            prompts_path=prompts_path,
            out_dir=tmp_path / "bad_out",
            max_new_tokens=4,
        )


def test_sampling_grid_end_to_end_determinism_and_schema(tmp_path: Path) -> None:
    """Kiểm chứng tính tất định, schema JSON/CSV khớp metrics.py & human_eval.py và không tạo .txt."""
    ckpt_path, tokenizer_path, prompts_path, _, _ = _create_tiny_sampling_fixtures(tmp_path)

    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"
    out_sub = tmp_path / "run_sub"

    res_a = run_sampling_grid(
        ckpt_path=ckpt_path,
        tokenizer_path=tokenizer_path,
        prompts_path=prompts_path,
        out_dir=out_a,
        max_new_tokens=10,
        seed=42,
        device_arg="cpu",
    )
    res_b = run_sampling_grid(
        ckpt_path=ckpt_path,
        tokenizer_path=tokenizer_path,
        prompts_path=prompts_path,
        out_dir=out_b,
        max_new_tokens=10,
        seed=42,
        device_arg="cpu",
    )
    # Chạy tập con 2 cấu hình để chứng minh mỗi cấu hình độc lập thứ tự nhờ reset seed theo prompt_id
    res_sub = run_sampling_grid(
        ckpt_path=ckpt_path,
        tokenizer_path=tokenizer_path,
        prompts_path=prompts_path,
        out_dir=out_sub,
        max_new_tokens=10,
        seed=42,
        device_arg="cpu",
        config_names=("topk_40", "combo_t0.8_p0.9"),
    )

    assert res_a["metadata"]["total_samples"] == 12 * 3
    for cfg in SAMPLING_GRID_CONFIGS:
        texts_a = [s["generated_text"] for s in res_a["configs"][cfg.config_name]["samples"]]
        texts_b = [s["generated_text"] for s in res_b["configs"][cfg.config_name]["samples"]]
        assert texts_a == texts_b
        assert res_a["configs"][cfg.config_name]["text_metrics"] == evaluate_generated_texts(texts_a)

    for cname in ("topk_40", "combo_t0.8_p0.9"):
        assert [s["generated_text"] for s in res_sub["configs"][cname]["samples"]] == [
            s["generated_text"] for s in res_a["configs"][cname]["samples"]
        ]

    # Kiểm tra đầy đủ artifact và TUYỆT ĐỐI không xuất tệp .txt (bẫy .gitignore)
    assert not list(out_a.glob("*.txt"))
    samples_csv = out_a / "sampling_grid_samples.csv"
    summary_csv = out_a / "sampling_grid_summary.csv"
    results_json = out_a / "sampling_grid_results.json"
    he_json = out_a / "gpt_pretrain_combo_for_human_eval.json"
    for expected in (samples_csv, summary_csv, results_json, he_json):
        assert expected.is_file()

    with samples_csv.open("r", encoding="utf-8-sig", newline="") as f:
        s_rows = list(csv.DictReader(f))
    assert len(s_rows) == 36
    assert list(s_rows[0].keys()) == SAMPLE_CSV_COLUMNS

    with summary_csv.open("r", encoding="utf-8-sig", newline="") as f:
        sum_rows = list(csv.DictReader(f))
    assert len(sum_rows) == 12
    assert list(sum_rows[0].keys()) == SUMMARY_CSV_COLUMNS

    # Tương thích trực tiếp với src/analysis/human_eval.py của Thành viên C
    he_samples = read_samples(he_json)
    assert len(he_samples) == 3
    assert {"id", "category", "prompt", "generated_text"}.issubset(he_samples[0].keys())


def test_eos_truncation_and_kv_cache_parity(tmp_path: Path) -> None:
    """Kiểm chứng cắt tại token <|endoftext|> và KV-Cache cho đầu ra khớp hoàn toàn không cache."""
    assert cut_at_eos_token([10, 20, 1, 30, 40], eos_token_id=1) == ([10, 20], True)
    assert cut_at_eos_token([1, 20, 30], eos_token_id=1) == ([], True)
    assert cut_at_eos_token([10, 20, 30], eos_token_id=1) == ([10, 20, 30], False)

    ckpt_path, _, _, tok, _ = _create_tiny_sampling_fixtures(tmp_path)
    from src.models.gpt import load_gpt_from_checkpoint

    model = load_gpt_from_checkpoint(ckpt_path, map_location="cpu")
    model.eval()
    eos_id = resolve_eos_token_id(tok)
    assert eos_id == 1

    greedy_cfg = SAMPLING_GRID_CONFIGS[0]
    out_cached = generate_single_prompt(
        model=model,
        tokenizer=tok,
        prompt="Trí tuệ nhân tạo đang thay đổi",
        cfg=greedy_cfg,
        max_new_tokens=16,
        seed=42,
        eos_token_id=eos_id,
        device=torch.device("cpu"),
        use_cache=True,
        prompt_id=1,
    )
    out_nocache = generate_single_prompt(
        model=model,
        tokenizer=tok,
        prompt="Trí tuệ nhân tạo đang thay đổi",
        cfg=greedy_cfg,
        max_new_tokens=16,
        seed=42,
        eos_token_id=eos_id,
        device=torch.device("cpu"),
        use_cache=False,
        prompt_id=1,
    )
    assert out_cached["generated_text"] == out_nocache["generated_text"]
    assert out_cached["num_generated_tokens"] == out_nocache["num_generated_tokens"]


def test_attention_map_extraction_metrics_and_plots(tmp_path: Path) -> None:
    """Kiểm chứng trích xuất Attention Map nhân quả, chọn head và xuất biểu đồ .pdf/.png."""
    ckpt_path, tokenizer_path, prompts_path, tok, cfg = _create_tiny_sampling_fixtures(tmp_path)
    from src.models.gpt import load_gpt_from_checkpoint

    model = load_gpt_from_checkpoint(ckpt_path, map_location="cpu")
    model.eval()

    sent = "Trí tuệ nhân tạo đang thay đổi cách con người làm việc."
    rec = extract_attention_maps(model, tok, sent, device=torch.device("cpu"))
    attn = rec["attn_tensor"]
    seq_len = len(rec["token_ids"])

    assert attn.shape == (cfg.n_layer, cfg.n_head, seq_len, seq_len)
    assert len(rec["token_labels"]) == seq_len
    assert decode_token_labels(tok, rec["token_ids"]) == rec["token_labels"]

    upper_tri = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
    for layer_idx in range(cfg.n_layer):
        for head_idx in range(cfg.n_head):
            mat = attn[layer_idx, head_idx]
            assert np.allclose(mat[upper_tri], 0.0, atol=1e-6)
            assert np.allclose(mat.sum(axis=-1), 1.0, atol=1e-5)

    selected = select_representative_heads(rec["head_stats"])
    assert len(selected) == 3
    assert len({(int(h["layer"]), int(h["head"])) for h in selected}) == 3

    out_dir = tmp_path / "cli_out"
    figs_dir = tmp_path / "figs"
    exit_code = sample_grid_main(
        [
            "--ckpt_path", str(ckpt_path),
            "--tokenizer_path", str(tokenizer_path),
            "--prompts_path", str(prompts_path),
            "--out_dir", str(out_dir),
            "--figures_dir", str(figs_dir),
            "--max_new_tokens", "6",
            "--seed", "42",
            "--device", "cpu",
            "--run_attention_viz",
        ]
    )
    assert exit_code == 0

    for stem in ("sampling_grid", "attention_maps", "attention_head_summary"):
        pdf_file = figs_dir / f"{stem}.pdf"
        png_file = figs_dir / f"{stem}.png"
        assert pdf_file.is_file() and pdf_file.stat().st_size > 1000
        assert png_file.is_file() and png_file.stat().st_size > 1000

    attn_json = json.loads((out_dir / "attention_analysis_summary.json").read_text(encoding="utf-8"))
    assert attn_json["num_sentences"] == 3
    assert len(attn_json["selected_heads"]) == 3

    # Kiểm chứng chế độ --replot_only và gọi trực tiếp các helper vẽ
    assert sample_grid_main(
        ["--replot_only", "--out_dir", str(out_dir), "--figures_dir", str(tmp_path / "figs_replot")]
    ) == 0
    assert (tmp_path / "figs_replot" / "sampling_grid.pdf").is_file()

    attn_summary = run_attention_analysis(
        model=model,
        tokenizer=tok,
        device=torch.device("cpu"),
        out_dir=tmp_path / "attn_only",
        figures_dir=tmp_path / "figs_attn",
        sentences=[sent],
    )
    assert math.isclose(sum(p["entropy"] for p in attn_summary["aggregated_head_stats"]), sum(
        p["entropy"] for p in attn_summary["sentences"][0]["head_stats"]
    ), abs_tol=1e-4)
    plotted = plot_sampling_grid_summary(
        json.loads((out_dir / "sampling_grid_results.json").read_text(encoding="utf-8"))["summary"],
        tmp_path / "figs_direct",
    )
    plotted.extend(plot_attention_maps([rec], tmp_path / "figs_direct"))
    assert len(plotted) == 6


def test_eval_prompts_contract() -> None:
    """Kiểm chứng bộ 50 prompt chuẩn của Thành viên C chia đều 5 nhóm."""
    prompts_file = REPO_ROOT / "src" / "eval" / "eval_prompts.json"
    prompts = json.loads(prompts_file.read_text(encoding="utf-8"))
    assert len(prompts) == 50
    assert [p["id"] for p in prompts] == list(range(1, 51))
    counts: dict[str, int] = {}
    for p in prompts:
        counts[p["category"]] = counts.get(p["category"], 0) + 1
    assert counts == {
        "continuation": 10,
        "qa": 10,
        "explanation": 10,
        "writing": 10,
        "summarization_reasoning": 10,
    }
