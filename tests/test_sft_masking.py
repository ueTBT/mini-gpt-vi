"""Unit tests for Week 3 SFT formatting, -100 loss masking, filtering, and CPU smoke run."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import torch
import torch.nn.functional as F

from src.data.prepare_sft import SFTFilterConfig, audit_sft_jsonl, prepare_sft_dataset
from src.tokenizer.bpe import ASSISTANT_TOKEN_ID, EOS_TOKEN_ID, PAD_TOKEN_ID, USER_TOKEN_ID
from src.tokenizer.train_bpe import train_bpe_tokenizer
from src.train.sft import SFTTrainConfig, run_sft
from src.train.sft_data import (
    IGNORE_INDEX,
    SFTDataset,
    collate_sft_batch,
    encode_sft_example,
    format_sft_prompt,
)

_SEED_CORPUS = [
    "Hà Nội là thủ đô của Việt Nam với bề dày lịch sử văn hóa lâu đời.",
    "Thành phố Hồ Chí Minh là trung tâm kinh tế lớn nhất cả nước.",
    "Đà Nẵng nằm bên bờ biển miền Trung với nhiều cây cầu nổi tiếng.",
    "Tiếng Việt có hệ thống thanh điệu phong phú gồm sáu thanh khác nhau.",
    "Khoa học dữ liệu và trí tuệ nhân tạo đang phát triển rất nhanh chóng.",
    "Vịnh Hạ Long là di sản thiên nhiên thế giới được UNESCO công nhận.",
    "Cố đô Huế lưu giữ nhiều công trình kiến trúc cung đình đặc sắc.",
    "Đồng bằng sông Cửu Long là vựa lúa lớn nhất của Việt Nam.",
]


def _build_temp_tokenizer(tmp_path: Path) -> Path:
    train_jsonl = tmp_path / "pretrain_train.jsonl"
    with train_jsonl.open("w", encoding="utf-8") as f:
        for i, text in enumerate(_SEED_CORPUS):
            f.write(json.dumps({"doc_id": f"p_{i}", "source": "test", "text": text}, ensure_ascii=False) + "\n")
    _, tok_path = train_bpe_tokenizer(
        train_jsonl=train_jsonl,
        output_dir=tmp_path / "tok",
        vocab_size=512,
        min_frequency=1,
    )
    return tok_path


class TestSFTMaskingAndTraining(unittest.TestCase):
    def test_prompt_formatting_and_nan_handling(self) -> None:
        p1 = format_sft_prompt("Giải thích quang hợp.", "nan")
        p2 = format_sft_prompt("Giải thích quang hợp.", None)
        self.assertEqual(p1, p2)
        self.assertNotIn("nan", p1.lower())
        self.assertTrue(p1.startswith("<|user|>\n"))
        self.assertTrue(p1.endswith("\n<|assistant|>\n"))

        p3 = format_sft_prompt("Tóm tắt đoạn sau:", "Hôm nay trời nắng đẹp.")
        self.assertIn("Hôm nay trời nắng đẹp.", p3)

    def test_exact_shift_masking_and_eos_retention(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tok_path = _build_temp_tokenizer(tmp_path)
            from src.tokenizer.bpe import load_bpe_tokenizer

            tok = load_bpe_tokenizer(tok_path)
            ex_long = encode_sft_example(
                tok,
                instruction="Hãy mô tả ngắn gọn về Hà Nội.",
                response="Hà Nội là thủ đô của Việt Nam với bề dày lịch sử văn hóa lâu đời.",
                max_seq_len=256,
            )
            ex_short = encode_sft_example(
                tok,
                instruction="Chào bạn.",
                response="Xin chào!",
                max_seq_len=256,
            )

            self.assertEqual(ex_long.input_ids[0], USER_TOKEN_ID)
            self.assertIn(ASSISTANT_TOKEN_ID, ex_long.input_ids[: ex_long.prompt_len])
            self.assertEqual(ex_long.input_ids[-1], EOS_TOKEN_ID)
            self.assertEqual(ex_long.labels[-1], EOS_TOKEN_ID)
            self.assertTrue(all(v == IGNORE_INDEX for v in ex_long.labels[: ex_long.prompt_len]))

            batch = collate_sft_batch([ex_long, ex_short])
            x, y = batch["x"], batch["y"]

            # Row 0 (longest, no pad): first response token predicted at index prompt_len - 1,
            # and EOS predicted at the very last position.
            p_len = ex_long.prompt_len
            self.assertTrue(torch.all(y[0, : p_len - 1] == IGNORE_INDEX))
            self.assertEqual(int(y[0, p_len - 1].item()), ex_long.input_ids[p_len])
            self.assertEqual(int(y[0, -1].item()), EOS_TOKEN_ID)

            # Row 1 (shorter, right-padded): pad positions in x/y are masked with -100,
            # while its own EOS token before padding remains supervised.
            s_len = ex_short.total_len
            self.assertEqual(int(x[1, s_len - 2].item()), ex_short.input_ids[-2])
            self.assertEqual(int(x[1, s_len - 1].item()), EOS_TOKEN_ID)
            self.assertEqual(int(y[1, s_len - 2].item()), EOS_TOKEN_ID)
            self.assertTrue(torch.all(y[1, s_len - 1 :] == IGNORE_INDEX))
            self.assertTrue(torch.all(batch["input_ids"][1, s_len:] == PAD_TOKEN_ID))

            # Verify logits at masked positions contribute zero to Cross-Entropy loss.
            vocab = tok.get_vocab_size()
            logits_a = torch.randn(x.shape[0], x.shape[1], vocab)
            logits_b = logits_a.clone()
            logits_b[y == IGNORE_INDEX] += 100.0
            loss_a = F.cross_entropy(logits_a.reshape(-1, vocab), y.reshape(-1), ignore_index=IGNORE_INDEX)
            loss_b = F.cross_entropy(logits_b.reshape(-1, vocab), y.reshape(-1), ignore_index=IGNORE_INDEX)
            self.assertAlmostEqual(float(loss_a.item()), float(loss_b.item()), places=6)

    def test_prepare_sft_filters_noise_and_splits_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tok_path = _build_temp_tokenizer(tmp_path)
            raw_sft = tmp_path / "raw_sft.jsonl"

            rows = [
                # Bad rows that must be dropped:
                {"instruction": "Điền vào {{ten_nguoi}}", "input": "", "output": "Xin chào bạn nhé."},
                {"instruction": "Bạn là ai?", "input": "", "output": "Tôi là một mô hình ngôn ngữ của OpenAI."},
                {"instruction": "Đọc đoạn văn sau và tóm tắt.", "input": "", "output": "Đây là phần tóm tắt nội dung."},
                {"instruction": "Cho hai số nguyên đầu vào, hãy trả về tổng của chúng.", "input": "", "output": "Tổng hai số là 11."},
                {"instruction": "Tạo biểu đồ cột dựa trên dữ liệu.", "input": "", "output": "(File đính kèm) hướng dẫn tiếp theo."},
                {"instruction": "Viết tiêu đề cho bài viết về thời gian.", "input": "", "output": "Quản Lý Thời Gian Hiệu Quả\""},
                {"instruction": "Write an English essay about physics.", "input": "", "output": "Physics is the study of matter."},
                # Good inline-data row that MUST be kept:
                {"instruction": "Hãy đánh giá đâu là số lớn hơn trong hai số sau: 89 và 75.", "input": "", "output": "Số lớn hơn là 89."},
                # Good duplicate row (kept once):
                {"instruction": "Thủ đô của Việt Nam là gì?", "input": "", "output": "Thủ đô của Việt Nam là Hà Nội."},
                {"instruction": "Thủ đô của Việt Nam là gì?", "input": "nan", "output": "Thủ đô của Việt Nam là Hà Nội."},
            ]
            for i in range(12):
                rows.append(
                    {
                        "instruction": f"Hãy giải thích khái niệm khoa học số {i} bằng tiếng Việt.",
                        "input": "",
                        "output": f"Khái niệm số {i} liên quan đến tri thức tự nhiên và đời sống con người.",
                    }
                )

            with raw_sft.open("w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

            out_dir = tmp_path / "sft_out"
            res = prepare_sft_dataset(
                tokenizer_path=tok_path,
                output_dir=out_dir,
                dataset_name=None,
                input_jsonl=raw_sft,
                config=SFTFilterConfig(
                    max_tokens=256,
                    val_size=3,
                    target_train_size=10,
                    seed=42,
                ),
            )
            self.assertEqual(res["stats"]["val_samples"], 3)
            self.assertEqual(res["stats"]["train_samples"], 10)
            self.assertEqual(res["stats"]["dropped_duplicate_prompt"], 1)
            self.assertEqual(res["stats"]["dropped_placeholder_or_ai_leak"], 2)
            self.assertEqual(res["stats"]["dropped_attachment_ref"], 1)
            self.assertEqual(res["stats"]["dropped_missing_context"], 2)
            self.assertEqual(res["stats"]["dropped_unbalanced_or_dangling"], 1)
            self.assertEqual(res["stats"]["dropped_non_vietnamese"], 1)
            self.assertTrue((out_dir / "CHECKSUMS.sha256").exists())

            audit_train = audit_sft_jsonl(out_dir / "sft_train.jsonl")
            self.assertEqual(audit_train["unbalanced_quotes"], 0)
            self.assertEqual(audit_train["attachment_refs"], 0)
            self.assertEqual(audit_train["missing_context_suspects"], 0)

            train_prompts = {
                json.loads(line)["instruction"]
                for line in (out_dir / "sft_train.jsonl").read_text(encoding="utf-8").splitlines()
            }
            val_prompts = {
                json.loads(line)["instruction"]
                for line in (out_dir / "sft_val.jsonl").read_text(encoding="utf-8").splitlines()
            }
            self.assertEqual(len(train_prompts & val_prompts), 0)

    def test_sft_cpu_smoke_training_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tok_path = _build_temp_tokenizer(tmp_path)
            train_jsonl = tmp_path / "sft_train.jsonl"
            val_jsonl = tmp_path / "sft_val.jsonl"

            with train_jsonl.open("w", encoding="utf-8") as f:
                for i in range(16):
                    f.write(
                        json.dumps(
                            {
                                "instruction": f"Câu hỏi huấn luyện số {i}: Việt Nam có những vùng nào?",
                                "input": "",
                                "output": "Việt Nam có ba miền Bắc, Trung, Nam với nhiều nét văn hóa đa dạng.",
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            with val_jsonl.open("w", encoding="utf-8") as f:
                for i in range(4):
                    f.write(
                        json.dumps(
                            {
                                "instruction": f"Câu hỏi kiểm định số {i}: Vịnh Hạ Long ở đâu?",
                                "input": "",
                                "output": "Vịnh Hạ Long nằm tại tỉnh Quảng Ninh ở miền Bắc Việt Nam.",
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

            run_dir = tmp_path / "sft_run"
            summary1 = run_sft(
                SFTTrainConfig(
                    train_jsonl=train_jsonl,
                    val_jsonl=val_jsonl,
                    tokenizer_path=tok_path,
                    output_dir=run_dir,
                    block_size=128,
                    batch_size=4,
                    epochs=2,
                    lr=1e-3,
                    eval_interval=2,
                    max_steps=4,
                    seed=42,
                    use_amp=False,
                    ref_n_layer=2,
                    ref_n_head=2,
                    ref_d_model=64,
                ),
                device=torch.device("cpu"),
            )
            self.assertEqual(summary1["total_steps"], 4)
            self.assertTrue((run_dir / "ckpt_sft_best.pt").exists())
            self.assertTrue((run_dir / "ckpt_sft_last.pt").exists())
            self.assertTrue((run_dir / "sft_summary.json").exists())

            # Resume from ckpt_sft_last.pt for 2 more steps.
            summary2 = run_sft(
                SFTTrainConfig(
                    train_jsonl=train_jsonl,
                    val_jsonl=val_jsonl,
                    tokenizer_path=tok_path,
                    output_dir=run_dir,
                    resume_path=run_dir / "ckpt_sft_last.pt",
                    block_size=128,
                    batch_size=4,
                    epochs=3,
                    lr=1e-3,
                    eval_interval=2,
                    max_steps=6,
                    seed=42,
                    use_amp=False,
                    ref_n_layer=2,
                    ref_n_head=2,
                    ref_d_model=64,
                ),
                device=torch.device("cpu"),
            )
            self.assertEqual(summary2["total_steps"], 6)

    def test_sft_loads_and_trains_member_b_gpt_checkpoint(self) -> None:
        from src.models.gpt import GPT, GPTConfig

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tok_path = _build_temp_tokenizer(tmp_path)
            from src.tokenizer.bpe import load_bpe_tokenizer

            vocab_size = load_bpe_tokenizer(tok_path).get_vocab_size()
            gpt_cfg = GPTConfig(
                vocab_size=vocab_size,
                block_size=128,
                n_layer=2,
                n_head=2,
                n_embd=64,
                dropout=0.0,
                bias=False,
            )
            b_model = GPT(gpt_cfg)
            b_ckpt_path = tmp_path / "b_ckpt_best.pt"
            torch.save(
                {
                    "config": gpt_cfg.to_dict(),
                    "model_state_dict": {f"module.{k}": v for k, v in b_model.state_dict().items()},
                    "step": 100,
                },
                b_ckpt_path,
            )

            train_jsonl = tmp_path / "sft_train.jsonl"
            val_jsonl = tmp_path / "sft_val.jsonl"
            with train_jsonl.open("w", encoding="utf-8") as f:
                for i in range(8):
                    f.write(
                        json.dumps(
                            {
                                "instruction": f"Câu hỏi {i}: Thủ đô Việt Nam là gì?",
                                "input": "",
                                "output": "Thủ đô của Việt Nam là Hà Nội.",
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            with val_jsonl.open("w", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "instruction": "Vịnh Hạ Long nằm ở tỉnh nào?",
                            "input": "",
                            "output": "Vịnh Hạ Long nằm ở tỉnh Quảng Ninh.",
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

            out_dir = tmp_path / "sft_b_run"
            summary = run_sft(
                SFTTrainConfig(
                    train_jsonl=train_jsonl,
                    val_jsonl=val_jsonl,
                    tokenizer_path=tok_path,
                    output_dir=out_dir,
                    checkpoint_path=b_ckpt_path,
                    block_size=128,
                    batch_size=4,
                    epochs=1,
                    lr=1e-3,
                    max_steps=2,
                    seed=42,
                    use_amp=False,
                ),
                device=torch.device("cpu"),
            )
            self.assertEqual(summary["total_steps"], 2)
            saved = torch.load(out_dir / "ckpt_sft_best.pt", map_location="cpu", weights_only=False)
            self.assertEqual(saved["model_config"]["n_embd"], 64)
            # Verify Member B's GPT can reload the SFT-tuned checkpoint directly.
            reloaded = GPT(GPTConfig(**saved["model_config"]))
            reloaded.load_state_dict(saved["model_state_dict"], strict=True)


if __name__ == "__main__":
    unittest.main()
