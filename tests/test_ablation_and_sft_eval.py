"""Unit tests for Week 4 Vocab Ablation BPC evaluator and Week 5 SFT before/after evaluator."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

import torch

from src.models.gpt import GPT, GPTConfig
from src.tokenizer.bpe import load_bpe_tokenizer
from src.tokenizer.encode_bin import encode_dataset_splits
from src.tokenizer.train_bpe import train_bpe_tokenizer
from src.train.ablation_bpc import AblationRunSpec, evaluate_ablation_suite
from src.train.sft_eval import run_before_after_sft_eval

_SAMPLE_DOCS = [
    "Hà Nội là thủ đô của nước Cộng hòa xã hội chủ nghĩa Việt Nam với lịch sử lâu đời.",
    "Thành phố Hồ Chí Minh là trung tâm kinh tế, văn hóa và giáo dục năng động bậc nhất.",
    "Tiếng Việt có sáu thanh điệu và hệ thống nguyên âm phong phú cần chuẩn hóa NFC.",
    "Vịnh Hạ Long nằm ở tỉnh Quảng Ninh, nổi tiếng với hàng nghìn đảo đá vôi kỳ vĩ.",
    "Khoa học máy tính và trí tuệ nhân tạo đang mở ra nhiều cơ hội nghiên cứu mới.",
    "Cố đô Huế lưu giữ nhiều di sản văn hóa vật thể và phi vật thể quý giá của dân tộc.",
    "Đồng bằng sông Cửu Long đóng góp sản lượng lúa gạo lớn nhất cho cả nước mỗi năm.",
    "Đà Nẵng có nhiều bãi biển đẹp và cây cầu nổi tiếng bắc qua dòng sông Hàn thơ mộng.",
]


class TestAblationAndSFTEval(unittest.TestCase):
    def test_vocab_8k_yaml_config_loads(self) -> None:
        cfg_path = Path("configs/gpt_3m_vocab8k.yaml")
        self.assertTrue(cfg_path.is_file())
        cfg = GPTConfig.from_yaml(cfg_path)
        self.assertEqual(cfg.vocab_size, 8192)
        self.assertEqual(cfg.block_size, 256)
        self.assertEqual(cfg.n_layer, 4)
        self.assertEqual(cfg.n_head, 4)
        self.assertEqual(cfg.n_embd, 128)

    def test_ablation_bpc_comparison_on_different_vocab_sizes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            splits_dir = tmp_path / "splits"
            splits_dir.mkdir()
            for sp in ("train", "val", "test"):
                with (splits_dir / f"{sp}.jsonl").open("w", encoding="utf-8") as f:
                    for idx, text in enumerate(_SAMPLE_DOCS):
                        f.write(
                            json.dumps({"doc_id": f"{sp}_{idx}", "source": "test", "text": text * 2}, ensure_ascii=False)
                            + "\n"
                        )

            specs: list[AblationRunSpec] = []
            for label, req_vocab in (("vocab_512", 512), ("vocab_256", 320)):
                _, tok_path = train_bpe_tokenizer(
                    train_jsonl=splits_dir / "train.jsonl",
                    output_dir=tmp_path / f"tok_{label}",
                    vocab_size=req_vocab,
                    min_frequency=1,
                )
                bin_dir = tmp_path / f"bin_{label}"
                encode_dataset_splits(splits_dir, tok_path, bin_dir, batch_size=8)
                actual_vocab = load_bpe_tokenizer(bin_dir / "tokenizer.json").get_vocab_size()

                gpt_cfg = GPTConfig(
                    vocab_size=actual_vocab,
                    block_size=32,
                    n_layer=2,
                    n_head=2,
                    n_embd=32,
                    dropout=0.0,
                )
                model = GPT(gpt_cfg)
                ckpt_path = tmp_path / f"{label}.pt"
                torch.save(
                    {"config": gpt_cfg.to_dict(), "model_state_dict": model.state_dict()},
                    ckpt_path,
                )
                specs.append(AblationRunSpec(label=label, checkpoint_path=ckpt_path, data_dir=bin_dir))

            out_json = tmp_path / "ablation_bpc.json"
            results = evaluate_ablation_suite(
                specs=specs,
                output_json=out_json,
                split="val",
                batch_size=2,
                device=torch.device("cpu"),
                use_amp=False,
            )
            self.assertTrue(out_json.is_file())
            self.assertEqual(len(results), 2)
            for row, spec in zip(results, specs, strict=True):
                self.assertGreater(row["bpc"], 0.0)
                self.assertGreater(row["num_nfc_chars_eval"], 0)
                self.assertEqual(row["char_count_source"], "meta.json:splits.val.num_nfc_chars")
                meta = json.loads((spec.data_dir / "meta.json").read_text(encoding="utf-8"))
                self.assertEqual(row["num_tokens_eval"], meta["splits"]["val"]["num_tokens"] - 1)

    def test_before_after_sft_eval_and_blind_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            train_jsonl = tmp_path / "train.jsonl"
            with train_jsonl.open("w", encoding="utf-8") as f:
                for idx, text in enumerate(_SAMPLE_DOCS):
                    f.write(json.dumps({"doc_id": f"d{idx}", "source": "test", "text": text}, ensure_ascii=False) + "\n")

            tok, tok_path = train_bpe_tokenizer(
                train_jsonl=train_jsonl,
                output_dir=tmp_path / "tok",
                vocab_size=512,
                min_frequency=1,
            )
            vocab = tok.get_vocab_size()
            gpt_cfg = GPTConfig(
                vocab_size=vocab,
                block_size=64,
                n_layer=2,
                n_head=2,
                n_embd=32,
                dropout=0.0,
            )
            base_ckpt = tmp_path / "base.pt"
            sft_ckpt = tmp_path / "sft.pt"
            torch.save({"config": gpt_cfg.to_dict(), "model_state_dict": GPT(gpt_cfg).state_dict()}, base_ckpt)
            torch.save({"config": gpt_cfg.to_dict(), "model_state_dict": GPT(gpt_cfg).state_dict()}, sft_ckpt)

            prompts_path = tmp_path / "prompts.json"
            prompts_path.write_text(
                json.dumps(
                    [
                        {"id": 1, "category": "qa", "prompt": "Thủ đô của Việt Nam là gì?"},
                        {"id": 2, "category": "writing", "prompt": "Viết một câu về Hà Nội."},
                        {"id": 3, "category": "explanation", "prompt": "Giải thích ngắn gọn về AI."},
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            out_dir = tmp_path / "sft_eval_out"
            summary = run_before_after_sft_eval(
                base_ckpt=base_ckpt,
                sft_ckpt=sft_ckpt,
                tokenizer_path=tok_path,
                prompts_path=prompts_path,
                output_dir=out_dir,
                max_new_tokens=10,
                temperature=0.8,
                top_k=20,
                top_p=0.9,
                seed=42,
                device=torch.device("cpu"),
            )
            self.assertEqual(len(summary["samples"]), 3)
            self.assertTrue((out_dir / "sft_comparison.json").is_file())
            self.assertTrue((out_dir / "sft_comparison.csv").is_file())
            self.assertTrue((out_dir / "blind_human_eval.csv").is_file())
            self.assertTrue((out_dir / "blind_key.json").is_file())

            with (out_dir / "blind_human_eval.csv").open("r", encoding="utf-8-sig") as f:
                blind_rows = list(csv.DictReader(f))
            blind_key = json.loads((out_dir / "blind_key.json").read_text(encoding="utf-8"))
            self.assertEqual(len(blind_rows), 3)
            self.assertEqual(len(blind_key), 3)
            for key_entry in blind_key:
                self.assertEqual({key_entry["A"], key_entry["B"]}, {"base", "sft"})


if __name__ == "__main__":
    unittest.main()
