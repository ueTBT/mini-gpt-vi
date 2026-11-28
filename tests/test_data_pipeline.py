"""Unit tests for Week 1 pre-train data cleaning, dedup, splitting, and auditing."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import unicodedata

from src.data.audit import audit_pretrain_splits
from src.data.clean import (
    CleanConfig,
    DocumentRecord,
    clean_corpus,
    is_boilerplate_paragraph,
    normalize_nfc,
    strip_control_and_normalize_whitespace,
)
from src.data.dedup import NearDedupConfig, deduplicate_near_duplicates
from src.data.prepare_pretrain import prepare_pretrain_corpus
from src.data.split import stratified_doc_split


def _make_vi_doc(doc_id: str, idx: int, source: str = "wikipedia:20231101.vi") -> dict:
    p1 = (
        f"Bài viết số {idx} trình bày tổng quan về lịch sử phát triển giáo dục và "
        f"khoa học tự nhiên tại khu vực đồng bằng sông Hồng qua nhiều giai đoạn khác nhau."
    )
    p2 = (
        f"Trong phần thứ hai của tài liệu mã {doc_id}, các nhà nghiên cứu phân tích "
        f"nguồn tư liệu địa phương, đặc điểm ngôn ngữ tiếng Việt và sự biến đổi văn hóa."
    )
    return {
        "doc_id": doc_id,
        "source": source,
        "title": f"Chủ đề {idx}",
        "url": f"https://vi.wikipedia.org/wiki/Bai_{idx}",
        "text": f"{p1}\n\n{p2}",
    }


class TestCleanAndDedup(unittest.TestCase):
    def test_nfc_normalization_and_noise_stripping(self) -> None:
        raw_nfd = unicodedata.normalize(
            "NFD",
            "Tiếng Việt có dấu thanh phức tạp như ngoằn ngoèo và khuỷu tay.\u200b",
        )
        cleaned = strip_control_and_normalize_whitespace(raw_nfd)
        self.assertTrue(unicodedata.is_normalized("NFC", cleaned))
        self.assertNotIn("\u200b", cleaned)
        self.assertEqual(
            cleaned,
            normalize_nfc("Tiếng Việt có dấu thanh phức tạp như ngoằn ngoèo và khuỷu tay."),
        )
        self.assertEqual(
            strip_control_and_normalize_whitespace("Xã Fairfield () là một xã nhỏ."),
            "Xã Fairfield là một xã nhỏ.",
        )

    def test_list_or_tag_block_filtering(self) -> None:
        prose = (
            "Đây là một đoạn văn xuôi hoàn chỉnh nói về loài chim quý hiếm tại vùng Nam Mỹ "
            "và đặc điểm sinh thái học đặc trưng của chúng trong rừng rậm nhiệt đới."
        )
        taxon_list = "Pharomachrus\nChim Brasil\nChim Bolivia\nChim Colombia\nChim Peru"
        docs = [
            DocumentRecord(
                doc_id="bird_1",
                source="wiki",
                text=f"{prose}\n\n{taxon_list}",
            )
        ]
        cleaned, stats = clean_corpus(docs, CleanConfig(min_paragraph_chars=20, min_doc_chars=80))
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(stats.dropped_list_paragraphs, 1)
        self.assertNotIn("Chim Brasil", cleaned[0].text)

    def test_boilerplate_and_exact_paragraph_dedup(self) -> None:
        shared_para = (
            "Đây là đoạn văn bản trùng lặp hoàn toàn xuất hiện ở nhiều bài viết khác nhau "
            "trong tập dữ liệu tiếng Việt cần được loại bỏ."
        )
        unique_1 = (
            "Thành phố Hà Nội nằm ở trung tâm đồng bằng sông Hồng với bề dày lịch sử "
            "hơn một nghìn năm văn hiến và phát triển."
        )
        unique_2 = (
            "Thành phố Huế từng là kinh đô của triều đại nhà Nguyễn với nhiều di sản "
            "kiến trúc cung đình độc đáo bên dòng sông Hương."
        )
        en_noise = (
            "This is a purely English paragraph that should be filtered out because it "
            "does not contain Vietnamese diacritic characters."
        )

        self.assertTrue(is_boilerplate_paragraph("== Tham khảo =="))
        self.assertTrue(is_boilerplate_paragraph("https://vi.wikipedia.org/wiki/Test"))

        docs = [
            DocumentRecord(
                doc_id="d1",
                source="wiki",
                text=f"== Tham khảo ==\n\n{shared_para}\n\n{unique_1}\n\n{en_noise}",
            ),
            DocumentRecord(
                doc_id="d2",
                source="wiki",
                text=f"{shared_para}\n\n{unique_2}",
            ),
        ]
        cfg = CleanConfig(min_paragraph_chars=30, min_doc_chars=80)
        cleaned, stats = clean_corpus(docs, cfg)

        self.assertEqual(len(cleaned), 2)
        self.assertEqual(stats.dropped_boilerplate_paragraphs, 1)
        self.assertEqual(stats.dropped_low_quality_paragraphs, 1)
        self.assertEqual(stats.exact_dedup_paragraphs, 1)
        self.assertIn(shared_para, cleaned[0].text)
        self.assertNotIn(shared_para, cleaned[1].text)

    def test_single_newline_consistency_and_infobox_stripping(self) -> None:
        shared_line = "Các đô thị giáp ranh trong vùng đồng bằng Bắc Bộ gồm nhiều huyện."
        body_1 = (
            "Thành phố thứ nhất có lịch sử lâu đời với nền kinh tế phát triển ổn định "
            "và hệ thống giao thông kết nối thuận tiện giữa các tỉnh lân cận."
        )
        body_2 = (
            "Thành phố thứ hai nổi tiếng với cảnh quan thiên nhiên hùng vĩ cùng nhiều "
            "di tích lịch sử văn hóa được bảo tồn nguyên vẹn qua nhiều thế kỷ."
        )
        docs = [
            DocumentRecord(
                doc_id="m1",
                source="wiki",
                text=f"== Tham khảo ==\n\n| ChemSpiderID_Ref =\n{shared_line}\n{body_1}",
            ),
            DocumentRecord(
                doc_id="m2",
                source="wiki",
                text=f"== Liên kết ngoài ==\n\n| UNII_Ref =\n{shared_line}\n{body_2}",
            ),
        ]
        cleaned, _ = clean_corpus(docs, CleanConfig(min_paragraph_chars=30, min_doc_chars=80))
        self.assertEqual(len(cleaned), 2)
        self.assertNotIn("ChemSpiderID_Ref", cleaned[0].text)
        self.assertNotIn("UNII_Ref", cleaned[1].text)
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            (out_dir / "train.jsonl").write_text(
                json.dumps(cleaned[0].to_dict(), ensure_ascii=False) + "\n", encoding="utf-8"
            )
            (out_dir / "val.jsonl").write_text(
                json.dumps(cleaned[1].to_dict(), ensure_ascii=False) + "\n", encoding="utf-8"
            )
            (out_dir / "test.jsonl").write_text("", encoding="utf-8")
            report = audit_pretrain_splits(out_dir, check_near_dedup=False)
            self.assertTrue(report.passed)

    def test_near_dedup_minhash_lsh(self) -> None:
        base_text = (
            "Hệ thống sông Cửu Long đóng vai trò cực kỳ quan trọng đối với nông nghiệp "
            "và đời sống kinh tế xã hội của người dân vùng Đồng bằng sông Cửu Long. "
            "Hàng năm lượng phù sa màu mỡ bồi đắp cho các cánh đồng lúa rộng lớn "
            "tại các tỉnh miền Tây Nam Bộ từ An Giang đến Cà Mau và Bạc Liêu."
        )
        near_dup_text = base_text.replace("Bạc Liêu", "Sóc Trăng")
        distinct_text = (
            "Công nghệ xử lý ngôn ngữ tự nhiên cho tiếng Việt đòi hỏi chuẩn hóa mã hóa "
            "ký tự thống nhất và bộ tách từ phù hợp với cấu trúc âm tiết đặc thù."
        )

        docs = [
            DocumentRecord(doc_id="a", source="wiki", text=base_text),
            DocumentRecord(doc_id="b", source="wiki", text=near_dup_text),
            DocumentRecord(doc_id="c", source="wiki", text=distinct_text),
        ]
        kept, dropped = deduplicate_near_duplicates(
            docs,
            NearDedupConfig(num_perm=128, shingle_size=5, threshold=0.80, seed=42),
        )
        self.assertEqual(dropped, 1)
        self.assertEqual([d.doc_id for d in kept], ["a", "c"])


class TestSplitAndAudit(unittest.TestCase):
    def test_stratified_split_90_5_5_and_determinism(self) -> None:
        records = [
            DocumentRecord(
                doc_id=f"w_{i}",
                source="wiki",
                text=_make_vi_doc(f"w_{i}", i)["text"],
            )
            for i in range(40)
        ] + [
            DocumentRecord(
                doc_id=f"n_{i}",
                source="news",
                text=_make_vi_doc(f"n_{i}", i + 100, source="news")["text"],
            )
            for i in range(20)
        ]

        s1 = stratified_doc_split(records, 0.90, 0.05, 0.05, seed=42)
        s2 = stratified_doc_split(records, 0.90, 0.05, 0.05, seed=42)

        self.assertEqual(
            {k: [d.doc_id for d in v] for k, v in s1.items()},
            {k: [d.doc_id for d in v] for k, v in s2.items()},
        )
        self.assertEqual(len(s1["train"]) + len(s1["val"]) + len(s1["test"]), 60)

        train_ids = {d.doc_id for d in s1["train"]}
        val_ids = {d.doc_id for d in s1["val"]}
        test_ids = {d.doc_id for d in s1["test"]}
        self.assertEqual(len(train_ids & val_ids), 0)
        self.assertEqual(len(train_ids & test_ids), 0)
        self.assertEqual(len(val_ids & test_ids), 0)

        # Each source should appear in val and test with 40 and 20 docs at 5%.
        self.assertEqual({d.source for d in s1["val"]}, {"news", "wiki"})
        self.assertEqual({d.source for d in s1["test"]}, {"news", "wiki"})

    def test_prepare_and_audit_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_jsonl = tmp_path / "raw.jsonl"
            out_dir = tmp_path / "processed"

            with raw_jsonl.open("w", encoding="utf-8") as f:
                for i in range(40):
                    doc = _make_vi_doc(f"doc_{i}", i)
                    if i == 0:
                        doc["text"] = unicodedata.normalize("NFD", doc["text"])
                    f.write(json.dumps(doc, ensure_ascii=False) + "\n")

            stats = prepare_pretrain_corpus(
                input_paths=[raw_jsonl],
                output_dir=out_dir,
                seed=42,
            )
            self.assertEqual(stats["final_docs"], 40)
            self.assertTrue((out_dir / "stats.json").exists())

            report = audit_pretrain_splits(out_dir, check_near_dedup=True)
            self.assertTrue(report.passed)
            self.assertEqual(report.non_nfc_docs, 0)
            self.assertEqual(report.cross_split_near_duplicates, 0)

            # Inject a leaked record into test.jsonl and verify audit catches it.
            train_first_line = (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()[0]
            with (out_dir / "test.jsonl").open("a", encoding="utf-8") as f:
                f.write(train_first_line + "\n")

            leaked_report = audit_pretrain_splits(out_dir, check_near_dedup=False)
            self.assertFalse(leaked_report.passed)
            self.assertGreater(leaked_report.doc_id_overlaps["train_test"], 0)


if __name__ == "__main__":
    unittest.main()
