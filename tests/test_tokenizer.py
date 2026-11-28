"""Unit tests for Week 2 BPE tokenizer, 100-sentence round-trip, and uint16 .bin shards."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import unicodedata

import numpy as np

from src.tokenizer.bpe import (
    ASSISTANT_TOKEN_ID,
    EOS_TOKEN_ID,
    PAD_TOKEN_ID,
    SPECIAL_TOKENS,
    USER_TOKEN_ID,
    load_bpe_tokenizer,
)
from src.tokenizer.encode_bin import encode_dataset_splits
from src.tokenizer.train_bpe import train_bpe_tokenizer

# 100 distinct Vietnamese sentences covering all 6 tones, special vowels/consonants,
# complex diphthongs/triphthongs, numbers, punctuation, and whitespace edge cases.
_COMPLEX_VI_SENTENCES: list[str] = [
    f"Câu mẫu số {i + 1}: " + body
    for i, body in enumerate(
        [
            "Tiếng Việt giàu thanh điệu với dấu huyền, sắc, hỏi, ngã, nặng.",
            "Con đường ngoằn ngoèo uốn lượn quanh khuỷu tay núi đá vôi.",
            "Người nghệ sĩ ưu tú biểu diễn khúc nhạc trữ tình sâu lắng.",
            "Buổi sáng sương mù giăng kín lối đi trên đỉnh đèo Hải Vân.",
            "Chiếc thuyền nan lướt nhẹ trên dòng sông Hương thơ mộng.",
            "Những nghiên cứu khoa học mới mở ra triển vọng chữa bệnh hiểm nghèo.",
            "Cây phượng vĩ nở hoa đỏ rực mỗi độ hè về trên sân trường cũ.",
            "Trời chuyển mưa giông khiến bầu không khí trở nên mát mẻ lạ thường.",
            "Các kỹ sư phần mềm đang tối ưu hóa mô hình ngôn ngữ cỡ nhỏ.",
            "Mùa thu Hà Nội nồng nàn hương hoa sữa dọc các con phố cổ.",
            "Giọt sương long lanh đọng trên tán lá non xanh biếc buổi sớm mai.",
            "Tiếng chuông chùa ngân vang giữa không gian tĩnh mịch của núi rừng.",
            "Đàn chim én chao liệng báo hiệu mùa xuân ấm áp đang tới gần.",
            "Bà ngoại khéo léo gói những chiếc bánh chưng vuông vắn ngày Tết.",
            "Học sinh chăm chỉ luyện viết chữ đẹp và rèn luyện tư duy phản biện.",
            "Dòng thác đổ ầm ầm từ vách đá cao xuống hồ nước trong vắt.",
            "Mùi cà phê rang xay thơm lừng lan tỏa khắp góc phố yên tĩnh.",
            "Ánh nắng ban mai xuyên qua kẽ lá tạo nên những vệt sáng lung linh.",
            "Người thợ mộc tỉ mỉ chạm khắc hoa văn tinh xảo trên gỗ quý.",
            "Cuốn tiểu thuyết lịch sử tái hiện sống động thời kỳ hào hùng của dân tộc.",
            "Cánh đồng lúa chín vàng óng ả trải dài tít tắp đến tận chân trời.",
            "Gió biển thổi lồng lộng mang theo vị mặn mòi của đại dương bao la.",
            "Chú mèo mướp cuộn tròn ngủ ngon lành bên bếp lửa hồng ấm áp.",
            "Các nhà khảo cổ học vừa phát hiện nhiều cổ vật quý giá ở miền Trung.",
            "Đêm trăng rằm sáng vằng vặc soi rõ bóng hàng dừa nghiêng mình bên sông.",
            "Nước lũ dâng cao đột ngột gây ngập úng nhiều vùng trũng thấp ven sông.",
            "Anh ấy giải quyết bài toán hóc búa bằng phương pháp quy nạp toán học.",
            "Khung cảnh hoàng hôn rực rỡ nhuộm đỏ cả một góc trời phương Tây.",
            "Tiếng sáo diều vi vu trên triền đê gợi nhớ ký ức tuổi thơ êm đềm.",
            "Hệ sinh thái rừng ngập mặn đóng vai trò lá chắn bảo vệ bờ biển.",
            "Ngôn ngữ lập trình Python rất phổ biến trong lĩnh vực trí tuệ nhân tạo.",
            "Những câu ca dao tục ngữ chứa đựng biết bao bài học quý báu của cha ông.",
            "Bác sĩ tận tình hướng dẫn bệnh nhân chế độ dinh dưỡng hợp lý mỗi ngày.",
            "Con tàu hỏa xình xịch vượt qua cây cầu sắt bắc ngang sông lớn.",
            "Đám mây trắng bồng bềnh trôi lững lờ trên nền trời xanh thẳm.",
            "Nhóm sinh viên tích cực thảo luận để hoàn thiện báo cáo khoa học đúng hạn.",
            "Món phở bò gia truyền có nước dùng thanh ngọt ninh từ xương ống.",
            "Cơn gió heo may se lạnh khẽ lay động những chiếc lá vàng cuối thu.",
            "Kho dữ liệu văn bản cần được chuẩn hóa Unicode NFC trước khi xử lý.",
            "Sự kiên trì và kỷ luật là chìa khóa dẫn tới thành công bền vững.",
            "Khu vườn nhỏ rực rỡ sắc màu với hoa cúc, hoa hồng và hoa đồng tiền.",
            "Tiếng ve kêu râm ran báo hiệu kỳ nghỉ hè sắp sửa bắt đầu.",
            "Người nông dân cần cù chăm sóc vườn cây ăn trái sai trĩu quả.",
            "Bức tranh sơn mài thể hiện nét đẹp truyền thống qua gam màu trầm ấm.",
            "Đoàn leo núi cẩn thận vượt qua những dốc đá trơn trượt hiểm trở.",
            "Chiếc đồng hồ quả lắc cổ kính vẫn chạy đều đặn suốt mấy chục năm qua.",
            "Các thuật toán khử trùng lặp giúp nâng cao chất lượng tập huấn luyện.",
            "Ánh đèn lồng lung linh phản chiếu xuống mặt hồ yên ả về đêm.",
            "Cô giáo nhẹ nhàng giảng giải từng chi tiết khó hiểu trong bài văn mẫu.",
            "Từng đàn cò trắng sải cánh bay lượn trên cánh đồng quê yên bình.",
            "Quy trình kiểm thử tự động giúp phát hiện sớm sai sót trong mã nguồn.",
            "Ngọn hải đăng đứng sừng sững giữa biển khơi dẫn lối cho tàu thuyền.",
            "Quả sầu riêng chín tỏa hương thơm nồng đặc trưng của vùng nhiệt đới.",
            "Cậu bé hào hứng lắp ghép mô hình tên lửa từ những mảnh nhựa nhiều màu.",
            "Những dãy núi trùng điệp ẩn hiện sau làn mây trắng xóa buổi bình minh.",
            "Chính sách bảo mật dữ liệu yêu cầu không đưa khóa bí mật lên kho mã.",
            "Vị chua thanh của chanh hòa quyện cùng vị ngọt dịu của mật ong rừng.",
            "Tiếng bước chân lạo xạo trên lớp lá khô giữa khu rừng thông tĩnh lặng.",
            "Các nhà nghiên cứu đo đạc độ nén dữ liệu bằng chỉ số ký tự trên token.",
            "Đĩa gốm sứ Bát Tràng nổi tiếng nhờ nước men sáng bóng và bền đẹp.",
            "Dòng xe cộ tấp nập qua lại trên đại lộ rực ánh đèn cao áp.",
            "Bài thơ lục bát mang âm hưởng ngọt ngào như lời ru của mẹ hiền.",
            "Tốc độ xử lý tăng vọt sau khi chuyển vòng lặp sang phép tính vector hóa.",
            "Cầu vồng bảy sắc xuất hiện rực rỡ ngay sau cơn mưa rào mùa hạ.",
            "Tài liệu đặc tả cần ghi trung thực mọi con số đo được từ nhật ký chạy.",
            "Con suối nhỏ róc rách len lỏi qua những tảng đá phủ đầy rêu xanh.",
            "Hội chợ sách thu hút đông đảo bạn trẻ yêu thích văn học nước nhà.",
            "Làn điệu quan họ mượt mà vang lên trong lễ hội truyền thống đầu xuân.",
            "Chiếc máy ảnh cũ lưu giữ nhiều khoảnh khắc đáng nhớ của gia đình.",
            "Cần tách riêng tập kiểm định theo mã bài viết để tránh rò rỉ dữ liệu.",
            "Hương trà sen dịu nhẹ giúp tinh thần thư thái sau giờ làm việc căng thẳng.",
            "Những ngôi nhà sàn bằng gỗ nằm nép mình dưới chân dãy núi cao.",
            "Phương pháp BPE mức byte không bao giờ gặp lỗi từ ngoài từ điển.",
            "Cánh buồm nâu no gió rẽ sóng vươn khơi từ lúc trời còn tờ mờ sáng.",
            "Các biểu đồ trực quan minh họa rõ nét sự thay đổi hàm mất mát theo bước.",
            "Trận bóng đá giao hữu diễn ra sôi nổi dưới sự cổ vũ cuồng nhiệt.",
            "Giấc ngủ đủ sâu giúp não bộ phục hồi năng lượng và củng cố trí nhớ.",
            "Rặng tre xanh rì rào trong gió tạo bóng mát cho con đường làng quanh co.",
            "Phép chuẩn hóa giúp ghép dấu thanh đúng chuẩn dựng sẵn trên mọi nền tảng.",
            "Cơn mưa phùn lất phất bay khiến mặt đường lát gạch trở nên ướt át.",
            "Ngành công nghệ bán dẫn đòi hỏi nguồn nhân lực chất lượng cao và bài bản.",
            "Tiếng cười giòn tan của lũ trẻ vang vọng khắp sân đình buổi chiều tà.",
            "Bản nhạc giao hưởng kết thúc bằng những hợp âm mạnh mẽ đầy nội lực.",
            "Hệ thống lưu trữ định dạng uint16 tiết kiệm một nửa dung lượng bộ nhớ.",
            "Bông hoa súng tím biếc nở rộ trên mặt ao tĩnh lặng lúc bình minh.",
            "Những bước tiến trong học sâu mở ra nhiều ứng dụng thiết thực cho xã hội.",
            "Chiếc khăn rằn mộc mạc gắn liền với hình ảnh người dân miền sông nước.",
            "Khối dữ liệu huấn luyện phải được kiểm tra checksum trước khi chạy GPU.",
            "Tia nắng cuối ngày hắt lên mặt nước tạo thành vệt vàng óng ánh.",
            "Bánh mì giòn rụm kẹp thịt nguội và rau thơm là món ăn sáng quen thuộc.",
            "Các mô hình nhỏ vẫn cần dữ liệu sạch để không học theo mẫu rác.",
            "Dãy hành lang dài hun hút dẫn vào thư viện cổ kính của trường đại học.",
            "Mặt hồ phẳng lặng như gương soi bóng những rặng liễu rủ thướt tha.",
            "Việc ghi nhận đầy đủ hạt giống ngẫu nhiên đảm bảo tái lập kết quả nghiên cứu.",
            "Đàn cá bơi lội tung tăng dưới làn nước trong xanh nhìn thấu tận đáy.",
            "Những chữ viết tay nắn nót trên trang giấy ố vàng gợi bao hoài niệm.",
            "Mỗi câu trả lời SFT cần kết thúc bằng token dừng để mô hình biết ngắt câu.",
            "Ngọn gió mát rượi từ sông thổi lên làm dịu đi cái oi bức buổi trưa hè.",
            "Không được dùng PPL mức token để so sánh hai bộ tách từ khác kích thước.",
            "Hôm nay thời tiết thật đẹp: nắng 28°C, gió nhẹ — rất hợp đi dạo (100%)!\nHết câu.",
        ]
    )
]


class TestTokenizerAndBinaryEncoding(unittest.TestCase):
    def setUp(self) -> None:
        self.assertEqual(len(_COMPLEX_VI_SENTENCES), 100)

    def test_train_bpe_special_tokens_and_100_sentence_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            train_jsonl = tmp_path / "train.jsonl"
            tok_dir = tmp_path / "tok"

            with train_jsonl.open("w", encoding="utf-8") as f:
                for idx, sent in enumerate(_COMPLEX_VI_SENTENCES):
                    f.write(
                        json.dumps({"doc_id": f"d{idx}", "source": "test", "text": sent}, ensure_ascii=False)
                        + "\n"
                    )

            tokenizer, tok_path = train_bpe_tokenizer(
                train_jsonl=train_jsonl,
                output_dir=tok_dir,
                vocab_size=1024,
                min_frequency=1,
            )
            self.assertTrue(tok_path.exists())
            reloaded = load_bpe_tokenizer(tok_path)

            # Check fixed special token IDs 0..3.
            for idx, tok in enumerate(SPECIAL_TOKENS):
                self.assertEqual(reloaded.token_to_id(tok), idx)
            self.assertEqual(PAD_TOKEN_ID, 0)
            self.assertEqual(EOS_TOKEN_ID, 1)
            self.assertEqual(USER_TOKEN_ID, 2)
            self.assertEqual(ASSISTANT_TOKEN_ID, 3)

            # Special tokens must not be split when embedded inside prompt text.
            prompt_enc = reloaded.encode("<|user|>Xin chào<|assistant|>Chào bạn!<|endoftext|>")
            self.assertEqual(prompt_enc.ids[0], USER_TOKEN_ID)
            self.assertIn(ASSISTANT_TOKEN_ID, prompt_enc.ids)
            self.assertEqual(prompt_enc.ids[-1], EOS_TOKEN_ID)

            # Strict 100-sentence Vietnamese round-trip check.
            for sent in _COMPLEX_VI_SENTENCES:
                nfc_sent = unicodedata.normalize("NFC", sent)
                ids = tokenizer.encode(nfc_sent).ids
                decoded = tokenizer.decode(ids, skip_special_tokens=False)
                self.assertEqual(decoded, nfc_sent)

    def test_encode_uint16_bin_and_meta_verification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            splits_dir = tmp_path / "splits"
            splits_dir.mkdir()
            bin_dir = tmp_path / "bins"

            split_docs = {
                "train": _COMPLEX_VI_SENTENCES[:80],
                "val": _COMPLEX_VI_SENTENCES[80:90],
                "test": _COMPLEX_VI_SENTENCES[90:100],
            }
            for split_name, texts in split_docs.items():
                with (splits_dir / f"{split_name}.jsonl").open("w", encoding="utf-8") as f:
                    for idx, t in enumerate(texts):
                        f.write(
                            json.dumps(
                                {"doc_id": f"{split_name}_{idx}", "source": "test", "text": t},
                                ensure_ascii=False,
                            )
                            + "\n"
                        )

            _, tok_path = train_bpe_tokenizer(
                train_jsonl=splits_dir / "train.jsonl",
                output_dir=tmp_path / "tok",
                vocab_size=1024,
                min_frequency=1,
            )
            meta = encode_dataset_splits(
                input_dir=splits_dir,
                tokenizer_path=tok_path,
                output_dir=bin_dir,
                batch_size=16,
            )

            self.assertEqual(meta["dtype"], "uint16")
            self.assertEqual(meta["endianness"], "little")
            self.assertTrue((bin_dir / "meta.json").exists())
            tok = load_bpe_tokenizer(bin_dir / "tokenizer.json")

            for split_name, expected_texts in split_docs.items():
                s_meta = meta["splits"][split_name]
                bin_path = bin_dir / s_meta["file"]
                self.assertTrue(bin_path.exists())

                actual_sha = hashlib.sha256(bin_path.read_bytes()).hexdigest()
                self.assertEqual(actual_sha, s_meta["sha256"])

                arr = np.memmap(bin_path, dtype="<u2", mode="r")
                try:
                    self.assertEqual(len(arr), s_meta["num_tokens"])
                    self.assertEqual(len(s_meta["doc_offsets"]), len(expected_texts))

                    offsets = s_meta["doc_offsets"]
                    for i, expected_text in enumerate(expected_texts):
                        start = offsets[i]
                        end = offsets[i + 1] if i + 1 < len(offsets) else s_meta["num_tokens"]
                        doc_tokens = arr[start:end].tolist()
                        self.assertEqual(doc_tokens[-1], EOS_TOKEN_ID)
                        decoded = tok.decode(doc_tokens[:-1], skip_special_tokens=False)
                        self.assertEqual(decoded, unicodedata.normalize("NFC", expected_text))
                finally:
                    arr._mmap.close()
                    del arr


if __name__ == "__main__":
    unittest.main()
