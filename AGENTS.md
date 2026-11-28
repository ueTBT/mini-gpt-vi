# Quy tắc Dự án `mini-gpt-vi` (Data & SFT Lead — Thành viên A)

## 1. Phạm vi & Ranh giới Mã nguồn
- Thư mục phụ trách của Thành viên A: `src/data/`, `src/tokenizer/`, `src/train/sft.py`, `docs/02_data_spec.md`, `tests/`.
- Không chỉnh sửa module của Thành viên B (kiến trúc GPT / pre-training) và Thành viên C (prompt đánh giá / Human Eval) nếu không có yêu cầu rõ ràng và lý do tương thích bắt buộc.
- Không đẩy dữ liệu thô, shard `.bin`, hoặc trọng số `.pt` lên GitHub; luôn làm việc trên nhánh `a/...` và đẩy qua Pull Request sau khi kiểm thử.

## 2. Hợp đồng Dữ liệu, Tokenizer & SFT (Không được tự ý thay đổi)
- Chuẩn văn bản: **Unicode NFC** trước khi khử trùng lặp, đếm ký tự, và tokenize.
- Khử trùng lặp & chia tập:
  - Lọc đoạn rác/quá ngắn, khử trùng lặp cấp đoạn văn (SHA-1) và near-dedup cấp bài viết (MinHash LSH) trước khi chia.
  - Chia `train/val/test` (90/5/5) **theo `doc_id`**, phân tầng theo `source` để chống rò rỉ dữ liệu.
- 4 Special Token đặt trước cố định ở đầu từ điển BPE:
  - `0`: `<|pad|>`
  - `1`: `<|endoftext|>`
  - `2`: `<|user|>`
  - `3`: `<|assistant|>`
- Định dạng nhị phân: `np.uint16` (little-endian), bắt buộc xuất kèm `meta.json` (`vocab_size`, `special_tokens`, `num_tokens`, `num_nfc_chars`, `doc_offsets`, `sha256`).
- SFT (`src/train/sft.py`):
  - Dùng prompt template cố định với `<|user|>` và `<|assistant|>`.
  - Gán nhãn `-100` (`ignore_index`) cho toàn bộ phần prompt của User và `<|pad|>`.
  - Bắt buộc giữ `<|endoftext|>` cuối câu trả lời trong phần tính loss.
- Ablation Vocab (`8k` vs `16k` trên GPT-XS 3M):
  - **Không** dùng token-level PPL để so sánh trực tiếp giữa hai tokenizer khác `vocab_size`; bắt buộc đánh giá bằng **Bits-Per-Character (BPC)** trên cùng văn bản NFC gốc.

## 3. Tính trung thực, Kiểm thử & Tái lập
- Tuyệt đối **không tự tạo hoặc điền giả số liệu thực nghiệm**; mọi con số trong báo cáo/spec phải đọc từ log hoặc output chạy thực tế.
- Mọi script huấn luyện/xử lý phải hỗ trợ `seed` cố định để tái lập kết quả.
- Trước khi đánh dấu hoàn thành hoặc đẩy lên Kaggle GPU (giới hạn 30h/tuần), phải chạy `python -m unittest discover -s tests -v` và kiểm chứng toàn bộ kiểm thử liên quan đều đạt.
