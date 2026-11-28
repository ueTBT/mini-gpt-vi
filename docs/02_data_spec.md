# Đặc tả Dữ liệu Pre-training & Instruction-Tuning (`mini-gpt-vi`)

> **Phạm vi**: Thành viên A (Data & SFT Lead) — Dự án Xây dựng và Đánh giá Mô hình Mini-GPT Tiếng Việt.
> **Trạng thái**: Đã hoàn tất đóng băng dữ liệu Pre-train (`16k` và `8k`), BPE Tokenizer và tập SFT (`4,000` train / `200` val).

---

## 1. Nguồn dữ liệu Pre-training

| Thành phần | Nguồn / Phiên bản | Giấy phép | Số bài thô | Ghi chú xử lý |
| :--- | :--- | :--- | ---: | :--- |
| **Wikipedia tiếng Việt** (Chính) | `wikimedia/wikipedia` (`20231101.vi`) | CC-BY-SA-3.0 / GFDL | 1,288,680 | Tải qua `python -m src.data.download_wiki --no-streaming`, manifest tại `data/raw/wiki_vi.manifest.json` |

---

## 2. Quy trình Làm sạch & Chống rò rỉ (`src/data/`)

Pipeline thực hiện qua `python -m src.data.prepare_pretrain --input data/raw/wiki_vi.jsonl --output-dir data/processed/pretrain`:

1. **Chuẩn hóa Unicode NFC**: Chuyển toàn bộ văn bản về dạng dựng sẵn (`unicodedata.normalize("NFC", text)`) trước khi lọc, dedup và đếm ký tự.
2. **Loại bỏ nhiễu kỹ thuật & boilerplate**:
   - Xóa ký tự điều khiển vô hình (`\u200b`–`\u200f`, `\ufeff`, `\u00ad`), thẻ HTML cơ bản, ngoặc rỗng `()` từ template Wikipedia bị gỡ, các dòng bảng/infobox MediaWiki (`| ...`, `{|`, `|-`, `|}`, `{{...}}`, `[[Tập tin:...]]`), chuẩn hóa khoảng trắng.
   - Lọc dòng chỉ chứa URL, thẻ thể loại Wikipedia (`Thể loại:`, `Category:`), tiêu đề mục rỗng (`Tham khảo`, `Liên kết ngoài`, `Xem thêm`), bài viết sơ khai, và khối danh sách thẻ/taxon rời rạc (`>= 4` dòng ngắn thiếu dấu kết câu).
3. **Lọc chất lượng tiếng Việt**:
   - Loại đoạn văn `< 40` ký tự và bài viết sau làm sạch `< 200` ký tự.
   - Yêu cầu tỷ lệ chữ cái (`alpha_ratio >= 0.60`) và tỷ lệ ký tự có dấu tiếng Việt (`vi_diacritic_ratio >= 0.03`).
4. **Khử trùng lặp 2 tầng**:
   - **Exact paragraph dedup**: SHA-1 trên từng đoạn văn NFC đã chuẩn hóa khoảng trắng (`194,608` đoạn trùng đã loại).
   - **Near-duplicate document dedup**: MinHash LSH (`128` permutations, `8 bands x 16 rows`, shingle `5` từ/âm tiết, ngưỡng Jaccard `>= 0.80` kiểm chứng chính xác trên cặp ứng viên; `seed = 42`, `1,837` bài near-duplicate đã loại).
5. **Chia tập `train / val / test (90% / 5% / 5%)`**:
   - Chia **theo `doc_id`** và **phân tầng theo `source`** (`seed = 42`).
6. **Kiểm định bắt buộc (`src.data.audit --check-near-dedup`)**:
   - Đã chạy thực tế trên `data/processed/pretrain`: **`passed: true`** (`non_nfc_docs: 0`, `doc_id_overlaps: 0`, `cross_split_paragraph_hash_overlaps: 0`, `intra_split_duplicate_paragraphs: 0`, `cross_split_near_duplicates: 0`).

---

## 3. Thống kê Corpus Thực tế (từ `stats.json`)

| Chỉ số làm sạch (`clean_stats` & `near_dedup`) | Giá trị đo thực tế |
| :--- | ---: |
| Số bài viết đầu vào (`raw_docs`) | 1,288,680 |
| Số bài không hợp lệ (`dropped_invalid_docs`) | 24 |
| Số bài quá ngắn `< 200` ký tự sau lọc (`dropped_short_docs`) | 932,602 |
| Số đoạn văn đầu vào (`raw_paragraphs`) | 7,767,965 |
| Số đoạn ngắn `< 40` ký tự (`dropped_short_paragraphs`) | 1,652,367 |
| Số đoạn boilerplate (`dropped_boilerplate_paragraphs`) | 2,178,596 |
| Số khối danh sách thẻ/taxon (`dropped_list_paragraphs`) | 218,922 |
| Số đoạn không đạt chuẩn tiếng Việt (`dropped_low_quality_paragraphs`) | 112,239 |
| Số đoạn trùng lặp SHA-1 đã loại (`exact_dedup_paragraphs`) | 194,608 |
| Số đoạn giữ lại (`kept_paragraphs`) | 3,411,233 |
| Số bài giữ lại trước LSH (`kept_docs`) | 356,054 |
| Số bài near-duplicate đã loại (`near_dedup_dropped_docs`) | 1,837 |
| **Số bài viết cuối cùng (`final_docs`)** | **354,217** |

| Split | Số bài (`num_docs`) | Số ký tự NFC (`num_nfc_chars`) | SHA-256 (`*.jsonl`) |
| :--- | ---: | ---: | :--- |
| `train` (90%) | 318,795 | 817,152,667 | `36d206f033c220505eea68b9016d2846a776345fe7f9e3388e7e408742dc97b1` |
| `val` (5%) | 17,711 | 45,466,104 | `fa5a97704cb1a1adf41ef996ccc1002f44865ef538a910e6b0032a88bd8c8ee8` |
| `test` (5%) | 17,711 | 44,493,828 | `8e96d38706c3a0836397ff666669f90affabc21ea516d9ac82afc1150e1c6507` |

---

## 4. BPE Tokenizer & Định dạng Nhị phân `np.uint16` (`Tuần 2`)

- **Thuật toán**: Byte-level BPE (`tokenizers`), chuẩn hóa NFC ở normalizer, huấn luyện **chỉ trên tập `train`** (`318,795` bài, `min_frequency = 2`).
- **4 Special Tokens cố định**: `0: <|pad|>`, `1: <|endoftext|>`, `2: <|user|>`, `3: <|assistant|>`.
- **Kiểm thử round-trip**: Đạt **`100 / 100`** trên bộ câu tiếng Việt phức tạp với cả hai bộ từ điển `16,384` và `8,192`.
- **Định dạng lưu trữ**: `train.bin`, `val.bin`, `test.bin` (`dtype: uint16`, little-endian `<u2`, gắn `<|endoftext|>` cuối mỗi bài), kèm `meta.json` và `CHECKSUMS.sha256`.

### 4.1. Bộ từ điển chính (`vocab_size = 16,384` — `data/processed/bin_16k/`)

| Split | Số tokens (`num_tokens`) | Ký tự / token | Dung lượng (MB) | SHA-256 (`*.bin`) |
| :--- | ---: | ---: | ---: | :--- |
| `train.bin` | 220,188,513 | 3.711150 | 419.98 | `c59ad5c88c010285b3eb82b5ca8b1260e062fa15d8d0ae41a1b92de4aa6ed6fb` |
| `val.bin` | 12,244,888 | 3.713068 | 23.36 | `172cf720aa7f604d85f6cd82a11691708e5a729268ce34b0c34e82dfaf2bc14c` |
| `test.bin` | 12,023,780 | 3.700486 | 22.93 | `69db9326f307f28f6ba873bddee43035338931d1a5b81e64be12850066fcc706` |

### 4.2. Bộ từ điển Ablation (`vocab_size = 8,192` — `data/processed/bin_8k/`)

| Split | Số tokens (`num_tokens`) | Ký tự / token | Dung lượng (MB) | SHA-256 (`*.bin`) |
| :--- | ---: | ---: | ---: | :--- |
| `train.bin` | 229,802,308 | 3.555894 | 438.31 | `784772fa97b46cbb4dafbe980019291e36f18e7bd834ad5767f7d334aea2608f` |
| `val.bin` | 12,775,032 | 3.558982 | 24.37 | `62f9989479af1ac80142637b1e13f58a54114a03c62bfea40d6eec1ad25d39e8` |
| `test.bin` | 12,549,319 | 3.545517 | 23.94 | `003459c1faf79f1af7555a62435ffbff6b90ff554085e9435fdc93b8ee0d9f87` |

---

## 5. SFT Dataset & Huấn luyện (`Tuần 3`)

- **Nguồn dữ liệu**: `bkai-foundation-models/vi-alpaca` (`50,006` mẫu thô), xử lý bằng `python -m src.data.prepare_sft`.
- **Bộ lọc chất lượng & chống nhiễu**:
  - Loại `730` mẫu quá ngắn/rỗng, `1,937` mẫu chứa placeholder hoặc rò rỉ AI (`OpenAI`, `ChatGPT`, `{{...}}`), `48` mẫu tham chiếu file/ảnh đính kèm, `17` mẫu thiếu ngữ cảnh đầu vào, `314` mẫu ngoặc lẻ hoặc kết thúc lơ lửng, `1,525` mẫu không đạt chuẩn tiếng Việt, `16,725` mẫu `>= 256` tokens, `6` mẫu trả lời `< 4` tokens, và `1` mẫu trùng lặp prompt.
  - Còn `28,703` mẫu đạt chuẩn; lấy mẫu tái lập (`seed = 42`) gồm **`4,000` mẫu train** và **`200` mẫu validation** tách biệt (`quality_audit` đạt `0` lỗi trên tất cả tiêu chí kiểm định).

| Split | Số mẫu | Min / Mean / Max tokens | SHA-256 (`*.jsonl`) |
| :--- | ---: | :---: | :--- |
| `sft_train.jsonl` | 4,000 | 21 / 122.06 / 255 | `80ce4de8a324285feada5b5eb0efaf8e716daeca061bb52a91db2235325fe035` |
| `sft_val.jsonl` | 200 | 30 / 118.22 / 252 | `4660600c3cd3803034dec6c02a9547fc465785b831a83aedcf0956b06477d8d4` |

- **Huấn luyện (`src/train/sft.py`)**: Dùng prompt template cố định `<|user|>\n...\n<|assistant|>\n`, gán nhãn `-100` (`ignore_index`) cho toàn bộ phần User và `<|pad|>`, giữ `<|endoftext|>` cuối câu trả lời trong loss. Đã kiểm chứng `test_sft_masking.py` và chạy smoke test CPU thành công; chờ `ckpt_best.pt` từ Thành viên B để chạy SFT Sweep (Tuần 4) và SFT chính thức (Tuần 5).
