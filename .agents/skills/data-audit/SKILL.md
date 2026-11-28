---
name: data-audit
description: >-
  Run strict data quality, Unicode NFC, deduplication, zero-leakage split,
  tokenizer round-trip, and SFT masking checks before freezing mini-gpt-vi-data
  or starting GPU training. Use whenever preparing, modifying, or validating
  pre-train corpora, BPE tokenizers, binary .bin shards, or SFT datasets.
---

# Data & Tokenizer Audit Runbook

Sử dụng skill này để kiểm chứng dữ liệu và tokenizer đạt chuẩn trước khi đóng băng Kaggle Dataset hoặc chạy huấn luyện GPU.

## 1. Kiểm tra Corpus Pre-train (Tuần 1)
1. Chạy audit trên thư mục đã xử lý (`train.jsonl`, `val.jsonl`, `test.jsonl`):
   ```powershell
   python -m src.data.audit --data-dir data/processed/pretrain
   ```
2. Xác nhận các điều kiện bắt buộc đều **PASS** (mã thoát `0`):
   - 100% văn bản chuẩn hóa **Unicode NFC**.
   - Giao tập `doc_id` giữa `train`, `val`, `test` bằng rỗng (`0` rò rỉ).
   - Giao tập SHA-1 hash đoạn văn giữa `train`, `val`, `test` bằng rỗng.
   - Kiểm tra `stats.json` có đầy đủ số liệu thật (`raw_docs`, `kept_docs`, `removed_short_paragraphs`, `exact_dedup_paragraphs`, `near_dedup_docs`, `num_nfc_chars`, `sha256`).

## 2. Kiểm tra Tokenizer & Shard Nhị phân (Tuần 2)
1. Chạy unit test tokenizer:
   ```powershell
   python -m unittest tests.test_tokenizer -v
   ```
2. Xác nhận:
   - ID 4 special token khớp tuyệt đối: `0: <|pad|>`, `1: <|endoftext|>`, `2: <|user|>`, `3: <|assistant|>`.
   - Round-trip `decode(encode(text)) == text` đạt 100/100 câu tiếng Việt có dấu phức tạp.
   - `meta.json` chứa `vocab_size`, `dtype: "uint16"`, `num_tokens`, `num_nfc_chars`, `doc_offsets`, và `sha256` khớp file `.bin` trên đĩa.

## 3. Kiểm tra Dữ liệu & Masking SFT (Tuần 3)
1. Xác nhận 3.000–5.000 mẫu SFT đều `< 256` tokens theo đúng `tokenizer.json`, không chứa placeholder rác, và tách riêng 200 mẫu SFT validation không trùng lặp với SFT train.
2. Chạy unit test kiểm tra nhãn `-100` và `<|endoftext|>` không bị lệch off-by-one:
   ```powershell
   python -m unittest tests.test_sft_masking -v
   ```
