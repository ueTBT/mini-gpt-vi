---
name: release-gate
description: >-
  Pre-PR and pre-Kaggle-GPU readiness gate for mini-gpt-vi. Use before pushing
  code to branch a/..., opening a Pull Request, or launching GPU training on
  Kaggle (30h/week quota) to verify unit tests, CPU smoke tests, reproducibility,
  and repository cleanliness.
---

# Pre-PR & Pre-Kaggle GPU Release Gate

Chạy đầy đủ các bước sau trước khi `git push` nhánh `a/...` hoặc chạy Kaggle Runner Notebook để tránh lãng phí giới hạn 30h GPU/tuần.

## 1. Kiểm thử Toàn bộ Unit Tests
```powershell
python -m unittest discover -s tests -v
```
- Yêu cầu: 100% test PASS, không bỏ qua (skip) hoặc nới lỏng assertion.

## 2. CPU Smoke Test (Khi có thay đổi trong `src/train/sft.py`)
- Chạy smoke test trên CPU với dữ liệu nhỏ và seed cố định để xác nhận:
  - Không lỗi shape, device, hoặc `ignore_index = -100`.
  - Loss hữu hạn (không `NaN`/`Inf`) và có thể lưu/nạp lại checkpoint.

## 3. Kiểm tra Sạch Git & Tính Tái lập
1. Kiểm tra `git status` và `git diff --stat`:
   - Đảm bảo **không** có file `.bin`, `.pt`, `.pth`, `.ckpt`, `.jsonl`, `.parquet` trong staging/tracked files.
   - Đảm bảo không chỉnh sửa ngoài phạm vi thư mục phụ trách nếu không cần thiết.
2. Kiểm tra tính tái lập:
   - Mọi script mới đều nhận `--seed` và lưu cấu hình chạy cùng log kết quả thật ra JSON/CSV.
3. Chỉ đánh dấu hoàn thành khi có đầu ra kiểm thử thực tế sau lần sửa code cuối cùng.
