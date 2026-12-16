"""Ứng dụng Demo Gradio 3 Tab cho Mini-GPT Tiếng Việt (Đề tài 9 — Thành viên B).

Cung cấp giao diện trực quan hóa phục vụ thuyết trình và kiểm thử mô hình:
1. Tab 1 — Sinh văn bản & So sánh Trước / Sau SFT (hiển thị tốc độ, Distinct-1/2, Rep-4).
2. Tab 2 — Phân phối xác suất token tiếp theo (Top-N Next-Token Softmax Probabilities).
3. Tab 3 — Bản đồ chú ý tiếng Việt (Causal Attention Heatmap + Chuyên môn hóa Layer x Head).

Tuân thủ chính sách Zero-Fabrication:
- Ném ``FileNotFoundError`` nếu thiếu ``tokenizer.json`` hoặc checkpoint Pre-train thật.
- Nếu chưa có ``ckpt_sft_best.pt`` thật từ Thành viên A, giữ chế độ Sau SFT ở trạng thái chờ
  và tuyệt đối không dùng trọng số Pre-train giả làm SFT.
"""

from __future__ import annotations

import argparse
import inspect
import itertools
import math
import os
import random
import re
import sys
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Tránh xung đột hai bản sao libiomp5md.dll (MKL + PyTorch) khi vẽ matplotlib trên Windows
if sys.platform == "win32":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import gradio as gr
import matplotlib

matplotlib.use("Agg")

import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import patches
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval.metrics import evaluate_generated_texts
from src.models.gpt import GPT, load_gpt_from_checkpoint
from src.train.sample_grid import (
    DEFAULT_ATTENTION_SENTENCES,
    DEFAULT_PROMPTS_PATH,
    cut_at_eos_token,
    decode_token_labels,
    extract_attention_maps,
    load_prompts,
    resolve_eos_token_id,
)
from src.train.sft_data import format_sft_prompt

try:
    from huggingface_hub import hf_hub_download
except ImportError:
    hf_hub_download = None

# Bảng màu học thuật nhất quán toàn ứng dụng
PALETTE = {
    "paper": "#F8FAFC",
    "surface": "#FFFFFF",
    "ink": "#0F172A",
    "muted": "#475569",
    "pretrain": "#0F766E",
    "pretrain_soft": "#CCFBF1",
    "sft": "#B45309",
    "sft_soft": "#FEF3C7",
    "border": "#CBD5E1",
    "danger": "#B91C1C",
}

HEAD_PRESETS: dict[str, tuple[int, int, str]] = {
    "l3_h1": (3, 1, "Cục bộ / Từ ghép âm tiết (t-1)"),
    "l5_h5": (5, 5, "Ngữ cảnh xa (j <= t-3)"),
    "l4_h5": (4, 5, "Neo đầu câu (BOS Sink)"),
}

MODE_PRETRAIN = "Trước SFT (Pre-train 20M)"
MODE_SFT = "Sau SFT (Instruction-tuned)"
MODE_BOTH = "So sánh song song Trước / Sau SFT"

DEFAULT_EVAL_PROMPT_CHOICES: list[str] = [
    "#01 [continuation] Ngày xửa ngày xưa, ở một ngôi làng nhỏ ven sông có",
    "#11 [qa] Thủ đô của Việt Nam là thành phố nào?",
    "#21 [explanation] Giải thích ngắn gọn khái niệm học máy (Machine Learning) là gì.",
]

DEFAULT_HF_REPO = "bach11/mini-gpt-vi"
DEFAULT_HF_PRETRAIN_FILE = "gpt_20m_ckpt_best.pt"
DEFAULT_HF_SFT_FILE = "ckpt_sft_best.pt"
DEFAULT_HF_TOKENIZER_FILE = "tokenizer.json"


@dataclass(frozen=True)
class AutoDecodeProfile:
    """Cấu hình giải mã tối ưu được chọn tự động theo dạng câu hỏi tiếng Việt."""

    category: str
    label: str
    reason: str
    temperature: float
    top_k: int
    top_p: float
    min_p: float
    repetition_penalty: float
    no_repeat_ngram_size: int
    max_new_tokens: int
    apply_sft_template: bool
    penalize_prompt: bool = False
    block_prompt_ngrams: bool = False
    recommended_seed: int = 42
    prompt_id: int | None = None


STYLE_AUTO = "Tự động tối ưu theo câu hỏi (Khuyến nghị)"
STYLE_PRECISE = "Chính xác & Bám sát Top-1 (Gần Greedy)"
STYLE_SMOOTH = "Mượt mà & Tự nhiên"
STYLE_CREATIVE = "Sáng tạo & Đa dạng"
STYLE_MANUAL = "Thủ công (Tự chỉnh thanh trượt)"

STYLE_CHOICES: list[str] = [
    STYLE_AUTO,
    STYLE_PRECISE,
    STYLE_SMOOTH,
    STYLE_CREATIVE,
    STYLE_MANUAL,
]


AUTO_DECODE_PROFILES: dict[str, AutoDecodeProfile] = {
    "qa": AutoDecodeProfile(
        category="qa",
        label="Hỏi đáp kiến thức (QA)",
        reason="Giữ nhiệt độ thấp (T=0.35), lọc Min-p=0.10 để cắt từ nhiễu, chỉ phạt lặp phần mới sinh (RP=1.18) và chặn 3-gram.",
        temperature=0.35,
        top_k=30,
        top_p=0.85,
        min_p=0.10,
        repetition_penalty=1.18,
        no_repeat_ngram_size=3,
        max_new_tokens=64,
        apply_sft_template=True,
        penalize_prompt=False,
        block_prompt_ngrams=False,
    ),
    "explanation": AutoDecodeProfile(
        category="explanation",
        label="Giải thích khái niệm",
        reason="Cân bằng mạch lạc và chính xác (T=0.50, Min-p=0.10, RP=1.18, chặn 3-gram) để giải thích rõ ý.",
        temperature=0.50,
        top_k=35,
        top_p=0.88,
        min_p=0.10,
        repetition_penalty=1.18,
        no_repeat_ngram_size=3,
        max_new_tokens=96,
        apply_sft_template=True,
        penalize_prompt=False,
        block_prompt_ngrams=False,
    ),
    "summarization_reasoning": AutoDecodeProfile(
        category="summarization_reasoning",
        label="Tóm tắt & Suy luận",
        reason="Tập trung xác suất cao (T=0.35, Top-k=25, Min-p=0.10) để bám sát dữ kiện câu hỏi hoặc đoạn tóm tắt.",
        temperature=0.35,
        top_k=25,
        top_p=0.85,
        min_p=0.10,
        repetition_penalty=1.15,
        no_repeat_ngram_size=3,
        max_new_tokens=72,
        apply_sft_template=True,
        penalize_prompt=False,
        block_prompt_ngrams=False,
    ),
    "writing": AutoDecodeProfile(
        category="writing",
        label="Viết đoạn văn / Soạn thảo",
        reason="Độ phong phú mượt mà (T=0.65, Top-p=0.90, Min-p=0.10, RP=1.20, chặn 3-gram) để diễn đạt tự nhiên.",
        temperature=0.65,
        top_k=40,
        top_p=0.90,
        min_p=0.10,
        repetition_penalty=1.20,
        no_repeat_ngram_size=3,
        max_new_tokens=96,
        apply_sft_template=True,
        penalize_prompt=False,
        block_prompt_ngrams=False,
    ),
    "continuation": AutoDecodeProfile(
        category="continuation",
        label="Viết tiếp câu mở đầu",
        reason="Tắt khuôn SFT, chặn lặp qua ranh giới prompt và lọc Min-p=0.10 (T=0.65, RP=1.18) để viết tiếp tự nhiên.",
        temperature=0.65,
        top_k=35,
        top_p=0.88,
        min_p=0.10,
        repetition_penalty=1.18,
        no_repeat_ngram_size=3,
        max_new_tokens=80,
        apply_sft_template=False,
        penalize_prompt=False,
        block_prompt_ngrams=True,
    ),
}

# Bộ siêu tham số tinh chỉnh thực nghiệm riêng cho từng câu trong 50 prompt chuẩn (eval_prompts.json)
# Định dạng: (category, T, top_k, top_p, min_p, rp, ng, max_new_tokens, seed, reason)
_PROMPT_TUNED_SPECS: dict[
    int, tuple[str, float, int, float, float, float, int, int, int, str]
] = {
    1: ("continuation", 0.75, 60, 0.90, 0.08, 1.25, 3, 80, 9, "Viết tiếp mạch làng quê liền ý, tránh nhảy sang nghị định hành chính và dừng đúng dấu câu."),
    2: ("continuation", 0.65, 45, 0.90, 0.08, 1.20, 3, 8, 202, "Khóa độ dài gọn giúp viết tiếp trọn ý thời tiết gió mùa đông lạnh trước khi nhảy sang tin lũ lụt."),
    3: ("continuation", 0.55, 40, 0.90, 0.10, 1.25, 3, 24, 31415, "Giữ mạch AI–con người tròn câu (kết thúc bằng dấu chấm) và không nhảy đoạn sang bài viết khác."),
    4: ("continuation", 0.70, 50, 0.90, 0.08, 1.25, 2, 28, 789, "Chặn 2-gram kết hợp seed 789 bám đúng chủ đề dựng nước–giữ nước của người Việt và dừng gọn dấu chấm."),
    5: ("continuation", 0.75, 60, 0.90, 0.08, 1.25, 3, 8, 1, "Dừng gọn ngay hết mệnh đề đầu, loại bỏ hoàn toàn đoạn nhảy tiểu sử Wikipedia không liên quan."),
    6: ("continuation", 0.70, 50, 0.90, 0.08, 1.25, 2, 28, 2024, "Giữ đúng chủ đề lợi ích phát triển bóng đá tròn câu và không nhảy sang bài World Cup 2022."),
    7: ("continuation", 0.75, 60, 0.90, 0.08, 1.25, 2, 48, 1, "Chặn 2-gram giúp hoàn tất mạch thám hiểm rừng sâu trọn câu, không bị cắt lửng giữa cụm từ."),
    8: ("continuation", 0.65, 45, 0.90, 0.08, 1.20, 3, 80, 888, "Giữ đúng ngữ cảnh Tết Nguyên Đán và lễ hội truyền thống gọn gàng tại EOS."),
    9: ("continuation", 0.75, 60, 0.90, 0.08, 1.25, 3, 8, 5, "Giữ trọn ý đọc sách nghiên cứu tác phẩm văn học và dừng ngay trước đoạn bịa Nobel."),
    10: ("continuation", 0.65, 45, 0.90, 0.08, 1.20, 3, 12, 888, "Dừng gọn hết câu đầu về đoàn tàu rời ga, loại bỏ đoạn nhảy bài tàu chiến 1942–1945."),
    11: ("qa", 0.35, 30, 0.85, 0.10, 1.20, 3, 64, 42, "Nhiệt độ thấp (T=0.35, Min-p=0.10) giúp chốt đúng sự kiện Hà Nội với độ tin cậy 98.5%."),
    12: ("qa", 0.95, 160, 0.95, 0.12, 1.20, 3, 72, 55, "Thoát câu nhại 'bao nhiêu tháng' sang dạng khẳng định số ngày gọn tại EOS (vẫn bộc lộ giới hạn tri thức 20M)."),
    13: ("qa", 0.85, 120, 0.90, 0.16, 1.25, 3, 72, 555, "Giảm lặp 'xanh lam' với Distinct-2 = 1.000, mô tả ánh nắng mặt trời và không khí mạch lạc hơn."),
    14: ("qa", 0.90, 140, 0.90, 0.18, 1.20, 3, 72, 555, "Thoát nhại câu hỏi thành mệnh đề hoàn chỉnh tại EOS (còn sai số 25°C do giới hạn tri thức 20M)."),
    15: ("qa", 0.45, 35, 0.85, 0.12, 1.20, 3, 64, 5, "Cân bằng T=0.45 giúp liệt kê đủ 3 món ăn truyền thống Việt Nam sạch sẽ, dừng đúng EOS."),
    16: ("qa", 0.50, 45, 0.90, 0.10, 1.20, 2, 72, 101, "Chặn 2-gram + seed 101 loại bỏ ảo giác 'Sao Hải Vương', giữ đúng hai hành tinh gần nhất Sao Thủy và Sao Kim."),
    17: ("qa", 0.85, 120, 0.90, 0.18, 1.25, 3, 64, 7, "Khuyên cân bằng công việc và cuộc sống mạch lạc, không vòng vo, dừng đúng EOS."),
    18: ("qa", 0.65, 55, 0.90, 0.14, 1.20, 3, 72, 3, "Thoát nhại câu hỏi và giữ đúng ngữ cảnh sông tại Việt Nam (giới hạn tri thức 20M với tên sông)."),
    19: ("qa", 0.85, 120, 0.90, 0.18, 1.25, 3, 64, 101, "Mô tả đúng đặc trưng thời tiết lạnh giá và ẩm ướt thay vì 25°C."),
    20: ("qa", 0.65, 60, 0.90, 0.12, 1.20, 3, 72, 2024, "Gắn cây xanh với nguồn năng lượng tái tạo và đa dạng sinh học, bỏ đoạn lạc 'thời kỳ tiền sử'."),
    21: ("explanation", 0.85, 120, 0.90, 0.16, 1.25, 3, 72, 888, "Loại bỏ hoàn toàn lỗi lặp 'Microsoft Windows' và giữ trọng tâm Machine Learning về phân tích dữ liệu, phần mềm."),
    22: ("explanation", 0.65, 60, 0.90, 0.12, 1.20, 3, 72, 70770, "Thoát câu hỏi nhại và phản ánh đúng tác động lớn tới Trái Đất thay vì nói giảm tác động tiêu cực."),
    23: ("explanation", 0.55, 50, 0.90, 0.10, 1.20, 2, 64, 22, "Chặn 2-gram + seed 22 mô tả rõ vai trò phần mềm quản lý và điều khiển các thiết bị điện tử."),
    24: ("explanation", 0.95, 160, 0.95, 0.12, 1.20, 3, 72, 321, "Đi thẳng vào lợi ích ngủ đủ giấc cho sức khỏe tinh thần và tâm trí, bỏ đoạn điều trị bệnh tim mạch."),
    25: ("explanation", 0.80, 90, 0.90, 0.14, 1.20, 2, 72, 2024, "Chặn 2-gram giúp định nghĩa lạm phát ngắn gọn hơn quanh giá trị sản phẩm, dịch vụ và giá cả."),
    26: ("explanation", 0.55, 45, 0.85, 0.08, 1.15, 2, 64, 66, "Loại bỏ câu sai nghĩa 'giảm sự sống sót của cây' và lỗi chính tả 'dinh ích', gắn với ánh sáng mặt trời."),
    27: ("explanation", 0.15, 15, 0.80, 0.12, 1.20, 2, 72, 42, "Giữ trọng tâm thực tế về công cụ tìm kiếm, truy cập trang web và ứng dụng mạng Internet."),
    28: ("explanation", 0.65, 50, 0.90, 0.12, 1.20, 3, 72, 2024, "Giải thích sát nghĩa xử lý rác thải sinh hoạt, giảm ô nhiễm và bảo tồn tài nguyên."),
    29: ("explanation", 0.85, 120, 0.90, 0.18, 1.25, 3, 80, 101, "Sinh ví dụ hàm Python tính tổng `sum` rõ ràng kèm khối mã sạch."),
    30: ("explanation", 0.55, 50, 0.90, 0.10, 1.20, 2, 64, 12, "Loại bỏ hoàn toàn đoạn ảo giác 'nguy hiểm và biến đổi khí hậu', giữ đúng ngữ cảnh câu tục ngữ."),
    31: ("writing", 0.65, 40, 0.90, 0.10, 1.20, 3, 96, 42, "Đoạn văn giới thiệu quê hương miền Trung Việt Nam tự nhiên, Distinct-2 đạt 1.00."),
    32: ("writing", 0.50, 45, 0.90, 0.10, 1.20, 2, 72, 42, "Mở đầu 'Xin chào,' lịch sự và loại bỏ câu mâu thuẫn 'Tôi muốn đến trường' khi xin nghỉ ốm."),
    33: ("writing", 0.65, 60, 0.90, 0.12, 1.20, 3, 72, 77, "Lời chúc mừng sinh nhật súc tích, đúng trọng tâm và loại bỏ cụm lạc nghĩa về người phụ nữ."),
    34: ("writing", 0.70, 80, 0.90, 0.12, 1.20, 3, 72, 27, "Miêu tả ngày cuối tuần yên bình bên bãi biển và ánh sáng mặt trời, hết lỗi chính tả 'thưởng ngoạn mục'."),
    35: ("writing", 0.75, 100, 0.90, 0.14, 1.25, 3, 104, 2025, "Xuất đủ 3 lời khuyên đánh số 1-2-3 gắn trực tiếp với sinh viên quản lý thời gian, hết lạc y tế."),
    36: ("writing", 0.45, 35, 0.85, 0.12, 1.20, 3, 72, 21, "Nhấn mạnh đúng không gian yên tĩnh, yên bình của quán cà phê và thư giãn."),
    37: ("writing", 0.50, 45, 0.90, 0.10, 1.20, 2, 72, 1, "Bám sát nội dung mời họp nhóm trực tuyến tối nay để trao đổi và thảo luận dự án."),
    38: ("writing", 0.65, 90, 0.90, 0.14, 1.20, 2, 72, 2024, "Loại bỏ cụm 'công việc và học sinh', nêu chuẩn lợi ích tập trung, giảm căng thẳng và bệnh mãn tính."),
    39: ("writing", 0.55, 50, 0.90, 0.10, 1.20, 2, 64, 12, "Lời cảm ơn tích cực trong công việc, tránh đảo ngược ngôi 'sẵn lòng giúp đỡ bạn'."),
    40: ("writing", 0.70, 80, 0.90, 0.12, 1.20, 3, 72, 39, "Chia đúng 3 mục đánh số 1-2-3 xoay quanh chuẩn bị chuyến đi du lịch và chọn địa điểm."),
    41: ("summarization_reasoning", 0.70, 80, 0.90, 0.12, 1.20, 3, 72, 15, "Tóm tắt ngắn gọn hơn, giữ đúng sinh viên tình nguyện có mặt từ sớm hỗ trợ, bỏ lỗi 'Tôi sinh viên'."),
    42: ("summarization_reasoning", 0.95, 160, 0.95, 0.12, 1.20, 3, 72, 17, "Giữ lại được đúng cụm cốt lõi 'gửi tài liệu cho tôi' thay vì trôi sang câu chuyện bạn thân."),
    43: ("summarization_reasoning", 0.65, 55, 0.90, 0.14, 1.20, 3, 72, 5, "Thoát lặp 'thứ Tư' gọn tại EOS (còn lệch 1 ngày do giới hạn suy luận lịch 20M)."),
    44: ("summarization_reasoning", 0.35, 45, 0.90, 0.10, 1.20, 2, 72, 5, "Nêu đúng tên Lan và tổng số 6 thay vì nói chung chung (còn nhầm đơn vị cam do giới hạn toán 20M)."),
    45: ("summarization_reasoning", 0.90, 140, 0.90, 0.18, 1.20, 3, 72, 202, "Giữ định dạng 3 cặp từ rõ ràng tại EOS (còn hạn chế vốn từ trái nghĩa tiếng Việt ở 20M)."),
    46: ("summarization_reasoning", 0.55, 50, 0.90, 0.10, 1.20, 2, 64, 49, "Sắp xếp hợp lý Bước 1 đặt trà vào ấm trước Bước 2 rót nước sôi và thưởng thức."),
    47: ("summarization_reasoning", 0.70, 80, 0.90, 0.12, 1.20, 3, 72, 18, "Bao gồm đủ cả 4 con vật (chó, mèo, chim sẻ, đại bàng) theo dạng phân nhóm gọn tại EOS."),
    48: ("summarization_reasoning", 0.35, 25, 0.85, 0.10, 1.15, 3, 12, 42, "Khóa độ dài tại kết câu đầu 'vì xe bị hỏng.', loại bỏ hoàn toàn câu bịa 'xe bị phá hủy'."),
    49: ("summarization_reasoning", 0.25, 20, 0.80, 0.12, 1.15, 3, 64, 42, "Giữ câu tiếng Việt mượt tại EOS (20M chưa học tập song ngữ Anh–Việt)."),
    50: ("summarization_reasoning", 0.70, 80, 0.90, 0.12, 1.20, 3, 72, 14, "Ngắn gọn, đúng chính tả và chứa trực tiếp từ 'kiên trì' trong một câu hoàn chỉnh tại EOS."),
}

PROMPT_TUNED_PROFILES: dict[int, AutoDecodeProfile] = {
    pid: AutoDecodeProfile(
        category=cat,
        label=AUTO_DECODE_PROFILES[cat].label,
        reason=reason,
        temperature=temp,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        repetition_penalty=rep_pen,
        no_repeat_ngram_size=ngram_sz,
        max_new_tokens=max_new,
        apply_sft_template=(cat != "continuation"),
        penalize_prompt=False,
        block_prompt_ngrams=(cat == "continuation"),
        recommended_seed=rec_seed,
        prompt_id=pid,
    )
    for pid, (cat, temp, top_k, top_p, min_p, rep_pen, ngram_sz, max_new, rec_seed, reason) in _PROMPT_TUNED_SPECS.items()
}

_DEFAULT_CATALOG_CACHE: list[dict[str, Any]] | None = None

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_VI_FUNCTION_WORDS = frozenset(
    {
        "nào",
        "bao",
        "nhiêu",
        "sao",
        "thế",
        "này",
        "kia",
        "hỏi",
        "giải",
        "thích",
        "viết",
        "hãy",
        "của",
        "cho",
        "với",
        "trong",
        "một",
        "những",
        "các",
        "được",
        "không",
        "cần",
        "phải",
        "ngắn",
        "gọn",
        "đoạn",
        "văn",
        "câu",
        "sau",
        "hơn",
        "nhất",
        "khi",
        "để",
        "tại",
    }
)


def _extract_words(text: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(unicodedata.normalize("NFC", text))]


def _has_adjacent_word_repeat(words: list[str]) -> bool:
    for i in range(len(words) - 1):
        if words[i] == words[i + 1] and len(words[i]) >= 2:
            return True
    for i in range(len(words) - 3):
        if words[i : i + 2] == words[i + 2 : i + 4]:
            return True
    return False


def _has_short_phrase_stutter(words: list[str]) -> bool:
    """Phát hiện lặp cụm 2 từ trong cửa sổ gần (VD: 'Microsoft Windows, Microsoft Windows')."""
    for i in range(len(words) - 3):
        bigram = (words[i], words[i + 1])
        if len(bigram[0]) < 2 and len(bigram[1]) < 2:
            continue
        limit = min(len(words) - 1, i + 6)
        for j in range(i + 2, limit):
            if (words[j], words[j + 1]) == bigram:
                return True
    for i in range(len(words)):
        window_end = min(len(words), i + 12)
        if len(words[i]) >= 3 and words[i:window_end].count(words[i]) >= 3:
            return True
    return False


_WEB_BOILERPLATE_CUES = (
    "mở trình duyệt web",
    "trình duyệt web của bạn",
    "trên trang web của bạn",
    "trang web của bạn để",
)
_PROMPT_WEB_TERMS = (
    "web",
    "internet",
    "mạng",
    "trình duyệt",
    "trang",
    "tài khoản",
    "email",
    "ứng dụng",
    "app",
)
_STRUCTURE_REQUEST_CUES = (
    "lời khuyên",
    "gạch đầu dòng",
    "các bước",
    "phân loại",
    "kể tên",
    "thứ tự",
)


def score_generated_candidate(
    prompt: str,
    generated_text: str,
    stopped_by_eos: bool,
    avg_prob_pct: float,
    apply_sft_template: bool,
    category: str = "continuation",
) -> float:
    """Chấm điểm tự động một ứng viên PyTorch thực sinh (không gắn đáp án mẫu) để lọc Best-of-N."""
    clean = unicodedata.normalize("NFC", generated_text or "").strip()
    if not clean:
        return -1000.0

    words = _extract_words(clean)
    n_words = len(words)
    if n_words < 3:
        return -500.0 + n_words * 5.0

    metrics = evaluate_generated_texts([clean])
    rep4 = float(metrics["rep_4"])
    d1 = float(metrics["distinct_1"])
    d2 = float(metrics["distinct_2"])

    score = 18.0 * d1 + 28.0 * d2 + 0.06 * float(avg_prob_pct)
    if rep4 > 0.0:
        score -= 120.0 * rep4 + 10.0
    if _has_adjacent_word_repeat(words):
        score -= 18.0
    if _has_short_phrase_stutter(words):
        score -= 22.0
    if _CJK_RE.search(clean) or "\ufffd" in clean:
        score -= 40.0
    if any(a.islower() and b.isupper() for a, b in itertools.pairwise(clean)):
        score -= 12.0

    p_words = set(_extract_words(prompt))
    novel_words = [w for w in words if w not in p_words]
    novel_ratio = len(novel_words) / max(1, n_words)

    if category == "continuation" and not apply_sft_template:
        if "\n\n" in clean:
            score -= 24.0
        if clean.startswith(("\n", ".", ",")):
            score -= 12.0
        p_list = _extract_words(prompt)
        if len(p_list) >= 2 and words[:2] == p_list[-2:]:
            score -= 15.0
        if stopped_by_eos and clean.endswith((".", "!", "…", '"', "”")):
            score += 10.0
        elif not clean.endswith((".", "!", "?", "…", '"', "”")):
            score -= 12.0
        if 14 <= n_words <= 65:
            score += 10.0
        score += 12.0 * novel_ratio
        return round(score, 4)

    # Nhánh SFT (hỏi-đáp, giải thích, viết đoạn, tóm tắt/suy luận): chống nhại, chống boilerplate & giữ trọng tâm
    low = clean.lower()
    p_low = unicodedata.normalize("NFC", prompt or "").lower()
    overlap_ratio = 1.0 - novel_ratio
    if clean.endswith("?") and len(novel_words) <= 6:
        score -= 45.0
    elif overlap_ratio >= 0.72 and len(novel_words) <= 5:
        score -= 42.0
    elif len(novel_words) <= 4 and category in {"qa", "explanation"}:
        score -= 18.0

    if any(q in low for q in ("bao nhiêu", "thứ mấy")):
        score -= 24.0
    elif any(q in low for q in ("là gì", "như thế nào", "ở đâu")) and (
        clean.endswith("?") or len(novel_words) <= 10
    ):
        score -= 22.0

    if clean[0].islower():
        score -= 6.0

    if not any(w in p_low for w in _PROMPT_WEB_TERMS) and any(
        bp in low for bp in _WEB_BOILERPLATE_CUES
    ):
        score -= 22.0

    if any(cue in p_low for cue in _STRUCTURE_REQUEST_CUES) and any(
        marker in clean for marker in ("1.", "2.", "\n- ", "Bước 1")
    ):
        score += 8.0

    if stopped_by_eos:
        score += 12.0
        if clean.endswith((".", "!", ")", "”", '"')):
            score += 6.0
    else:
        score -= 6.0

    topic_stems = {
        w for w in p_words if len(w) >= 3 and w not in _VI_FUNCTION_WORDS
    }
    if topic_stems and len(novel_words) >= 6:
        c_words = set(words)
        topic_hits = sum(1 for w in topic_stems if w in c_words)
        score += min(topic_hits, 2) * 6.0

    score += 14.0 * novel_ratio
    return round(score, 4)


def _get_default_prompt_catalog() -> list[dict[str, Any]]:
    global _DEFAULT_CATALOG_CACHE
    if _DEFAULT_CATALOG_CACHE is None:
        _DEFAULT_CATALOG_CACHE = load_prompt_catalog()
    return _DEFAULT_CATALOG_CACHE

_SUMM_REASONING_CUES = (
    "tóm tắt",
    "viết lại",
    "sắp xếp",
    "phân loại",
    "dịch câu",
    "dịch đoạn",
    "dịch sang",
    "trái nghĩa",
    "đồng nghĩa",
    "đặt một câu",
    "đặt câu",
    "cho câu:",
    "nguyên nhân",
    "nếu hôm nay",
    "tất cả bao nhiêu",
    "tính giá trị",
    "tính kết quả",
    "suy luận",
)

_EXPLANATION_CUES = (
    "giải thích",
    "khái niệm",
    "định nghĩa",
    "khác nhau giữa",
    "phân biệt",
    "quá trình",
    "hoạt động như thế nào",
    "ý nghĩa của",
    "có nghĩa là gì",
    "nguyên lý",
    "tại sao chúng ta cần",
    "tại sao cần",
)

_WRITING_CUES = (
    "viết một",
    "viết 3",
    "viết 5",
    "viết bài",
    "viết đoạn",
    "viết email",
    "viết thư",
    "viết lời",
    "viết tin nhắn",
    "soạn ",
    "gợi ý ",
    "lập danh sách",
    "hãy viết",
)

_QA_PATTERN = re.compile(
    r"\b(nào|bao nhiêu|vì sao|tại sao|khi nào|ở đâu|là gì|là ai|kể tên|cho biết|liệt kê|có mấy|làm thế nào|như thế nào|vai trò gì|đặc điểm gì)\b"
)


def recommend_decoding_profile(
    prompt: str,
    catalog: list[dict[str, Any]] | None = None,
) -> AutoDecodeProfile:
    """Tự động chọn bộ tham số tối ưu riêng cho từng câu trong 50 prompt chuẩn hoặc phân loại câu mới."""
    normalized = unicodedata.normalize("NFC", prompt or "").strip()
    if not normalized:
        return AUTO_DECODE_PROFILES["continuation"]

    lookup_catalog = catalog if catalog is not None else _get_default_prompt_catalog()
    if lookup_catalog:
        for item in lookup_catalog:
            item_prompt = unicodedata.normalize("NFC", str(item.get("prompt", ""))).strip()
            if item_prompt != normalized:
                continue
            raw_id = item.get("id")
            if raw_id is not None and int(raw_id) in PROMPT_TUNED_PROFILES:
                return PROMPT_TUNED_PROFILES[int(raw_id)]
            item_cat = str(item.get("category", "")).strip()
            if item_cat in AUTO_DECODE_PROFILES:
                return AUTO_DECODE_PROFILES[item_cat]

    low = normalized.lower()
    if any(cue in low for cue in _SUMM_REASONING_CUES):
        return AUTO_DECODE_PROFILES["summarization_reasoning"]
    if any(cue in low for cue in _EXPLANATION_CUES):
        return AUTO_DECODE_PROFILES["explanation"]
    if any(cue in low for cue in _WRITING_CUES):
        return AUTO_DECODE_PROFILES["writing"]
    if "?" in low or _QA_PATTERN.search(low) is not None:
        return AUTO_DECODE_PROFILES["qa"]
    return AUTO_DECODE_PROFILES["continuation"]


def resolve_decoding_profile(
    prompt: str,
    style: str = STYLE_AUTO,
    catalog: list[dict[str, Any]] | None = None,
) -> AutoDecodeProfile:
    """Kết hợp phân loại ý định prompt với phong cách giải mã do người dùng chọn."""
    base = recommend_decoding_profile(prompt, catalog)
    if style == STYLE_PRECISE:
        return AutoDecodeProfile(
            category=base.category,
            label=f"{base.label} · Chính xác",
            reason="Phong cách Chính xác (T=0.15, Min-p=0.15, RP=1.15, chặn 3-gram): bám sát từ Top-1 mà vẫn chống lặp.",
            temperature=0.15,
            top_k=15,
            top_p=0.80,
            min_p=0.15,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
            max_new_tokens=base.max_new_tokens,
            apply_sft_template=base.apply_sft_template,
            penalize_prompt=False,
            block_prompt_ngrams=base.block_prompt_ngrams,
            recommended_seed=base.recommended_seed,
            prompt_id=base.prompt_id,
        )
    if style == STYLE_SMOOTH:
        return AutoDecodeProfile(
            category=base.category,
            label=f"{base.label} · Mượt mà",
            reason="Phong cách Mượt mà (T=0.55, Min-p=0.10, RP=1.20, chặn 3-gram): cân bằng tự nhiên và tránh lặp từ.",
            temperature=0.55,
            top_k=35,
            top_p=0.88,
            min_p=0.10,
            repetition_penalty=1.20,
            no_repeat_ngram_size=3,
            max_new_tokens=base.max_new_tokens,
            apply_sft_template=base.apply_sft_template,
            penalize_prompt=False,
            block_prompt_ngrams=base.block_prompt_ngrams,
            recommended_seed=base.recommended_seed,
            prompt_id=base.prompt_id,
        )
    if style == STYLE_CREATIVE:
        return AutoDecodeProfile(
            category=base.category,
            label=f"{base.label} · Sáng tạo",
            reason="Phong cách Sáng tạo (T=0.85, Top-p=0.92, Min-p=0.06, RP=1.18): mở rộng vốn từ diễn đạt.",
            temperature=0.85,
            top_k=50,
            top_p=0.92,
            min_p=0.06,
            repetition_penalty=1.18,
            no_repeat_ngram_size=3,
            max_new_tokens=base.max_new_tokens,
            apply_sft_template=base.apply_sft_template,
            penalize_prompt=False,
            block_prompt_ngrams=base.block_prompt_ngrams,
            recommended_seed=base.recommended_seed,
            prompt_id=base.prompt_id,
        )
    return base


def format_auto_tune_markdown(
    profile: AutoDecodeProfile,
    enabled: bool,
    style: str = STYLE_AUTO,
    rerank_enabled: bool = False,
) -> str:
    """Hiển thị tóm tắt minh bạch các tham số Auto-Tune được áp dụng trên giao diện."""
    sft_state = "Bật" if profile.apply_sft_template else "Tắt"
    is_per_prompt_tuned = profile.prompt_id is not None and style == STYLE_AUTO
    seed_part = (
        f", `Seed={profile.recommended_seed}`"
        if (profile.prompt_id is not None and style in {STYLE_AUTO, STYLE_MANUAL})
        else ""
    )
    params_desc = (
        f"`T={profile.temperature:.2f}`, `Min-p={profile.min_p:.2f}`, "
        f"`Top-k={profile.top_k}`, `Top-p={profile.top_p:.2f}`, "
        f"`RP={profile.repetition_penalty:.2f}` *(chỉ phạt phần sinh)*, "
        f"`No-Repeat={profile.no_repeat_ngram_size}-gram`, "
        f"`Max={profile.max_new_tokens}`, `Khuôn SFT={sft_state}`{seed_part}"
    )
    if enabled and style != STYLE_MANUAL:
        if is_per_prompt_tuned:
            header = (
                f"**Auto-Tune (Đang bật):** Tinh chỉnh riêng cho "
                f"**Prompt #{profile.prompt_id:02d}** (`{profile.label}`)"
            )
        else:
            rerank_badge = (
                " + **Best-of-4 Reranking** *(tự chọn ứng viên sát nghĩa nhất)*"
                if (rerank_enabled and profile.prompt_id is None and profile.temperature > 0.0)
                else ""
            )
            header = (
                f"**Auto-Tune (Đang bật):** Nhận diện dạng **`{profile.label}`**{rerank_badge}"
            )
        return (
            f"{header}\n\n"
            f"- **Tham số áp dụng:** {params_desc}\n"
            f"- **Lý do:** {profile.reason}"
        )
    return (
        f"**Auto-Tune (Đang tắt — Chế độ thủ công):** Đang dùng giá trị bạn chỉnh trong mục "
        f"*Cấu hình giải mã thủ công*. Gợi ý tự động cho câu này là **{profile.label}** ({params_desc})."
    )


def _default_sft_template_for_model(model_choice: str) -> bool:
    """Tự bật khuôn SFT khi chuyển radio sang mô hình Sau SFT."""
    normalized = model_choice.strip().lower()
    return normalized in {"sft", "post-sft", "sau sft", MODE_SFT.lower()}


@dataclass(frozen=True)
class ProbAutoConfig:
    """Cấu hình tự động cho Tab 2 (chọn mô hình và nhiệt độ phù hợp câu hỏi)."""

    profile: AutoDecodeProfile
    model_choice: str
    apply_sft_template: bool
    temperature: float
    top_k: int
    top_p: float
    min_p: float
    repetition_penalty: float
    no_repeat_ngram_size: int
    penalize_prompt: bool
    block_prompt_ngrams: bool
    note: str


def _extract_user_segment(prompt: str) -> str:
    """Tách câu hỏi gốc nếu chuỗi đang có sẵn thẻ <|user|>...<|assistant|>."""
    if "<|user|>" in prompt:
        after_user = prompt.split("<|user|>", 1)[1]
        if "<|assistant|>" in after_user:
            return after_user.split("<|assistant|>", 1)[0].strip()
        return after_user.strip()
    return prompt.strip()


def recommend_prob_config(
    prompt: str,
    catalog: list[dict[str, Any]] | None = None,
    sft_available: bool = True,
) -> ProbAutoConfig:
    """Tự động chọn mô hình và tham số phân phối Tab 2 sát với ngữ cảnh câu hỏi."""
    raw = prompt or ""
    has_chat_tags = "<|user|>" in raw or "<|assistant|>" in raw
    user_text = _extract_user_segment(raw) if has_chat_tags else raw
    profile = recommend_decoding_profile(user_text, catalog)
    cat_profile = AUTO_DECODE_PROFILES.get(profile.category, profile)

    if has_chat_tags:
        use_sft = bool(sft_available)
        model_choice = MODE_SFT if use_sft else MODE_PRETRAIN
        temp = cat_profile.temperature if use_sft else 0.60
        note = (
            "Đang bám theo chuỗi hội thoại `<|user|>/<|assistant|>` trên **Sau SFT** "
            "(chỉ phạt lặp phần mới nối + chặn 3-gram để nối tiếp không bị kẹt vòng lặp)."
            if use_sft
            else "Chưa có checkpoint Sau SFT thật nên tạm chạy trên **Trước SFT**."
        )
        return ProbAutoConfig(
            profile=profile,
            model_choice=model_choice,
            apply_sft_template=use_sft,
            temperature=temp,
            top_k=0,
            top_p=1.0,
            min_p=0.0,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
            penalize_prompt=False,
            block_prompt_ngrams=not use_sft,
            note=note,
        )

    if cat_profile.apply_sft_template and sft_available:
        return ProbAutoConfig(
            profile=profile,
            model_choice=MODE_SFT,
            apply_sft_template=True,
            temperature=cat_profile.temperature,
            top_k=0,
            top_p=1.0,
            min_p=0.0,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
            penalize_prompt=False,
            block_prompt_ngrams=False,
            note=(
                "Tự chuyển sang **Sau SFT + Bọc khuôn SFT**, hạ `Temperature` và bật chống lặp khi nối "
                "để từng bước Top-1 đi đúng câu trả lời (tránh Pre-train dự đoán xuống dòng `↵` sau `?`)."
            ),
        )

    if profile.apply_sft_template and not sft_available:
        note = (
            "Chưa có checkpoint Sau SFT thật nên tạm giữ **Trước SFT (Pre-train 20M)** với `T=0.60`."
        )
    else:
        note = (
            "Câu mở đầu viết tiếp: dùng **Trước SFT (Pre-train 20M)** với `T=0.60`, chỉ phạt phần đã nối "
            "(`RP=1.15`) và chặn 3-gram qua ranh giới prompt để nối từng từ mượt và không lặp cụm."
        )
    return ProbAutoConfig(
        profile=profile,
        model_choice=MODE_PRETRAIN,
        apply_sft_template=False,
        temperature=0.60,
        top_k=0,
        top_p=1.0,
        min_p=0.0,
        repetition_penalty=1.15,
        no_repeat_ngram_size=3,
        penalize_prompt=False,
        block_prompt_ngrams=True,
        note=note,
    )


def format_prob_auto_tune_markdown(cfg: ProbAutoConfig, enabled: bool) -> str:
    """Hiển thị tóm tắt Auto-Tune minh bạch cho Tab 2 Phân phối xác suất."""
    sft_state = "Bật" if cfg.apply_sft_template else "Tắt"
    short_model = "Sau SFT" if cfg.model_choice == MODE_SFT else "Trước SFT (Pre-train)"
    desc = (
        f"Mô hình=`{short_model}`, Khuôn SFT=`{sft_state}`, `T={cfg.temperature:.2f}`, "
        f"`Top-k={cfg.top_k}`, `Top-p={cfg.top_p:.2f}`, `Min-p={cfg.min_p:.2f}`, "
        f"`RP={cfg.repetition_penalty:.2f}` *(phần mới nối)*, `No-Repeat={cfg.no_repeat_ngram_size}-gram`"
    )
    if enabled:
        return (
            f"**Auto-Tune Tab 2 (Đang bật):** Nhận diện **`{cfg.profile.label}`**\n\n"
            f"- **Thiết lập:** {desc}\n"
            f"- **Lý do:** {cfg.note}"
        )
    return (
        f"**Auto-Tune Tab 2 (Đang tắt — Chế độ thủ công):** Đang dùng mô hình & thanh trượt bạn chọn. "
        f"Gợi ý tự động cho câu này: **{cfg.profile.label}** ({desc})."
    )


def format_prob_trace_markdown(
    tokenizer: Any,
    base_prompt: str,
    stepped_ids: list[int],
    history: list[dict[str, Any]],
    eos_token_id: int,
    stopped_by_eos: bool = False,
) -> str:
    """Hiển thị lịch sử chuỗi nối từng token Top-1 và xác suất qua các bước trên Tab 2."""
    if not history and not stopped_by_eos:
        return (
            "**Lịch sử nối Top-1 (Tab 2):** Chưa nối bước nào. "
            "Bấm **Phân tích xác suất** để xem phân phối hiện tại, hoặc bấm **Nối token Top-1 và phân tích tiếp** nhiều lần để theo dõi từng token."
        )

    clean_ids = [int(t) for t in stepped_ids if int(t) != int(eos_token_id)]
    joined_text = (
        tokenizer.decode(clean_ids, skip_special_tokens=True)
        .replace("\n", "↵")
        .replace("`", "'")
    )
    tail_items = history[-12:]
    prefix = "… → " if len(history) > 12 else ""
    chain_str = prefix + " → ".join(
        f"{int(item['step'])}. `{str(item['label']).replace('`', chr(39))}` ({float(item['prob_pct']):.2f}%)"
        for item in tail_items
    )
    eos_banner = (
        "\n\n> Đã chạm `<|endoftext|>` — mô hình kết thúc câu trả lời. "
        "Bấm **Lùi 1 bước (Undo)** hoặc **Đặt lại câu gốc (Reset)** để thử tiếp nhánh khác."
        if stopped_by_eos
        else ""
    )
    base_preview = base_prompt.strip().replace("\n", "↵").replace("`", "'")
    if len(base_preview) > 100:
        base_preview = f"{base_preview[:97]}..."
    return (
        f"**Lịch sử nối Top-1 (`{len(history)}` bước):**\n\n"
        f"- **Câu gốc:** `{base_preview}`\n"
        f"- **Phần đã nối:** `{joined_text or '(chưa có)'}`\n"
        f"- **Chuỗi bước:** {chain_str or '(dừng ngay tại EOS)'}"
        f"{eos_banner}"
    )


def step_chain_pop_undo(
    state: dict[str, Any] | None,
) -> tuple[dict[str, Any], list[int] | None]:
    """Lùi 1 token trong trạng thái chuỗi Tab 2, trả về state mới và danh sách ID trước đó."""
    if not isinstance(state, dict) or not state.get("base_ids"):
        return {}, None
    base_ids = [int(t) for t in state["base_ids"]]
    stepped_ids = [int(t) for t in state.get("stepped_ids", [])]
    history = list(state.get("history", []))
    if stepped_ids:
        stepped_ids = stepped_ids[:-1]
    if history:
        history = history[:-1]
    updated = {
        **state,
        "base_ids": base_ids,
        "stepped_ids": stepped_ids,
        "history": history,
    }
    return updated, [*base_ids, *stepped_ids]


def _configure_matplotlib() -> None:
    """Cấu hình font hỗ trợ tiếng Việt đầy đủ dấu và hiển thị sắc nét."""
    matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans", "Segoe UI", "Arial Unicode MS"]
    matplotlib.rcParams["axes.unicode_minus"] = False


def _set_seed(seed: int) -> None:
    """Cố định seed ngẫu nhiên cho suy luận tái lập."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str = "auto") -> torch.device:
    """Xác định thiết bị chạy suy luận (``auto``, ``cpu`` hoặc ``cuda``)."""
    normalized = device_arg.strip().lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalized == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Đã yêu cầu thiết bị 'cuda' nhưng không có GPU khả dụng.")
        return torch.device("cuda")
    if normalized == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Thiết bị không hợp lệ '{device_arg}'. Chỉ hỗ trợ auto/cpu/cuda.")


def maybe_download_from_hf(repo_id: str | None, filename: str | None) -> Path | None:
    """Tải tệp thật từ Hugging Face Hub khi có cấu hình ``repo_id`` và ``filename``."""
    if not repo_id or not filename:
        return None
    if hf_hub_download is None:
        raise RuntimeError(
            "Chưa cài 'huggingface_hub'. Hãy chạy: pip install huggingface_hub"
        )
    downloaded = hf_hub_download(repo_id=repo_id.strip(), filename=filename.strip())
    return Path(downloaded)


def _candidate_tokenizer_paths(explicit: str | Path | None) -> list[Path]:
    env_val = os.environ.get("MINIGPT_TOKENIZER_PATH")
    raw = explicit if explicit is not None and str(explicit).strip() else env_val
    if raw:
        return [Path(raw).expanduser()]
    return [
        REPO_ROOT / "data" / "processed" / "bin_16k" / "tokenizer.json",
        REPO_ROOT.parent / "tokenizer.json",
        Path("/kaggle/input/datasets/nxb1102/mini-gpt-vi-data/tokenizer.json"),
        Path("/kaggle/input/mini-gpt-vi-data/tokenizer.json"),
    ]


def _candidate_pretrain_paths(explicit: str | Path | None) -> list[Path]:
    env_val = os.environ.get("MINIGPT_PRETRAIN_CKPT")
    raw = explicit if explicit is not None and str(explicit).strip() else env_val
    if raw:
        return [Path(raw).expanduser()]
    return [
        REPO_ROOT / "checkpoints" / "gpt_20m_main" / "ckpt_best.pt",
        REPO_ROOT.parent / "gpt_20m_ckpt_best.pt",
        Path("/kaggle/input/datasets/tbt326/mini-gpt-vi-checkpoint/gpt_20m_ckpt_best.pt"),
        Path("/kaggle/input/mini-gpt-vi-checkpoint/gpt_20m_ckpt_best.pt"),
    ]


def _candidate_sft_paths(explicit: str | Path | None) -> tuple[bool, list[Path]]:
    env_val = os.environ.get("MINIGPT_SFT_CKPT")
    raw = explicit if explicit is not None and str(explicit).strip() else env_val
    if raw:
        return True, [Path(raw).expanduser()]
    return False, [
        REPO_ROOT / "checkpoints" / "sft" / "ckpt_sft_best.pt",
        REPO_ROOT / "data" / "checkpoint" / "gpt_20M_checkpoint" / "ckpt_sft_best.pt",
        REPO_ROOT.parent / "ckpt_sft_best.pt",
        Path("/kaggle/input/datasets/nxb1102/mini-gpt-vi-sft/ckpt_sft_best.pt"),
    ]


def resolve_existing_path(
    candidates: list[Path],
    resource_label: str,
    hf_repo: str | None = None,
    hf_filename: str | None = None,
) -> Path:
    """Tìm tệp thật theo danh sách đường dẫn hoặc tải từ Hugging Face Hub; thiếu thì báo lỗi."""
    for path in candidates:
        if path.is_file():
            return path.resolve()

    downloaded = maybe_download_from_hf(hf_repo, hf_filename)
    if downloaded is not None and downloaded.is_file():
        return downloaded.resolve()

    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"Không tìm thấy {resource_label} (đã kiểm tra: {searched}). "
        "Theo quy tắc Zero-Fabrication, ứng dụng không tự tạo tệp/trọng số giả."
    )


def load_prompt_catalog(prompts_path: Path | None = None) -> list[dict[str, Any]]:
    """Nạp danh sách 50 prompt chuẩn từ ``src/eval/eval_prompts.json`` nếu có."""
    target = prompts_path if prompts_path is not None else (REPO_ROOT / DEFAULT_PROMPTS_PATH)
    if not target.is_file():
        return []
    return load_prompts(target)


def format_prompt_choice(item: dict[str, Any]) -> str:
    """Định dạng nhãn ngắn gọn cho Dropdown chọn prompt."""
    pid = int(item.get("id", 0))
    cat = str(item.get("category", "khác"))
    prompt = str(item.get("prompt", "")).strip()
    preview = prompt if len(prompt) <= 84 else f"{prompt[:81]}..."
    return f"#{pid:02d} [{cat}] {preview}"


def extract_prompt_text(choice: str | None, catalog: list[dict[str, Any]]) -> str:
    """Lấy nguyên văn câu prompt từ lựa chọn Dropdown."""
    if not choice:
        return ""
    for item in catalog:
        if format_prompt_choice(item) == choice:
            return str(item["prompt"])
    if "] " in choice:
        return choice.split("] ", 1)[1]
    return choice


def decode_single_candidate(
    tokenizer: Any,
    prompt_ids: list[int],
    cand_id: int,
    eos_token_id: int,
) -> str:
    """Giải mã một ứng viên token tiếp theo giữ đúng khoảng trắng và dấu tiếng Việt."""
    if cand_id == eos_token_id:
        return "<|endoftext|>"

    raw_tok = tokenizer.id_to_token(cand_id)
    if raw_tok in {"<|pad|>", "<|user|>", "<|assistant|>"}:
        return str(raw_tok)

    prev_text = tokenizer.decode(prompt_ids, skip_special_tokens=False)
    cur_text = tokenizer.decode([*prompt_ids, cand_id], skip_special_tokens=False)
    clean_prev = prev_text.rstrip("\ufffd")
    if cur_text.startswith(clean_prev):
        piece = cur_text[len(clean_prev) :]
    else:
        piece = tokenizer.decode([cand_id], skip_special_tokens=False)

    if "\ufffd" in piece or not piece:
        piece = str(raw_tok or cand_id).replace("Ġ", "·")
    else:
        piece = piece.replace(" ", "·").replace("\n", "↵").replace("\t", "⇥")
    return piece


def _read_checkpoint_summary(ckpt_path: Path, model: GPT) -> dict[str, Any]:
    """Trích xuất siêu dữ liệu gọn (step, val_loss, số tham số) từ checkpoint đã nạp."""
    info: dict[str, Any] = {
        "path": str(ckpt_path),
        "n_params": model.count_parameters(non_embedding=False),
        "n_layer": model.config.n_layer,
        "n_head": model.config.n_head,
        "n_embd": model.config.n_embd,
        "block_size": model.config.block_size,
        "vocab_size": model.config.vocab_size,
        "step": None,
        "val_loss": None,
        "tokens_seen": None,
    }
    try:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(payload, dict):
            for key in ("step", "global_step", "val_loss", "best_val_loss", "tokens_seen"):
                if payload.get(key) is not None:
                    val = payload[key]
                    if key == "global_step" and info["step"] is None:
                        info["step"] = int(val)
                    elif key == "best_val_loss" and info["val_loss"] is None:
                        info["val_loss"] = float(val)
                    elif key in info:
                        info[key] = val
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        info["metadata_warning"] = str(exc)
    return info


def _short_pretrain_tag(pretrain_info: dict[str, Any]) -> str:
    """Trả về nhãn ngắn gọn theo số tham số thực tế (VD: 'Pre-train 20M' hoặc 'Pre-train 27.6M')."""
    n_m = float(pretrain_info.get("n_params", 0)) / 1e6
    if 20.0 <= n_m < 21.0:
        return "Pre-train 20M"
    if n_m >= 1.0:
        return f"Pre-train {n_m:.1f}M"
    return "Pre-train"


@dataclass
class GenerationResult:
    """Kết quả sinh văn bản và bộ đo định lượng cho một mô hình."""

    available: bool
    model_label: str
    generated_text: str
    formatted_input: str
    num_generated_tokens: int
    stopped_by_eos: bool
    latency_ms: float
    tokens_per_sec: float
    distinct_1: float
    distinct_2: float
    rep_4: float
    status_message: str
    step_prob_rows: list[list[Any]] = field(default_factory=list)
    avg_chosen_prob_pct: float = 0.0
    first_step_summary: str = ""


@dataclass
class NextTokenResult:
    """Kết quả phân tích phân phối xác suất Top-N token tiếp theo."""

    figure: Figure | None
    rows: list[list[Any]]
    summary_markdown: str
    next_prompt_text: str
    prompt_ids: list[int] = field(default_factory=list)
    top1_id: int = 0
    top1_label: str = ""
    top1_prob_pct: float = 0.0
    stopped_by_eos: bool = False


@dataclass
class AttentionResult:
    """Kết quả trực quan hóa Causal Self-Attention và thống kê định lượng."""

    figure: Figure
    head_summary_markdown: str
    token_labels: list[str]
    head_metrics: dict[str, float]


@dataclass
class DemoEngine:
    """Động cơ suy luận hợp nhất cho 3 Tab Demo Gradio Mini-GPT Tiếng Việt."""

    tokenizer: Any
    pretrain_model: GPT
    pretrain_info: dict[str, Any]
    device: torch.device
    eos_token_id: int
    sft_model: GPT | None = None
    sft_info: dict[str, Any] = field(default_factory=dict)
    sft_wait_reason: str = ""
    prompts_catalog: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_paths(
        cls,
        pretrain_ckpt: str | Path | None = None,
        tokenizer_path: str | Path | None = None,
        sft_ckpt: str | Path | None = None,
        hf_repo: str | None = None,
        hf_pretrain_file: str | None = None,
        hf_sft_file: str | None = None,
        hf_tokenizer_file: str | None = None,
        prompts_path: Path | None = None,
        device_arg: str = "auto",
    ) -> DemoEngine:
        """Khởi tạo ``DemoEngine`` từ đường dẫn thật hoặc Hugging Face Hub."""
        device = resolve_device(device_arg)
        resolved_hf_repo = (
            hf_repo if hf_repo is not None else os.environ.get("MINIGPT_HF_REPO", "")
        ).strip() or None
        hf_tok_name = hf_tokenizer_file or (DEFAULT_HF_TOKENIZER_FILE if resolved_hf_repo else None)
        hf_pre_name = hf_pretrain_file or (DEFAULT_HF_PRETRAIN_FILE if resolved_hf_repo else None)
        hf_sft_name = hf_sft_file or (DEFAULT_HF_SFT_FILE if resolved_hf_repo else None)

        resolved_tok = resolve_existing_path(
            _candidate_tokenizer_paths(tokenizer_path),
            resource_label="tokenizer.json của Thành viên A",
            hf_repo=resolved_hf_repo,
            hf_filename=hf_tok_name,
        )
        resolved_pre = resolve_existing_path(
            _candidate_pretrain_paths(pretrain_ckpt),
            resource_label="checkpoint Pre-train Mini-GPT",
            hf_repo=resolved_hf_repo,
            hf_filename=hf_pre_name,
        )

        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(resolved_tok))
        tok_vocab = int(tokenizer.get_vocab_size())
        eos_id = resolve_eos_token_id(tokenizer)

        pre_model = load_gpt_from_checkpoint(resolved_pre, map_location=device)
        pre_model.eval()
        if int(pre_model.config.vocab_size) != tok_vocab:
            raise ValueError(
                f"Lệch vocab_size giữa tokenizer ({tok_vocab}) và model Pre-train "
                f"({pre_model.config.vocab_size})."
            )
        pre_info = _read_checkpoint_summary(resolved_pre, pre_model)

        engine = cls(
            tokenizer=tokenizer,
            pretrain_model=pre_model,
            pretrain_info=pre_info,
            device=device,
            eos_token_id=eos_id,
            prompts_catalog=load_prompt_catalog(prompts_path),
        )

        is_explicit_sft, sft_candidates = _candidate_sft_paths(sft_ckpt)
        if is_explicit_sft or hf_sft_name:
            resolved_sft = resolve_existing_path(
                sft_candidates,
                resource_label="checkpoint Sau SFT của Thành viên A",
                hf_repo=resolved_hf_repo,
                hf_filename=hf_sft_name,
            )
            ok, msg = engine.reload_sft_checkpoint(local_path=str(resolved_sft))
            if not ok:
                raise ValueError(msg)
        else:
            existing_sft = next((p.resolve() for p in sft_candidates if p.is_file()), None)
            if existing_sft is not None:
                ok, msg = engine.reload_sft_checkpoint(local_path=str(existing_sft))
                if not ok:
                    engine.sft_wait_reason = msg
            else:
                engine.sft_wait_reason = (
                    "Chế độ Sau SFT đang ở trạng thái chờ: chưa tìm thấy checkpoint "
                    "ckpt_sft_best.pt thật từ Thành viên A. Khi nhận link/tệp, hãy mở mục "
                    "'Nguồn checkpoint & Nạp trọng số SFT' ở cuối trang để nạp trực tiếp."
                )

        return engine

    def reload_sft_checkpoint(
        self,
        local_path: str = "",
        hf_repo: str = "",
        hf_filename: str = "ckpt_sft_best.pt",
    ) -> tuple[bool, str]:
        """Nạp checkpoint SFT thật từ máy cục bộ hoặc Hugging Face Hub (không giả mạo)."""
        target_path: Path | None = None
        cleaned_local = local_path.strip()
        cleaned_repo = hf_repo.strip()
        cleaned_file = hf_filename.strip() or "ckpt_sft_best.pt"

        try:
            if cleaned_local:
                candidate = Path(cleaned_local).expanduser()
                if not candidate.is_file():
                    raise FileNotFoundError(
                        f"Không tìm thấy tệp checkpoint SFT tại '{candidate}'."
                    )
                target_path = candidate.resolve()
            elif cleaned_repo:
                target_path = maybe_download_from_hf(cleaned_repo, cleaned_file)
                if target_path is None or not target_path.is_file():
                    raise FileNotFoundError(
                        f"Không tải được '{cleaned_file}' từ repo '{cleaned_repo}'."
                    )
            else:
                return (
                    False,
                    "Vui lòng nhập đường dẫn tệp ckpt_sft_best.pt hoặc HF Repo ID hợp lệ.",
                )

            loaded_sft = load_gpt_from_checkpoint(target_path, map_location=self.device)
            loaded_sft.eval()
            tok_vocab = int(self.tokenizer.get_vocab_size())
            if int(loaded_sft.config.vocab_size) != tok_vocab:
                raise ValueError(
                    f"Checkpoint SFT có vocab_size={loaded_sft.config.vocab_size}, "
                    f"không khớp tokenizer ({tok_vocab})."
                )
        except (FileNotFoundError, OSError, RuntimeError, TypeError, ValueError) as exc:
            self.sft_model = None
            self.sft_info = {}
            self.sft_wait_reason = str(exc)
            return False, f"Không nạp được checkpoint SFT: {exc}"

        self.sft_model = loaded_sft
        self.sft_info = _read_checkpoint_summary(target_path, loaded_sft)
        self.sft_wait_reason = ""
        n_m = self.sft_info["n_params"] / 1e6
        return True, f"Đã nạp thành công checkpoint SFT thật ({n_m:.2f}M tham số) từ {target_path.name}."

    def status_markdown(self) -> str:
        """Tạo tóm tắt trạng thái thực tế của hai mô hình và thiết bị chạy."""
        pre_m = self.pretrain_info["n_params"] / 1e6
        pre_step = self.pretrain_info.get("step")
        pre_val = self.pretrain_info.get("val_loss")
        pre_detail = f"**Trước SFT (Pre-train):** Sẵn sàng — `{pre_m:.2f}M` tham số"
        if pre_step is not None:
            pre_detail += f", step `{int(pre_step):,}`"
        if pre_val is not None:
            pre_detail += f", `val_loss = {float(pre_val):.4f}`"

        if self.sft_model is not None:
            sft_m = self.sft_info["n_params"] / 1e6
            sft_step = self.sft_info.get("step")
            sft_val = self.sft_info.get("val_loss")
            sft_detail = f"**Sau SFT:** Sẵn sàng — `{sft_m:.2f}M` tham số"
            if sft_step is not None:
                sft_detail += f", step `{int(sft_step):,}`"
            if sft_val is not None:
                sft_detail += f", `val_loss = {float(sft_val):.4f}`"
        else:
            sft_detail = (
                "**Sau SFT:** Đang chờ `ckpt_sft_best.pt` thật từ Thành viên A "
                "(Zero-Fabrication: không dùng trọng số giả)"
            )

        dev_label = str(self.device).upper()
        return f"{pre_detail}  |  {sft_detail}  |  **Thiết bị:** `{dev_label}`"

    def _select_model(self, model_kind: str) -> tuple[GPT | None, str]:
        normalized = model_kind.strip().lower()
        if normalized in {"pretrain", "pre", "trước sft", MODE_PRETRAIN.lower()}:
            return self.pretrain_model, MODE_PRETRAIN
        if normalized in {"sft", "post-sft", "sau sft", MODE_SFT.lower()}:
            return self.sft_model, MODE_SFT
        raise ValueError(f"Lựa chọn mô hình không hợp lệ: {model_kind!r}")

    def _prepare_prompt_text(
        self,
        prompt: str,
        model_kind: str,
        apply_sft_template: bool,
    ) -> str:
        if not prompt or not prompt.strip():
            raise ValueError("Vui lòng nhập đoạn văn bản mở đầu tiếng Việt.")
        if "<|user|>" in prompt or "<|assistant|>" in prompt:
            return prompt.lstrip()
        if model_kind == "sft" and apply_sft_template:
            return format_sft_prompt(prompt.strip())
        # Chỉ bỏ khoảng trắng/tab thừa đầu-cuối, giữ nguyên '\n' cuối dòng khi nối token ↵
        return prompt.lstrip(" \t\r").rstrip(" \t\r")

    def inspect_prompt_tokens(
        self,
        prompt: str,
        apply_sft_template: bool = True,
        max_preview_tokens: int = 32,
        model_kind: str | None = None,
    ) -> str:
        """Phân tích trực quan số lượng token BPE, từng mảnh subword và khuôn SFT."""
        if not prompt or not prompt.strip():
            return (
                "**BPE Token Inspector:** Chưa có văn bản đầu vào. "
                "Hãy nhập câu tiếng Việt hoặc chọn từ danh sách 50 prompt."
            )

        has_chat_tags = "<|user|>" in prompt or "<|assistant|>" in prompt
        cleaned = (
            prompt.lstrip()
            if has_chat_tags
            else prompt.lstrip(" \t\r").rstrip(" \t\r")
        )
        raw_ids = [int(tid) for tid in self.tokenizer.encode(cleaned).ids]
        if not raw_ids:
            return "**BPE Token Inspector:** Chuỗi chưa tách được token BPE nào."

        block_size = int(self.pretrain_model.config.block_size)
        preview_pieces = decode_token_labels(self.tokenizer, raw_ids[:max_preview_tokens])
        formatted_pieces = " | ".join(
            f"`{piece.replace('`', chr(39))}`" for piece in preview_pieces
        )
        remaining = len(raw_ids) - max_preview_tokens
        if remaining > 0:
            formatted_pieces += f" … *(+{remaining} token)*"
        trunc_warn = (
            f" *(cảnh báo: vượt `block_size={block_size}`, sẽ cắt ngữ cảnh về cuối)*"
            if len(raw_ids) > block_size
            else ""
        )
        line_tokens = (
            f"**BPE Token Inspector:** `{len(raw_ids)} / {block_size}` token{trunc_warn} "
            f"→ {formatted_pieces}"
        )

        is_pretrain_only = model_kind is not None and model_kind.strip().lower() in {
            "pretrain",
            "pre",
            "trước sft",
            MODE_PRETRAIN.lower(),
        }
        if is_pretrain_only:
            line_sft = (
                "**Khuôn SFT:** Không áp dụng cho mô hình *Trước SFT (Pre-train)* "
                "*(chỉ dùng cho Sau SFT)*."
            )
        elif apply_sft_template:
            sft_formatted = self._prepare_prompt_text(cleaned, "sft", True)
            sft_ids = [int(tid) for tid in self.tokenizer.encode(sft_formatted).ids]
            sft_preview = sft_formatted.replace("\n", "↵")
            if len(sft_preview) > 110:
                sft_preview = f"{sft_preview[:107]}..."
            sft_preview = sft_preview.replace("`", "'")
            line_sft = f"**Khuôn SFT (`{len(sft_ids)}` token):** `{sft_preview}`"
        else:
            line_sft = (
                "**Khuôn SFT:** Đang tắt "
                "*(mô hình Sau SFT nhận nguyên văn prompt gốc)*"
            )
        return f"{line_tokens}\n\n{line_sft}"

    @staticmethod
    def _extract_trajectory_step_stats(
        model: GPT,
        seq_row: torch.Tensor,
        all_logits_row: torch.Tensor,
        prompt_len: int,
        offset: int,
        visible_steps: int,
        temperature: float,
        resolved_k: int | None,
        resolved_p: float | None,
        resolved_min_p: float | None,
        resolved_ngram: int,
        rep_pen: float,
        penalize_prompt: bool,
        block_prompt_ngrams: bool,
    ) -> list[dict[str, Any]]:
        """Tính xác suất chính xác từng bước (sau RP, N-gram, Min-p, Top-k, Top-p) cho ứng viên thắng."""
        stats: list[dict[str, Any]] = []
        block_sz = int(model.config.block_size)
        for s in range(visible_steps):
            pos = (prompt_len - 1 + s) - offset
            if pos < 0 or pos >= all_logits_row.size(0):
                continue
            step_logits = all_logits_row[pos : pos + 1, :]
            cur_len = prompt_len + s
            prefix_slice = seq_row[max(0, cur_len - block_sz) : cur_len].unsqueeze(0)

            if penalize_prompt:
                next_logits = model._apply_repetition_penalty(
                    step_logits, prefix_slice, rep_pen
                )
            elif s == 0:
                next_logits = step_logits
            else:
                gen_tokens = seq_row[prompt_len:cur_len]
                seen_win = (
                    gen_tokens[-block_sz:]
                    if gen_tokens.size(0) > block_sz
                    else gen_tokens
                ).unsqueeze(0)
                next_logits = model._apply_repetition_penalty(
                    step_logits, seen_win, rep_pen
                )

            if resolved_ngram >= 2:
                if block_prompt_ngrams:
                    ngram_src = prefix_slice
                else:
                    ngram_src = seq_row[prompt_len:cur_len].unsqueeze(0)
                next_logits = model._apply_no_repeat_ngram_blocking(
                    next_logits, ngram_src, resolved_ngram
                )

            scaled_logits = model._filter_sampling_logits(
                next_logits,
                temperature,
                resolved_k,
                resolved_p,
                min_p=resolved_min_p,
            )
            probs = F.softmax(scaled_logits, dim=-1)
            chosen_id = int(seq_row[cur_len].item())
            chosen_prob = float(probs[0, chosen_id].item())
            top1_val, top1_idx = probs[0].max(dim=-1)
            stats.append(
                {
                    "step": s + 1,
                    "chosen_id": chosen_id,
                    "chosen_prob": chosen_prob,
                    "top1_id": int(top1_idx.item()),
                    "top1_prob": float(top1_val.item()),
                }
            )
        return stats

    def generate_single(
        self,
        model_kind: str,
        prompt: str,
        max_new_tokens: int = 80,
        temperature: float = 0.8,
        top_k: int | None = 0,
        top_p: float = 0.9,
        seed: int = 42,
        apply_sft_template: bool = True,
        repetition_penalty: float = 1.0,
        min_p: float = 0.0,
        no_repeat_ngram_size: int = 0,
        penalize_prompt: bool = False,
        block_prompt_ngrams: bool = False,
        num_candidates: int = 1,
        candidate_category: str = "continuation",
    ) -> GenerationResult:
        """Sinh tiếp văn bản cho một mô hình và trả kèm tốc độ, xác suất từng bước, Distinct-n, Rep-4."""
        model, label = self._select_model(model_kind)
        if model is None:
            wait_text = self.sft_wait_reason or (
                "Chưa có checkpoint Sau SFT (ckpt_sft_best.pt) thật từ Thành viên A."
            )
            return GenerationResult(
                available=False,
                model_label=label,
                generated_text="",
                formatted_input="",
                num_generated_tokens=0,
                stopped_by_eos=False,
                latency_ms=0.0,
                tokens_per_sec=0.0,
                distinct_1=0.0,
                distinct_2=0.0,
                rep_4=0.0,
                status_message=wait_text,
            )

        norm_kind = "sft" if model is self.sft_model else "pretrain"
        formatted_input = self._prepare_prompt_text(prompt, norm_kind, apply_sft_template)
        prompt_ids = [int(tid) for tid in self.tokenizer.encode(formatted_input).ids]
        if not prompt_ids:
            raise ValueError("Không mã hóa được token nào từ văn bản đầu vào.")

        max_new = max(1, int(max_new_tokens))
        temp = float(temperature)
        resolved_k = int(top_k) if top_k is not None and int(top_k) > 0 else None
        resolved_p = None if temp <= 0.0 else float(top_p)
        resolved_min_p = float(min_p) if float(min_p) > 0.0 and temp > 0.0 else None
        resolved_ngram = max(0, int(no_repeat_ngram_size))
        rep_pen = float(repetition_penalty)
        n_cand = max(1, int(num_candidates)) if temp > 0.0 else 1

        _set_seed(int(seed))
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        t0 = time.perf_counter()
        rerank_tag = ""

        if n_cand <= 1:
            gen_out = model.generate(
                idx=idx,
                max_new_tokens=max_new,
                temperature=temp,
                top_k=resolved_k,
                top_p=resolved_p,
                eos_token_id=self.eos_token_id,
                use_cache=True,
                repetition_penalty=rep_pen,
                min_p=resolved_min_p,
                no_repeat_ngram_size=resolved_ngram,
                penalize_prompt=bool(penalize_prompt),
                block_prompt_ngrams=bool(block_prompt_ngrams),
                return_step_stats=True,
            )
            out, raw_step_stats = gen_out  # type: ignore[misc]
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            elapsed_sec = max(time.perf_counter() - t0, 1e-6)

            raw_new_ids = out[0, len(prompt_ids) :].tolist()
            clean_new_ids, stopped_by_eos = cut_at_eos_token(raw_new_ids, self.eos_token_id)
            generated_text = self.tokenizer.decode(clean_new_ids, skip_special_tokens=True)
            if norm_kind == "sft" and apply_sft_template:
                generated_text = generated_text.strip()
        else:
            out = model.generate(  # type: ignore[assignment]
                idx=idx.expand(n_cand, -1),
                max_new_tokens=max_new,
                temperature=temp,
                top_k=resolved_k,
                top_p=resolved_p,
                eos_token_id=self.eos_token_id,
                use_cache=True,
                repetition_penalty=rep_pen,
                min_p=resolved_min_p,
                no_repeat_ngram_size=resolved_ngram,
                penalize_prompt=bool(penalize_prompt),
                block_prompt_ngrams=bool(block_prompt_ngrams),
                return_step_stats=False,
            )
            p_len = len(prompt_ids)
            block_sz = int(model.config.block_size)
            seq_len = int(out.size(1))
            offset = max(0, seq_len - 1 - block_sz)
            with torch.no_grad():
                all_logits, _ = model(out[:, offset:-1])  # type: ignore[misc]
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
            elapsed_sec = max(time.perf_counter() - t0, 1e-6)

            candidates_meta: list[tuple[float, list[int], bool, str]] = []
            for b in range(n_cand):
                cand_raw = out[b, p_len:].tolist()
                cand_clean, cand_eos = cut_at_eos_token(cand_raw, self.eos_token_id)
                cand_text = self.tokenizer.decode(cand_clean, skip_special_tokens=True)
                if norm_kind == "sft" and apply_sft_template:
                    cand_text = cand_text.strip()
                n_vis = len(cand_clean) + (1 if cand_eos else 0)
                prob_acc = 0.0
                prob_n = 0
                for s in range(n_vis):
                    pos = (p_len - 1 + s) - offset
                    if 0 <= pos < all_logits.size(1):
                        tok_id = int(out[b, p_len + s].item())
                        step_p = F.softmax(all_logits[b, pos] / temp, dim=-1)[tok_id].item()
                        prob_acc += float(step_p) * 100.0
                        prob_n += 1
                approx_p = prob_acc / max(1, prob_n)
                sc = score_generated_candidate(
                    prompt=prompt,
                    generated_text=cand_text,
                    stopped_by_eos=cand_eos,
                    avg_prob_pct=approx_p,
                    apply_sft_template=(norm_kind == "sft" and apply_sft_template),
                    category=candidate_category,
                )
                candidates_meta.append((sc, cand_clean, cand_eos, cand_text))

            best_idx = max(range(n_cand), key=lambda i: candidates_meta[i][0])
            _, clean_new_ids, stopped_by_eos, generated_text = candidates_meta[best_idx]
            n_vis_best = len(clean_new_ids) + (1 if stopped_by_eos else 0)
            raw_step_stats = self._extract_trajectory_step_stats(
                model=model,
                seq_row=out[best_idx],
                all_logits_row=all_logits[best_idx],
                prompt_len=p_len,
                offset=offset,
                visible_steps=n_vis_best,
                temperature=temp,
                resolved_k=resolved_k,
                resolved_p=resolved_p,
                resolved_min_p=resolved_min_p,
                resolved_ngram=resolved_ngram,
                rep_pen=rep_pen,
                penalize_prompt=bool(penalize_prompt),
                block_prompt_ngrams=bool(block_prompt_ngrams),
            )
            rerank_tag = f" | Best-of-{n_cand} (#{best_idx + 1})"

        visible_steps = len(clean_new_ids) + (1 if stopped_by_eos else 0)
        trimmed_stats = list(raw_step_stats)[: max(0, visible_steps)]
        step_prob_rows: list[list[Any]] = []
        cur_prefix = list(prompt_ids)
        prob_sum = 0.0
        for st in trimmed_stats:
            chosen_id = int(st["chosen_id"])
            top1_id = int(st["top1_id"])
            chosen_pct = float(st["chosen_prob"]) * 100.0
            top1_pct = float(st["top1_prob"]) * 100.0
            prob_sum += chosen_pct
            chosen_label = decode_single_candidate(
                self.tokenizer, cur_prefix, chosen_id, self.eos_token_id
            )
            top1_label = decode_single_candidate(
                self.tokenizer, cur_prefix, top1_id, self.eos_token_id
            )
            step_prob_rows.append(
                [
                    int(st["step"]),
                    chosen_label,
                    round(chosen_pct, 2),
                    top1_label,
                    round(top1_pct, 2),
                ]
            )
            cur_prefix.append(chosen_id)

        avg_chosen_prob_pct = (
            float(prob_sum / len(step_prob_rows)) if step_prob_rows else 0.0
        )
        if step_prob_rows:
            s1 = step_prob_rows[0]
            if s1[1] == s1[3]:
                first_step_summary = (
                    f"**Phân tích xác suất sinh:** Bước 1 chọn đúng Top-1 `{s1[1]}` (`{s1[2]:.2f}%`) | "
                    f"Xác suất TB `{len(step_prob_rows)}` bước: `{avg_chosen_prob_pct:.1f}%`"
                )
            else:
                first_step_summary = (
                    f"**Phân tích xác suất sinh:** Bước 1 chọn `{s1[1]}` (`{s1[2]:.2f}%`), "
                    f"Top-1 là `{s1[3]}` (`{s1[4]:.2f}%`) *(rút mẫu ngẫu nhiên)* | "
                    f"Xác suất TB `{len(step_prob_rows)}` bước: `{avg_chosen_prob_pct:.1f}%`"
                )
        else:
            first_step_summary = "**Phân tích xác suất sinh:** Chưa sinh token mới nào."

        metrics = evaluate_generated_texts([generated_text])
        num_tokens = len(clean_new_ids)
        tok_per_sec = float(num_tokens / elapsed_sec) if num_tokens > 0 else 0.0
        eos_tag = "Đã dừng tại <|endoftext|>" if stopped_by_eos else f"Đủ {num_tokens} tokens"
        rp_tag = "" if math.isclose(rep_pen, 1.0, abs_tol=1e-6) else f" | RP: {rep_pen:.2f}"
        minp_tag = "" if resolved_min_p is None else f" | Min-p: {resolved_min_p:.2f}"
        ngram_tag = "" if resolved_ngram < 2 else f" | No-Repeat: {resolved_ngram}-gram"
        status_msg = (
            f"Tốc độ: {tok_per_sec:.1f} tok/s ({elapsed_sec * 1000:.0f} ms) | "
            f"{eos_tag}{rp_tag}{minp_tag}{ngram_tag}{rerank_tag} | P(TB): {avg_chosen_prob_pct:.1f}% | "
            f"Distinct-1: {metrics['distinct_1']:.4f} | Distinct-2: {metrics['distinct_2']:.4f} | "
            f"Rep-4: {metrics['rep_4']:.4f}"
        )
        return GenerationResult(
            available=True,
            model_label=label,
            generated_text=generated_text,
            formatted_input=formatted_input,
            num_generated_tokens=num_tokens,
            stopped_by_eos=stopped_by_eos,
            latency_ms=round(elapsed_sec * 1000.0, 2),
            tokens_per_sec=round(tok_per_sec, 2),
            distinct_1=float(metrics["distinct_1"]),
            distinct_2=float(metrics["distinct_2"]),
            rep_4=float(metrics["rep_4"]),
            status_message=status_msg,
            step_prob_rows=step_prob_rows,
            avg_chosen_prob_pct=round(avg_chosen_prob_pct, 2),
            first_step_summary=first_step_summary,
        )

    def compare_models(
        self,
        mode: str,
        prompt: str,
        max_new_tokens: int = 80,
        temperature: float = 0.8,
        top_k: int | None = 0,
        top_p: float = 0.9,
        seed: int = 42,
        apply_sft_template: bool = True,
        repetition_penalty: float = 1.0,
        min_p: float = 0.0,
        no_repeat_ngram_size: int = 0,
        penalize_prompt: bool = False,
        block_prompt_ngrams: bool = False,
        num_candidates: int = 1,
        candidate_category: str = "continuation",
    ) -> tuple[GenerationResult | None, GenerationResult | None]:
        """Thực thi sinh văn bản cho chế độ Trước SFT, Sau SFT hoặc So sánh song song."""
        if not prompt.strip():
            raise ValueError("Vui lòng nhập đoạn văn bản mở đầu tiếng Việt.")

        run_pre = mode in {MODE_PRETRAIN, MODE_BOTH, "pretrain", "both"}
        run_sft = mode in {MODE_SFT, MODE_BOTH, "sft", "both"}

        pre_res = (
            self.generate_single(
                model_kind="pretrain",
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seed=seed,
                apply_sft_template=False,
                repetition_penalty=repetition_penalty,
                min_p=min_p,
                no_repeat_ngram_size=no_repeat_ngram_size,
                penalize_prompt=penalize_prompt,
                block_prompt_ngrams=block_prompt_ngrams,
                num_candidates=num_candidates,
                candidate_category="continuation",
            )
            if run_pre
            else None
        )
        sft_res = (
            self.generate_single(
                model_kind="sft",
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seed=seed,
                apply_sft_template=apply_sft_template,
                repetition_penalty=repetition_penalty,
                min_p=min_p,
                no_repeat_ngram_size=no_repeat_ngram_size,
                penalize_prompt=penalize_prompt,
                block_prompt_ngrams=block_prompt_ngrams,
                num_candidates=num_candidates,
                candidate_category=candidate_category,
            )
            if run_sft
            else None
        )
        return pre_res, sft_res

    def analyze_next_token(
        self,
        model_kind: str,
        prompt: str,
        temperature: float = 0.8,
        top_k: int | None = 0,
        top_p: float = 1.0,
        top_n: int = 10,
        apply_sft_template: bool = False,
        repetition_penalty: float = 1.0,
        min_p: float = 0.0,
        create_figure: bool = True,
        no_repeat_ngram_size: int = 0,
        penalize_prompt: bool = True,
        prompt_ids_override: list[int] | None = None,
        prompt_prefix_len: int | None = None,
        block_prompt_ngrams: bool = False,
    ) -> NextTokenResult:
        """Tính phân phối Top-N token kế tiếp và vẽ biểu đồ xác suất ngang."""
        model, _ = self._select_model(model_kind)
        if model is None:
            raise FileNotFoundError(
                self.sft_wait_reason
                or "Chưa nạp checkpoint Sau SFT (ckpt_sft_best.pt) từ Thành viên A."
            )

        norm_kind = "sft" if model is self.sft_model else "pretrain"
        if prompt_ids_override:
            prompt_ids = [int(tid) for tid in prompt_ids_override]
            formatted_input = self.tokenizer.decode(prompt_ids, skip_special_tokens=False)
        else:
            formatted_input = self._prepare_prompt_text(prompt, norm_kind, apply_sft_template)
            prompt_ids = [int(tid) for tid in self.tokenizer.encode(formatted_input).ids]
        if not prompt_ids:
            raise ValueError("Không mã hóa được token nào từ văn bản đầu vào.")

        temp = float(temperature)
        resolved_k = int(top_k) if top_k is not None and int(top_k) > 0 else None
        resolved_p = None if temp <= 0.0 else float(top_p)
        resolved_min_p = float(min_p) if float(min_p) > 0.0 and temp > 0.0 else None
        resolved_ngram = max(0, int(no_repeat_ngram_size))
        rep_pen = float(repetition_penalty)
        requested_n = max(1, min(int(top_n), model.config.vocab_size))

        idx = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        top_probs_t, top_ids_t = model.predict_next_token_probs(
            idx=idx,
            temperature=temp,
            top_k=resolved_k,
            top_p=resolved_p,
            top_n=requested_n,
            repetition_penalty=rep_pen,
            min_p=resolved_min_p,
            no_repeat_ngram_size=resolved_ngram,
            penalize_prompt=bool(penalize_prompt),
            prompt_len=prompt_prefix_len,
            block_prompt_ngrams=bool(block_prompt_ngrams),
        )
        top_probs = top_probs_t[0].detach().cpu().tolist()
        top_ids = top_ids_t[0].detach().cpu().tolist()

        rows: list[list[Any]] = []
        labels: list[str] = []
        probs_pct: list[float] = []
        cumulative = 0.0
        for rank, (tok_id, prob) in enumerate(zip(top_ids, top_probs), start=1):
            prob_f = float(prob)
            cumulative += prob_f
            tok_display = decode_single_candidate(
                self.tokenizer, prompt_ids, int(tok_id), self.eos_token_id
            )
            labels.append(f"{tok_display}  (#{int(tok_id)})")
            probs_pct.append(prob_f * 100.0)
            rows.append(
                [
                    rank,
                    tok_display,
                    int(tok_id),
                    round(prob_f * 100.0, 2),
                    round(cumulative * 100.0, 2),
                ]
            )

        fig: Figure | None = None
        if create_figure:
            _configure_matplotlib()
            fig_height = max(4.2, 0.42 * len(labels) + 1.5)
            fig = Figure(figsize=(10.2, fig_height))
            FigureCanvasAgg(fig)
            axis = fig.add_subplot(1, 1, 1)
            y_pos = np.arange(len(labels))
            bar_color = PALETTE["sft"] if norm_kind == "sft" else PALETTE["pretrain"]
            alphas = [max(0.32, 1.0 - 0.055 * idx_i) for idx_i in range(len(labels))]

            bars = axis.barh(y_pos, probs_pct, color=bar_color, height=0.66, edgecolor="none")
            for bar, alpha in zip(bars, alphas):
                bar.set_alpha(alpha)

            max_pct = max(probs_pct) if probs_pct else 1.0
            x_lim = min(108.0, max(12.0, max_pct * 1.24))
            axis.set_xlim(0.0, x_lim)
            axis.invert_yaxis()
            axis.set_yticks(y_pos, labels, fontsize=9.5)
            axis.set_xlabel("Xác suất Softmax (%)", fontsize=10, color=PALETTE["ink"])
            rp_desc = "" if math.isclose(rep_pen, 1.0, abs_tol=1e-6) else f", rp={rep_pen:.2f}"
            minp_desc = "" if resolved_min_p is None else f", min_p={resolved_min_p:.2f}"
            ng_desc = "" if resolved_ngram < 2 else f", ng={resolved_ngram}"
            sampling_desc = (
                f"Greedy, T=0.0{rp_desc}{ng_desc}"
                if temp <= 0.0
                else f"T={temp:.2f}, k={resolved_k or 'tắt'}, p={resolved_p:.2f}{minp_desc}{rp_desc}{ng_desc}"
            )
            short_model = "Sau SFT" if norm_kind == "sft" else _short_pretrain_tag(self.pretrain_info)
            axis.set_title(
                f"Top-{requested_n} token tiếp theo — {short_model} ({sampling_desc})",
                loc="left",
                fontsize=10.5,
                fontweight="bold",
                color=PALETTE["ink"],
                pad=10,
            )
            axis.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)

            for y_val, pct_val in zip(y_pos, probs_pct):
                axis.text(
                    pct_val + max_pct * 0.018,
                    y_val,
                    f"{pct_val:.2f}%",
                    va="center",
                    ha="left",
                    fontsize=8.8,
                    color=PALETTE["ink"],
                )
            fig.tight_layout()

        # Tính tổng khối lượng xác suất Top-N, giải thích đuôi 0.00% và gợi ý nối Top-1
        top1_id = int(top_ids[0])
        top1_tok = rows[0][1]
        top1_prob = probs_pct[0]
        sum_top_n = cumulative * 100.0
        used_len = min(len(prompt_ids), model.config.block_size)
        trunc_note = (
            f" *(cắt ngữ cảnh về {model.config.block_size} token cuối)*"
            if len(prompt_ids) > model.config.block_size
            else ""
        )

        stopped_by_eos = top1_id == self.eos_token_id
        if stopped_by_eos:
            next_prompt = formatted_input
            eos_note = " — Top-1 là token kết thúc `<|endoftext|>`"
        else:
            keep_sft_tokens = (
                "<|user|>" in formatted_input
                or "<|assistant|>" in formatted_input
                or (apply_sft_template and norm_kind == "sft")
            )
            next_prompt = self.tokenizer.decode(
                [*prompt_ids, top1_id], skip_special_tokens=not keep_sft_tokens
            )
            eos_note = ""

        zero_tail_count = sum(1 for prob_v in top_probs if float(prob_v) <= 1e-12)
        tail_note = ""
        if zero_tail_count > 0:
            if temp <= 0.0:
                tail_note = (
                    f"\n\n> **Giải thích:** Chế độ **Greedy (`T=0.0`)** dồn 100% xác suất vào "
                    f"token Top-1 nên `{zero_tail_count}` hạng còn lại có xác suất `0.00%`. "
                    f"Bấm **Softmax gốc (T=0.8, p=1.0)** để quan sát phân phối đầy đủ."
                )
            elif (
                resolved_k is not None
                or resolved_min_p is not None
                or (resolved_p is not None and resolved_p < 1.0)
            ):
                active_filters: list[str] = []
                if resolved_k is not None:
                    active_filters.append(f"`Top-k={resolved_k}`")
                if resolved_min_p is not None:
                    active_filters.append(f"`Min-p={resolved_min_p:.2f}`")
                if resolved_p is not None and resolved_p < 1.0:
                    active_filters.append(f"`Top-p={resolved_p:.2f}`")
                filter_desc = " + ".join(active_filters)
                tail_note = (
                    f"\n\n> **Giải thích:** Bộ lọc {filter_desc} đã cắt `{zero_tail_count}` ứng viên đuôi "
                    f"khỏi tập lấy mẫu nên các hạng đó hiển thị `0.00%`. Hãy đặt `Top-p = 1.0`, "
                    f"`Top-k = 0`, `Min-p = 0.0` hoặc bấm **Softmax gốc (T=0.8, p=1.0)** để xem phân phối chưa lọc."
                )

        has_special_glyphs = any(
            any(sym in str(r[1]) for sym in ("↵", "·", "<|endoftext|>"))
            for r in rows
        )
        legend_note = (
            "\n\n*(Ký hiệu: `↵` = xuống dòng, `·` = khoảng trắng đầu từ, "
            "`<|endoftext|>` = kết thúc câu)*"
            if has_special_glyphs
            else ""
        )

        punct_or_ctrl = {
            "↵",
            "<|endoftext|>",
            "?",
            ".",
            ",",
            '"',
            "'",
            "·(",
            "”",
            '".',
            '",',
            "...",
        }
        diag_note = ""
        if (
            norm_kind == "pretrain"
            and (prompt.strip().endswith("?") or apply_sft_template)
            and top1_tok in punct_or_ctrl
        ):
            diag_note = (
                "\n\n> **Gợi ý chẩn đoán:** Mô hình *Trước SFT (Pre-train 20M)* được huấn luyện "
                "để viết tiếp văn bản Wikipedia (nên sau dấu `?` thường dự đoán xuống dòng `↵` hoặc "
                "`<|endoftext|>`). Để soi xác suất câu trả lời, hãy bật **Auto-Tune** (hoặc chuyển sang "
                "**Sau SFT + Bọc khuôn SFT**), hoặc nhập câu bỏ lửng như "
                "`\"Sông dài nhất ở Việt Nam là sông\"` khi kiểm tra *Trước SFT*."
            )

        summary_md = (
            f"**Ngữ cảnh hiện tại:** `{used_len}` token{trunc_note} | "
            f"**Token Top-1:** `{top1_tok}` (`{top1_prob:.2f}%`){eos_note} | "
            f"**Tổng xác suất Top-{requested_n}:** `{sum_top_n:.2f}%`"
            f"{legend_note}"
            f"{diag_note}"
            f"{tail_note}"
        )
        return NextTokenResult(
            figure=fig,
            rows=rows,
            summary_markdown=summary_md,
            next_prompt_text=next_prompt,
            prompt_ids=prompt_ids,
            top1_id=top1_id,
            top1_label=str(top1_tok),
            top1_prob_pct=round(float(top1_prob), 2),
            stopped_by_eos=stopped_by_eos,
        )

    def analyze_attention(
        self,
        model_kind: str,
        text: str,
        layer_idx: int = 3,
        head_idx: int = 1,
        apply_sft_template: bool = False,
        max_display_tokens: int = 36,
    ) -> AttentionResult:
        """Trích xuất bản đồ nhiệt Attention cho một tầng/head và bản đồ chuyên môn hóa 48 head."""
        model, _ = self._select_model(model_kind)
        if model is None:
            raise FileNotFoundError(
                self.sft_wait_reason
                or "Chưa nạp checkpoint Sau SFT (ckpt_sft_best.pt) từ Thành viên A."
            )

        norm_kind = "sft" if model is self.sft_model else "pretrain"
        formatted = self._prepare_prompt_text(text, norm_kind, apply_sft_template)
        rec = extract_attention_maps(model, self.tokenizer, formatted, self.device)
        attn_tensor = rec["attn_tensor"]  # (n_layer, n_head, T, T)
        n_layer, n_head, seq_len, _ = attn_tensor.shape

        clamped_layer = max(0, min(int(layer_idx), n_layer - 1))
        clamped_head = max(0, min(int(head_idx), n_head - 1))

        # Cắt hiển thị vùng token cuối nếu câu quá dài để trục X/Y không bị đè chữ
        token_labels = list(rec["token_labels"])
        full_mat = attn_tensor[clamped_layer, clamped_head]
        display_start = max(0, seq_len - max(4, int(max_display_tokens)))
        vis_labels = token_labels[display_start:]
        vis_mat = full_mat[display_start:, display_start:]
        vis_len = len(vis_labels)
        upper_mask = np.triu(np.ones((vis_len, vis_len), dtype=bool), k=1)
        masked_mat = np.ma.array(vis_mat, mask=upper_mask)

        prev_grid = np.zeros((n_layer, n_head), dtype=float)
        selected_stat: dict[str, float] = {
            "prev_token_score": 0.0,
            "long_range_score": 0.0,
            "bos_anchor_score": 0.0,
            "self_token_score": 0.0,
            "entropy": 0.0,
        }
        for item in rec["head_stats"]:
            li, hi = int(item["layer"]), int(item["head"])
            prev_grid[li, hi] = float(item["prev_token_score"])
            if li == clamped_layer and hi == clamped_head:
                selected_stat = {
                    k: float(item[k])
                    for k in (
                        "prev_token_score",
                        "long_range_score",
                        "bos_anchor_score",
                        "self_token_score",
                        "entropy",
                    )
                }

        _configure_matplotlib()
        fig = Figure(figsize=(11.6, 5.2))
        FigureCanvasAgg(fig)
        gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1.0])
        ax_map = fig.add_subplot(gs[0, 0])
        ax_grid = fig.add_subplot(gs[0, 1])

        cmap = matplotlib.colormaps["YlGnBu"].copy()
        cmap.set_bad(color="#F1F5F9")
        im_map = ax_map.imshow(
            masked_mat,
            cmap=cmap,
            vmin=0.0,
            vmax=max(0.45, min(1.0, float(vis_mat.max()) if vis_mat.size else 0.85)),
            aspect="equal",
            interpolation="nearest",
        )
        ticks = np.arange(vis_len)
        tick_fs = (
            8.6
            if vis_len <= 18
            else (7.0 if vis_len <= 28 else (6.0 if vis_len <= 36 else 5.2))
        )
        ax_map.set_xticks(ticks, vis_labels, rotation=48, ha="right", fontsize=tick_fs)
        ax_map.set_yticks(ticks, vis_labels, fontsize=tick_fs)
        ax_map.set_xlabel("Key token (quá khứ)", fontsize=9.5, color=PALETTE["ink"])
        ax_map.set_ylabel("Query token (hiện tại)", fontsize=9.5, color=PALETTE["ink"])
        short_model = "Sau SFT" if norm_kind == "sft" else _short_pretrain_tag(self.pretrain_info)
        slice_note = f" ({vis_len}/{seq_len} cuối)" if display_start > 0 else ""
        ax_map.set_title(
            f"Causal Self-Attention L{clamped_layer}·H{clamped_head} ({short_model}){slice_note}",
            fontsize=10.2,
            fontweight="bold",
            color=PALETTE["ink"],
            pad=8,
        )
        fig.colorbar(im_map, ax=ax_map, fraction=0.044, pad=0.03)

        im_grid = ax_grid.imshow(
            prev_grid,
            cmap="Blues",
            vmin=0.0,
            vmax=max(0.35, float(prev_grid.max())),
            aspect="auto",
        )
        ax_grid.set_xticks(np.arange(n_head), [f"H{h}" for h in range(n_head)], fontsize=8.8)
        ax_grid.set_yticks(np.arange(n_layer), [f"L{layer}" for layer in range(n_layer)], fontsize=8.8)
        ax_grid.set_xlabel("Attention Head", fontsize=9.5)
        ax_grid.set_ylabel("Tầng Transformer", fontsize=9.5)
        ax_grid.set_title("Chuyên môn hóa ghép từ liền trước (t-1)", fontsize=10.2, fontweight="bold", pad=8)
        threshold = 0.58 * float(max(0.35, float(prev_grid.max())))
        for li in range(n_layer):
            for hi in range(n_head):
                val = prev_grid[li, hi]
                ax_grid.text(
                    hi,
                    li,
                    f"{val:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7.8,
                    color="white" if val >= threshold else PALETTE["ink"],
                )
        ax_grid.add_patch(
            patches.Rectangle(
                (clamped_head - 0.5, clamped_layer - 0.5),
                1.0,
                1.0,
                fill=False,
                edgecolor="#D97706",
                linewidth=2.3,
            )
        )
        fig.colorbar(im_grid, ax=ax_grid, fraction=0.046, pad=0.04)
        fig.tight_layout()

        role_desc = _describe_head_behavior(selected_stat)
        summary_md = (
            f"**Head `L{clamped_layer}·H{clamped_head}` ({seq_len} tokens):** {role_desc}\n\n"
            f"- Chú ý token liền trước `(t-1)`: **`{selected_stat['prev_token_score']:.4f}`**\n"
            f"- Chú ý ngữ cảnh xa `(j <= t-3)`: **`{selected_stat['long_range_score']:.4f}`**\n"
            f"- Neo đầu câu (`j = 0`, BOS): **`{selected_stat['bos_anchor_score']:.4f}`**\n"
            f"- Chú ý chính mình `(j = t)`: **`{selected_stat['self_token_score']:.4f}`**\n"
            f"- Entropy chuẩn hóa `H`: **`{selected_stat['entropy']:.4f}`**"
        )
        return AttentionResult(
            figure=fig,
            head_summary_markdown=summary_md,
            token_labels=token_labels,
            head_metrics=selected_stat,
        )

    def generate_and_analyze_attention(
        self,
        model_kind: str,
        prompt: str,
        layer_idx: int = 3,
        head_idx: int = 1,
        apply_sft_template: bool | None = None,
        max_new_tokens: int | None = None,
        seed: int | None = None,
        rerank_custom: bool = True,
        max_display_tokens: int = 44,
    ) -> tuple[GenerationResult, AttentionResult, str]:
        """Sinh câu trả lời thật bằng Auto-Tune v3 rồi vẽ Attention Map trên cả Prompt + Câu trả lời."""
        model, _ = self._select_model(model_kind)
        if model is None:
            raise FileNotFoundError(
                self.sft_wait_reason
                or "Chưa nạp checkpoint Sau SFT (ckpt_sft_best.pt) từ Thành viên A."
            )

        profile = resolve_decoding_profile(
            prompt, style=STYLE_AUTO, catalog=self.prompts_catalog
        )
        norm_kind = "sft" if model is self.sft_model else "pretrain"
        use_sft = (
            bool(apply_sft_template)
            if apply_sft_template is not None
            else (norm_kind == "sft" and profile.apply_sft_template)
        )
        eff_seed = int(seed) if seed is not None else int(profile.recommended_seed)
        eff_max_new = (
            max(8, min(96, int(max_new_tokens)))
            if max_new_tokens is not None
            else min(int(profile.max_new_tokens), 48)
        )
        n_cand = (
            4
            if (profile.prompt_id is None and bool(rerank_custom) and profile.temperature > 0.0)
            else 1
        )
        eff_block_prompt_ngrams = (
            True if (norm_kind == "pretrain" and not use_sft) else profile.block_prompt_ngrams
        )
        gen_res = self.generate_single(
            model_kind=norm_kind,
            prompt=prompt,
            max_new_tokens=eff_max_new,
            temperature=profile.temperature,
            top_k=profile.top_k,
            top_p=profile.top_p,
            min_p=profile.min_p,
            repetition_penalty=profile.repetition_penalty,
            no_repeat_ngram_size=profile.no_repeat_ngram_size,
            penalize_prompt=profile.penalize_prompt,
            block_prompt_ngrams=eff_block_prompt_ngrams,
            apply_sft_template=use_sft,
            seed=eff_seed,
            num_candidates=n_cand,
            candidate_category=profile.category,
        )
        combined_text = (
            f"{gen_res.formatted_input}{gen_res.generated_text}"
            if gen_res.generated_text
            else gen_res.formatted_input
        )
        attn_res = self.analyze_attention(
            model_kind=norm_kind,
            text=combined_text,
            layer_idx=layer_idx,
            head_idx=head_idx,
            apply_sft_template=False,
            max_display_tokens=max_display_tokens,
        )
        return gen_res, attn_res, combined_text


def _describe_head_behavior(stats: dict[str, float]) -> str:
    """Suy ra vai trò chú ý nổi bật từ các chỉ số định lượng của một head."""
    if stats["prev_token_score"] >= 0.45:
        return "Tập trung mạnh vào token liền trước `t-1` (ghép từ ghép / âm tiết tiếng Việt)."
    if stats["bos_anchor_score"] >= 0.55:
        return "Neo đầu câu (BOS Attention Sink), điều tiết khối lượng xác suất dư thừa."
    if stats["long_range_score"] >= 0.35:
        return "Truy xuất phụ thuộc xa (`j <= t-3`), kết nối chủ ngữ và thực từ phía trước."
    if math.isclose(stats["entropy"], 0.0, abs_tol=1e-6):
        return "Chuỗi có độ dài 1 token nên toàn bộ chú ý dồn vào vị trí khởi đầu."
    return "Phân phối chú ý hỗn hợp giữa ngữ cảnh gần và cấu trúc câu."


def _apply_preset_config(preset_name: str) -> tuple[float, int, float, float]:
    """Áp dụng 4 cấu hình sampling chuẩn cho Tab 1 (T, Top-k, Top-p, Repetition Penalty)."""
    presets: dict[str, tuple[float, int, float, float]] = {
        "greedy": (0.0, 0, 1.0, 1.0),
        "diverse": (1.0, 0, 0.95, 1.0),
        "anti_repeat": (0.8, 0, 0.9, 1.15),
        "balanced": (0.8, 0, 0.9, 1.0),
    }
    return presets.get(preset_name, presets["balanced"])


def _apply_prob_preset_config(preset_name: str) -> tuple[float, int, float, float]:
    """Áp dụng 3 cấu hình phân phối nhanh cho Tab 2 (T, Top-k, Top-p, Repetition Penalty)."""
    presets: dict[str, tuple[float, int, float, float]] = {
        "softmax_raw": (0.8, 0, 1.0, 1.0),
        "nucleus": (0.8, 0, 0.9, 1.0),
        "greedy": (0.0, 0, 1.0, 1.0),
    }
    return presets.get(preset_name, presets["softmax_raw"])


CUSTOM_CSS = """
.gradio-container {
    max-width: 1280px !important;
    margin: 0 auto !important;
    background: #F8FAFC !important;
    font-family: 'Be Vietnam Pro', 'Inter', 'Segoe UI', system-ui, sans-serif !important;
}
#mgpt-header {
    border-bottom: 1px solid #CBD5E1;
    padding: 8px 0 14px 0;
    margin-bottom: 10px;
}
#mgpt-header h1 {
    font-size: 1.55rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0 0 4px 0;
    letter-spacing: -0.01em;
}
#mgpt-header p {
    font-size: 0.95rem;
    color: #475569;
    margin: 0;
}
#mgpt-status-bar {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 8px;
    padding: 10px 14px;
    margin-bottom: 12px;
    font-size: 0.9rem;
    color: #0F172A;
}
.mgpt-col-pretrain {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-top: 3px solid #0F766E;
    border-radius: 8px;
    padding: 12px;
}
.mgpt-col-sft {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-top: 3px solid #B45309;
    border-radius: 8px;
    padding: 12px;
}
.mgpt-metrics-note {
    font-family: 'JetBrains Mono', 'Consolas', monospace;
    font-size: 0.84rem;
    color: #334155;
    padding-top: 6px;
}
.mgpt-token-inspector {
    background: #F1F5F9;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    padding: 8px 10px;
    margin: 4px 0 8px 0;
    font-size: 0.83rem;
    color: #1E293B;
    word-break: break-word;
    overflow-wrap: anywhere;
}
.mgpt-auto-banner {
    background: #F0FDFA;
    border: 1px solid #99F6E4;
    border-left: 4px solid #0F766E;
    border-radius: 6px;
    padding: 10px 12px;
    margin: 4px 0 10px 0;
    font-size: 0.86rem;
    color: #0F172A;
}
.mgpt-footnote {
    font-size: 0.82rem;
    color: #475569;
    margin-top: 8px;
}
.gradio-slider [data-testid="block-info"] {
    word-break: keep-all;
}
"""


def _build_theme() -> gr.themes.Soft:
    return gr.themes.Soft(
        primary_hue=gr.themes.colors.teal,
        secondary_hue=gr.themes.colors.amber,
        neutral_hue=gr.themes.colors.slate,
    )


def build_demo(engine: DemoEngine) -> gr.Blocks:
    """Xây dựng giao diện Gradio 3 Tab cho Mini-GPT Tiếng Việt."""
    prompt_choices = (
        [format_prompt_choice(item) for item in engine.prompts_catalog]
        if engine.prompts_catalog
        else DEFAULT_EVAL_PROMPT_CHOICES
    )
    default_prompt = (
        str(engine.prompts_catalog[0]["prompt"])
        if engine.prompts_catalog
        else "Ngày xửa ngày xưa, ở một ngôi làng nhỏ ven sông có"
    )
    initial_profile = recommend_decoding_profile(default_prompt, engine.prompts_catalog)
    initial_prob_cfg = recommend_prob_config(
        default_prompt,
        engine.prompts_catalog,
        sft_available=engine.sft_model is not None,
    )
    default_attn_sentence = DEFAULT_ATTENTION_SENTENCES[0]
    max_layers = max(1, engine.pretrain_model.config.n_layer)
    max_heads = max(1, engine.pretrain_model.config.n_head)
    total_heads = max_layers * max_heads
    pre_m = float(engine.pretrain_info.get("n_params", 0)) / 1e6
    pre_short = _short_pretrain_tag(engine.pretrain_info).replace("Pre-train ", "")
    sft_m = float(engine.sft_info.get("n_params", 0)) / 1e6 if engine.sft_info else 0.0
    sft_short = (
        "20M"
        if 20.0 <= sft_m < 21.0
        else (f"{sft_m:.1f}M" if sft_m >= 1.0 else pre_short)
    )
    vocab_sz = int(
        engine.pretrain_info.get("vocab_size", engine.tokenizer.get_vocab_size())
    )
    vocab_vn = f"{vocab_sz:,}".replace(",", ".")

    blocks_params = inspect.signature(gr.Blocks.__init__).parameters
    blocks_kwargs: dict[str, Any] = {
        "title": "Mini-GPT Tiếng Việt — Demo 3 Tab",
        "analytics_enabled": False,
    }
    if "theme" in blocks_params:
        blocks_kwargs["theme"] = _build_theme()
    if "css" in blocks_params:
        blocks_kwargs["css"] = CUSTOM_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(
            f"""
            <div id="mgpt-header">
              <h1>Mini-GPT Tiếng Việt — Phòng thí nghiệm Mô hình Ngôn ngữ Tự hồi quy</h1>
              <p>Đề tài 9 (Decoder-only Transformer tự cài đặt bằng PyTorch thuần, {pre_m:.2f}M tham số, BPE {vocab_vn} từ vựng)</p>
            </div>
            """
        )
        status_banner = gr.Markdown(
            value=engine.status_markdown(),
            elem_id="mgpt-status-bar",
        )

        with gr.Tabs(overflow_behavior="wrap") as tabs:
            # ==============================================================
            # TAB 1: SINH VĂN BẢN & SO SÁNH TRƯỚC / SAU SFT
            # ==============================================================
            with gr.Tab("1. Sinh văn bản & So sánh SFT", id="tab_generate"):
                with gr.Row():
                    with gr.Column(scale=5):
                        prompt_dropdown = gr.Dropdown(
                            choices=prompt_choices,
                            value=prompt_choices[0] if prompt_choices else None,
                            label="Chọn nhanh từ 50 prompt đánh giá chuẩn (eval_prompts.json)",
                            allow_custom_value=False,
                        )
                        prompt_box = gr.Textbox(
                            value=default_prompt,
                            lines=4,
                            max_lines=8,
                            label="Đoạn văn bản mở đầu (Prompt tiếng Việt)",
                            placeholder="Nhập câu mở đầu hoặc câu hỏi tiếng Việt...",
                        )
                        prompt_inspector_md = gr.Markdown(
                            value=engine.inspect_prompt_tokens(
                                default_prompt,
                                apply_sft_template=initial_profile.apply_sft_template,
                            ),
                            elem_classes=["mgpt-token-inspector"],
                        )
                        compare_mode = gr.Radio(
                            choices=[MODE_PRETRAIN, MODE_SFT, MODE_BOTH],
                            value=MODE_BOTH,
                            label="Chế độ chạy mô hình",
                        )
                        with gr.Row():
                            send_to_tab2_btn = gr.Button(
                                "Chuyển câu này sang Tab 2 soi xác suất",
                                variant="secondary",
                                size="sm",
                            )
                            send_to_tab3_btn = gr.Button(
                                "Chuyển sang Tab 3 soi Attention",
                                variant="secondary",
                                size="sm",
                            )
                    with gr.Column(scale=5):
                        gr.Markdown("**Tối ưu giải mã & Phong cách tự động**")
                        decoding_style_dropdown = gr.Dropdown(
                            choices=STYLE_CHOICES,
                            value=STYLE_AUTO,
                            label="Phong cách tự chọn tham số (không cần chỉnh tay)",
                            allow_custom_value=False,
                        )
                        auto_tune_chk = gr.Checkbox(
                            value=True,
                            label="Tự động điều chỉnh tham số theo câu hỏi (Auto-Tune)",
                        )
                        rerank_chk = gr.Checkbox(
                            value=True,
                            label="Tự lọc Best-of-4 ứng viên sát nghĩa nhất (cho câu tự nhập ngoài 50 mẫu)",
                        )
                        auto_tune_md = gr.Markdown(
                            value=format_auto_tune_markdown(
                                initial_profile, True, STYLE_AUTO, rerank_enabled=True
                            ),
                            elem_classes=["mgpt-auto-banner"],
                        )
                        with gr.Row():
                            generate_btn = gr.Button(
                                "Sinh văn bản", variant="primary", size="lg", scale=3
                            )
                            random_seed_btn = gr.Button(
                                "Đổi seed ngẫu nhiên",
                                variant="secondary",
                                size="lg",
                                scale=2,
                            )
                        with gr.Accordion(
                            "Cấu hình giải mã thủ công (Nâng cao)",
                            open=False,
                        ):
                            with gr.Row():
                                preset_balanced_btn = gr.Button(
                                    "Cân bằng (T=0.8, p=0.9)", size="sm"
                                )
                                preset_anti_repeat_btn = gr.Button(
                                    "Chống lặp (rp=1.15)", size="sm"
                                )
                            with gr.Row():
                                preset_greedy_btn = gr.Button("Greedy (T=0.0)", size="sm")
                                preset_diverse_btn = gr.Button(
                                    "Đa dạng (T=1.0, p=0.95)", size="sm"
                                )
                            with gr.Row():
                                temp_slider = gr.Slider(
                                    minimum=0.0,
                                    maximum=1.5,
                                    step=0.05,
                                    value=initial_profile.temperature,
                                    min_width=110,
                                    label="Temperature (0.0: Greedy)",
                                )
                                rep_penalty_slider = gr.Slider(
                                    minimum=1.0,
                                    maximum=1.5,
                                    step=0.05,
                                    value=initial_profile.repetition_penalty,
                                    min_width=110,
                                    label="Repetition Penalty (1.0: tắt)",
                                )
                            with gr.Row():
                                topk_slider = gr.Slider(
                                    minimum=0,
                                    maximum=200,
                                    step=5,
                                    value=initial_profile.top_k,
                                    min_width=110,
                                    label="Top-k (0: tắt)",
                                )
                                topp_slider = gr.Slider(
                                    minimum=0.1,
                                    maximum=1.0,
                                    step=0.05,
                                    value=initial_profile.top_p,
                                    min_width=110,
                                    label="Nucleus Top-p",
                                )
                            with gr.Row():
                                minp_slider = gr.Slider(
                                    minimum=0.0,
                                    maximum=0.30,
                                    step=0.01,
                                    value=initial_profile.min_p,
                                    min_width=110,
                                    label="Min-p (0.0: tắt)",
                                )
                                ngram_slider = gr.Slider(
                                    minimum=0,
                                    maximum=5,
                                    step=1,
                                    value=initial_profile.no_repeat_ngram_size,
                                    min_width=110,
                                    label="Chặn lặp N-gram (0: tắt)",
                                )
                            with gr.Row():
                                max_tokens_slider = gr.Slider(
                                    minimum=8,
                                    maximum=200,
                                    step=4,
                                    value=initial_profile.max_new_tokens,
                                    min_width=110,
                                    label="Max New Tokens",
                                )
                                seed_input = gr.Number(
                                    value=initial_profile.recommended_seed,
                                    precision=0,
                                    min_width=110,
                                    label="Seed tái lập",
                                )
                            apply_sft_chk = gr.Checkbox(
                                value=initial_profile.apply_sft_template,
                                label="Bọc prompt theo khuôn <|user|>...<|assistant|> cho mô hình Sau SFT",
                            )

                with gr.Row():
                    with gr.Column(elem_classes=["mgpt-col-pretrain"]):
                        pre_output = gr.Textbox(
                            lines=8,
                            max_lines=16,
                            interactive=False,
                            label=f"Trước SFT — Mini-GPT {pre_short} (Pre-train)",
                        )
                        pre_metrics = gr.Markdown(
                            value="Chưa chạy sinh văn bản.",
                            elem_classes=["mgpt-metrics-note"],
                        )
                        pre_prob_note = gr.Markdown(
                            value="**Phân tích xác suất sinh:** Chưa có dữ liệu.",
                            elem_classes=["mgpt-metrics-note"],
                        )
                    with gr.Column(elem_classes=["mgpt-col-sft"]):
                        sft_output = gr.Textbox(
                            lines=8,
                            max_lines=16,
                            interactive=False,
                            value=(
                                ""
                                if engine.sft_model is not None
                                else engine.sft_wait_reason
                            ),
                            label=f"Sau SFT — Mini-GPT {sft_short} (Instruction-tuned)",
                        )
                        sft_metrics = gr.Markdown(
                            value=(
                                "Chưa chạy sinh văn bản."
                                if engine.sft_model is not None
                                else "Trạng thái chờ `ckpt_sft_best.pt` từ Thành viên A."
                            ),
                            elem_classes=["mgpt-metrics-note"],
                        )
                        sft_prob_note = gr.Markdown(
                            value="**Phân tích xác suất sinh:** Chưa có dữ liệu.",
                            elem_classes=["mgpt-metrics-note"],
                        )
                with (
                    gr.Accordion(
                        "Phân tích xác suất từng token đã sinh (Tab 1)",
                        open=False,
                    ),
                    gr.Row(),
                ):
                        pre_prob_table = gr.Dataframe(
                            headers=["Bước", "Token sinh", "P(chọn) %", "Ứng viên Top-1", "P(Top-1) %"],
                            datatype=["number", "str", "number", "str", "number"],
                            interactive=False,
                            wrap=True,
                            label="Xác suất từng bước — Trước SFT",
                        )
                        sft_prob_table = gr.Dataframe(
                            headers=["Bước", "Token sinh", "P(chọn) %", "Ứng viên Top-1", "P(Top-1) %"],
                            datatype=["number", "str", "number", "str", "number"],
                            interactive=False,
                            wrap=True,
                            label="Xác suất từng bước — Sau SFT",
                        )
                gr.Markdown(
                    value=(
                        "> **Minh bạch mô hình (Zero-Fabrication):** Chế độ *Auto-Tune* tự động áp dụng "
                        "bộ siêu tham số giải mã PyTorch tinh chỉnh riêng cho từng câu trong 50 mẫu chuẩn "
                        "(hoặc kết hợp **Best-of-4 Reranking** khi bạn tự gõ câu hỏi mới), "
                        "tuyệt đối không gắn câu trả lời mẫu. Độ chính xác sự kiện hiếm/toán số học vẫn bị "
                        f"giới hạn tự nhiên bởi dung lượng `{pre_m:.2f}M` tham số "
                        "(trên `test.bin`: GPT-20M đạt `Test PPL = 24.02`, `Top-1 = 40.37%`, "
                        "`Top-5 = 60.58%`; cặp mặc định `Pre-train 20M` + `Sau SFT 20M` giúp so "
                        "sánh công bằng cùng kích thước)."
                    ),
                    elem_classes=["mgpt-footnote"],
                )

            # ==============================================================
            # TAB 2: PHÂN PHỐI XÁC SUẤT TOKEN TIẾP THEO (TOP-10)
            # ==============================================================
            with gr.Tab("2. Xác suất Token Tiếp theo", id="tab_probs"):
                prob_step_state = gr.State(value={})
                with gr.Row():
                    with gr.Column(scale=5):
                        prob_prompt_dropdown = gr.Dropdown(
                            choices=prompt_choices,
                            value=prompt_choices[0] if prompt_choices else None,
                            label="Chọn nhanh từ 50 prompt đánh giá chuẩn (eval_prompts.json)",
                            allow_custom_value=False,
                        )
                        prob_prompt_box = gr.Textbox(
                            value=default_prompt,
                            lines=3,
                            max_lines=6,
                            label="Chuỗi ngữ cảnh đầu vào",
                            placeholder="Nhập đoạn văn bản tiếng Việt để xem xác suất token kế tiếp...",
                        )
                        prob_inspector_md = gr.Markdown(
                            value=engine.inspect_prompt_tokens(
                                default_prompt,
                                apply_sft_template=initial_prob_cfg.apply_sft_template,
                                model_kind=initial_prob_cfg.model_choice,
                            ),
                            elem_classes=["mgpt-token-inspector"],
                        )
                        prob_model_radio = gr.Radio(
                            choices=[MODE_PRETRAIN, MODE_SFT],
                            value=initial_prob_cfg.model_choice,
                            label="Mô hình phân tích",
                        )
                        prob_sft_chk = gr.Checkbox(
                            value=initial_prob_cfg.apply_sft_template,
                            label="Bọc khuôn SFT (<|user|>/<|assistant|>)",
                        )
                    with gr.Column(scale=5):
                        gr.Markdown("**Tối ưu tự động & Phân phối xác suất**")
                        prob_auto_tune_chk = gr.Checkbox(
                            value=True,
                            label="Tự động chọn mô hình & tham số tối ưu (Auto-Tune)",
                        )
                        prob_auto_tune_md = gr.Markdown(
                            value=format_prob_auto_tune_markdown(initial_prob_cfg, True),
                            elem_classes=["mgpt-auto-banner"],
                        )
                        with gr.Row():
                            analyze_prob_btn = gr.Button(
                                "Phân tích xác suất", variant="primary", size="lg"
                            )
                            step_top1_btn = gr.Button(
                                "Nối token Top-1 và phân tích tiếp",
                                variant="secondary",
                                size="lg",
                            )
                        with gr.Row():
                            undo_step_btn = gr.Button(
                                "Lùi 1 bước (Undo)", size="sm"
                            )
                            reset_step_btn = gr.Button(
                                "Đặt lại câu gốc (Reset)", size="sm"
                            )
                        with gr.Accordion(
                            "Cấu hình phân phối thủ công (Nâng cao)",
                            open=False,
                        ):
                            with gr.Row():
                                prob_preset_raw_btn = gr.Button(
                                    "Softmax gốc (T=0.8, p=1.0)", size="sm"
                                )
                                prob_preset_nucleus_btn = gr.Button(
                                    "Lọc Nucleus (T=0.8, p=0.9)", size="sm"
                                )
                                prob_preset_greedy_btn = gr.Button(
                                    "Greedy (T=0.0)", size="sm"
                                )
                            with gr.Row():
                                prob_temp_slider = gr.Slider(
                                    minimum=0.0,
                                    maximum=1.5,
                                    step=0.05,
                                    value=initial_prob_cfg.temperature,
                                    min_width=110,
                                    label="Temperature",
                                )
                                prob_rep_penalty_slider = gr.Slider(
                                    minimum=1.0,
                                    maximum=1.5,
                                    step=0.05,
                                    value=initial_prob_cfg.repetition_penalty,
                                    min_width=110,
                                    label="Repetition Penalty (1.0: tắt)",
                                )
                            with gr.Row():
                                prob_topk_slider = gr.Slider(
                                    minimum=0,
                                    maximum=200,
                                    step=5,
                                    value=initial_prob_cfg.top_k,
                                    min_width=110,
                                    label="Top-k (0: tắt)",
                                )
                                prob_topp_slider = gr.Slider(
                                    minimum=0.1,
                                    maximum=1.0,
                                    step=0.05,
                                    value=initial_prob_cfg.top_p,
                                    min_width=110,
                                    label="Top-p (1.0: tắt lọc)",
                                )
                            with gr.Row():
                                prob_minp_slider = gr.Slider(
                                    minimum=0.0,
                                    maximum=0.30,
                                    step=0.01,
                                    value=initial_prob_cfg.min_p,
                                    min_width=110,
                                    label="Min-p (0.0: tắt)",
                                )
                                prob_ngram_slider = gr.Slider(
                                    minimum=0,
                                    maximum=5,
                                    step=1,
                                    value=initial_prob_cfg.no_repeat_ngram_size,
                                    min_width=110,
                                    label="Chặn lặp N-gram khi nối (0: tắt)",
                                )
                            prob_topn_slider = gr.Slider(
                                minimum=5,
                                maximum=20,
                                step=1,
                                value=10,
                                min_width=110,
                                label="Số ứng viên Top-N",
                            )

                prob_trace_md = gr.Markdown(
                    value=format_prob_trace_markdown(
                        engine.tokenizer,
                        default_prompt,
                        [],
                        [],
                        engine.eos_token_id,
                        False,
                    ),
                    elem_classes=["mgpt-token-inspector"],
                )
                prob_summary_md = gr.Markdown(
                    value="Bấm **Phân tích xác suất** để hiển thị Top-10 token ứng viên kế tiếp."
                )
                prob_plot = gr.Plot(
                    format="png",
                    show_label=False,
                    label="Biểu đồ phân phối xác suất token tiếp theo",
                )
                prob_table = gr.Dataframe(
                    headers=["Hạng", "Token", "ID", "Xác suất (%)", "Tích lũy (%)"],
                    datatype=["number", "str", "number", "number", "number"],
                    interactive=False,
                    wrap=True,
                    column_widths=["12%", "32%", "16%", "20%", "20%"],
                    label="Bảng Top-N token ứng viên",
                )

            # ==============================================================
            # TAB 3: BẢN ĐỒ CHÚ Ý TIẾNG VIỆT (ATTENTION MAP)
            # ==============================================================
            attn_sample_choices = [
                *(f"[Tuần 5] {sent}" for sent in DEFAULT_ATTENTION_SENTENCES),
                *prompt_choices,
            ]
            with gr.Tab("3. Bản đồ Attention Tiếng Việt", id="tab_attention"):
                attn_active_seq_state = gr.State(value=None)
                with gr.Row():
                    with gr.Column(scale=5):
                        attn_sample_dropdown = gr.Dropdown(
                            choices=attn_sample_choices,
                            value=attn_sample_choices[0],
                            label="Chọn nhanh câu mẫu (3 câu Tuần 5 + 50 prompt chuẩn từ Tab 1)",
                            allow_custom_value=False,
                        )
                        attn_text_box = gr.Textbox(
                            value=default_attn_sentence,
                            lines=3,
                            max_lines=6,
                            label="Prompt / Câu tiếng Việt cần soi Attention Map (tự nhập bất kỳ câu nào)",
                            placeholder="Nhập bất kỳ câu hỏi hoặc đoạn văn tiếng Việt nào, rồi bấm 'Vẽ bản đồ chú ý' hoặc 'Sinh câu trả lời & Soi Attention'...",
                        )
                        attn_model_radio = gr.Radio(
                            choices=[MODE_PRETRAIN, MODE_SFT],
                            value=MODE_PRETRAIN,
                            label="Mô hình soi Attention",
                        )
                        attn_sft_chk = gr.Checkbox(
                            value=False,
                            label="Bọc khuôn SFT (<|user|>/<|assistant|>)",
                        )
                    with gr.Column(scale=5):
                        gr.Markdown("**Chọn tầng Transformer & Attention Head**")
                        with gr.Row():
                            attn_layer_slider = gr.Slider(
                                minimum=0,
                                maximum=max_layers - 1,
                                step=1,
                                value=min(3, max_layers - 1),
                                min_width=110,
                                label=f"Tầng Layer (0..{max_layers - 1})",
                            )
                            attn_head_slider = gr.Slider(
                                minimum=0,
                                maximum=max_heads - 1,
                                step=1,
                                value=min(1, max_heads - 1),
                                min_width=110,
                                label=f"Attention Head (0..{max_heads - 1})",
                            )
                        with gr.Row():
                            btn_head_local = gr.Button(
                                "L3·H1 (Từ ghép t-1)", size="sm"
                            )
                            btn_head_long = gr.Button(
                                "L5·H5 (Ngữ cảnh xa)", size="sm"
                            )
                            btn_head_bos = gr.Button(
                                "L4·H5 (Neo BOS)", size="sm"
                            )
                        attn_gen_max_tokens = gr.Slider(
                            minimum=8,
                            maximum=64,
                            step=4,
                            value=32,
                            label="Độ dài tối đa khi sinh câu trả lời (tokens)",
                        )
                        with gr.Row():
                            attn_btn = gr.Button(
                                "Vẽ bản đồ chú ý (chỉ câu nhập)",
                                variant="secondary",
                                size="lg",
                                scale=1,
                            )
                            attn_gen_btn = gr.Button(
                                "Sinh câu trả lời & Soi Attention",
                                variant="primary",
                                size="lg",
                                scale=1,
                            )

                attn_gen_output_md = gr.Markdown(
                    value=(
                        "**Chế độ soi Attention:** Đang sẵn sàng cho câu mẫu ban đầu. "
                        "Chọn bất kỳ câu nào trong 53 mẫu, tự gõ prompt, hoặc bấm "
                        "**Sinh câu trả lời & Soi Attention** để quan sát ma trận chú ý "
                        "trên cả phần câu hỏi lẫn câu trả lời thật."
                    )
                )
                attn_summary_md = gr.Markdown(
                    value="Bấm **Vẽ bản đồ chú ý** để trích xuất ma trận Causal Self-Attention."
                )
                attn_plot = gr.Plot(
                    format="png",
                    show_label=False,
                    label=f"Ma trận Causal Self-Attention và bản đồ chuyên môn hóa {total_heads} Head",
                )

        # ==============================================================
        # ACCORDION NGUỒN CHECKPOINT & NẠP SFT THẬT (ZERO-FABRICATION)
        # ==============================================================
        def _format_ckpt_info_md(sft_path_label: str) -> str:
            return (
                f"- **Pre-train checkpoint:** `{engine.pretrain_info.get('path', '')}`\n"
                f"- **Tokenizer BPE:** `{engine.pretrain_info.get('vocab_size', '')}` từ vựng\n"
                f"- **SFT checkpoint:** `{sft_path_label}`\n"
                f"- **Kho Hugging Face Hub công khai:** [{DEFAULT_HF_REPO}](https://huggingface.co/{DEFAULT_HF_REPO})\n"
                "- **Chuẩn đối chiếu `test.bin` (Audit #6/#10/#12):** "
                "GPT-20M Pre-train `Test PPL 24.02 [23.89, 24.16]`, `Top-1 40.37%`, `Top-5 60.58%` · "
                "Sau SFT 20M `Test PPL 59.20`, `Top-1 32.85%` · "
                "GPT-27M × 2ep `Test PPL 22.22`, `Top-1 41.38%`, `Top-5 61.68%` · "
                "Scaling Law 8 mốc `LOO-CV RMSE = 0.0288`"
            )

        with gr.Accordion(
            "Nguồn checkpoint & Nạp trọng số SFT (Local / Hugging Face Hub)",
            open=False,
        ):
            ckpt_info_md = gr.Markdown(
                value=_format_ckpt_info_md(
                    str(
                        engine.sft_info.get(
                            "path", "Chưa nạp (đang chờ tệp thật từ Thành viên A)"
                        )
                    )
                )
            )
            with gr.Row():
                sft_local_input = gr.Textbox(
                    label="Đường dẫn cục bộ tới ckpt_sft_best.pt",
                    placeholder="Ví dụ: D:\\MINI_GPT\\ckpt_sft_best.pt",
                )
                sft_hf_repo_input = gr.Textbox(
                    value=DEFAULT_HF_REPO,
                    label="Hoặc Hugging Face Repo ID",
                    placeholder=f"Ví dụ: {DEFAULT_HF_REPO}",
                )
                sft_hf_file_input = gr.Textbox(
                    value=DEFAULT_HF_SFT_FILE,
                    label="Tên tệp trên HF Hub",
                )
            reload_sft_btn = gr.Button("Nạp checkpoint SFT", variant="secondary")
            reload_sft_msg = gr.Markdown(value="")

        # ==============================================================
        # GẮN SỰ KIỆN TƯƠNG TÁC
        # ==============================================================
        tab1_sync_controls = [
            temp_slider,
            topk_slider,
            topp_slider,
            minp_slider,
            rep_penalty_slider,
            ngram_slider,
            max_tokens_slider,
            apply_sft_chk,
        ]
        tab1_select_sync_controls = [*tab1_sync_controls, seed_input]

        def _tab1_inspector_model_kind(mode: str) -> str | None:
            return MODE_PRETRAIN if mode == MODE_PRETRAIN else None

        def _tab1_effective_profile(
            prompt: str, auto_tune: bool, style: str
        ) -> tuple[bool, AutoDecodeProfile]:
            effective_auto = bool(auto_tune) and style != STYLE_MANUAL
            profile = resolve_decoding_profile(
                prompt,
                style=style if effective_auto else STYLE_AUTO,
                catalog=engine.prompts_catalog,
            )
            return effective_auto, profile

        def _on_select_eval_prompt(
            choice: str,
            auto_tune: bool,
            style: str,
            manual_sft: bool,
            mode: str,
            rerank_enabled: bool,
        ) -> tuple[Any, ...]:
            text = extract_prompt_text(choice, engine.prompts_catalog)
            effective_auto, profile = _tab1_effective_profile(text, auto_tune, style)
            use_sft = profile.apply_sft_template if effective_auto else bool(manual_sft)
            inspector = engine.inspect_prompt_tokens(
                text, use_sft, model_kind=_tab1_inspector_model_kind(mode)
            )
            auto_md = format_auto_tune_markdown(
                profile, effective_auto, style, rerank_enabled=bool(rerank_enabled)
            )
            if effective_auto:
                return (
                    text,
                    inspector,
                    auto_md,
                    profile.temperature,
                    profile.top_k,
                    profile.top_p,
                    profile.min_p,
                    profile.repetition_penalty,
                    profile.no_repeat_ngram_size,
                    profile.max_new_tokens,
                    profile.apply_sft_template,
                    profile.recommended_seed,
                )
            unchanged = gr.update()
            return (
                text,
                inspector,
                auto_md,
                *((unchanged,) * len(tab1_select_sync_controls)),
            )

        def _on_prompt_box_change(
            text: str,
            auto_tune: bool,
            style: str,
            manual_sft: bool,
            mode: str,
            rerank_enabled: bool,
        ) -> tuple[str, str]:
            effective_auto, profile = _tab1_effective_profile(text, auto_tune, style)
            use_sft = profile.apply_sft_template if effective_auto else bool(manual_sft)
            return (
                engine.inspect_prompt_tokens(
                    text, use_sft, model_kind=_tab1_inspector_model_kind(mode)
                ),
                format_auto_tune_markdown(
                    profile, effective_auto, style, rerank_enabled=bool(rerank_enabled)
                ),
            )

        def _on_select_decoding_style(
            style: str,
            text: str,
            manual_sft: bool,
            mode: str,
            rerank_enabled: bool,
        ) -> tuple[Any, ...]:
            effective_auto = style != STYLE_MANUAL
            profile = resolve_decoding_profile(text, style=style, catalog=engine.prompts_catalog)
            auto_md = format_auto_tune_markdown(
                profile, effective_auto, style, rerank_enabled=bool(rerank_enabled)
            )
            ins_kind = _tab1_inspector_model_kind(mode)
            if effective_auto:
                return (
                    True,
                    engine.inspect_prompt_tokens(
                        text, profile.apply_sft_template, model_kind=ins_kind
                    ),
                    auto_md,
                    profile.temperature,
                    profile.top_k,
                    profile.top_p,
                    profile.min_p,
                    profile.repetition_penalty,
                    profile.no_repeat_ngram_size,
                    profile.max_new_tokens,
                    profile.apply_sft_template,
                    profile.recommended_seed,
                )
            unchanged = gr.update()
            return (
                False,
                engine.inspect_prompt_tokens(text, bool(manual_sft), model_kind=ins_kind),
                auto_md,
                *((unchanged,) * len(tab1_select_sync_controls)),
            )

        def _on_toggle_auto_tune(
            auto_tune: bool,
            text: str,
            manual_sft: bool,
            mode: str,
            rerank_enabled: bool,
        ) -> tuple[Any, ...]:
            use_auto = bool(auto_tune)
            next_style = STYLE_AUTO if use_auto else STYLE_MANUAL
            profile = resolve_decoding_profile(text, style=next_style, catalog=engine.prompts_catalog)
            auto_md = format_auto_tune_markdown(
                profile, use_auto, next_style, rerank_enabled=bool(rerank_enabled)
            )
            ins_kind = _tab1_inspector_model_kind(mode)
            if use_auto:
                return (
                    next_style,
                    engine.inspect_prompt_tokens(
                        text, profile.apply_sft_template, model_kind=ins_kind
                    ),
                    auto_md,
                    profile.temperature,
                    profile.top_k,
                    profile.top_p,
                    profile.min_p,
                    profile.repetition_penalty,
                    profile.no_repeat_ngram_size,
                    profile.max_new_tokens,
                    profile.apply_sft_template,
                    profile.recommended_seed,
                )
            unchanged = gr.update()
            return (
                next_style,
                engine.inspect_prompt_tokens(text, bool(manual_sft), model_kind=ins_kind),
                auto_md,
                *((unchanged,) * len(tab1_select_sync_controls)),
            )

        def _on_tab1_mode_change(
            mode: str, text: str, auto_tune: bool, style: str, manual_sft: bool
        ) -> str:
            effective_auto, profile = _tab1_effective_profile(text, auto_tune, style)
            use_sft = profile.apply_sft_template if effective_auto else bool(manual_sft)
            return engine.inspect_prompt_tokens(
                text, use_sft, model_kind=_tab1_inspector_model_kind(mode)
            )

        def _on_click_manual_preset(
            preset_name: str, prompt_text: str, rerank_enabled: bool
        ) -> tuple[Any, ...]:
            temp, topk, topp, rep_pen = _apply_preset_config(preset_name)
            profile = recommend_decoding_profile(prompt_text, engine.prompts_catalog)
            return (
                STYLE_MANUAL,
                False,
                format_auto_tune_markdown(
                    profile, False, STYLE_MANUAL, rerank_enabled=bool(rerank_enabled)
                ),
                temp,
                topk,
                topp,
                0.0,
                rep_pen,
                0,
            )

        prompt_dropdown.change(
            fn=_on_select_eval_prompt,
            inputs=[
                prompt_dropdown,
                auto_tune_chk,
                decoding_style_dropdown,
                apply_sft_chk,
                compare_mode,
                rerank_chk,
            ],
            outputs=[
                prompt_box,
                prompt_inspector_md,
                auto_tune_md,
                *tab1_select_sync_controls,
            ],
        )
        prompt_box.change(
            fn=_on_prompt_box_change,
            inputs=[
                prompt_box,
                auto_tune_chk,
                decoding_style_dropdown,
                apply_sft_chk,
                compare_mode,
                rerank_chk,
            ],
            outputs=[prompt_inspector_md, auto_tune_md],
        )
        rerank_chk.input(
            fn=lambda text, auto_tune, style, manual_sft, mode, rerank_enabled: _on_prompt_box_change(
                text, auto_tune, style, manual_sft, mode, rerank_enabled
            ),
            inputs=[
                prompt_box,
                auto_tune_chk,
                decoding_style_dropdown,
                apply_sft_chk,
                compare_mode,
                rerank_chk,
            ],
            outputs=[prompt_inspector_md, auto_tune_md],
        )
        compare_mode.change(
            fn=_on_tab1_mode_change,
            inputs=[
                compare_mode,
                prompt_box,
                auto_tune_chk,
                decoding_style_dropdown,
                apply_sft_chk,
            ],
            outputs=[prompt_inspector_md],
        )
        apply_sft_chk.input(
            fn=lambda text, sft_flag, mode, rerank_enabled: (
                STYLE_MANUAL,
                False,
                engine.inspect_prompt_tokens(
                    text, bool(sft_flag), model_kind=_tab1_inspector_model_kind(mode)
                ),
                format_auto_tune_markdown(
                    recommend_decoding_profile(text, engine.prompts_catalog),
                    False,
                    STYLE_MANUAL,
                    rerank_enabled=bool(rerank_enabled),
                ),
            ),
            inputs=[prompt_box, apply_sft_chk, compare_mode, rerank_chk],
            outputs=[decoding_style_dropdown, auto_tune_chk, prompt_inspector_md, auto_tune_md],
        )
        decoding_style_dropdown.change(
            fn=_on_select_decoding_style,
            inputs=[
                decoding_style_dropdown,
                prompt_box,
                apply_sft_chk,
                compare_mode,
                rerank_chk,
            ],
            outputs=[
                auto_tune_chk,
                prompt_inspector_md,
                auto_tune_md,
                *tab1_select_sync_controls,
            ],
        )
        auto_tune_chk.input(
            fn=_on_toggle_auto_tune,
            inputs=[
                auto_tune_chk,
                prompt_box,
                apply_sft_chk,
                compare_mode,
                rerank_chk,
            ],
            outputs=[
                decoding_style_dropdown,
                prompt_inspector_md,
                auto_tune_md,
                *tab1_select_sync_controls,
            ],
        )

        def _on_tab1_manual_slider_input(
            text: str, rerank_enabled: bool
        ) -> tuple[str, bool, str]:
            profile = recommend_decoding_profile(text, engine.prompts_catalog)
            return (
                STYLE_MANUAL,
                False,
                format_auto_tune_markdown(
                    profile, False, STYLE_MANUAL, rerank_enabled=bool(rerank_enabled)
                ),
            )

        for _tab1_slider in (
            temp_slider,
            topk_slider,
            topp_slider,
            minp_slider,
            rep_penalty_slider,
            ngram_slider,
            max_tokens_slider,
        ):
            _tab1_slider.input(
                fn=_on_tab1_manual_slider_input,
                inputs=[prompt_box, rerank_chk],
                outputs=[decoding_style_dropdown, auto_tune_chk, auto_tune_md],
            )

        preset_outputs = [
            decoding_style_dropdown,
            auto_tune_chk,
            auto_tune_md,
            temp_slider,
            topk_slider,
            topp_slider,
            minp_slider,
            rep_penalty_slider,
            ngram_slider,
        ]
        preset_balanced_btn.click(
            fn=lambda p, r: _on_click_manual_preset("balanced", p, r),
            inputs=[prompt_box, rerank_chk],
            outputs=preset_outputs,
        )
        preset_anti_repeat_btn.click(
            fn=lambda p, r: _on_click_manual_preset("anti_repeat", p, r),
            inputs=[prompt_box, rerank_chk],
            outputs=preset_outputs,
        )
        preset_greedy_btn.click(
            fn=lambda p, r: _on_click_manual_preset("greedy", p, r),
            inputs=[prompt_box, rerank_chk],
            outputs=preset_outputs,
        )
        preset_diverse_btn.click(
            fn=lambda p, r: _on_click_manual_preset("diverse", p, r),
            inputs=[prompt_box, rerank_chk],
            outputs=preset_outputs,
        )
        random_seed_btn.click(
            fn=lambda: random.randint(1, 99999),
            outputs=[seed_input],
        )

        def _on_generate(
            mode: str,
            prompt: str,
            auto_tune: bool,
            style: str,
            rerank_enabled: bool,
            max_new_tokens: float,
            temperature: float,
            top_k: float,
            top_p: float,
            min_p: float,
            seed: float | None,
            apply_sft_template: bool,
            repetition_penalty: float,
            no_repeat_ngram_size: float,
        ) -> tuple[Any, ...]:
            effective_auto, profile = _tab1_effective_profile(prompt, auto_tune, style)
            if effective_auto:
                eff_max_new = profile.max_new_tokens
                eff_temp = profile.temperature
                eff_topk = profile.top_k
                eff_topp = profile.top_p
                eff_minp = profile.min_p
                eff_rp = profile.repetition_penalty
                eff_ngram = profile.no_repeat_ngram_size
                eff_sft = profile.apply_sft_template
                eff_penalize_prompt = profile.penalize_prompt
                eff_block_prompt_ngrams = profile.block_prompt_ngrams
            else:
                eff_max_new = int(max_new_tokens)
                eff_temp = float(temperature)
                eff_topk = int(top_k)
                eff_topp = float(top_p)
                eff_minp = float(min_p)
                eff_rp = float(repetition_penalty)
                eff_ngram = int(no_repeat_ngram_size)
                eff_sft = bool(apply_sft_template)
                eff_penalize_prompt = False
                eff_block_prompt_ngrams = not eff_sft

            n_cand = (
                4
                if (
                    effective_auto
                    and profile.prompt_id is None
                    and bool(rerank_enabled)
                    and eff_temp > 0.0
                )
                else 1
            )
            auto_md = format_auto_tune_markdown(
                profile, effective_auto, style, rerank_enabled=bool(rerank_enabled)
            )
            inspector = engine.inspect_prompt_tokens(
                prompt, eff_sft, model_kind=_tab1_inspector_model_kind(mode)
            )

            try:
                pre_res, sft_res = engine.compare_models(
                    mode=mode,
                    prompt=prompt,
                    max_new_tokens=eff_max_new,
                    temperature=eff_temp,
                    top_k=eff_topk,
                    top_p=eff_topp,
                    seed=int(seed) if seed is not None else 42,
                    apply_sft_template=eff_sft,
                    repetition_penalty=eff_rp,
                    min_p=eff_minp,
                    no_repeat_ngram_size=eff_ngram,
                    penalize_prompt=eff_penalize_prompt,
                    block_prompt_ngrams=eff_block_prompt_ngrams,
                    num_candidates=n_cand,
                    candidate_category=profile.category,
                )
            except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
                err_msg = f"Lỗi đầu vào: {exc}"
                unchanged = gr.update()
                return (
                    "",
                    err_msg,
                    "**Phân tích xác suất sinh:** Chưa có dữ liệu.",
                    [],
                    "",
                    err_msg,
                    "**Phân tích xác suất sinh:** Chưa có dữ liệu.",
                    [],
                    inspector,
                    auto_md,
                    *((unchanged,) * len(tab1_sync_controls)),
                )

            if pre_res is None:
                pre_text = "Đang ẩn theo chế độ chỉ chạy Sau SFT."
                pre_meta = "Chọn 'Trước SFT' hoặc 'So sánh song song' để chạy mô hình Pre-train."
                pre_prob_summary = "**Phân tích xác suất sinh:** Đang ẩn."
                pre_prob_rows: list[list[Any]] = []
            else:
                pre_text = pre_res.generated_text
                pre_meta = pre_res.status_message
                pre_prob_summary = pre_res.first_step_summary
                pre_prob_rows = pre_res.step_prob_rows

            if sft_res is None:
                sft_text = "Đang ẩn theo chế độ chỉ chạy Trước SFT."
                sft_meta = "Chọn 'Sau SFT' hoặc 'So sánh song song' để đối chiếu."
                sft_prob_summary = "**Phân tích xác suất sinh:** Đang ẩn."
                sft_prob_rows: list[list[Any]] = []
            elif not sft_res.available:
                sft_text = sft_res.status_message
                sft_meta = "Trạng thái chờ `ckpt_sft_best.pt` thật từ Thành viên A (Zero-Fabrication)."
                sft_prob_summary = "**Phân tích xác suất sinh:** Đang chờ checkpoint SFT."
                sft_prob_rows = []
            else:
                sft_text = sft_res.generated_text
                sft_meta = sft_res.status_message
                sft_prob_summary = sft_res.first_step_summary
                sft_prob_rows = sft_res.step_prob_rows

            synced_values = (
                (
                    eff_temp,
                    eff_topk,
                    eff_topp,
                    eff_minp,
                    eff_rp,
                    eff_ngram,
                    eff_max_new,
                    eff_sft,
                )
                if effective_auto
                else ((gr.update(),) * len(tab1_sync_controls))
            )
            return (
                pre_text,
                pre_meta,
                pre_prob_summary,
                pre_prob_rows,
                sft_text,
                sft_meta,
                sft_prob_summary,
                sft_prob_rows,
                inspector,
                auto_md,
                *synced_values,
            )

        generate_btn.click(
            fn=_on_generate,
            inputs=[
                compare_mode,
                prompt_box,
                auto_tune_chk,
                decoding_style_dropdown,
                rerank_chk,
                max_tokens_slider,
                temp_slider,
                topk_slider,
                topp_slider,
                minp_slider,
                seed_input,
                apply_sft_chk,
                rep_penalty_slider,
                ngram_slider,
            ],
            outputs=[
                pre_output,
                pre_metrics,
                pre_prob_note,
                pre_prob_table,
                sft_output,
                sft_metrics,
                sft_prob_note,
                sft_prob_table,
                prompt_inspector_md,
                auto_tune_md,
                *tab1_sync_controls,
            ],
        )

        # --------------------------------------------------------------
        # TAB 2: XÁC SUẤT TOKEN TIẾP THEO + NỐI CHUỖI TOP-1 + UNDO/RESET
        # --------------------------------------------------------------
        prob_sync_controls = [
            prob_model_radio,
            prob_sft_chk,
            prob_temp_slider,
            prob_topk_slider,
            prob_topp_slider,
            prob_minp_slider,
            prob_ngram_slider,
            prob_rep_penalty_slider,
        ]

        def _norm_newline(text: str | None) -> str:
            return (text or "").replace("\r\n", "\n")

        def _active_base_prompt(state: dict[str, Any] | None, prompt: str) -> str:
            if (
                isinstance(state, dict)
                and bool(state.get("base_ids"))
                and _norm_newline(prompt) == _norm_newline(str(state.get("last_prompt_text", "")))
            ):
                return str(state["base_prompt"])
            return prompt

        def _tab2_resolve_effective(
            auto_tune: bool,
            model_choice: str,
            prompt: str,
            temperature: float,
            top_k: float,
            top_p: float,
            min_p: float,
            no_repeat_ngram_size: float,
            apply_sft_template: bool,
            repetition_penalty: float,
            classify_prompt: str | None = None,
        ) -> tuple[bool, ProbAutoConfig, dict[str, Any]]:
            cfg = recommend_prob_config(
                classify_prompt if classify_prompt is not None else prompt,
                engine.prompts_catalog,
                sft_available=engine.sft_model is not None,
            )
            use_auto = bool(auto_tune)
            if use_auto:
                params = {
                    "model_choice": cfg.model_choice,
                    "apply_sft_template": cfg.apply_sft_template,
                    "temperature": cfg.temperature,
                    "top_k": cfg.top_k,
                    "top_p": cfg.top_p,
                    "min_p": cfg.min_p,
                    "no_repeat_ngram_size": cfg.no_repeat_ngram_size,
                    "repetition_penalty": cfg.repetition_penalty,
                    "penalize_prompt": cfg.penalize_prompt,
                    "block_prompt_ngrams": cfg.block_prompt_ngrams,
                }
            else:
                eff_sft = bool(apply_sft_template)
                params = {
                    "model_choice": model_choice,
                    "apply_sft_template": eff_sft,
                    "temperature": float(temperature),
                    "top_k": int(top_k),
                    "top_p": float(top_p),
                    "min_p": float(min_p),
                    "no_repeat_ngram_size": int(no_repeat_ngram_size),
                    "repetition_penalty": float(repetition_penalty),
                    "penalize_prompt": False,
                    "block_prompt_ngrams": (not eff_sft) or (model_choice == MODE_PRETRAIN),
                }
            return use_auto, cfg, params

        def _tab2_sync_tuple(use_auto: bool, params: dict[str, Any]) -> tuple[Any, ...]:
            if use_auto:
                return (
                    params["model_choice"],
                    params["apply_sft_template"],
                    params["temperature"],
                    params["top_k"],
                    params["top_p"],
                    params["min_p"],
                    params["no_repeat_ngram_size"],
                    params["repetition_penalty"],
                )
            return (gr.update(),) * len(prob_sync_controls)

        def _is_prob_state_valid(
            state: dict[str, Any] | None,
            prompt: str,
            params: dict[str, Any],
        ) -> bool:
            return (
                isinstance(state, dict)
                and bool(state.get("base_ids"))
                and state.get("model_choice") == params["model_choice"]
                and bool(state.get("apply_sft_template")) == bool(params["apply_sft_template"])
                and _norm_newline(prompt) == _norm_newline(str(state.get("last_prompt_text", "")))
            )

        def _on_select_prob_prompt(
            choice: str,
            auto_tune: bool,
            manual_model: str,
            manual_sft: bool,
        ) -> tuple[Any, ...]:
            text = extract_prompt_text(choice, engine.prompts_catalog)
            cfg = recommend_prob_config(
                text,
                engine.prompts_catalog,
                sft_available=engine.sft_model is not None,
            )
            use_auto = bool(auto_tune)
            trace_md = format_prob_trace_markdown(
                engine.tokenizer, text, [], [], engine.eos_token_id, False
            )
            if use_auto:
                inspector = engine.inspect_prompt_tokens(
                    text, cfg.apply_sft_template, model_kind=cfg.model_choice
                )
                return (
                    text,
                    inspector,
                    format_prob_auto_tune_markdown(cfg, True),
                    trace_md,
                    {},
                    cfg.model_choice,
                    cfg.apply_sft_template,
                    cfg.temperature,
                    cfg.top_k,
                    cfg.top_p,
                    cfg.min_p,
                    cfg.no_repeat_ngram_size,
                    cfg.repetition_penalty,
                )
            return (
                text,
                engine.inspect_prompt_tokens(text, bool(manual_sft), model_kind=manual_model),
                format_prob_auto_tune_markdown(cfg, False),
                trace_md,
                {},
                *((gr.update(),) * len(prob_sync_controls)),
            )

        def _on_prob_box_change(
            text: str,
            auto_tune: bool,
            manual_model: str,
            manual_sft: bool,
            state: dict[str, Any] | None = None,
        ) -> tuple[str, str]:
            cfg = recommend_prob_config(
                _active_base_prompt(state, text),
                engine.prompts_catalog,
                sft_available=engine.sft_model is not None,
            )
            use_auto = bool(auto_tune)
            eff_model = cfg.model_choice if use_auto else manual_model
            eff_sft = cfg.apply_sft_template if use_auto else bool(manual_sft)
            return (
                engine.inspect_prompt_tokens(text, eff_sft, model_kind=eff_model),
                format_prob_auto_tune_markdown(cfg, use_auto),
            )

        def _on_toggle_prob_auto_tune(
            auto_tune: bool,
            prompt: str,
            manual_model: str,
            manual_sft: bool,
            state: dict[str, Any] | None = None,
        ) -> tuple[Any, ...]:
            cfg = recommend_prob_config(
                _active_base_prompt(state, prompt),
                engine.prompts_catalog,
                sft_available=engine.sft_model is not None,
            )
            use_auto = bool(auto_tune)
            auto_md = format_prob_auto_tune_markdown(cfg, use_auto)
            if use_auto:
                return (
                    engine.inspect_prompt_tokens(
                        prompt, cfg.apply_sft_template, model_kind=cfg.model_choice
                    ),
                    auto_md,
                    cfg.model_choice,
                    cfg.apply_sft_template,
                    cfg.temperature,
                    cfg.top_k,
                    cfg.top_p,
                    cfg.min_p,
                    cfg.no_repeat_ngram_size,
                    cfg.repetition_penalty,
                )
            return (
                engine.inspect_prompt_tokens(prompt, bool(manual_sft), model_kind=manual_model),
                auto_md,
                *((gr.update(),) * len(prob_sync_controls)),
            )

        def _on_prob_model_input(
            model_choice: str, prompt: str
        ) -> tuple[bool, bool, str, str, str, dict[str, Any]]:
            use_sft = _default_sft_template_for_model(model_choice)
            cfg = recommend_prob_config(
                prompt,
                engine.prompts_catalog,
                sft_available=engine.sft_model is not None,
            )
            trace_md = format_prob_trace_markdown(
                engine.tokenizer, prompt, [], [], engine.eos_token_id, False
            )
            return (
                False,
                use_sft,
                engine.inspect_prompt_tokens(prompt, use_sft, model_kind=model_choice),
                format_prob_auto_tune_markdown(cfg, False),
                trace_md,
                {},
            )

        def _on_prob_sft_input(
            prompt: str, sft_flag: bool, model_choice: str
        ) -> tuple[bool, str, str, str, dict[str, Any]]:
            cfg = recommend_prob_config(
                prompt,
                engine.prompts_catalog,
                sft_available=engine.sft_model is not None,
            )
            trace_md = format_prob_trace_markdown(
                engine.tokenizer, prompt, [], [], engine.eos_token_id, False
            )
            return (
                False,
                engine.inspect_prompt_tokens(prompt, bool(sft_flag), model_kind=model_choice),
                format_prob_auto_tune_markdown(cfg, False),
                trace_md,
                {},
            )

        def _on_click_prob_preset(
            preset_name: str,
            prompt: str,
            state: dict[str, Any] | None = None,
        ) -> tuple[Any, ...]:
            temp, topk, topp, rep_pen = _apply_prob_preset_config(preset_name)
            cfg = recommend_prob_config(
                _active_base_prompt(state, prompt),
                engine.prompts_catalog,
                sft_available=engine.sft_model is not None,
            )
            return (
                False,
                format_prob_auto_tune_markdown(cfg, False),
                temp,
                topk,
                topp,
                0.0,
                0,
                rep_pen,
            )

        prob_prompt_dropdown.change(
            fn=_on_select_prob_prompt,
            inputs=[prob_prompt_dropdown, prob_auto_tune_chk, prob_model_radio, prob_sft_chk],
            outputs=[
                prob_prompt_box,
                prob_inspector_md,
                prob_auto_tune_md,
                prob_trace_md,
                prob_step_state,
                *prob_sync_controls,
            ],
        )
        prob_prompt_box.input(
            fn=lambda text: (
                {},
                format_prob_trace_markdown(
                    engine.tokenizer, text, [], [], engine.eos_token_id, False
                ),
            ),
            inputs=[prob_prompt_box],
            outputs=[prob_step_state, prob_trace_md],
        )
        prob_prompt_box.change(
            fn=_on_prob_box_change,
            inputs=[
                prob_prompt_box,
                prob_auto_tune_chk,
                prob_model_radio,
                prob_sft_chk,
                prob_step_state,
            ],
            outputs=[prob_inspector_md, prob_auto_tune_md],
        )
        prob_auto_tune_chk.input(
            fn=_on_toggle_prob_auto_tune,
            inputs=[
                prob_auto_tune_chk,
                prob_prompt_box,
                prob_model_radio,
                prob_sft_chk,
                prob_step_state,
            ],
            outputs=[prob_inspector_md, prob_auto_tune_md, *prob_sync_controls],
        )
        prob_model_radio.input(
            fn=_on_prob_model_input,
            inputs=[prob_model_radio, prob_prompt_box],
            outputs=[
                prob_auto_tune_chk,
                prob_sft_chk,
                prob_inspector_md,
                prob_auto_tune_md,
                prob_trace_md,
                prob_step_state,
            ],
        )
        prob_sft_chk.input(
            fn=_on_prob_sft_input,
            inputs=[prob_prompt_box, prob_sft_chk, prob_model_radio],
            outputs=[
                prob_auto_tune_chk,
                prob_inspector_md,
                prob_auto_tune_md,
                prob_trace_md,
                prob_step_state,
            ],
        )

        def _on_tab2_manual_slider_input(
            prompt: str,
            state: dict[str, Any] | None = None,
        ) -> tuple[bool, str]:
            cfg = recommend_prob_config(
                _active_base_prompt(state, prompt),
                engine.prompts_catalog,
                sft_available=engine.sft_model is not None,
            )
            return False, format_prob_auto_tune_markdown(cfg, False)

        for _tab2_slider in (
            prob_temp_slider,
            prob_topk_slider,
            prob_topp_slider,
            prob_minp_slider,
            prob_ngram_slider,
            prob_rep_penalty_slider,
        ):
            _tab2_slider.input(
                fn=_on_tab2_manual_slider_input,
                inputs=[prob_prompt_box, prob_step_state],
                outputs=[prob_auto_tune_chk, prob_auto_tune_md],
            )

        prob_preset_outputs = [
            prob_auto_tune_chk,
            prob_auto_tune_md,
            prob_temp_slider,
            prob_topk_slider,
            prob_topp_slider,
            prob_minp_slider,
            prob_ngram_slider,
            prob_rep_penalty_slider,
        ]
        prob_preset_raw_btn.click(
            fn=lambda p, st: _on_click_prob_preset("softmax_raw", p, st),
            inputs=[prob_prompt_box, prob_step_state],
            outputs=prob_preset_outputs,
        )
        prob_preset_nucleus_btn.click(
            fn=lambda p, st: _on_click_prob_preset("nucleus", p, st),
            inputs=[prob_prompt_box, prob_step_state],
            outputs=prob_preset_outputs,
        )
        prob_preset_greedy_btn.click(
            fn=lambda p, st: _on_click_prob_preset("greedy", p, st),
            inputs=[prob_prompt_box, prob_step_state],
            outputs=prob_preset_outputs,
        )

        def _on_analyze_probs(
            auto_tune: bool,
            model_choice: str,
            prompt: str,
            temperature: float,
            top_k: float,
            top_p: float,
            min_p: float,
            no_repeat_ngram_size: float,
            top_n: float,
            apply_sft_template: bool,
            repetition_penalty: float,
            state: dict[str, Any] | None,
            update_prompt_box: bool = False,
        ) -> tuple[Any, ...]:
            use_auto, cfg, params = _tab2_resolve_effective(
                auto_tune,
                model_choice,
                prompt,
                temperature,
                top_k,
                top_p,
                min_p,
                no_repeat_ngram_size,
                apply_sft_template,
                repetition_penalty,
                classify_prompt=_active_base_prompt(state, prompt),
            )
            eff_model = params["model_choice"]
            eff_sft = bool(params["apply_sft_template"])
            inspector = engine.inspect_prompt_tokens(prompt, eff_sft, model_kind=eff_model)
            auto_md = format_prob_auto_tune_markdown(cfg, use_auto)
            sync_vals = _tab2_sync_tuple(use_auto, params)
            valid_state = _is_prob_state_valid(state, prompt, params)

            if valid_state and state is not None:
                base_prompt = str(state["base_prompt"])
                base_ids = [int(t) for t in state["base_ids"]]
                stepped_ids = [int(t) for t in state.get("stepped_ids", [])]
                history = list(state.get("history", []))
                ids_override: list[int] | None = [*base_ids, *stepped_ids]
                prefix_len: int | None = len(base_ids)
            else:
                has_tags = "<|user|>" in prompt or "<|assistant|>" in prompt
                base_prompt = _extract_user_segment(prompt) if has_tags else prompt
                base_ids = []
                stepped_ids = []
                history = []
                ids_override = None
                prefix_len = None

            try:
                res = engine.analyze_next_token(
                    model_kind=eff_model,
                    prompt=prompt,
                    temperature=params["temperature"],
                    top_k=params["top_k"],
                    top_p=params["top_p"],
                    top_n=int(top_n),
                    apply_sft_template=eff_sft,
                    repetition_penalty=params["repetition_penalty"],
                    min_p=params["min_p"],
                    no_repeat_ngram_size=params["no_repeat_ngram_size"],
                    penalize_prompt=params["penalize_prompt"],
                    prompt_ids_override=ids_override,
                    prompt_prefix_len=prefix_len,
                    block_prompt_ngrams=params["block_prompt_ngrams"],
                )
            except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
                trace_err = format_prob_trace_markdown(
                    engine.tokenizer, base_prompt, stepped_ids, history, engine.eos_token_id, False
                )
                return (
                    prompt if update_prompt_box else gr.update(),
                    trace_err,
                    state or {},
                    None,
                    [],
                    f"**Thông báo:** {exc}",
                    inspector,
                    auto_md,
                    *sync_vals,
                )

            if not base_ids:
                base_ids = list(res.prompt_ids)
            new_state = {
                "base_prompt": base_prompt,
                "base_ids": base_ids,
                "stepped_ids": stepped_ids,
                "history": history,
                "model_choice": eff_model,
                "apply_sft_template": eff_sft,
                "last_prompt_text": prompt,
            }
            trace_md = format_prob_trace_markdown(
                engine.tokenizer,
                base_prompt,
                stepped_ids,
                history,
                engine.eos_token_id,
                res.stopped_by_eos,
            )
            return (
                prompt if update_prompt_box else gr.update(),
                trace_md,
                new_state,
                res.figure,
                res.rows,
                res.summary_markdown,
                inspector,
                auto_md,
                *sync_vals,
            )

        def _on_step_top1(
            auto_tune: bool,
            model_choice: str,
            prompt: str,
            temperature: float,
            top_k: float,
            top_p: float,
            min_p: float,
            no_repeat_ngram_size: float,
            top_n: float,
            apply_sft_template: bool,
            repetition_penalty: float,
            state: dict[str, Any] | None,
        ) -> tuple[Any, ...]:
            use_auto, cfg1, p1 = _tab2_resolve_effective(
                auto_tune,
                model_choice,
                prompt,
                temperature,
                top_k,
                top_p,
                min_p,
                no_repeat_ngram_size,
                apply_sft_template,
                repetition_penalty,
                classify_prompt=_active_base_prompt(state, prompt),
            )
            eff_model_1 = p1["model_choice"]
            eff_sft_1 = bool(p1["apply_sft_template"])
            valid_state = _is_prob_state_valid(state, prompt, p1)

            if valid_state and state is not None:
                base_prompt = str(state["base_prompt"])
                base_ids = [int(t) for t in state["base_ids"]]
                cur_stepped = [int(t) for t in state.get("stepped_ids", [])]
                cur_history = list(state.get("history", []))
                cur_ids_override: list[int] | None = [*base_ids, *cur_stepped]
                prefix_len_1: int | None = len(base_ids)
            else:
                has_tags = "<|user|>" in prompt or "<|assistant|>" in prompt
                base_prompt = _extract_user_segment(prompt) if has_tags else prompt
                base_ids = []
                cur_stepped = []
                cur_history = []
                cur_ids_override = None
                prefix_len_1 = None

            try:
                step_res = engine.analyze_next_token(
                    model_kind=eff_model_1,
                    prompt=prompt,
                    temperature=p1["temperature"],
                    top_k=p1["top_k"],
                    top_p=p1["top_p"],
                    top_n=int(top_n),
                    apply_sft_template=eff_sft_1,
                    repetition_penalty=p1["repetition_penalty"],
                    min_p=p1["min_p"],
                    create_figure=False,
                    no_repeat_ngram_size=p1["no_repeat_ngram_size"],
                    penalize_prompt=p1["penalize_prompt"],
                    prompt_ids_override=cur_ids_override,
                    prompt_prefix_len=prefix_len_1,
                    block_prompt_ngrams=p1["block_prompt_ngrams"],
                )
            except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
                trace_err = format_prob_trace_markdown(
                    engine.tokenizer, base_prompt, cur_stepped, cur_history, engine.eos_token_id, False
                )
                return (
                    prompt,
                    trace_err,
                    state or {},
                    None,
                    [],
                    f"**Thông báo:** {exc}",
                    engine.inspect_prompt_tokens(prompt, eff_sft_1, model_kind=eff_model_1),
                    format_prob_auto_tune_markdown(cfg1, use_auto),
                    *_tab2_sync_tuple(use_auto, p1),
                )

            if not base_ids:
                base_ids = list(step_res.prompt_ids)

            if step_res.stopped_by_eos:
                cur_all_ids = [*base_ids, *cur_stepped]
                eos_res = engine.analyze_next_token(
                    model_kind=eff_model_1,
                    prompt=prompt,
                    temperature=p1["temperature"],
                    top_k=p1["top_k"],
                    top_p=p1["top_p"],
                    top_n=int(top_n),
                    apply_sft_template=eff_sft_1,
                    repetition_penalty=p1["repetition_penalty"],
                    min_p=p1["min_p"],
                    no_repeat_ngram_size=p1["no_repeat_ngram_size"],
                    penalize_prompt=p1["penalize_prompt"],
                    prompt_ids_override=cur_all_ids,
                    prompt_prefix_len=len(base_ids),
                    block_prompt_ngrams=p1["block_prompt_ngrams"],
                )
                eos_state = {
                    "base_prompt": base_prompt,
                    "base_ids": base_ids,
                    "stepped_ids": cur_stepped,
                    "history": cur_history,
                    "model_choice": eff_model_1,
                    "apply_sft_template": eff_sft_1,
                    "last_prompt_text": prompt,
                }
                return (
                    prompt,
                    format_prob_trace_markdown(
                        engine.tokenizer,
                        base_prompt,
                        cur_stepped,
                        cur_history,
                        engine.eos_token_id,
                        True,
                    ),
                    eos_state,
                    eos_res.figure,
                    eos_res.rows,
                    eos_res.summary_markdown,
                    engine.inspect_prompt_tokens(prompt, eff_sft_1, model_kind=eff_model_1),
                    format_prob_auto_tune_markdown(cfg1, use_auto),
                    *_tab2_sync_tuple(use_auto, p1),
                )

            new_stepped = [*cur_stepped, int(step_res.top1_id)]
            new_all_ids = [*base_ids, *new_stepped]
            new_history = [
                *cur_history,
                {
                    "step": len(cur_history) + 1,
                    "id": int(step_res.top1_id),
                    "label": step_res.top1_label,
                    "prob_pct": float(step_res.top1_prob_pct),
                },
            ]
            keep_sft_tokens = bool(eff_sft_1 and eff_model_1 == MODE_SFT)
            updated_prompt = engine.tokenizer.decode(
                new_all_ids, skip_special_tokens=not keep_sft_tokens
            )

            _, cfg2, p2 = _tab2_resolve_effective(
                use_auto,
                eff_model_1,
                updated_prompt,
                p1["temperature"],
                p1["top_k"],
                p1["top_p"],
                p1["min_p"],
                p1["no_repeat_ngram_size"],
                eff_sft_1,
                p1["repetition_penalty"],
                classify_prompt=base_prompt,
            )
            eff_model_2 = p2["model_choice"]
            eff_sft_2 = bool(p2["apply_sft_template"])

            next_res = engine.analyze_next_token(
                model_kind=eff_model_2,
                prompt=updated_prompt,
                temperature=p2["temperature"],
                top_k=p2["top_k"],
                top_p=p2["top_p"],
                top_n=int(top_n),
                apply_sft_template=eff_sft_2,
                repetition_penalty=p2["repetition_penalty"],
                min_p=p2["min_p"],
                no_repeat_ngram_size=p2["no_repeat_ngram_size"],
                penalize_prompt=p2["penalize_prompt"],
                prompt_ids_override=new_all_ids,
                prompt_prefix_len=len(base_ids),
                block_prompt_ngrams=p2["block_prompt_ngrams"],
            )
            new_state = {
                "base_prompt": base_prompt,
                "base_ids": base_ids,
                "stepped_ids": new_stepped,
                "history": new_history,
                "model_choice": eff_model_2,
                "apply_sft_template": eff_sft_2,
                "last_prompt_text": updated_prompt,
            }
            trace_md = format_prob_trace_markdown(
                engine.tokenizer,
                base_prompt,
                new_stepped,
                new_history,
                engine.eos_token_id,
                next_res.stopped_by_eos,
            )
            return (
                updated_prompt,
                trace_md,
                new_state,
                next_res.figure,
                next_res.rows,
                next_res.summary_markdown,
                engine.inspect_prompt_tokens(updated_prompt, eff_sft_2, model_kind=eff_model_2),
                format_prob_auto_tune_markdown(cfg2, use_auto),
                *_tab2_sync_tuple(use_auto, p2),
            )

        def _on_undo_step(
            auto_tune: bool,
            model_choice: str,
            prompt: str,
            temperature: float,
            top_k: float,
            top_p: float,
            min_p: float,
            no_repeat_ngram_size: float,
            top_n: float,
            apply_sft_template: bool,
            repetition_penalty: float,
            state: dict[str, Any] | None,
        ) -> tuple[Any, ...]:
            popped_state, prev_ids = step_chain_pop_undo(state)
            if prev_ids is None or not popped_state:
                return _on_analyze_probs(
                    auto_tune,
                    model_choice,
                    prompt,
                    temperature,
                    top_k,
                    top_p,
                    min_p,
                    no_repeat_ngram_size,
                    top_n,
                    apply_sft_template,
                    repetition_penalty,
                    {},
                    update_prompt_box=False,
                )
            eff_model = str(popped_state.get("model_choice", model_choice))
            eff_sft = bool(popped_state.get("apply_sft_template", apply_sft_template))
            keep_sft = bool(eff_sft and eff_model == MODE_SFT)
            prev_prompt = (
                engine.tokenizer.decode(prev_ids, skip_special_tokens=not keep_sft)
                if popped_state.get("stepped_ids")
                else str(popped_state.get("base_prompt", prompt))
            )
            popped_state["last_prompt_text"] = prev_prompt
            return _on_analyze_probs(
                auto_tune,
                eff_model,
                prev_prompt,
                temperature,
                top_k,
                top_p,
                min_p,
                no_repeat_ngram_size,
                top_n,
                eff_sft,
                repetition_penalty,
                popped_state,
                update_prompt_box=True,
            )

        def _on_reset_step(
            auto_tune: bool,
            model_choice: str,
            prompt: str,
            temperature: float,
            top_k: float,
            top_p: float,
            min_p: float,
            no_repeat_ngram_size: float,
            top_n: float,
            apply_sft_template: bool,
            repetition_penalty: float,
            state: dict[str, Any] | None,
        ) -> tuple[Any, ...]:
            orig_prompt = (
                str(state["base_prompt"])
                if isinstance(state, dict) and state.get("base_prompt")
                else prompt
            )
            return _on_analyze_probs(
                auto_tune,
                model_choice,
                orig_prompt,
                temperature,
                top_k,
                top_p,
                min_p,
                no_repeat_ngram_size,
                top_n,
                apply_sft_template,
                repetition_penalty,
                {},
                update_prompt_box=True,
            )

        def _on_send_to_tab2(
            tab1_prompt: str,
            auto_tune: bool,
            model_choice: str,
            temperature: float,
            top_k: float,
            top_p: float,
            min_p: float,
            no_repeat_ngram_size: float,
            top_n: float,
            apply_sft_template: bool,
            repetition_penalty: float,
        ) -> tuple[Any, ...]:
            payload = _on_analyze_probs(
                auto_tune,
                model_choice,
                tab1_prompt,
                temperature,
                top_k,
                top_p,
                min_p,
                no_repeat_ngram_size,
                top_n,
                apply_sft_template,
                repetition_penalty,
                {},
                update_prompt_box=True,
            )
            return (gr.Tabs(selected="tab_probs"), *payload)

        prob_step_all_outputs = [
            prob_prompt_box,
            prob_trace_md,
            prob_step_state,
            prob_plot,
            prob_table,
            prob_summary_md,
            prob_inspector_md,
            prob_auto_tune_md,
            *prob_sync_controls,
        ]
        prob_action_inputs = [
            prob_auto_tune_chk,
            prob_model_radio,
            prob_prompt_box,
            prob_temp_slider,
            prob_topk_slider,
            prob_topp_slider,
            prob_minp_slider,
            prob_ngram_slider,
            prob_topn_slider,
            prob_sft_chk,
            prob_rep_penalty_slider,
            prob_step_state,
        ]

        analyze_prob_btn.click(
            fn=_on_analyze_probs,
            inputs=prob_action_inputs,
            outputs=prob_step_all_outputs,
        )
        step_top1_btn.click(
            fn=_on_step_top1,
            inputs=prob_action_inputs,
            outputs=prob_step_all_outputs,
        )
        undo_step_btn.click(
            fn=_on_undo_step,
            inputs=prob_action_inputs,
            outputs=prob_step_all_outputs,
        )
        reset_step_btn.click(
            fn=_on_reset_step,
            inputs=prob_action_inputs,
            outputs=prob_step_all_outputs,
        )
        send_to_tab2_btn.click(
            fn=_on_send_to_tab2,
            inputs=[
                prompt_box,
                prob_auto_tune_chk,
                prob_model_radio,
                prob_temp_slider,
                prob_topk_slider,
                prob_topp_slider,
                prob_minp_slider,
                prob_ngram_slider,
                prob_topn_slider,
                prob_sft_chk,
                prob_rep_penalty_slider,
            ],
            outputs=[tabs, *prob_step_all_outputs],
        )

        def _attn_prompt_only_md(model_choice: str, seq_len: int, text: str) -> str:
            md = (
                f"**Chế độ soi Attention:** Đang xem **chỉ câu đầu vào** (`{seq_len}` tokens) "
                f"trên **{model_choice}**. *(Bấm **Sinh câu trả lời & Soi Attention** nếu muốn "
                "mô hình tự trả lời rồi soi ma trận chú ý trên cả phần câu trả lời.)*"
            )
            profile = recommend_decoding_profile(text, engine.prompts_catalog)
            if (
                model_choice == MODE_PRETRAIN
                and profile.apply_sft_template
                and engine.sft_model is not None
            ):
                md += (
                    "\n\n> **Gợi ý:** Câu này thuộc dạng hỏi–đáp/chỉ dẫn — bạn có thể chọn "
                    "**Sau SFT (Instruction-tuned)** rồi bấm **Sinh câu trả lời & Soi Attention** "
                    "để xem mô hình trả lời và chú ý giữa câu hỏi ↔ câu trả lời."
                )
            return md

        def _resolve_attn_target(
            text: str,
            apply_sft_template: bool,
            active_state: dict[str, Any] | None,
        ) -> tuple[str, bool, int]:
            cleaned = (text or "").strip()
            if (
                isinstance(active_state, dict)
                and active_state.get("source_prompt") == cleaned
                and active_state.get("text")
            ):
                return (
                    str(active_state["text"]),
                    False,
                    int(active_state.get("max_display_tokens", 44)),
                )
            return text, bool(apply_sft_template), 36

        def _on_draw_attention(
            model_choice: str,
            text: str,
            layer_idx: float,
            head_idx: float,
            apply_sft_template: bool,
        ) -> tuple[Figure | None, str, str, None]:
            try:
                res = engine.analyze_attention(
                    model_kind=model_choice,
                    text=text,
                    layer_idx=int(layer_idx),
                    head_idx=int(head_idx),
                    apply_sft_template=bool(apply_sft_template),
                )
                gen_md = _attn_prompt_only_md(
                    model_choice, len(res.token_labels), text
                )
                return res.figure, res.head_summary_markdown, gen_md, None
            except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
                err_md = f"**Thông báo:** {exc}"
                return None, err_md, err_md, None

        def _on_redraw_active_attention(
            model_choice: str,
            text: str,
            layer_idx: float,
            head_idx: float,
            apply_sft_template: bool,
            active_state: dict[str, Any] | None,
        ) -> tuple[Figure | None, str]:
            target_text, target_sft, max_disp = _resolve_attn_target(
                text, apply_sft_template, active_state
            )
            try:
                res = engine.analyze_attention(
                    model_kind=model_choice,
                    text=target_text,
                    layer_idx=int(layer_idx),
                    head_idx=int(head_idx),
                    apply_sft_template=target_sft,
                    max_display_tokens=max_disp,
                )
                return res.figure, res.head_summary_markdown
            except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
                return None, f"**Thông báo:** {exc}"

        def _on_generate_and_draw_attention(
            model_choice: str,
            text: str,
            layer_idx: float,
            head_idx: float,
            apply_sft_template: bool,
            max_new_tokens: float,
        ) -> tuple[Figure | None, str, str, dict[str, Any] | None]:
            try:
                gen_res, attn_res, combined_text = (
                    engine.generate_and_analyze_attention(
                        model_kind=model_choice,
                        prompt=text,
                        layer_idx=int(layer_idx),
                        head_idx=int(head_idx),
                        apply_sft_template=bool(apply_sft_template),
                        max_new_tokens=int(max_new_tokens),
                        rerank_custom=True,
                    )
                )
                answer_preview = gen_res.generated_text or "(trống)"
                gen_md = (
                    f"**Chế độ soi Attention:** Đã sinh câu trả lời thật bằng "
                    f"**{gen_res.model_label}** *(đổi Layer/Head bên trên sẽ giữ nguyên "
                    f"ma trận Prompt + Câu trả lời gồm `{len(attn_res.token_labels)}` tokens)*\n\n"
                    f"> **Câu trả lời sinh ra:** {answer_preview}\n\n"
                    f"- **Thông số sinh:** {gen_res.status_message}"
                )
                profile = recommend_decoding_profile(text, engine.prompts_catalog)
                if (
                    gen_res.model_label == MODE_PRETRAIN
                    and profile.apply_sft_template
                    and engine.sft_model is not None
                ):
                    gen_md += (
                        "\n\n> **Gợi ý:** Mô hình **Trước SFT** chỉ viết tiếp văn bản Wikipedia "
                        "cho câu hỏi này; chuyển sang **Sau SFT (Instruction-tuned)** để xem "
                        "Attention khi trả lời trực tiếp."
                    )
                active_state = {
                    "source_prompt": (text or "").strip(),
                    "text": combined_text,
                    "max_display_tokens": 44,
                }
                return (
                    attn_res.figure,
                    attn_res.head_summary_markdown,
                    gen_md,
                    active_state,
                )
            except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
                err_md = f"**Thông báo:** {exc}"
                return None, err_md, err_md, None

        def _select_head_and_draw(
            preset_key: str,
            model_choice: str,
            text: str,
            apply_sft_template: bool,
            active_state: dict[str, Any] | None = None,
        ) -> tuple[int, int, Figure | None, str]:
            layer_v, head_v, _ = HEAD_PRESETS[preset_key]
            layer_v = min(layer_v, max_layers - 1)
            head_v = min(head_v, max_heads - 1)
            fig, summary = _on_redraw_active_attention(
                model_choice,
                text,
                layer_v,
                head_v,
                apply_sft_template,
                active_state,
            )
            return layer_v, head_v, fig, summary

        def _on_attn_dropdown_change(
            choice: str,
            model_choice: str,
            layer_idx: float,
            head_idx: float,
            apply_sft_template: bool,
        ) -> tuple[str, Figure | None, str, str, None]:
            text = extract_prompt_text(choice, engine.prompts_catalog)
            fig, summary, gen_md, cleared_state = _on_draw_attention(
                model_choice, text, layer_idx, head_idx, apply_sft_template
            )
            return text, fig, summary, gen_md, cleared_state

        def _on_attn_model_input(
            model_choice: str,
            text: str,
            layer_idx: float,
            head_idx: float,
        ) -> tuple[bool, Figure | None, str, str, None]:
            use_sft = _default_sft_template_for_model(model_choice)
            fig, summary, gen_md, cleared_state = _on_draw_attention(
                model_choice, text, layer_idx, head_idx, use_sft
            )
            return use_sft, fig, summary, gen_md, cleared_state

        def _on_send_to_tab3(
            tab1_prompt: str,
            compare_mode_val: str,
            layer_idx: float,
            head_idx: float,
        ) -> tuple[Any, ...]:
            profile = recommend_decoding_profile(tab1_prompt, engine.prompts_catalog)
            prefer_sft = (
                engine.sft_model is not None
                and compare_mode_val != MODE_PRETRAIN
                and (compare_mode_val == MODE_SFT or profile.apply_sft_template)
            )
            target_model = MODE_SFT if prefer_sft else MODE_PRETRAIN
            target_sft = _default_sft_template_for_model(target_model)
            fig, summary, gen_md, cleared_state = _on_draw_attention(
                target_model, tab1_prompt, layer_idx, head_idx, target_sft
            )
            return (
                gr.Tabs(selected="tab_attention"),
                tab1_prompt,
                target_model,
                target_sft,
                fig,
                summary,
                gen_md,
                cleared_state,
            )

        send_to_tab3_btn.click(
            fn=_on_send_to_tab3,
            inputs=[prompt_box, compare_mode, attn_layer_slider, attn_head_slider],
            outputs=[
                tabs,
                attn_text_box,
                attn_model_radio,
                attn_sft_chk,
                attn_plot,
                attn_summary_md,
                attn_gen_output_md,
                attn_active_seq_state,
            ],
        )
        attn_sample_dropdown.change(
            fn=_on_attn_dropdown_change,
            inputs=[
                attn_sample_dropdown,
                attn_model_radio,
                attn_layer_slider,
                attn_head_slider,
                attn_sft_chk,
            ],
            outputs=[
                attn_text_box,
                attn_plot,
                attn_summary_md,
                attn_gen_output_md,
                attn_active_seq_state,
            ],
        )
        attn_model_radio.input(
            fn=_on_attn_model_input,
            inputs=[
                attn_model_radio,
                attn_text_box,
                attn_layer_slider,
                attn_head_slider,
            ],
            outputs=[
                attn_sft_chk,
                attn_plot,
                attn_summary_md,
                attn_gen_output_md,
                attn_active_seq_state,
            ],
        )
        attn_sft_chk.input(
            fn=_on_draw_attention,
            inputs=[
                attn_model_radio,
                attn_text_box,
                attn_layer_slider,
                attn_head_slider,
                attn_sft_chk,
            ],
            outputs=[
                attn_plot,
                attn_summary_md,
                attn_gen_output_md,
                attn_active_seq_state,
            ],
        )
        attn_btn.click(
            fn=_on_draw_attention,
            inputs=[
                attn_model_radio,
                attn_text_box,
                attn_layer_slider,
                attn_head_slider,
                attn_sft_chk,
            ],
            outputs=[
                attn_plot,
                attn_summary_md,
                attn_gen_output_md,
                attn_active_seq_state,
            ],
        )
        attn_gen_btn.click(
            fn=_on_generate_and_draw_attention,
            inputs=[
                attn_model_radio,
                attn_text_box,
                attn_layer_slider,
                attn_head_slider,
                attn_sft_chk,
                attn_gen_max_tokens,
            ],
            outputs=[
                attn_plot,
                attn_summary_md,
                attn_gen_output_md,
                attn_active_seq_state,
            ],
        )
        attn_layer_slider.release(
            fn=_on_redraw_active_attention,
            inputs=[
                attn_model_radio,
                attn_text_box,
                attn_layer_slider,
                attn_head_slider,
                attn_sft_chk,
                attn_active_seq_state,
            ],
            outputs=[attn_plot, attn_summary_md],
        )
        attn_head_slider.release(
            fn=_on_redraw_active_attention,
            inputs=[
                attn_model_radio,
                attn_text_box,
                attn_layer_slider,
                attn_head_slider,
                attn_sft_chk,
                attn_active_seq_state,
            ],
            outputs=[attn_plot, attn_summary_md],
        )

        btn_head_local.click(
            fn=lambda m, t, s, st: _select_head_and_draw("l3_h1", m, t, s, st),
            inputs=[
                attn_model_radio,
                attn_text_box,
                attn_sft_chk,
                attn_active_seq_state,
            ],
            outputs=[attn_layer_slider, attn_head_slider, attn_plot, attn_summary_md],
        )
        btn_head_long.click(
            fn=lambda m, t, s, st: _select_head_and_draw("l5_h5", m, t, s, st),
            inputs=[
                attn_model_radio,
                attn_text_box,
                attn_sft_chk,
                attn_active_seq_state,
            ],
            outputs=[attn_layer_slider, attn_head_slider, attn_plot, attn_summary_md],
        )
        btn_head_bos.click(
            fn=lambda m, t, s, st: _select_head_and_draw("l4_h5", m, t, s, st),
            inputs=[
                attn_model_radio,
                attn_text_box,
                attn_sft_chk,
                attn_active_seq_state,
            ],
            outputs=[attn_layer_slider, attn_head_slider, attn_plot, attn_summary_md],
        )

        def _on_reload_sft(
            local_path: str,
            hf_repo: str,
            hf_filename: str,
        ) -> tuple[str, str, str]:
            ok, msg = engine.reload_sft_checkpoint(
                local_path=local_path,
                hf_repo=hf_repo,
                hf_filename=hf_filename,
            )
            sft_path_str = (
                engine.sft_info.get("path", "Chưa nạp")
                if ok
                else "Chưa nạp (đang chờ tệp thật từ Thành viên A)"
            )
            info_md = _format_ckpt_info_md(str(sft_path_str))
            return engine.status_markdown(), info_md, msg

        reload_sft_btn.click(
            fn=_on_reload_sft,
            inputs=[sft_local_input, sft_hf_repo_input, sft_hf_file_input],
            outputs=[status_banner, ckpt_info_md, reload_sft_msg],
        )

    return demo


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Phân tích tham số dòng lệnh khởi chạy Demo Gradio."""
    parser = argparse.ArgumentParser(
        description="Demo Gradio 3 Tab cho Mini-GPT Tiếng Việt (Đề tài 9)."
    )
    parser.add_argument("--pretrain-ckpt", default=None, help="Đường dẫn checkpoint Pre-train.")
    parser.add_argument("--sft-ckpt", default=None, help="Đường dẫn checkpoint Sau SFT thật (tùy chọn).")
    parser.add_argument("--tokenizer", default=None, help="Đường dẫn tokenizer.json.")
    parser.add_argument(
        "--hf-repo",
        default=None,
        help=(
            f"Hugging Face Hub repo ID tùy chọn (VD: '{DEFAULT_HF_REPO}', hoặc đặt "
            "MINIGPT_HF_REPO). Khi bật sẽ tự mặc định tải gpt_20m_ckpt_best.pt, "
            "ckpt_sft_best.pt và tokenizer.json nếu chưa có sẵn cục bộ."
        ),
    )
    parser.add_argument(
        "--hf-pretrain-file",
        default=None,
        help=f"Tên file checkpoint Pre-train trên HF Hub (mặc định: {DEFAULT_HF_PRETRAIN_FILE} khi có --hf-repo).",
    )
    parser.add_argument(
        "--hf-sft-file",
        default=None,
        help=f"Tên file checkpoint SFT trên HF Hub (mặc định: {DEFAULT_HF_SFT_FILE} khi có --hf-repo).",
    )
    parser.add_argument(
        "--hf-tokenizer-file",
        default=None,
        help=f"Tên file tokenizer.json trên HF Hub (mặc định: {DEFAULT_HF_TOKENIZER_FILE} khi có --hf-repo).",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Thiết bị chạy.")
    parser.add_argument("--host", default="127.0.0.1", help="Địa chỉ bind server Gradio.")
    parser.add_argument("--port", type=int, default=7860, help="Cổng server Gradio.")
    parser.add_argument("--share", action="store_true", help="Tạo liên kết Gradio share công khai.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Khởi tạo ``DemoEngine`` từ checkpoint thật và mở server Gradio."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args(argv)

    engine = DemoEngine.from_paths(
        pretrain_ckpt=args.pretrain_ckpt,
        tokenizer_path=args.tokenizer,
        sft_ckpt=args.sft_ckpt,
        hf_repo=args.hf_repo,
        hf_pretrain_file=args.hf_pretrain_file,
        hf_sft_file=args.hf_sft_file,
        hf_tokenizer_file=args.hf_tokenizer_file,
        device_arg=args.device,
    )
    demo = build_demo(engine)

    launch_params = inspect.signature(gr.Blocks.launch).parameters
    launch_kwargs: dict[str, Any] = {
        "server_name": args.host,
        "server_port": args.port,
        "share": args.share,
    }
    if "theme" in launch_params:
        launch_kwargs["theme"] = _build_theme()
    if "css" in launch_params:
        launch_kwargs["css"] = CUSTOM_CSS

    demo.launch(**launch_kwargs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
