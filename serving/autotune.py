"""Tự động điều chỉnh tham số giải mã theo ngữ nghĩa prompt & chấm điểm ứng viên."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass
from typing import Any

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")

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
    "tại sao",
    "vì sao",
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
    "giới thiệu",
    "kể về",
    "soạn ",
    "gợi ý ",
    "lập danh sách",
    "liệt kê",
    "hãy viết",
)

_QA_PATTERN = re.compile(
    r"\b(nào|bao nhiêu|khi nào|ở đâu|là gì|là ai|kể tên|cho biết|có mấy|làm thế nào|như thế nào|vai trò gì|đặc điểm gì)\b"
)

_WEB_BOILERPLATE_CUES = (
    "xem thêm",
    "liên kết ngoài",
    "tham khảo thêm",
    "bản mẫu",
    "chính quyền địa phương",
    "nghị định",
)
_ALPACA_FILLER_CUES = (
    "truyền đạt thông tin chi tiết",
    "các sự kiện hoặc dự án",
    "sự kiện hoặc dự án",
    "bạn có thể sử dụng phương thức",
    "về các vấn đề và giao tiếp",
    "tạo ra một tác phẩm",
    "thực hiện các nhiệm vụ cụ thể một cách hiệu quả",
)
_PROMPT_WEB_TERMS = ("wikipedia", "bách khoa", "nghị định", "chính quyền", "luật")
_STRUCTURE_REQUEST_CUES = ("liệt kê", "3 ", "5 ", "bước", "các bước", "sắp xếp")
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
        "một",
        "những",
        "các",
        "của",
        "cho",
        "trong",
        "với",
        "tại",
        "được",
        "làm",
        "như",
        "cách",
        "nếu",
        "thì",
        "và",
        "hay",
        "hoặc",
        "trên",
        "dưới",
        "khi",
        "đâu",
        "gì",
        "từ",
        "đến",
        "bằng",
        "về",
    }
)


@dataclass(frozen=True)
class AutoTuneProfile:
    """Bộ tham số giải mã khuyến nghị theo phân loại ngữ nghĩa câu prompt."""

    category: str
    label: str
    reason: str
    recommended_mode: str
    temperature: float
    top_k: int
    top_p: float
    min_p: float
    repetition_penalty: float
    no_repeat_ngram_size: int
    max_tokens: int
    penalize_prompt: bool
    block_prompt_ngrams: bool

    def to_dict(self) -> dict[str, Any]:
        """Chuyển sang dictionary thuần phục vụ API."""
        return asdict(self)


_PROFILES: dict[str, AutoTuneProfile] = {
    "qa": AutoTuneProfile(
        category="qa",
        label="Hỏi đáp trực tiếp",
        reason="Nhiệt độ thấp (T=0.35, Min-p=0.10, RP=1.20, chặn 3-gram) giúp bám sát sự kiện và hạn chế lạc đề.",
        recommended_mode="chat",
        temperature=0.35,
        top_k=30,
        top_p=0.85,
        min_p=0.10,
        repetition_penalty=1.20,
        no_repeat_ngram_size=3,
        max_tokens=72,
        penalize_prompt=False,
        block_prompt_ngrams=False,
    ),
    "summarization_reasoning": AutoTuneProfile(
        category="summarization_reasoning",
        label="Tóm tắt & Suy luận",
        reason="Tập trung phân phối xác suất hẹp (T=0.35, Top-k=25, Min-p=0.10) để bám sát dữ kiện đầu vào.",
        recommended_mode="chat",
        temperature=0.35,
        top_k=25,
        top_p=0.85,
        min_p=0.10,
        repetition_penalty=1.15,
        no_repeat_ngram_size=3,
        max_tokens=80,
        penalize_prompt=False,
        block_prompt_ngrams=False,
    ),
    "explanation": AutoTuneProfile(
        category="explanation",
        label="Giải thích & Phân tích",
        reason="Cân bằng mạch giải thích và độ đa dạng ứng viên (T=0.65, Min-p=0.06, Top-k=50, RP=1.22, chặn 3-gram).",
        recommended_mode="chat",
        temperature=0.65,
        top_k=50,
        top_p=0.90,
        min_p=0.06,
        repetition_penalty=1.22,
        no_repeat_ngram_size=3,
        max_tokens=96,
        penalize_prompt=False,
        block_prompt_ngrams=False,
    ),
    "writing": AutoTuneProfile(
        category="writing",
        label="Viết đoạn văn / Liệt kê",
        reason="Độ đa dạng vừa phải (T=0.65, Top-p=0.90, Min-p=0.10, RP=1.20) để câu văn tự nhiên, không lặp ý.",
        recommended_mode="chat",
        temperature=0.65,
        top_k=40,
        top_p=0.90,
        min_p=0.10,
        repetition_penalty=1.20,
        no_repeat_ngram_size=3,
        max_tokens=112,
        penalize_prompt=False,
        block_prompt_ngrams=False,
    ),
    "continuation": AutoTuneProfile(
        category="continuation",
        label="Viết tiếp câu mở đầu",
        reason="Chặn lặp qua ranh giới prompt và lọc Min-p=0.10 (T=0.65, RP=1.18) giúp nối mạch câu tự nhiên.",
        recommended_mode="completion",
        temperature=0.65,
        top_k=35,
        top_p=0.88,
        min_p=0.10,
        repetition_penalty=1.18,
        no_repeat_ngram_size=3,
        max_tokens=80,
        penalize_prompt=False,
        block_prompt_ngrams=True,
    ),
}


def recommend_autotune(prompt: str, mode: str = "auto") -> AutoTuneProfile:
    """Phân loại ý định câu prompt tiếng Việt và trả về cấu hình giải mã tối ưu."""
    if mode == "completion":
        return _PROFILES["continuation"]

    normalized = unicodedata.normalize("NFC", prompt or "").strip()
    if not normalized:
        return _PROFILES["writing" if mode == "chat" else "continuation"]

    low = normalized.lower()
    if any(cue in low for cue in _SUMM_REASONING_CUES):
        return _PROFILES["summarization_reasoning"]
    if any(cue in low for cue in _EXPLANATION_CUES):
        return _PROFILES["explanation"]
    if any(cue in low for cue in _WRITING_CUES):
        return _PROFILES["writing"]
    if "?" in low or _QA_PATTERN.search(low) is not None:
        return _PROFILES["qa"]
    return _PROFILES["writing" if mode == "chat" else "continuation"]


def _has_short_phrase_stutter(words: list[str]) -> bool:
    """Phát hiện lỗi lặp cụm 2–4 từ liên tiếp (ví dụ: 'học máy học máy')."""
    n = len(words)
    for span in (2, 3, 4):
        for i in range(n - 2 * span + 1):
            if words[i : i + span] == words[i + span : i + 2 * span]:
                return True
    return False


def score_candidate(
    prompt: str,
    generated_text: str,
    stopped_by_eos: bool,
    category: str = "qa",
) -> float:
    """Chấm điểm độ sát nghĩa, hoàn chỉnh câu và chống lặp để chọn ứng viên Best-of-N tốt nhất."""
    clean = unicodedata.normalize("NFC", generated_text or "").strip()
    if not clean:
        return -500.0
    if len(clean) < 2:
        return -200.0

    score = 0.0
    low = clean.lower()
    p_low = unicodedata.normalize("NFC", prompt or "").strip().lower()

    if _CJK_RE.search(clean):
        score -= 60.0

    words = _WORD_RE.findall(low)
    p_words = _WORD_RE.findall(p_low)
    novel_words = [w for w in words if w not in set(p_words)] if words else []
    novel_ratio = (len(set(words)) / max(1, len(words))) if words else 0.0

    if words and _has_short_phrase_stutter(words):
        score -= 28.0

    if category != "continuation" and clean.endswith("?"):
        score -= 35.0

    if clean[0].islower():
        score -= 6.0

    if not any(t in p_low for t in _PROMPT_WEB_TERMS) and any(
        bp in low for bp in _WEB_BOILERPLATE_CUES
    ):
        score -= 22.0

    filler_hits = sum(
        1 for cue in _ALPACA_FILLER_CUES if cue in low and cue not in p_low
    )
    if filler_hits:
        score -= min(filler_hits * 20.0, 40.0)

    if ("`" in clean and "`" not in p_low) or (
        clean.count("'") % 2 == 1 and "'" not in p_low
    ):
        score -= 18.0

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

    topic_stems = {w for w in p_words if len(w) >= 3 and w not in _VI_FUNCTION_WORDS}
    if topic_stems and len(novel_words) >= 4:
        c_words = set(words)
        hits = sum(1 for w in topic_stems if w in c_words)
        score += min(hits, 3) * 6.0

    score += 14.0 * novel_ratio
    return round(score, 4)
