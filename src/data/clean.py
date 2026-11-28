"""Text normalization, boilerplate filtering, and paragraph-level deduplication."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import re
import unicodedata
from typing import Iterable

# Vietnamese-specific characters (precomposed NFC) used to distinguish
# Vietnamese prose from English/code/noise blocks.
_VI_DIACRITICS = frozenset(
    "àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợ"
    "ùúủũụưừứửữựỳýỷỹỵđ"
    "ÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢ"
    "ÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴĐ"
)

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff\u00ad]")
_MULTI_SPACE_RE = re.compile(r"[ \t\u00a0]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_HTML_TAG_RE = re.compile(r"</?(?:br|p|div|span|ref|sup|sub|table|tr|td|th|ul|li|ol|a|img)[^>]*>", re.IGNORECASE)
_URL_ONLY_RE = re.compile(r"^(?:https?://|www\.)\S+$", re.IGNORECASE)
_WIKI_CATEGORY_RE = re.compile(r"^(?:\[\[)?(?:Thể loại|Category)\s*:", re.IGNORECASE)
_WIKI_HEADER_NOISE_RE = re.compile(
    r"^(?:=+\s*)?(?:Tham khảo|Tài liệu tham khảo|Liên kết ngoài|Xem thêm|Chú thích|Ghi chú|Đọc thêm|Nguồn)(?:\s*=+)?\s*:?$",
    re.IGNORECASE,
)
_WIKI_STUB_RE = re.compile(
    r"bài viết này (?:vẫn còn|còn) sơ khai|bạn có thể giúp wikipedia bằng cách mở rộng",
    re.IGNORECASE,
)
_WIKI_MARKUP_LINE_RE = re.compile(
    r"^(?:\{\||\|\}|\|-|\||!|\{\{.*\}\}$|\[\[(?:File|Image|Tập tin|Hình)\s*:)",
    re.IGNORECASE,
)
_EMPTY_PARENS_RE = re.compile(r"\(\s*\)")


@dataclass(frozen=True)
class CleanConfig:
    """Configuration thresholds for pre-train corpus cleaning."""

    min_paragraph_chars: int = 40
    min_doc_chars: int = 200
    min_alpha_ratio: float = 0.60
    min_vi_diacritic_ratio: float = 0.03
    dedup_paragraphs: bool = True


@dataclass(frozen=True)
class DocumentRecord:
    """Normalized document schema exchanged across Week 1 pipeline steps."""

    doc_id: str
    text: str
    source: str
    title: str = ""
    url: str = ""

    def to_dict(self) -> dict[str, str]:
        return {
            "doc_id": self.doc_id,
            "text": self.text,
            "source": self.source,
            "title": self.title,
            "url": self.url,
        }


@dataclass
class CleanStats:
    """Observed counters emitted by corpus cleaning."""

    raw_docs: int = 0
    kept_docs: int = 0
    dropped_invalid_docs: int = 0
    dropped_short_docs: int = 0
    raw_paragraphs: int = 0
    kept_paragraphs: int = 0
    dropped_short_paragraphs: int = 0
    dropped_boilerplate_paragraphs: int = 0
    dropped_list_paragraphs: int = 0
    dropped_low_quality_paragraphs: int = 0
    exact_dedup_paragraphs: int = 0

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def normalize_nfc(text: str) -> str:
    """Normalize Unicode text to canonical composed form (NFC)."""
    return unicodedata.normalize("NFC", text)


def strip_control_and_normalize_whitespace(text: str) -> str:
    """Normalize line endings, strip invisible control chars, and tidy spacing."""
    text = normalize_nfc(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _ZERO_WIDTH_RE.sub("", text)
    text = _HTML_TAG_RE.sub(" ", text)

    cleaned_chars = []
    for ch in text:
        if ch == "\n" or not unicodedata.category(ch).startswith("C"):
            cleaned_chars.append(ch)
        elif ch == "\t":
            cleaned_chars.append(" ")
    text = "".join(cleaned_chars)

    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    lines = [
        _MULTI_SPACE_RE.sub(" ", _EMPTY_PARENS_RE.sub("", line)).strip()
        for line in lines
        if not _WIKI_MARKUP_LINE_RE.match(line)
    ]
    joined = "\n".join(lines)
    return _MULTI_NEWLINE_RE.sub("\n\n", joined).strip()


def is_list_or_tag_block(para: str) -> bool:
    """Detect degenerate category/taxon lists (>=4 short lines mostly lacking prose punctuation)."""
    lines = [ln.strip() for ln in para.split("\n") if ln.strip()]
    if len(lines) < 4:
        return False
    avg_len = sum(len(ln) for ln in lines) / len(lines)
    punct_lines = sum(1 for ln in lines if ln[-1] in ".!?;:")
    return avg_len < 30.0 and (punct_lines / len(lines)) < 0.25


def is_boilerplate_paragraph(para: str) -> bool:
    """Return True if a paragraph is Wikipedia/web boilerplate or URL-only noise."""
    stripped = para.strip()
    if not stripped:
        return True
    if _URL_ONLY_RE.match(stripped):
        return True
    if _WIKI_CATEGORY_RE.match(stripped):
        return True
    if len(stripped) <= 80 and _WIKI_HEADER_NOISE_RE.match(stripped):
        return True
    if _WIKI_STUB_RE.search(stripped):
        return True
    return False


def is_vietnamese_quality_ok(
    text: str,
    min_alpha_ratio: float = 0.60,
    min_vi_diacritic_ratio: float = 0.03,
) -> bool:
    """Check alphabetic density and Vietnamese diacritic ratio."""
    non_space = [ch for ch in text if not ch.isspace()]
    if not non_space:
        return False

    alpha_chars = [ch for ch in non_space if ch.isalpha()]
    alpha_ratio = len(alpha_chars) / len(non_space)
    if alpha_ratio < min_alpha_ratio:
        return False

    if not alpha_chars:
        return False

    vi_count = sum(1 for ch in alpha_chars if ch in _VI_DIACRITICS)
    return (vi_count / len(alpha_chars)) >= min_vi_diacritic_ratio


def paragraph_hash(para: str) -> str:
    """Compute SHA-1 hash of a whitespace-collapsed NFC paragraph."""
    canonical = _MULTI_SPACE_RE.sub(" ", normalize_nfc(para)).strip()
    return hashlib.sha1(canonical.encode("utf-8")).hexdigest()


def split_paragraphs(text: str) -> list[str]:
    """Split normalized document text into non-empty double-newline paragraphs."""
    return [p.strip() for p in text.split("\n\n") if p.strip()]


def clean_document(
    record: DocumentRecord,
    config: CleanConfig,
    seen_para_hashes: set[str],
    stats: CleanStats,
) -> DocumentRecord | None:
    """Clean one document, filter paragraphs, and deduplicate globally by paragraph hash."""
    if not record.doc_id or not isinstance(record.text, str):
        stats.dropped_invalid_docs += 1
        return None

    normalized = strip_control_and_normalize_whitespace(record.text)
    if not normalized:
        stats.dropped_invalid_docs += 1
        return None

    kept_paras: list[str] = []
    for para in split_paragraphs(normalized):
        stats.raw_paragraphs += 1
        if is_boilerplate_paragraph(para):
            stats.dropped_boilerplate_paragraphs += 1
            continue
        if is_list_or_tag_block(para):
            stats.dropped_list_paragraphs += 1
            continue
        if len(para) < config.min_paragraph_chars:
            stats.dropped_short_paragraphs += 1
            continue
        if not is_vietnamese_quality_ok(
            para,
            min_alpha_ratio=config.min_alpha_ratio,
            min_vi_diacritic_ratio=config.min_vi_diacritic_ratio,
        ):
            stats.dropped_low_quality_paragraphs += 1
            continue

        if config.dedup_paragraphs:
            h = paragraph_hash(para)
            if h in seen_para_hashes:
                stats.exact_dedup_paragraphs += 1
                continue
            seen_para_hashes.add(h)

        kept_paras.append(para)
        stats.kept_paragraphs += 1

    cleaned_text = "\n\n".join(kept_paras).strip()
    if len(cleaned_text) < config.min_doc_chars:
        stats.dropped_short_docs += 1
        return None

    return DocumentRecord(
        doc_id=str(record.doc_id),
        text=cleaned_text,
        source=record.source or "unknown",
        title=normalize_nfc(record.title).strip() if record.title else "",
        url=record.url.strip() if record.url else "",
    )


def clean_corpus(
    records: Iterable[DocumentRecord],
    config: CleanConfig | None = None,
) -> tuple[list[DocumentRecord], CleanStats]:
    """Clean an iterable of documents with global paragraph deduplication."""
    cfg = config or CleanConfig()
    stats = CleanStats()
    seen_para_hashes: set[str] = set()
    seen_doc_ids: set[str] = set()
    cleaned_docs: list[DocumentRecord] = []

    for rec in records:
        stats.raw_docs += 1
        if stats.raw_docs % 100000 == 0:
            print(
                f"[clean_corpus] Processed {stats.raw_docs:,} docs "
                f"(kept={stats.kept_docs:,}, dedup_paras={stats.exact_dedup_paragraphs:,})...",
                flush=True,
            )
        if rec.doc_id in seen_doc_ids:
            stats.dropped_invalid_docs += 1
            continue
        seen_doc_ids.add(rec.doc_id)

        cleaned = clean_document(rec, cfg, seen_para_hashes, stats)
        if cleaned is not None:
            cleaned_docs.append(cleaned)
            stats.kept_docs += 1

    return cleaned_docs, stats
