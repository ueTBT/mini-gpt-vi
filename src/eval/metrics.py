##Các metric đánh giá văn bản và ngôn ngữ cho Mini-GPT tiếng Việt.
##
##Module này không phụ thuộc vào tokenizer hay thư viện bên ngoài, nên có thể
##được dùng chung cho mô hình n-gram LM, LSTM LM và Mini-GPT.

import math
from typing import Dict, List, Tuple


def compute_ppl(avg_nll: float) -> float:
    ##Tính Perplexity từ NLL trung bình theo logarit tự nhiên.
    ##
    ##    Args:
    ##        avg_nll: Negative Log-Likelihood trung bình, tính theo cơ số e.
    ##
    ##    Returns:
    ##        Perplexity bằng ``exp(avg_nll)``; trả về vô cùng nếu ``avg_nll > 100``
    ##        để tránh lỗi tràn số.
    ##
    if avg_nll > 100:
        return float("inf")
    return math.exp(avg_nll)


def compute_bpc(total_nll_nats: float, total_chars: int) -> float:
    ##Tính Bits-per-character từ tổng NLL tính theo nat.
    ##
    ##    Args:
    ##        total_nll_nats: Tổng Negative Log-Likelihood theo logarit tự nhiên.
    ##        total_chars: Tổng số ký tự được đánh giá.
    ##
    ##    Returns:
    ##        Số bit trung bình trên mỗi ký tự.
    ##
    ##    Raises:
    ##        ValueError: Nếu ``total_chars`` không dương.
    ##
    if total_chars <= 0:
        raise ValueError("total_chars phải lớn hơn 0")
    return (total_nll_nats / math.log(2)) / total_chars


def _collect_ngrams(texts: List[str], n: int) -> List[Tuple[str, ...]]:
    ##Thu thập toàn bộ n-gram theo từ từ danh sách văn bản.
    if n <= 0:
        raise ValueError("n phải lớn hơn 0")

    ngrams: List[Tuple[str, ...]] = []
    for text in texts:
        words = text.strip().split()
        ngrams.extend(tuple(words[i : i + n]) for i in range(len(words) - n + 1))
    return ngrams


def compute_distinct_n(texts: List[str], n: int = 1) -> float:
    ##Tính tỷ lệ n-gram duy nhất trên toàn bộ danh sách văn bản.
    ##
    ##    Văn bản được tách từ bằng ``text.strip().split()``. Nếu không tạo được
    ##    n-gram nào, hàm trả về ``0.0``.
    ##
    ngrams = _collect_ngrams(texts, n)
    if not ngrams:
        return 0.0
    return len(set(ngrams)) / len(ngrams)


def compute_repetition_rate(texts: List[str], n: int = 4) -> float:
    ##Tính tỷ lệ lặp n-gram, bằng ``1 - distinct_n``.
    ##
    ##    Nếu không có n-gram nào, hàm trả về ``0.0`` thay vì coi toàn bộ là lặp.
    ##
    ngrams = _collect_ngrams(texts, n)
    if not ngrams:
        return 0.0
    return 1.0 - (len(set(ngrams)) / len(ngrams))


def evaluate_generated_texts(texts: List[str]) -> Dict[str, float]:
    ##Tính bộ metric đa dạng và lặp lại cho các văn bản được sinh.
    ##
    ##    Returns:
    ##        Dictionary gồm ``distinct_1``, ``distinct_2`` và ``rep_4``, mỗi giá
    ##        trị được làm tròn đến 4 chữ số thập phân.
    ##
    return {
        "distinct_1": round(compute_distinct_n(texts, n=1), 4),
        "distinct_2": round(compute_distinct_n(texts, n=2), 4),
        "rep_4": round(compute_repetition_rate(texts, n=4), 4),
    }


if __name__ == "__main__":
    ##Tự kiểm tra nhanh các hàm metric với dữ liệu mẫu tiếng Việt.
    sample_texts = [
        "một ngày đẹp trời",
        "một ngày đẹp trời",
        "trời xanh và gió mát",
    ]

    assert compute_ppl(0.0) == 1.0
    assert compute_ppl(101.0) == float("inf")
    assert math.isclose(compute_bpc(math.log(2) * 10, 10), 1.0)
    assert compute_distinct_n(["một hai một"], n=1) == 2 / 3
    assert compute_distinct_n(["một hai"], n=3) == 0.0
    assert compute_repetition_rate(["một hai ba"], n=4) == 0.0

    print("Perplexity (NLL=0):", compute_ppl(0.0))
    print("BPC (10 nats / 10 chars):", compute_bpc(10.0, 10))
    print("Sample text metrics:", evaluate_generated_texts(sample_texts))
    print("Self-test: PASS")
