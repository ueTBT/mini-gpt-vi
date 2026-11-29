##Mô hình ngôn ngữ n-gram làm mượt Interpolated Kneser-Ney.

import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

try:
    from src.eval.metrics import compute_ppl
except ModuleNotFoundError:
    if __package__ in (None, ""):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from eval.metrics import compute_ppl


class KneserNeyNGramLM:
    ##Mô hình n-gram trên chuỗi ID token, dùng làm mượt Kneser-Ney nội suy.

    def __init__(
        self, n: int = 3, discount: float = 0.75, vocab_size: int = 16384
    ) -> None:
        ##Khởi tạo mô hình.
        ##
        ##        Args:
        ##            n: Bậc lớn nhất của mô hình; chỉ hỗ trợ 3, 4 hoặc 5.
        ##            discount: Hệ số chiết khấu Kneser-Ney, thường nằm trong (0, 1).
        ##            vocab_size: Số ID token trong từ điển.
        ##
        if n not in (3, 4, 5):
            raise ValueError("n phải là một trong các giá trị 3, 4 hoặc 5")
        if not 0.0 < discount < 1.0:
            raise ValueError("discount phải nằm trong khoảng (0, 1)")
        if vocab_size <= 0:
            raise ValueError("vocab_size phải lớn hơn 0")

        self.n = n
        self.discount = float(discount)
        self.vocab_size = int(vocab_size)
        self.counts: Dict[int, Dict[Tuple[int, ...], Counter]] = {}
        self.context_totals: Dict[int, Counter] = {}
        self.context_types: Dict[int, Counter] = {}
        self.continuation_counts: Counter = Counter()
        self.total_bigram_types = 0
        self.fitted = False

    def fit(self, tokens: Iterable[int]) -> "KneserNeyNGramLM":
        ##Đếm n-gram từ bậc một đến bậc lớn nhất và chuẩn bị xác suất.
        ##
        ##        Mỗi bảng đếm lưu các token tiếp theo của cùng một ngữ cảnh trong
        ##        ``Counter``. Cách này tránh lưu các khóa n-gram không cần thiết và
        ##        phù hợp hơn với tập dữ liệu lớn.
        ##
        ##        Args:
        ##            tokens: Có thể là danh sách, tuple, mảng NumPy hoặc iterable ID.
        ##
        ##        Returns:
        ##            Chính đối tượng mô hình để thuận tiện khi gọi nối tiếp.
        ##
        sequence = [int(token) for token in tokens]
        self.counts = {}
        self.context_totals = {}
        self.context_types = {}
        self.continuation_counts = Counter()
        self.total_bigram_types = 0

        for order in range(1, self.n + 1):
            table: Dict[Tuple[int, ...], Counter] = defaultdict(Counter)
            for index in range(order - 1, len(sequence)):
                context = tuple(sequence[index - order + 1 : index])
                table[context][sequence[index]] += 1
            self.counts[order] = dict(table)
            self.context_totals[order] = Counter(
                {context: sum(followers.values()) for context, followers in table.items()}
            )
            self.context_types[order] = Counter(
                {context: len(followers) for context, followers in table.items()}
            )

        if self.n >= 2:
            preceding_contexts: Dict[int, set] = defaultdict(set)
            for index in range(1, len(sequence)):
                preceding_contexts[sequence[index]].add(sequence[index - 1])
            self.continuation_counts = Counter(
                {token: len(contexts) for token, contexts in preceding_contexts.items()}
            )
            self.total_bigram_types = sum(self.continuation_counts.values())

        self.fitted = True
        return self

    def _base_probability(self, token: int) -> float:
        ##Tính xác suất nền từ xác suất tiếp diễn và phân phối đều.
        uniform = 1.0 / self.vocab_size
        if self.total_bigram_types == 0:
            return uniform
        continuation = self.continuation_counts.get(token, 0) / self.total_bigram_types
        # Một lượng nhỏ phân phối đều bảo đảm token chưa gặp vẫn có xác suất.
        return 0.999999 * continuation + 0.000001 * uniform

    def prob(self, token: int, context: Tuple[int, ...]) -> float:
        ##Tính xác suất token theo ngữ cảnh bằng công thức nội suy.
        ##
        ##        Args:
        ##            token: ID token cần tính xác suất.
        ##            context: Các ID token đứng trước token; chỉ dùng tối đa ``n - 1`` ID
        ##                cuối cùng.
        ##
        ##        Returns:
        ##            Xác suất thuộc khoảng ``(0, 1]``.
        ##
        if not self.fitted:
            raise RuntimeError("Cần gọi fit trước khi tính xác suất")

        token = int(token)
        context = tuple(int(item) for item in context[-(self.n - 1) :])
        probability = self._base_probability(token)

        for order in range(2, self.n + 1):
            needed = order - 1
            if len(context) < needed:
                continue
            current_context = context[-needed:]
            followers = self.counts[order].get(current_context)
            if not followers:
                continue

            total = self.context_totals[order][current_context]
            discounted = max(followers.get(token, 0) - self.discount, 0.0) / total
            interpolation = self.discount * self.context_types[order][current_context] / total
            probability = discounted + interpolation * probability

        # Bảo vệ số học và bảo đảm logarit luôn xác định với token lạ.
        return min(max(probability, 1e-300), 1.0)

    def evaluate(self, tokens: Iterable[int]) -> Dict[str, float]:
        ##Tính tổng NLL, NLL trung bình và perplexity trên chuỗi token.
        sequence = [int(token) for token in tokens]
        if not sequence:
            raise ValueError("tokens không được rỗng")
        if not self.fitted:
            raise RuntimeError("Cần gọi fit trước khi đánh giá")

        total_nll = 0.0
        for index, token in enumerate(sequence):
            probability = self.prob(token, tuple(sequence[max(0, index - self.n + 1) : index]))
            total_nll -= math.log(probability)
        avg_nll = total_nll / len(sequence)
        return {
            "total_nll_nats": total_nll,
            "avg_nll": avg_nll,
            "ppl": compute_ppl(avg_nll),
        }

    def generate(
        self,
        prompt_tokens: List[int],
        max_new_tokens: int = 50,
        temperature: float = 1.0,
        top_k: int = 40,
    ) -> List[int]:
        ##Sinh token tiếp theo bằng temperature sampling và top-k sampling.
        if not self.fitted:
            raise RuntimeError("Cần gọi fit trước khi sinh văn bản")
        if temperature <= 0.0:
            raise ValueError("temperature phải lớn hơn 0")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens không được âm")
        if top_k <= 0:
            raise ValueError("top_k phải lớn hơn 0")

        result = [int(token) for token in prompt_tokens]
        for _ in range(max_new_tokens):
            context = tuple(result[-(self.n - 1) :])
            candidates = range(self.vocab_size)
            scored = [(token, self.prob(token, context)) for token in candidates]
            scored.sort(key=lambda item: item[1], reverse=True)
            scored = scored[: min(top_k, len(scored))]

            weights = [probability ** (1.0 / temperature) for _, probability in scored]
            next_token = random.choices([token for token, _ in scored], weights=weights, k=1)[0]
            result.append(next_token)
        return result


if __name__ == "__main__":
    ##Tự kiểm tra nhanh khả năng học, đánh giá và sinh token của mô hình.
    train_tokens = [1, 2, 3, 4, 1, 2, 3, 4] * 100
    test_tokens = [1, 2, 3, 4, 1, 2, 3, 4]
    model = KneserNeyNGramLM(n=3, discount=0.75, vocab_size=32).fit(train_tokens)

    probability = model.prob(3, (1, 2))
    metrics = model.evaluate(test_tokens)
    generated = model.generate([1, 2], max_new_tokens=8, temperature=1.0, top_k=4)

    assert 0.0 < probability <= 1.0
    assert metrics["ppl"] < model.vocab_size
    assert len(generated) == 10
    print("Probability:", probability)
    print("Evaluation:", metrics)
    print("Generated token IDs:", generated)
    print("Self-test: PASS")
