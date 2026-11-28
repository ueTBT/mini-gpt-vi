"""Leak-free, source-stratified train/val/test splitting by document ID."""

from __future__ import annotations

from collections import defaultdict
import math
import random
from typing import Sequence

from src.data.clean import DocumentRecord


def _allocate_counts(total: int, ratios: tuple[float, float, float]) -> tuple[int, int, int]:
    """Allocate integer counts for (train, val, test) preserving exact sum=total."""
    if total <= 0:
        return (0, 0, 0)
    if total == 1:
        return (1, 0, 0)
    if total == 2:
        return (1, 1, 0)

    raw = [total * r for r in ratios]
    counts = [int(math.floor(x)) for x in raw]
    remainder = total - sum(counts)

    # Distribute remaining slots by largest fractional part, biasing ties toward train.
    order = sorted(range(3), key=lambda idx: (raw[idx] - counts[idx], -idx), reverse=True)
    for idx in order[:remainder]:
        counts[idx] += 1

    # Ensure train always gets at least 1 document when total >= 3.
    if counts[0] == 0:
        donor = 1 if counts[1] >= counts[2] else 2
        counts[donor] -= 1
        counts[0] += 1

    return counts[0], counts[1], counts[2]


def stratified_doc_split(
    records: Sequence[DocumentRecord],
    train_ratio: float = 0.90,
    val_ratio: float = 0.05,
    test_ratio: float = 0.05,
    seed: int = 42,
) -> dict[str, list[DocumentRecord]]:
    """Split documents into train/val/test by doc_id, stratified by source.

    Guarantees that all records sharing the same doc_id stay in the same split,
    and that splits are deterministic given (records, ratios, seed).
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")
    if min(train_ratio, val_ratio, test_ratio) < 0:
        raise ValueError("Split ratios must be non-negative")

    by_doc_id: dict[str, list[DocumentRecord]] = defaultdict(list)
    for rec in records:
        by_doc_id[rec.doc_id].append(rec)

    by_source: dict[str, list[str]] = defaultdict(list)
    for doc_id, doc_recs in by_doc_id.items():
        by_source[doc_recs[0].source].append(doc_id)

    rng = random.Random(seed)
    splits: dict[str, list[DocumentRecord]] = {"train": [], "val": [], "test": []}
    ratios = (train_ratio, val_ratio, test_ratio)

    for source in sorted(by_source):
        doc_ids = sorted(by_source[source])
        rng.shuffle(doc_ids)
        n_train, n_val, n_test = _allocate_counts(len(doc_ids), ratios)

        train_ids = doc_ids[:n_train]
        val_ids = doc_ids[n_train : n_train + n_val]
        test_ids = doc_ids[n_train + n_val : n_train + n_val + n_test]

        for did in train_ids:
            splits["train"].extend(by_doc_id[did])
        for did in val_ids:
            splits["val"].extend(by_doc_id[did])
        for did in test_ids:
            splits["test"].extend(by_doc_id[did])

    return splits
