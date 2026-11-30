"""Deterministic vectorized MinHash LSH document near-deduplication."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import random
import re
from typing import Iterable, Sequence

import numpy as np

from src.data.clean import DocumentRecord, normalize_nfc

_WORD_SPLIT_RE = re.compile(r"\s+")
_U64_MASK = (1 << 64) - 1


@dataclass(frozen=True)
class NearDedupConfig:
    """Configuration for MinHash LSH near-duplicate filtering."""

    num_perm: int = 128
    shingle_size: int = 5
    threshold: float = 0.80
    seed: int = 42


def _choose_banding(num_perm: int, threshold: float) -> tuple[int, int]:
    """Pick (bands, rows) maximizing probability sharpness near threshold."""
    best_pair = (1, num_perm)
    best_err = float("inf")
    for bands in range(1, num_perm + 1):
        if num_perm % bands != 0:
            continue
        rows = num_perm // bands
        approx_t = (1.0 / bands) ** (1.0 / rows)
        err = abs(approx_t - threshold)
        if err < best_err:
            best_err = err
            best_pair = (bands, rows)
    return best_pair


def build_shingles(text: str, shingle_size: int = 5) -> set[bytes]:
    """Build syllable/word n-gram shingles, falling back to char n-grams on short texts."""
    canonical = _WORD_SPLIT_RE.sub(" ", normalize_nfc(text).lower()).strip()
    if not canonical:
        return set()

    words = canonical.split(" ")
    if len(words) >= shingle_size:
        return {
            " ".join(words[i : i + shingle_size]).encode("utf-8")
            for i in range(len(words) - shingle_size + 1)
        }

    if len(canonical) >= shingle_size:
        return {
            canonical[i : i + shingle_size].encode("utf-8")
            for i in range(len(canonical) - shingle_size + 1)
        }
    return {canonical.encode("utf-8")}


@lru_cache(maxsize=65536)
def _hash_token_u64(token: str) -> int:
    return int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest(), "little")


def _shingle_hashes_u64(text: str, shingle_size: int = 5) -> np.ndarray:
    """Return sorted unique 64-bit hashes of document shingles."""
    canonical = _WORD_SPLIT_RE.sub(" ", normalize_nfc(text).lower()).strip()
    if not canonical:
        return np.empty(0, dtype=np.uint64)

    words = canonical.split(" ")
    if len(words) >= shingle_size:
        # Hash each token once (cached across corpus), then combine n-gram token
        # hashes via 64-bit polynomial mixing for fast deterministic shingling.
        word_hashes = [_hash_token_u64(w) for w in words]
        n = len(word_hashes) - shingle_size + 1
        base = np.uint64(0x9E3779B97F4A7C15)
        with np.errstate(over="ignore"):
            wh_arr = np.asarray(word_hashes, dtype=np.uint64)
            acc = np.zeros(n, dtype=np.uint64)
            for offset in range(shingle_size):
                acc = acc * base + wh_arr[offset : offset + n]
            hashes = acc ^ (acc >> np.uint64(30))
        return np.unique(hashes)

    shingles = build_shingles(canonical, shingle_size=shingle_size)
    arr = np.fromiter(
        (_hash_token_u64(s.decode("utf-8")) for s in shingles),
        dtype=np.uint64,
        count=len(shingles),
    )
    return np.unique(arr)


class MinHashLSH:
    """Seeded vectorized MinHash LSH using 64-bit multiply-shift universal hashing."""

    def __init__(self, config: NearDedupConfig | None = None) -> None:
        self.config = config or NearDedupConfig()
        rng = random.Random(self.config.seed)
        # Odd 64-bit multipliers form a universal family mod 2^64.
        a_vals = [rng.randrange(1, _U64_MASK, 2) for _ in range(self.config.num_perm)]
        b_vals = [rng.randrange(0, _U64_MASK) for _ in range(self.config.num_perm)]
        self._a = np.asarray(a_vals, dtype=np.uint64)[:, None]
        self._b = np.asarray(b_vals, dtype=np.uint64)[:, None]
        self.bands, self.rows = _choose_banding(self.config.num_perm, self.config.threshold)

    def signature_u32_bytes(self, hashes_u64: np.ndarray) -> bytes:
        """Compute MinHash signature packed as uint32 bytes for compact LSH keys."""
        if hashes_u64.size == 0:
            return np.full(self.config.num_perm, 0xFFFFFFFF, dtype=np.uint32).tobytes()

        chunk_size = 4096
        min_sig = np.full(self.config.num_perm, 0xFFFFFFFF, dtype=np.uint64)
        with np.errstate(over="ignore"):
            for start in range(0, hashes_u64.size, chunk_size):
                chunk = hashes_u64[start : start + chunk_size][None, :]
                vals = (self._a * chunk + self._b) >> np.uint64(32)
                chunk_min = vals.min(axis=1)
                min_sig = np.minimum(min_sig, chunk_min)
        return min_sig.astype(np.uint32).tobytes()

    def signature_from_hashes(self, hashes_u64: np.ndarray) -> tuple[int, ...]:
        """Compute MinHash signature in C-speed NumPy over chunked shingle hashes."""
        sig_bytes = self.signature_u32_bytes(hashes_u64)
        return tuple(int(x) for x in np.frombuffer(sig_bytes, dtype=np.uint32).tolist())

    def signature(self, shingles: Iterable[bytes]) -> tuple[int, ...]:
        """Compute MinHash signature from raw byte shingles."""
        from_bytes = int.from_bytes
        blake2b = hashlib.blake2b
        arr = np.fromiter(
            (from_bytes(blake2b(s, digest_size=8).digest(), "little") for s in shingles),
            dtype=np.uint64,
        )
        return self.signature_from_hashes(np.unique(arr))

    @staticmethod
    def jaccard_sorted_u64(a: np.ndarray, b: np.ndarray) -> float:
        if a.size == 0 and b.size == 0:
            return 1.0
        if a.size == 0 or b.size == 0:
            return 0.0
        inter = int(np.intersect1d(a, b, assume_unique=True).size)
        return inter / (int(a.size) + int(b.size) - inter)

    @staticmethod
    def jaccard(a: set[bytes], b: set[bytes]) -> float:
        if not a and not b:
            return 1.0
        if not a or not b:
            return 0.0
        inter = len(a & b)
        return inter / (len(a) + len(b) - inter)


def deduplicate_near_duplicates(
    records: Sequence[DocumentRecord],
    config: NearDedupConfig | None = None,
) -> tuple[list[DocumentRecord], int]:
    """Remove near-duplicate documents using MinHash LSH + exact Jaccard check.

    Keeps the first occurrence in input order when two documents have Jaccard >= threshold.
    Returns (kept_records, dropped_count).
    """
    cfg = config or NearDedupConfig()
    lsh = MinHashLSH(cfg)
    row_bytes = lsh.rows * 4

    buckets: list[dict[bytes, list[int]]] = [defaultdict(list) for _ in range(lsh.bands)]
    kept_hashes: dict[int, np.ndarray] = {}
    kept_indices: list[int] = []
    dropped = 0
    total = len(records)

    for idx, rec in enumerate(records):
        if idx > 0 and idx % 50000 == 0:
            print(
                f"[near_dedup] Processed {idx:,}/{total:,} docs (dropped={dropped:,})...",
                flush=True,
            )
        sh_hashes = _shingle_hashes_u64(rec.text, shingle_size=cfg.shingle_size)
        sig_bytes = lsh.signature_u32_bytes(sh_hashes)

        candidates: set[int] = set()
        for band_idx in range(lsh.bands):
            start = band_idx * row_bytes
            band_key = sig_bytes[start : start + row_bytes]
            candidates.update(buckets[band_idx].get(band_key, ()))

        is_dup = False
        for cand_idx in candidates:
            if lsh.jaccard_sorted_u64(sh_hashes, kept_hashes[cand_idx]) >= cfg.threshold:
                is_dup = True
                break

        if is_dup:
            dropped += 1
            continue

        kept_indices.append(idx)
        kept_hashes[idx] = sh_hashes
        for band_idx in range(lsh.bands):
            start = band_idx * row_bytes
            band_key = sig_bytes[start : start + row_bytes]
            buckets[band_idx][band_key].append(idx)

    return [records[i] for i in kept_indices], dropped


def find_cross_split_near_duplicates(
    split_records: dict[str, Sequence[DocumentRecord]],
    config: NearDedupConfig | None = None,
) -> list[tuple[str, str, str, str, float]]:
    """Detect near-duplicate pairs across different splits (for audit verification)."""
    cfg = config or NearDedupConfig()
    lsh = MinHashLSH(cfg)
    row_bytes = lsh.rows * 4

    indexed: list[tuple[str, str, np.ndarray, bytes]] = []
    buckets: list[dict[bytes, list[int]]] = [defaultdict(list) for _ in range(lsh.bands)]

    for split_name, recs in split_records.items():
        for rec in recs:
            sh_hashes = _shingle_hashes_u64(rec.text, shingle_size=cfg.shingle_size)
            sig_bytes = lsh.signature_u32_bytes(sh_hashes)
            item_idx = len(indexed)
            indexed.append((split_name, rec.doc_id, sh_hashes, sig_bytes))
            for band_idx in range(lsh.bands):
                start = band_idx * row_bytes
                buckets[band_idx][sig_bytes[start : start + row_bytes]].append(item_idx)

    seen_pairs: set[tuple[int, int]] = set()
    overlaps: list[tuple[str, str, str, str, float]] = []

    for i, (split_i, id_i, sh_i, sig_i) in enumerate(indexed):
        candidates: set[int] = set()
        for band_idx in range(lsh.bands):
            start = band_idx * row_bytes
            candidates.update(buckets[band_idx][sig_i[start : start + row_bytes]])

        for j in candidates:
            if j <= i:
                continue
            split_j, id_j, sh_j, _ = indexed[j]
            if split_i == split_j:
                continue
            pair_key = (i, j)
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            sim = lsh.jaccard_sorted_u64(sh_i, sh_j)
            if sim >= cfg.threshold:
                overlaps.append((split_i, id_i, split_j, id_j, sim))

    return overlaps
