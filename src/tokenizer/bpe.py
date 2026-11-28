"""Shared Byte-level BPE constants and tokenizer helpers."""

from __future__ import annotations

from pathlib import Path
from tokenizers import AddedToken, Tokenizer, decoders, normalizers, pre_tokenizers
from tokenizers.models import BPE

PAD_TOKEN = "<|pad|>"
EOS_TOKEN = "<|endoftext|>"
USER_TOKEN = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"

SPECIAL_TOKENS: tuple[str, ...] = (
    PAD_TOKEN,
    EOS_TOKEN,
    USER_TOKEN,
    ASSISTANT_TOKEN,
)

SPECIAL_TOKEN_IDS: dict[str, int] = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
PAD_TOKEN_ID = SPECIAL_TOKEN_IDS[PAD_TOKEN]
EOS_TOKEN_ID = SPECIAL_TOKEN_IDS[EOS_TOKEN]
USER_TOKEN_ID = SPECIAL_TOKEN_IDS[USER_TOKEN]
ASSISTANT_TOKEN_ID = SPECIAL_TOKEN_IDS[ASSISTANT_TOKEN]


def build_base_bpe_tokenizer() -> Tokenizer:
    """Construct an untrained Byte-level BPE tokenizer with NFC normalization."""
    tokenizer = Tokenizer(BPE(byte_fallback=False))
    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    return tokenizer


def register_special_tokens(tokenizer: Tokenizer) -> None:
    """Register special tokens so they are never split by ByteLevel pre-tokenization."""
    tokens = [AddedToken(tok, special=True, normalized=False) for tok in SPECIAL_TOKENS]
    tokenizer.add_special_tokens(tokens)


def verify_special_tokens(tokenizer: Tokenizer) -> None:
    """Assert that special tokens 0..3 match the fixed project contract."""
    for expected_id, token in enumerate(SPECIAL_TOKENS):
        actual_id = tokenizer.token_to_id(token)
        if actual_id != expected_id:
            raise ValueError(
                f"Special token mismatch for {token!r}: expected id {expected_id}, got {actual_id}"
            )


def load_bpe_tokenizer(path: Path) -> Tokenizer:
    """Load a saved tokenizer.json and verify its special token IDs."""
    tokenizer = Tokenizer.from_file(str(path))
    verify_special_tokens(tokenizer)
    return tokenizer
