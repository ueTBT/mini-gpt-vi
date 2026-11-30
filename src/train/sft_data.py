"""Shared SFT prompt formatting, tokenization, and -100 loss masking utilities."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Sequence

import torch
from torch.utils.data import Dataset
from tokenizers import Tokenizer

from src.data.clean import normalize_nfc
from src.tokenizer.bpe import (
    ASSISTANT_TOKEN,
    EOS_TOKEN_ID,
    PAD_TOKEN_ID,
    USER_TOKEN,
)

IGNORE_INDEX = -100


def clean_optional_field(value: str | None) -> str:
    """Normalize optional SFT fields such as 'input', filtering literal 'nan'/'none'."""
    if value is None:
        return ""
    text = normalize_nfc(str(value)).strip()
    if text.lower() in {"nan", "none", "null", "n/a"}:
        return ""
    return text


def format_sft_prompt(instruction: str, input_text: str = "") -> str:
    """Format User prompt with fixed <|user|> and <|assistant|> special-token boundaries."""
    inst = normalize_nfc(instruction).strip()
    inp = clean_optional_field(input_text)
    user_body = f"{inst}\n\n{inp}" if inp else inst
    return f"{USER_TOKEN}\n{user_body}\n{ASSISTANT_TOKEN}\n"


@dataclass(frozen=True)
class EncodedSFTExample:
    """Tokenized SFT sample ready for dynamic batch padding."""

    input_ids: list[int]
    labels: list[int]
    prompt_len: int
    total_len: int


def encode_sft_example(
    tokenizer: Tokenizer,
    instruction: str,
    response: str,
    input_text: str = "",
    max_seq_len: int = 256,
) -> EncodedSFTExample:
    """Tokenize one (prompt, response) pair and mask User tokens with -100.

    Keeps <|endoftext|> (id=1) at the end of the response unmasked so the model
    learns when to stop generating.
    """
    prompt_str = format_sft_prompt(instruction, input_text)
    resp_str = normalize_nfc(response).strip()

    prompt_ids = tokenizer.encode(prompt_str).ids
    resp_ids = tokenizer.encode(resp_str).ids + [EOS_TOKEN_ID]

    full_ids = prompt_ids + resp_ids
    labels = [IGNORE_INDEX] * len(prompt_ids) + resp_ids

    if len(full_ids) > max_seq_len:
        full_ids = full_ids[:max_seq_len]
        labels = labels[:max_seq_len]

    return EncodedSFTExample(
        input_ids=full_ids,
        labels=labels,
        prompt_len=min(len(prompt_ids), max_seq_len),
        total_len=len(full_ids),
    )


class SFTDataset(Dataset):
    """PyTorch Dataset of pre-filtered SFT JSONL records."""

    def __init__(
        self,
        jsonl_path: Path,
        tokenizer: Tokenizer,
        max_seq_len: int = 256,
    ) -> None:
        self.examples: list[EncodedSFTExample] = []
        with jsonl_path.open("r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line:
                    continue
                row = json.loads(line)
                ex = encode_sft_example(
                    tokenizer=tokenizer,
                    instruction=row["instruction"],
                    response=row["output"],
                    input_text=row.get("input", ""),
                    max_seq_len=max_seq_len,
                )
                # Ensure at least one supervised response token remains after truncation.
                if any(lbl != IGNORE_INDEX for lbl in ex.labels[1:]):
                    self.examples.append(ex)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> EncodedSFTExample:
        return self.examples[idx]


def collate_sft_batch(
    batch: Sequence[EncodedSFTExample],
    pad_token_id: int = PAD_TOKEN_ID,
    ignore_index: int = IGNORE_INDEX,
) -> dict[str, torch.Tensor]:
    """Pad a batch of SFT examples to batch max length and build shifted next-token tensors.

    Returns both unshifted (`input_ids`, `labels`) and causal-LM shifted (`x`, `y`)
    tensors so downstream models can consume either interface cleanly.
    """
    max_len = max(len(ex.input_ids) for ex in batch)
    if max_len < 2:
        raise ValueError("SFT batch sequence length must be at least 2 for causal shifting.")

    batch_size = len(batch)
    input_ids = torch.full((batch_size, max_len), pad_token_id, dtype=torch.long)
    labels = torch.full((batch_size, max_len), ignore_index, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)

    for i, ex in enumerate(batch):
        seq_len = len(ex.input_ids)
        input_ids[i, :seq_len] = torch.tensor(ex.input_ids, dtype=torch.long)
        labels[i, :seq_len] = torch.tensor(ex.labels, dtype=torch.long)
        attention_mask[i, :seq_len] = 1

    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
        "x": input_ids[:, :-1],
        "y": labels[:, 1:],
    }
