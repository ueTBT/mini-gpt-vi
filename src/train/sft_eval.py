"""Generate before/after SFT comparisons on the 50 fixed prompts and export blind Human Eval CSV."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
from typing import Any, Sequence

import torch

from src.eval.metrics import evaluate_generated_texts
from src.tokenizer.bpe import EOS_TOKEN_ID, load_bpe_tokenizer
from src.train.sft import _extract_logits, load_sft_model, set_seed
from src.train.sft_data import format_sft_prompt


def _cut_at_eos(token_ids: Sequence[int], eos_id: int = EOS_TOKEN_ID) -> tuple[list[int], bool]:
    out: list[int] = []
    for tid in token_ids:
        if int(tid) == eos_id:
            return out, True
        out.append(int(tid))
    return out, False


@torch.no_grad()
def generate_one(
    model: torch.nn.Module,
    prompt_ids: list[int],
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
    device: torch.device,
) -> tuple[list[int], bool]:
    """Generate continuation token IDs for one prompt, supporting Member B GPT or fallback."""
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    if hasattr(model, "generate"):
        out = model.generate(
            idx,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eos_token_id=EOS_TOKEN_ID,
        )
        new_ids = out[0, len(prompt_ids) :].tolist()
        return _cut_at_eos(new_ids, EOS_TOKEN_ID)

    # Generic fallback for models exposing only forward(idx) -> logits.
    block_size = int(getattr(getattr(model, "config", None), "block_size", 256))
    cur = idx
    generated: list[int] = []
    stopped_eos = False
    for _ in range(max_new_tokens):
        cond = cur[:, -block_size:]
        logits = _extract_logits(model(cond))[:, -1, :]
        if temperature <= 0.0:
            next_id = int(torch.argmax(logits, dim=-1).item())
        else:
            scaled = logits / temperature
            if top_k is not None and top_k > 0:
                vals, _ = torch.topk(scaled, min(top_k, scaled.size(-1)))
                scaled[scaled < vals[:, [-1]]] = float("-inf")
            probs = torch.softmax(scaled, dim=-1)
            next_id = int(torch.multinomial(probs, num_samples=1).item())
        if next_id == EOS_TOKEN_ID:
            stopped_eos = True
            break
        generated.append(next_id)
        cur = torch.cat([cur, torch.tensor([[next_id]], dtype=torch.long, device=device)], dim=1)
    return generated, stopped_eos


def run_before_after_sft_eval(
    base_ckpt: Path,
    sft_ckpt: Path,
    tokenizer_path: Path,
    prompts_path: Path,
    output_dir: Path,
    max_new_tokens: int = 128,
    temperature: float = 0.8,
    top_k: int | None = 40,
    top_p: float | None = 0.9,
    seed: int = 42,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run deterministic before/after SFT generation and build blind Human Eval sheets."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_bpe_tokenizer(tokenizer_path)
    vocab_size = tokenizer.get_vocab_size()
    prompts = json.loads(prompts_path.read_text(encoding="utf-8"))

    base_model, _ = load_sft_model(vocab_size=vocab_size, block_size=256, device=dev, checkpoint_path=base_ckpt)
    sft_model, _ = load_sft_model(vocab_size=vocab_size, block_size=256, device=dev, checkpoint_path=sft_ckpt)
    base_model.eval()
    sft_model.eval()

    rows: list[dict[str, Any]] = []
    base_texts: list[str] = []
    sft_texts: list[str] = []

    for idx, item in enumerate(prompts):
        raw_prompt = str(item["prompt"])
        prompt_ids = tokenizer.encode(format_sft_prompt(raw_prompt)).ids

        set_seed(seed + idx)
        base_gen_ids, base_eos = generate_one(
            base_model, prompt_ids, max_new_tokens, temperature, top_k, top_p, dev
        )
        set_seed(seed + idx)
        sft_gen_ids, sft_eos = generate_one(
            sft_model, prompt_ids, max_new_tokens, temperature, top_k, top_p, dev
        )

        base_txt = tokenizer.decode(base_gen_ids, skip_special_tokens=True).strip()
        sft_txt = tokenizer.decode(sft_gen_ids, skip_special_tokens=True).strip()
        base_texts.append(base_txt)
        sft_texts.append(sft_txt)

        rows.append(
            {
                "id": item.get("id", idx + 1),
                "category": item.get("category", ""),
                "prompt": raw_prompt,
                "base_output": base_txt,
                "base_stopped_eos": base_eos,
                "sft_output": sft_txt,
                "sft_stopped_eos": sft_eos,
            }
        )

    base_metrics = evaluate_generated_texts(base_texts)
    sft_metrics = evaluate_generated_texts(sft_texts)
    base_eos_rate = sum(1 for r in rows if r["base_stopped_eos"]) / max(1, len(rows))
    sft_eos_rate = sum(1 for r in rows if r["sft_stopped_eos"]) / max(1, len(rows))

    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "config": {
            "base_ckpt": str(base_ckpt),
            "sft_ckpt": str(sft_ckpt),
            "tokenizer": str(tokenizer_path),
            "prompts": str(prompts_path),
            "prompt_format": "sft_template_for_both_models",
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "seed": seed,
            "device": str(dev),
        },
        "base_metrics": {
            **base_metrics,
            "eos_stop_rate": round(base_eos_rate, 4),
            "empty_responses": base_texts.count(""),
        },
        "sft_metrics": {
            **sft_metrics,
            "eos_stop_rate": round(sft_eos_rate, 4),
            "empty_responses": sft_texts.count(""),
        },
        "samples": rows,
    }
    (output_dir / "sft_comparison.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with (output_dir / "sft_comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "id",
                "category",
                "prompt",
                "base_output",
                "base_stopped_eos",
                "sft_output",
                "sft_stopped_eos",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    # Create randomized A/B blind Human Eval sheet + private answer key.
    rng = random.Random(seed)
    blind_keys: list[dict[str, Any]] = []
    with (output_dir / "blind_human_eval.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "id",
                "category",
                "prompt",
                "response_A",
                "response_B",
                "A_fluency_1_5",
                "A_coherence_1_5",
                "A_grammar_1_5",
                "B_fluency_1_5",
                "B_coherence_1_5",
                "B_grammar_1_5",
                "preferred_A_or_B",
            ],
        )
        writer.writeheader()
        for r in rows:
            swap = rng.random() < 0.5
            resp_a = r["sft_output"] if swap else r["base_output"]
            resp_b = r["base_output"] if swap else r["sft_output"]
            blind_keys.append(
                {
                    "id": r["id"],
                    "A": "sft" if swap else "base",
                    "B": "base" if swap else "sft",
                }
            )
            writer.writerow(
                {
                    "id": r["id"],
                    "category": r["category"],
                    "prompt": r["prompt"],
                    "response_A": resp_a,
                    "response_B": resp_b,
                    "A_fluency_1_5": "",
                    "A_coherence_1_5": "",
                    "A_grammar_1_5": "",
                    "B_fluency_1_5": "",
                    "B_coherence_1_5": "",
                    "B_grammar_1_5": "",
                    "preferred_A_or_B": "",
                }
            )

    (output_dir / "blind_key.json").write_text(
        json.dumps(blind_keys, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare base vs SFT checkpoints on 50 fixed prompts and export blind eval."
    )
    parser.add_argument("--base-ckpt", type=Path, required=True)
    parser.add_argument("--sft-ckpt", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, default=Path("src/eval/eval_prompts.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/sft_eval"))
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    summary = run_before_after_sft_eval(
        base_ckpt=args.base_ckpt,
        sft_ckpt=args.sft_ckpt,
        tokenizer_path=args.tokenizer,
        prompts_path=args.prompts,
        output_dir=args.output_dir,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k if args.top_k > 0 else None,
        top_p=args.top_p,
        seed=args.seed,
    )
    print(
        json.dumps(
            {
                "base_metrics": summary["base_metrics"],
                "sft_metrics": summary["sft_metrics"],
                "num_prompts": len(summary["samples"]),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
