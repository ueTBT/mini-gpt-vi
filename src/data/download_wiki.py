"""Download Vietnamese Wikipedia from Hugging Face datasets to raw JSONL + manifest."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys


def download_wikipedia(
    output_path: Path,
    dataset_name: str = "wikimedia/wikipedia",
    dataset_config: str = "20231101.vi",
    split: str = "train",
    max_docs: int | None = None,
    streaming: bool = True,
) -> Path:
    """Download Vietnamese Wikipedia records to JSONL and write a provenance manifest."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Missing optional dependency 'datasets'. "
            "Install it with: python -m pip install datasets"
        ) from exc

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(dataset_name, dataset_config, split=split, streaming=streaming)

    written = 0
    with output_path.open("w", encoding="utf-8", newline="\n") as f:
        for idx, row in enumerate(ds):
            if max_docs is not None and written >= max_docs:
                break
            text = (row.get("text") or "").strip()
            if not text:
                continue
            raw_id = row.get("id")
            doc_id = f"wiki_{raw_id}" if raw_id is not None else f"wiki_idx_{idx}"
            record = {
                "doc_id": doc_id,
                "title": row.get("title") or "",
                "url": row.get("url") or "",
                "source": f"wikipedia:{dataset_config}",
                "text": text,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
            if written % 50000 == 0:
                print(f"[download_wiki] Written {written:,} docs...", flush=True)

    manifest_path = output_path.with_suffix(".manifest.json")
    manifest = {
        "dataset": dataset_name,
        "config": dataset_config,
        "split": split,
        "license": "CC-BY-SA-3.0 / GFDL",
        "streaming": streaming,
        "max_docs": max_docs,
        "num_docs_written": written,
        "output_file": str(output_path),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download Vietnamese Wikipedia to JSONL.")
    parser.add_argument("--output", type=Path, default=Path("data/raw/wiki_vi.jsonl"))
    parser.add_argument("--dataset", default="wikimedia/wikipedia")
    parser.add_argument("--config", default="20231101.vi")
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-docs", type=int, default=None)
    parser.add_argument("--no-streaming", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest_path = download_wikipedia(
            output_path=args.output,
            dataset_name=args.dataset,
            dataset_config=args.config,
            split=args.split,
            max_docs=args.max_docs,
            streaming=not args.no_streaming,
        )
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Saved manifest to {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
