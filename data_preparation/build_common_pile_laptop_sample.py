#!/usr/bin/env python3
"""Build a deterministic, laptop-sized text mix from downloaded Common Pile data."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/common-pile-mix")
    parser.add_argument("--output", default="data/common-pile-mix-laptop")
    parser.add_argument("--train-chars", type=int, default=25_000_000)
    parser.add_argument("--validation-chars", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_sources(root: Path) -> list[dict]:
    sources = []
    for metadata_path in sorted(root.glob("*/source.json")):
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        name = metadata_path.parent.name
        train_path = metadata_path.parent / "train.jsonl"
        validation_path = metadata_path.parent / "validation.jsonl"
        if not train_path.is_file() or not validation_path.is_file():
            raise SystemExit(f"Missing extracted train/validation data for source {name}: {metadata_path.parent}")
        if int(metadata.get("train_chars", 0)) <= 0:
            raise SystemExit(f"Source {name} has no recorded training text.")
        sources.append(
            {
                "name": name,
                "metadata": metadata,
                "train_path": train_path,
                "validation_path": validation_path,
            }
        )
    if not sources:
        raise SystemExit(f"No Common Pile source metadata found under {root}.")
    return sources


def make_temp_file(directory: Path, prefix: str):
    handle = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=directory, prefix=prefix, delete=False
    )
    return handle, Path(handle.name)


def should_keep(seed: int, split: str, source: str, row_number: int, probability: float) -> bool:
    digest = hashlib.blake2b(
        f"{seed}:{split}:{source}:{row_number}".encode("utf-8"), digest_size=8
    ).digest()
    return int.from_bytes(digest, "big") / 2**64 < probability


def sample_split(
    sources: list[dict],
    split: str,
    total_budget: int,
    seed: int,
    output,
) -> dict:
    char_field = f"{split}_chars"
    total_available = sum(int(source["metadata"].get(char_field, 0)) for source in sources)
    if total_available <= 0:
        raise SystemExit(f"No source text is available for {split}.")

    summary = {}
    for source in sources:
        name = source["name"]
        available = int(source["metadata"].get(char_field, 0))
        if available <= 0:
            summary[name] = {"chars": 0, "documents": 0, "budget": 0}
            continue
        budget = round(total_budget * available / total_available)
        path = source[f"{split}_path"]
        probability = min(1.0, budget / available)
        chars = 0
        documents = 0
        with path.open(encoding="utf-8") as handle:
            for row_number, line in enumerate(handle):
                row = json.loads(line)
                text = row.get("text")
                if not isinstance(text, str) or not text.strip():
                    continue
                text = text.strip().replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
                if (
                    not text
                    or chars + len(text) > budget
                    or not should_keep(seed, split, name, row_number, probability)
                ):
                    continue
                output.write(text + "\n")
                chars += len(text)
                documents += 1
        summary[name] = {"chars": chars, "documents": documents, "budget": budget}
    return summary


def main() -> None:
    args = parse_args()
    if args.train_chars < 1 or args.validation_chars < 1:
        raise SystemExit("Training and validation character budgets must be positive.")
    input_root = Path(args.input)
    output_root = Path(args.output)
    if input_root.resolve() == output_root.resolve():
        raise SystemExit("Input and output directories must be different.")
    if not input_root.is_dir():
        raise SystemExit(f"Common Pile data directory not found: {input_root}")

    sources = read_sources(input_root)
    output_root.mkdir(parents=True, exist_ok=True)
    final_paths = [output_root / "train.txt", output_root / "validation.txt", output_root / "source.json"]
    if not args.overwrite and any(path.exists() for path in final_paths):
        raise SystemExit(f"Output already exists under {output_root}; pass --overwrite to replace it.")

    temporary_paths: list[Path] = []
    try:
        train_file, train_temp = make_temp_file(output_root, "train.")
        temporary_paths.append(train_temp)
        with train_file:
            train_summary = sample_split(sources, "train", args.train_chars, args.seed, train_file)

        validation_file, validation_temp = make_temp_file(output_root, "validation.")
        temporary_paths.append(validation_temp)
        with validation_file:
            validation_summary = sample_split(
                sources, "validation", args.validation_chars, args.seed, validation_file
            )

        train_total = sum(item["chars"] for item in train_summary.values())
        validation_total = sum(item["chars"] for item in validation_summary.values())
        provenance = {
            "dataset": "Common Pile",
            "input": str(input_root),
            "seed": args.seed,
            "requested_train_chars": args.train_chars,
            "actual_train_chars": train_total,
            "requested_validation_chars": args.validation_chars,
            "actual_validation_chars": validation_total,
            "sampling": "Deterministic per-document hash sampling, weighted by available source characters.",
            "sources": {
                source["name"]: {
                    "dataset": source["metadata"].get("dataset"),
                    "license": source["metadata"].get("license"),
                    "train": train_summary[source["name"]],
                    "validation": validation_summary[source["name"]],
                }
                for source in sources
            },
        }
        source_file, source_temp = make_temp_file(output_root, "source.")
        temporary_paths.append(source_temp)
        with source_file:
            json.dump(provenance, source_file, indent=2)
            source_file.write("\n")

        os.replace(train_temp, final_paths[0])
        temporary_paths.remove(train_temp)
        os.replace(validation_temp, final_paths[1])
        temporary_paths.remove(validation_temp)
        os.replace(source_temp, final_paths[2])
        temporary_paths.remove(source_temp)
    finally:
        for path in temporary_paths:
            path.unlink(missing_ok=True)

    print(
        f"Wrote {train_total:,} training chars and {validation_total:,} validation chars "
        f"from {len(sources)} sources to {output_root}.",
        flush=True,
    )
    for name in sorted(train_summary):
        train = train_summary[name]
        validation = validation_summary[name]
        print(
            f"  {name}: {train['documents']:,} train / {validation['documents']:,} validation docs",
            flush=True,
        )


if __name__ == "__main__":
    main()
