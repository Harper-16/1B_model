#!/usr/bin/env python3
"""Stream public text datasets into a raw pretraining corpus (one document per line).

Writes, mirroring the layout of data/pretrain-25m/:
    <output>/train.txt        one document per line (training corpus)
    <output>/validation.txt   ~5% held out, capped near 1.5M chars
    <output>/source.json      provenance record for the split

Sources (select with --sources, add entries to SOURCES to extend):
    fineweb-edu   HuggingFaceFW/fineweb-edu sample-10BT   educational web crawl
    wikitext      wikitext  wikitext-103-raw-v1           encyclopedia articles

The char budget is split evenly across the selected sources so every source
contributes; --max-documents applies per source. Example (matches the runbook
in docs/How to Build a 1B Language Model.md):

    python3 data_preparation/download_pretrain_data.py --max-documents 12000 --max-total-chars 25000000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from datasets import load_dataset

SOURCES = {
    "fineweb-edu": {
        "path": "HuggingFaceFW/fineweb-edu",
        "config": "sample-10BT",
        "license": "ODC-By-1.0",
        "card": "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu",
    },
    "wikitext": {
        "path": "Salesforce/wikitext",
        "config": "wikitext-103-raw-v1",
        "license": "CC-BY-SA-3.0",
        "card": "https://huggingface.co/datasets/Salesforce/wikitext",
    },
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/pretrain-all")
    parser.add_argument("--sources", default="fineweb-edu,wikitext",
                        help="Comma-separated keys of SOURCES to stream and mix.")
    parser.add_argument("--max-documents", type=int, default=60000,
                        help="Document cap per source.")
    parser.add_argument("--max-total-chars", type=int, default=100_000_000,
                        help="Character budget for the whole split, divided evenly across sources.")
    parser.add_argument("--max-document-chars", type=int, default=20000)
    parser.add_argument("--validation-max-chars", type=int, default=1_500_000,
                        help="Stop routing documents to validation.txt once it holds this many chars.")
    parser.add_argument("--seed", type=int, default=1337)
    return parser.parse_args()


def document_hash(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "big")


def main():
    args = parse_args()
    names = [name.strip() for name in args.sources.split(",") if name.strip()]
    unknown = [name for name in names if name not in SOURCES]
    if unknown:
        raise SystemExit(f"Unknown sources {unknown}; choose from {sorted(SOURCES)}.")
    if not names:
        raise SystemExit("At least one source is required.")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    per_source_chars = args.max_total_chars // len(names)

    started = time.time()
    seen: set[int] = set()
    duplicate_rows = 0
    skipped_rows = 0
    records = []
    errors: list[dict] = []
    train_chars = 0
    validation_chars = 0
    train_docs = 0
    validation_docs = 0

    train_path = output / "train.txt"
    validation_path = output / "validation.txt"

    with train_path.open("w", encoding="utf-8") as train_file, \
            validation_path.open("w", encoding="utf-8") as validation_file:
        for name in names:
            spec = SOURCES[name]
            print(f"Streaming {name} ({spec['path']}/{spec['config']}) ...", flush=True)
            source_docs = 0
            source_chars = 0
            source_skipped = 0
            source_duplicates = 0
            try:
                dataset = load_dataset(spec["path"], spec["config"], split="train", streaming=True)
                dataset = dataset.shuffle(seed=args.seed, buffer_size=2000)
                for row in dataset:
                    if source_docs >= args.max_documents or source_chars >= per_source_chars:
                        break
                    text = (row.get("text") or "").strip()
                    if len(text) < 40 or len(text) > args.max_document_chars:
                        source_skipped += 1
                        continue
                    digest = document_hash(text)
                    if digest in seen:
                        source_duplicates += 1
                        continue
                    seen.add(digest)

                    # ~5% hold-out until the validation file reaches its cap.
                    if digest % 100 < 5 and validation_chars < args.validation_max_chars:
                        validation_file.write(text.replace("\n", " ") + "\n")
                        validation_chars += len(text)
                        validation_docs += 1
                    else:
                        train_file.write(text.replace("\n", " ") + "\n")
                        train_chars += len(text)
                        train_docs += 1
                    source_docs += 1
                    source_chars += len(text)

                    if source_docs % 5000 == 0:
                        print(f"  {name}: {source_docs:,} docs, {source_chars:,} chars, "
                              f"{time.time() - started:.0f}s elapsed", flush=True)
            except Exception as error:  # one unreachable source must not lose the others
                print(f"  {name} FAILED after {source_docs:,} docs: {error}", flush=True)
                errors.append({"name": name, "error": str(error)})

            duplicate_rows += source_duplicates
            skipped_rows += source_skipped
            records.append({
                "name": name,
                "dataset": spec["path"],
                "configuration": spec["config"],
                "license": spec["license"],
                "dataset_card": spec["card"],
                "documents": source_docs,
                "characters": source_chars,
                "skipped_or_duplicate_rows": source_skipped + source_duplicates,
            })
            print(f"  {name} done: {source_docs:,} docs, {source_chars:,} chars "
                  f"({source_skipped} skipped, {source_duplicates} duplicates)", flush=True)

    provenance = {
        "sources": records,
        "errors": errors,
        "split": "train (streamed)",
        "limits": {
            "max_documents_per_source": args.max_documents,
            "max_total_chars": args.max_total_chars,
            "max_document_chars": args.max_document_chars,
            "validation_max_chars": args.validation_max_chars,
        },
        "documents": {"train": train_docs, "validation": validation_docs},
        "characters": {"train": train_chars, "validation": validation_chars,
                       "total": train_chars + validation_chars},
        "skipped_or_duplicate_rows": skipped_rows + duplicate_rows,
        "seed": args.seed,
        "created_unix": int(time.time()),
    }
    (output / "source.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")

    total_seconds = time.time() - started
    print(f"Wrote {train_docs:,} train docs ({train_chars:,} chars) and "
          f"{validation_docs:,} validation docs ({validation_chars:,} chars) "
          f"in {total_seconds / 60:.1f} min -> {output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
