#!/usr/bin/env python3
"""Download a seven-source pretraining mix from the Common Pile.

The video this project follows trains on YouTube transcripts, Wikipedia,
Stack Exchange, books, science papers and Creative-Commons web crawl text.
All of those sources are available as gzipped JSONL shards under
``huggingface.co/datasets/common-pile``.  This script downloads the shards
directly (much faster than the ``datasets`` streaming API), extracts a
configurable character budget from each source, and writes:

    <output>/<source>/train.jsonl        one {"text": ...} document per line
    <output>/<source>/validation.jsonl   held-out documents (small cap)
    <output>/<source>/state.json         resumable counters + shard position
    <output>/<source>/source.json        provenance for that source
    <output>/raw/<source>/...            downloaded gzip shards
    <output>/manifest.json               combined provenance

JSONL is used instead of one-line plain text so newlines survive inside
documents; that matters for code-heavy Stack Exchange and book text.

Examples:
    # quick smoke test: first shard of YouTube only
    python3 data_preparation/download_common_pile.py --sources youtube --total-chars 7000000

    # the default 5B-token-scale mix (~20 GB of text)
    python3 data_preparation/download_common_pile.py

    # YouTube + Wikipedia only
    python3 data_preparation/download_common_pile.py --sources youtube,wikipedia

    # continue an interrupted download
    python3 data_preparation/download_common_pile.py --resume
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Iterator

from huggingface_hub import HfApi, hf_hub_download

SOURCES = {
    "youtube": {
        "repo": "common-pile/youtube",
        "pattern": r"_youtube_commons\.jsonl\.gz$",
        "weight": 0.30,
        "sort": "name",
        "description": "Creative-Commons YouTube video transcripts",
        "license": "CC-BY-4.0 per video (recorded in row metadata)",
    },
    "wikipedia": {
        "repo": "common-pile/wikimedia",
        "pattern": r"_wikipedia\.com\.jsonl\.gz$",
        "weight": 0.15,
        "sort": "name",
        "description": "English Wikipedia articles",
        "license": "CC-BY-SA-4.0 (recorded in row metadata)",
    },
    "stackexchange": {
        "repo": "common-pile/stackexchange",
        "pattern": r"/documents/\d+_se\.jsonl\.gz$",
        "weight": 0.15,
        "sort": "size",
        "description": "Stack Exchange / Stack Overflow Q&A sites",
        "license": "CC-BY-SA-3.0/4.0 (recorded in row metadata)",
    },
    "books": {
        "repo": "common-pile/project_gutenberg",
        "pattern": r"v0/documents/\d+_pg\.jsonl\.gz$",
        "weight": 0.10,
        "sort": "name",
        "description": "Project Gutenberg public-domain books",
        "license": "public domain / per-book",
    },
    "arxiv": {
        "repo": "common-pile/arxiv_papers",
        "pattern": r"_arxiv-papers\.jsonl\.gz$",
        "weight": 0.10,
        "sort": "name",
        "description": "arXiv paper text (open licenses)",
        "license": "per-paper open license",
    },
    "pubmed": {
        "repo": "common-pile/pubmed",
        "pattern": r"data/\d+_pubmedcentral\.jsonl\.gz$",
        "weight": 0.10,
        "sort": "name",
        "description": "PubMed Central biomedical full text",
        "license": "per-record open license",
    },
    "commoncrawl": {
        "repo": "common-pile/cccc_filtered",
        "pattern": r"dolma-cccc-filtered-\d+\.json\.gz$",
        "weight": 0.10,
        "sort": "name",
        "description": "Common Crawl text filtered to Creative-Commons pages",
        "license": "CC-BY / CC-BY-SA / public domain per page",
    },
}

TEXT_FIELDS = ("text", "content", "document")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/common-pile-mix")
    parser.add_argument(
        "--sources",
        default=",".join(SOURCES),
        help="Comma-separated source keys. Default: all of them.",
    )
    parser.add_argument(
        "--total-chars",
        type=int,
        default=20_000_000_000,
        help="Total character budget across all sources (20B chars ~= 5B tokens).",
    )
    parser.add_argument(
        "--max-chars-per-source",
        type=int,
        default=None,
        help="Equal per-source character cap; overrides the weighted budget.",
    )
    parser.add_argument("--min-document-chars", type=int, default=100)
    parser.add_argument("--max-document-chars", type=int, default=20_000)
    parser.add_argument(
        "--validation-chars",
        type=int,
        default=20_000_000,
        help="Whole-mix cap for held-out validation text.",
    )
    parser.add_argument("--validation-percent", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--resume", action="store_true", help="Continue from state.json files.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing extracted text.")
    parser.add_argument(
        "--max-shards-per-source",
        type=int,
        default=0,
        help="Debug limit on shards fetched per source (0 = no limit).",
    )
    parser.add_argument(
        "--delete-raw",
        action="store_true",
        help="Delete a gzip shard after it has been fully processed.",
    )
    parser.add_argument(
        "--dedup",
        action="store_true",
        help="Drop exact duplicate chunks (keeps up to two million hashes in RAM).",
    )
    parser.add_argument("--log-every", type=int, default=2000)
    return parser.parse_args()


def chunk_text(text: str, max_chars: int) -> Iterator[str]:
    """Yield chunks of at most ``max_chars`` characters, preferring word breaks."""
    text = text.strip()
    if not text:
        return
    if len(text) <= max_chars:
        yield text
        return
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        if end < len(text):
            cut = text.rfind("\n", start, end)
            if cut < start + max_chars // 2:
                cut = text.rfind(" ", start, end)
            if cut > start + max_chars // 2:
                end = cut
        piece = text[start:end].strip()
        if piece:
            yield piece
        start = end


def document_hash(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "big")


def get_text(row: dict) -> str:
    for field in TEXT_FIELDS:
        value = row.get(field)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def get_license(row: dict) -> str | None:
    metadata = row.get("metadata")
    if isinstance(metadata, dict):
        value = metadata.get("license")
        if isinstance(value, str) and value:
            return value
    value = row.get("license")
    return value if isinstance(value, str) and value else None


def read_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def list_shards(spec: dict) -> list[dict]:
    api = HfApi()
    files = []
    for entry in api.list_repo_tree(spec["repo"], repo_type="dataset", recursive=True):
        name = getattr(entry, "rfilename", None) or getattr(entry, "path", None)
        if not name or not re.search(spec["pattern"], name):
            continue
        files.append({"path": name, "size": int(getattr(entry, "size", 0) or 0)})
    if spec.get("sort") == "size":
        files.sort(key=lambda item: (-item["size"], item["path"]))
    else:
        files.sort(key=lambda item: item["path"])
    return files


def source_budget(args: argparse.Namespace, name: str, selected: list[str]) -> int:
    if args.max_chars_per_source is not None:
        return args.max_chars_per_source
    weight_sum = sum(SOURCES[item]["weight"] for item in selected)
    return int(args.total_chars * SOURCES[name]["weight"] / weight_sum)


def fresh_counters(name: str, spec: dict, budget: int, seed: int) -> dict:
    return {
        "source": name,
        "dataset": spec["repo"],
        "description": spec["description"],
        "license": spec["license"],
        "budget_chars": budget,
        "train_chars": 0,
        "validation_chars": 0,
        "documents": 0,
        "rows_seen": 0,
        "skipped": 0,
        "duplicates": 0,
        "licenses_seen": {},
        "processed_files": [],
        "current_file": None,
        "current_row": 0,
        "complete": False,
        "exhausted": False,
        "error": None,
        "seed": seed,
        "started_unix": int(time.time()),
    }


def download_shard(repo: str, filename: str, raw_root: Path) -> Path:
    print(f"  downloading {filename} ...", flush=True)
    started = time.time()
    local = hf_hub_download(
        repo_id=repo,
        filename=filename,
        repo_type="dataset",
        local_dir=str(raw_root),
    )
    size_mb = os.path.getsize(local) / 1e6
    print(
        f"  downloaded {filename} ({size_mb:.1f} MB in {time.time() - started:.1f}s)",
        flush=True,
    )
    return Path(local)


def process_source(
    name: str,
    spec: dict,
    budget: int,
    args: argparse.Namespace,
    validation_budget: int,
    seen: set[int] | None,
) -> dict:
    root = Path(args.output) / name
    root.mkdir(parents=True, exist_ok=True)
    train_path = root / "train.jsonl"
    validation_path = root / "validation.jsonl"
    state_path = root / "state.json"
    raw_root = Path(args.output) / "raw" / name

    counters = read_json(state_path) if args.resume else None
    if counters is None and (train_path.exists() or validation_path.exists()):
        if not args.overwrite:
            raise SystemExit(
                f"{root} already contains extracted text. Pass --resume to continue it "
                f"or --overwrite to replace it."
            )
        train_path.unlink(missing_ok=True)
        validation_path.unlink(missing_ok=True)
        state_path.unlink(missing_ok=True)
        counters = None

    if counters is None:
        counters = fresh_counters(name, spec, budget, args.seed)
    else:
        print(
            f"[{name}] resuming: {counters['train_chars']:,} train chars, "
            f"{counters['documents']:,} chunks, {len(counters['processed_files'])} shards done",
            flush=True,
        )
        if budget > counters.get("budget_chars", 0):
            counters["budget_chars"] = budget
            counters["complete"] = False
    counters["error"] = None

    if counters.get("complete"):
        print(f"[{name}] already complete; skipping", flush=True)
        return counters

    shards = list_shards(spec)
    if args.max_shards_per_source:
        shards = shards[: args.max_shards_per_source]
    if not shards:
        counters["error"] = "no matching shards found"
        write_json(state_path, counters)
        print(f"[{name}] ERROR: {counters['error']}", flush=True)
        return counters
    print(f"[{name}] {len(shards)} matching shards, budget {budget:,} chars", flush=True)

    processed = set(counters.get("processed_files") or [])
    started = time.time()
    initial_chars = counters["train_chars"] + counters["validation_chars"]
    train_mode = "a" if train_path.exists() else "w"
    validation_mode = "a" if validation_path.exists() else "w"

    with train_path.open(train_mode, encoding="utf-8") as train_file, \
            validation_path.open(validation_mode, encoding="utf-8") as validation_file:
        for shard in shards:
            if counters["complete"]:
                break
            filename = shard["path"]
            if filename in processed:
                continue
            local_path = download_shard(spec["repo"], filename, raw_root)

            if counters.get("current_file") != filename:
                counters["current_file"] = filename
                counters["current_row"] = 0
                write_json(state_path, counters)
            resume_row = int(counters.get("current_row") or 0)
            if resume_row:
                print(f"  resuming {filename} at row {resume_row:,}", flush=True)

            last_save = time.time()
            row_idx = -1
            try:
                with gzip.open(local_path, "rt", encoding="utf-8", errors="replace") as handle:
                    for row_idx, line in enumerate(handle):
                        if row_idx < resume_row:
                            continue
                        try:
                            row = json.loads(line)
                        except json.JSONDecodeError:
                            counters["skipped"] += 1
                            counters["current_row"] = row_idx + 1
                            continue
                        counters["rows_seen"] += 1
                        text = get_text(row)
                        if not text:
                            counters["skipped"] += 1
                            counters["current_row"] = row_idx + 1
                            continue

                        for piece in chunk_text(text, args.max_document_chars):
                            if len(piece) < args.min_document_chars:
                                counters["skipped"] += 1
                                continue
                            if counters["train_chars"] + counters["validation_chars"] >= counters["budget_chars"]:
                                counters["complete"] = True
                                break
                            digest = document_hash(piece)
                            if seen is not None:
                                if digest in seen:
                                    counters["duplicates"] += 1
                                    continue
                                seen.add(digest)
                            license_name = get_license(row)
                            if license_name:
                                licenses = counters["licenses_seen"]
                                licenses[license_name] = licenses.get(license_name, 0) + 1

                            record = json.dumps({"text": piece}, ensure_ascii=False) + "\n"
                            if (
                                digest % 100 < args.validation_percent
                                and counters["validation_chars"] + len(piece) <= validation_budget
                            ):
                                validation_file.write(record)
                                counters["validation_chars"] += len(piece)
                            else:
                                train_file.write(record)
                                counters["train_chars"] += len(piece)
                            counters["documents"] += 1

                        counters["current_row"] = row_idx + 1
                        if counters["complete"]:
                            break
                        if counters["documents"] and counters["documents"] % args.log_every == 0:
                            elapsed = max(1e-9, time.time() - started)
                            done = counters["train_chars"] + counters["validation_chars"] - initial_chars
                            rate = done / elapsed
                            remaining = max(
                                0,
                                counters["budget_chars"]
                                - counters["train_chars"]
                                - counters["validation_chars"],
                            )
                            print(
                                f"[{name}] {counters['documents']:,} chunks | "
                                f"{counters['train_chars'] / 1e9:.2f} GB train | "
                                f"{rate / 1e6:.1f} MB/s | eta {remaining / max(1, rate) / 60:.0f} min",
                                flush=True,
                            )
                        if time.time() - last_save >= 30:
                            write_json(state_path, counters)
                            last_save = time.time()
            except KeyboardInterrupt:
                write_json(state_path, counters)
                print(f"[{name}] interrupted; state saved", flush=True)
                raise
            except Exception as error:
                counters["error"] = f"{type(error).__name__}: {error}"
                write_json(state_path, counters)
                print(f"[{name}] FAILED on {filename}: {counters['error']}", flush=True)
                break

            if not counters["complete"] and row_idx >= 0:
                # Reached the end of the shard without filling the budget.
                processed.add(filename)
                counters["processed_files"] = sorted(processed)
                counters["current_file"] = None
                counters["current_row"] = 0
                write_json(state_path, counters)
                if args.delete_raw:
                    local_path.unlink(missing_ok=True)

        if not counters["complete"] and len(processed) >= len(shards):
            counters["complete"] = True
            counters["exhausted"] = True

    counters["elapsed_seconds"] = round(time.time() - started, 1)
    counters["updated_unix"] = int(time.time())
    write_json(state_path, counters)
    write_json(root / "source.json", counters)
    print(
        f"[{name}] done: {counters['documents']:,} chunks, "
        f"{counters['train_chars'] / 1e9:.2f} GB train, "
        f"{counters['validation_chars'] / 1e6:.1f} MB validation"
        + (f" (error: {counters['error']})" if counters.get("error") else ""),
        flush=True,
    )
    return counters


def main() -> None:
    args = parse_args()
    selected = [name.strip() for name in args.sources.split(",") if name.strip()]
    unknown = [name for name in selected if name not in SOURCES]
    if unknown:
        raise SystemExit(f"Unknown sources {unknown}; choose from {sorted(SOURCES)}.")
    if not selected:
        raise SystemExit("At least one source is required.")
    if args.total_chars < 1_000_000:
        raise SystemExit("--total-chars must be at least 1,000,000.")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and not (args.resume or args.overwrite):
        raise SystemExit(f"{manifest_path} already exists. Pass --resume or --overwrite.")

    budgets = {name: source_budget(args, name, selected) for name in selected}
    validation_budget = max(100_000, args.validation_chars // len(selected))
    seen: set[int] | None = set() if args.dedup else None

    started = time.time()
    results = []
    for name in selected:
        results.append(
            process_source(
                name,
                SOURCES[name],
                budgets[name],
                args,
                validation_budget,
                seen,
            )
        )

    manifest = {
        "name": "common-pile-mix",
        "description": "Seven-source Common Pile pretraining mix: YouTube, Wikipedia, Stack Exchange, books, arXiv, PubMed, and Common Crawl",
        "sources": results,
        "limits": {
            "total_chars": args.total_chars,
            "max_chars_per_source": args.max_chars_per_source,
            "min_document_chars": args.min_document_chars,
            "max_document_chars": args.max_document_chars,
            "validation_chars": args.validation_chars,
            "validation_percent": args.validation_percent,
        },
        "totals": {
            "train_chars": sum(item["train_chars"] for item in results),
            "validation_chars": sum(item["validation_chars"] for item in results),
            "documents": sum(item["documents"] for item in results),
        },
        "elapsed_seconds": round(time.time() - started, 1),
        "created_unix": int(time.time()),
        "seed": args.seed,
    }
    write_json(manifest_path, manifest)
    print(
        f"\nWrote {manifest['totals']['train_chars'] / 1e9:.2f} GB train + "
        f"{manifest['totals']['validation_chars'] / 1e6:.1f} MB validation "
        f"({manifest['totals']['documents']:,} chunks) -> {output.resolve()}",
        flush=True,
    )
    print(f"Manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
