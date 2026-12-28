# Scratch Transformer — A Language Model Built From Zero

**Who I am:** I'm **player6** ([@Harper-16](https://github.com/Harper-16)) — I'm not waiting to grow up to start building the future, so I'm building a GPT-style decoder-only language model completely from scratch, in public, one milestone at a time.  
**Status:** ✅ **15M trained** · 🔨 **150M next** · 🎯 **1B goal** — no pretrained weights, no borrowed brains, no shortcuts.

> **The 10-second pitch:** Most repos fine-tune somebody else's giant model. This repo is the entire ladder — data pipelines, tokenizer, Transformer, low-RAM optimizer, pretraining, chat fine-tuning, training supervisors, and an interactive chat CLI — for a model that starts as pure random noise and learns to talk.

## The 30-second tour

| Milestone | Status | What it is |
|---|---|---|
| **15M** | ✅ **Trained** | A **15,735,168-parameter** decoder-only Transformer: 8 layers, width 384, 6 attention heads / 2 KV heads, 512-token context, 8k byte-level BPE tokenizer. Small enough to understand end to end, real enough to chat back. |
| **150M** | 🔨 **Next** | The next rung on the ladder — the same from-scratch pipeline, scaled up with every lesson learned at 15M. |
| **1B** | 🎯 **Goal** | The destination: a **~1.086B-parameter** Transformer (23 layers, width 2048, 16 heads / 4 KV heads, 32k tokenizer) with a 5.14B-token Common Pile cache, a low-RAM CPU path, and an RTX 5090 recipe already in the repo. |

## Why this repo is different

- 🧬 **From-scratch DNA.** Every weight is initialized randomly and trained here. No `from_pretrained()`, no hidden downloads, no borrowed checkpoints.
- 💻 **Laptop-first engineering.** The 1B trainer keeps peak RAM near the 4.4 GB of fp32 weights instead of the ~17 GB AdamW would demand — by stepping a per-parameter factored Adafactor optimizer inside backward, freeing gradients the moment they are produced.
- 📊 **Brutally honest numbers.** We measure, publish, and embrace the results that hurt: the full 5.14B-token 1B pass would take **65–78 years** on this laptop, but roughly **4–6 days** on a single RTX 5090. Knowing the math is half the fun.
- 🧰 **The whole pipeline, not a notebook fragment.** Downloaders, tokenizer training, uint16 token caches, pretraining, chat fine-tuning, resume-aware supervisors, power-off-after-training, SQLite knowledge grounding, and a real chat CLI.
- 🧠 **Readable size, serious techniques.** RoPE, RMSNorm, SwiGLU, grouped-query attention, FlashAttention via SDPA, memory-mapped checkpoints, bf16/AMP, `torch.compile` — in code short enough to actually read.

## Contents

- [The 30-second tour](#the-30-second-tour)
- [Why this repo is different](#why-this-repo-is-different)
- [Project status](#project-status)
- [Architecture](#architecture)
- [Repository layout](#repository-layout)
- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Chat interface](#chat-interface)
- [Building data](#building-data)
- [Training](#training)
- [Chat fine-tuning](#chat-fine-tuning)
- [Knowledge grounding](#knowledge-grounding)
- [Conversation helpers](#conversation-helpers)
- [Checkpoint format](#checkpoint-format)
- [Memory and performance](#memory-and-performance)
- [Long-running training](#long-running-training)
- [Generation options](#generation-options)
- [Troubleshooting](#troubleshooting)

## Project status

**Current chapter:** ✅ **15M trained** → 🔨 **150M next** → 🎯 **1B goal**.

The repository currently contains:

- A **15M trained small model** configuration and checkpoints workflow. The default small config is exactly **15,735,168 parameters** (the default output directory keeps the historical name `checkpoints/scratch/scratch-17m` for compatibility).
- A byte-level BPE tokenizer at `data/scratch_tokenizer.json` and an upgraded 32k tokenizer at `data/tokenizer_32k.json`.
- Pretraining splits in `data/pretrain-25m/` and `data/pretrain-all/`.
- Six JSONL chat/SFT datasets in `data/`.
- A 29 MB SQLite knowledge index at `data/squad_knowledge.sqlite3`.
- A downloaded, seven-source Common Pile mix under `data/common-pile-mix/`.
- 1B pretraining checkpoints under `checkpoints/scratch/scratch-1b/` and `checkpoints/scratch/scratch-1b-all/`.
- A chat data format usable by `scratch_transformer/training/finetune_1b.py`.

The project is designed to run from the repository root. It does not download a pretrained model for chat: the model weights in `checkpoints/` are checkpoints produced by the included training scripts.

**GitHub gets code only.** The large local assets — `data/` (corpus, tokenizers, datasets) and `checkpoints/` (model weights and token caches) — are ignored via `.gitignore` and stay on the machine.

There is no chat fine-tuned `final.pt` included by default. Before chat, train a chat checkpoint or place an existing compatible checkpoint at one of these locations:

1. `checkpoints/scratch/scratch-chat-grounded/final.pt`
2. `checkpoints/scratch/scratch-chat-expanded/final.pt`
3. `checkpoints/scratch/scratch-chat/final.pt`

The chat script uses the first existing path from that list. If `--model` is omitted and none exists, it falls back to the expanded path and stops with a “Train it first” error.

## Architecture

The implementation in `scratch_transformer/transformer.py` is a GPT-style decoder-only Transformer with:

- Causal multi-head or grouped-query self-attention.
- Rotary position embeddings (RoPE).
- RMSNorm.
- SwiGLU feed-forward blocks.
- Shared input/output embedding weights.
- Byte-level BPE token input.
- A 512-token maximum sequence length.
- A model configuration stored inside every checkpoint.

The default small configuration is:

| Setting | Default |
|---|---:|
| Vocabulary | 8,192 |
| Model width | 384 |
| Transformer layers | 8 |
| Attention heads | 6 |
| Key/value heads | 2 |
| Feed-forward width | 1,024 |
| Context length | 512 |
| Dropout | 0.1 |
| Parameters | **15,735,168 (~15M)** |

The 1B recipe in `scratch_transformer/training/pretrain_1b.py` defaults to width 2048, 23 layers, 16 attention heads, 4 key/value heads, feed-forward width 5504, and the 32k tokenizer. It is approximately 1.086B parameters.

Every attention layer calls `torch.nn.functional.scaled_dot_product_attention`, which is PyTorch's FlashAttention path. On CUDA, `auto` selects FlashAttention-2; on recent CPU builds the fused FlashAttention kernel is also available. Pass `--attention-backend flash` to force it, or `efficient`/`math` to compare.

Special tokenizer tokens are:

- `<|pad|>`
- `<|unk|>`
- `<|bos|>`
- `<|eos|>`
- `<|end|>`
- `<|system|>`
- `<|user|>`
- `<|assistant|>`

## Repository layout

```text
README.md                             This file
.gitignore                            Keeps data/, checkpoints/, and caches out of git
scratch_transformer/
  __init__.py                         Package marker
  transformer.py                      Transformer architecture
  dataset.py                          Corpus discovery, tokenization, and batching
  optimizer.py                        Low-RAM AdafactorLite optimizer
  tokenization/
    __init__.py                       Package marker
    train_tokenizer.py                Byte-level BPE tokenizer builder
    tokenize_corpus.py                Build contiguous uint16 token caches
  training/
    __init__.py                       Package marker
    chat_dataset.py                   Shared chat-example loading and batching
    pretrain_small.py                 15M from-random pretrainer
    pretrain_1b.py                    Low-RAM ~1B pretrainer
    finetune_small.py                 Small-model chat fine-tuning
    finetune_1b.py                    Low-RAM ~1B chat fine-tuning
  chat/
    __init__.py                       Package marker
    interactive_chat.py               Interactive chat CLI
    conversation_helpers.py           Optional preset everyday replies and arithmetic
    knowledge_store.py                Read-only SQLite FTS knowledge search
data_preparation/
  download_pretrain_data.py           Stream FineWeb-Edu and Wikitext
  download_common_pile.py             Download the seven-source Common Pile mix
  build_common_pile_laptop_sample.py  Make the laptop-sized 25M-char sample
scripts/
  train_1b_laptop.sh                  CPU-tuned ~1B pretraining launcher
  train_1b_rtx5090.sh                 RTX 5090 ~1B pretraining launcher
  supervise_training.sh               Resume-aware pretraining/chat supervisor
  supervise_chat_finetune.sh          Multi-pass 1B chat fine-tune supervisor
  run_chat_smoke_test.sh              Wait and run a fixed chat smoke test
  power_off_after_training.sh         Power off only after the target step is saved
logs/
  *.log                               Training, tokenization, and chat output logs
```

Local-only (ignored by git, never uploaded):

```text
data/
  pretrain-25m/                       25M-character pretraining split
  pretrain-all/                       Full available pretraining split
  common-pile-mix/                    Seven-source Common Pile corpus (~20 GB text)
  common-pile-mix-laptop/             Laptop-sized sample of the Common Pile mix
  *sft*.jsonl and other JSONL        Chat fine-tuning conversations
  squad_knowledge.sqlite3             Local FTS passage index
  scratch_tokenizer.json              Original 8k tokenizer
  tokenizer_32k.json                  Upgraded 32k tokenizer
checkpoints/scratch/                  Pretraining and fine-tuning checkpoints
```

## Requirements

- Linux is assumed by the supplied shell supervisors.
- Python 3.9 or newer is recommended.
- PyTorch.
- `tokenizers`.
- NumPy.
- `datasets` for downloading Hugging Face pretraining corpora.

Install the Python dependencies with:

```bash
python3 -m pip install torch tokenizers numpy datasets
```

For CUDA, install the PyTorch build that matches the host's NVIDIA driver/CUDA setup. The chat script can verify availability and prints a clear error for `--device cuda` when no GPU is visible.

Run commands from the repository root (for example `~/Projects/ai/model`). The Python entry points add the repository root to `sys.path`, so package imports work when they are launched by path.

## Quick start

Make sure a compatible chat checkpoint exists, then run:

```bash
python3 scratch_transformer/chat/interactive_chat.py
```

The default command:

- Auto-selects CUDA or CPU.
- Uses 8 CPU threads pinned to the first eight logical CPUs.
- Auto-detects `data/tokenizer_32k.json` (new 32k vocabulary) or `data/scratch_tokenizer.json`.
- Uses FlashAttention through SDPA (`--attention-backend auto`).
- Keeps 2 recent user/assistant exchanges.
- Generates up to 64 tokens.
- Uses temperature `0.35` and top-k `40`.
- Loads the SQLite knowledge index when it exists.
- Uses the Transformer only unless `--conversation-helpers` is enabled.

Example with an explicit checkpoint and CPU:

```bash
python3 scratch_transformer/chat/interactive_chat.py \
  --model checkpoints/scratch/scratch-1b-chat/final.pt \
  --device cpu \
  --threads 8
```

Useful modes:

```bash
# Optional preset replies for greetings, feelings, names, and arithmetic
python3 scratch_transformer/chat/interactive_chat.py --conversation-helpers

# Disable local passage retrieval
python3 scratch_transformer/chat/interactive_chat.py --no-knowledge

# Disable the optional Transformer relevance filter
python3 scratch_transformer/chat/interactive_chat.py --conversation-helpers --no-relevance-filter

# Deterministic generation
python3 scratch_transformer/chat/interactive_chat.py --temperature 0 --top-k 0
```

An explicit CUDA run:

```bash
python3 scratch_transformer/chat/interactive_chat.py --device cuda
```

## Chat interface

Interactive commands:

- `/clear` clears recent conversation history and forgets the optional remembered name.
- `/exit` or `/quit` closes the chat.
- `Ctrl+C` or `EOF` closes the chat cleanly.

The prompt is built as chat-role blocks:

```text
<|bos|><|system|>...<|end|><|user|>...<|end|><|assistant|>
```

Recent history is retained according to `--history-turns`. The system prompt is always kept. If the prompt is too long for the model context, older turns are removed first, then the current user content is truncated if necessary.

## Building data

### Download pretraining text

The downloader streams public datasets instead of materializing all of them in memory:

```bash
python3 data_preparation/download_pretrain_data.py \
  --output data/pretrain-all \
  --sources fineweb-edu,wikitext \
  --max-documents 12000 \
  --max-total-chars 25000000
```

The default sources are:

- FineWeb-Edu: `HuggingFaceFW/fineweb-edu`, `sample-10BT`, ODC-By-1.0.
- Wikitext: `Salesforce/wikitext`, `wikitext-103-raw-v1`, CC-BY-SA-3.0.

Output:

- `<output>/train.txt`: training documents, one document per line.
- `<output>/validation.txt`: held-out documents, about 5% of the split.
- `<output>/source.json`: licenses, source datasets, counts, limits, and errors.

Long or short documents, duplicate hashes, and inaccessible sources are reported in the run output and provenance file.

### Build the tokenizer

The tokenizer builder needs a pretraining text file and optionally reads JSONL chat data:

```bash
python3 scratch_transformer/tokenization/train_tokenizer.py \
  --text data/pretrain/train.txt \
  --chat-data data/ultrachat.jsonl \
  --output data/scratch_tokenizer.json \
  --vocab-size 8192
```

The existing chat scripts expect the chat special tokens to be in the tokenizer. The builder uses byte-level BPE and includes all chat role/end markers.

`data/ultrachat.jsonl` is optional. If it is absent, the tokenizer is trained only from `--text`.

## Training

### Small model from scratch (15M)

Pretrain the laptop-scale model:

```bash
python3 scratch_transformer/training/pretrain_small.py \
  --train-text data/pretrain/train.txt \
  --validation-text data/pretrain/validation.txt \
  --tokenizer data/scratch_tokenizer.json \
  --output checkpoints/scratch/scratch-17m \
  --steps 3000 \
  --seq-len 128 \
  --batch-size 1 \
  --grad-accum 1
```

Training uses AdamW, warmup, cosine decay, gradient clipping, validation, resumable checkpoints, and a random seed. The script caches the corpus as `train_tokens.u16` and `validation_tokens.u16`.

Resume:

```bash
python3 scratch_transformer/training/pretrain_small.py \
  --resume checkpoints/scratch/scratch-17m/latest.pt \
  --output checkpoints/scratch/scratch-17m \
  --steps 6000
```

The small-model trainer saves `latest.pt` at regular intervals and `final.pt` at the final step. The default directory name `scratch-17m` is kept for compatibility with existing scripts and checkpoints; the actual default model has **15,735,168 parameters (~15M)**.

### ~1B model from scratch

The video-inspired 20 GB corpus is already stored under `data/common-pile-mix/`
(YouTube, Wikipedia, Stack Exchange, Gutenberg, arXiv, PubMed, Common Crawl).
The 32k tokenizer is at `data/tokenizer_32k.json`.

Pretrain the 1B architecture with the tuned laptop settings:

```bash
./scripts/train_1b_laptop.sh
```

The script exports `OMP_NUM_THREADS=8`, pins the process to CPUs 0-7, enables
the token cache, and resumes from `checkpoints/scratch/scratch-1b-common-pile/latest.pt`
when one exists. Extra arguments pass through:

```bash
# Short benchmark: measure real tokens/second on this machine
./scripts/train_1b_laptop.sh --steps 3 --seq-len 128

# Force the fused FlashAttention kernel instead of auto-selection
./scripts/train_1b_laptop.sh --attention-backend flash

# Run on a rented CUDA GPU with bf16 + torch.compile
./scripts/train_1b_laptop.sh --device cuda --amp --compile

# Consume the entire 5.14B-token cache (one full pass; GPU only in practice)
./scripts/train_1b_laptop.sh --tokens 5138943185 --device cuda --amp --compile
```

Equivalent direct command:

```bash
python3 scratch_transformer/training/pretrain_1b.py \
  --output checkpoints/scratch/scratch-1b-common-pile \
  --tokenizer data/tokenizer_32k.json \
  --train-text data/common-pile-mix \
  --steps 1000 \
  --seq-len 256 \
  --batch-size 1 \
  --threads 8
```

The token cache (`train_tokens.u16`, `validation_tokens.u16`) is built on the
first run at roughly 700k tokens/s. The 1B trainer uses per-parameter factored
Adafactor stepped during backward, so peak RAM stays near the 4.4 GB of fp32
weights. On CUDA it switches to fused AdamW with optional gradient
accumulation and bf16/fp16 autocast. A full 5B-token run is a GPU job; the
laptop path is for real but small experiments.

#### Measured laptop speed (November 2026)

After tokenizing all 19.98 GB of `data/common-pile-mix`:

| Item | Value |
|---|---:|
| Training tokens | **5,138,943,185** (9.6 GiB u16 cache) |
| Validation tokens | 5,165,642 |
| Documents | 2,660,547 |
| Sequence length / batch | 256 / 1 |
| Steps for one full pass | 20,073,997 |
| Measured throughput (eager, 8 threads pinned) | **2.1–2.5 tokens/s** |
| Time per step | ~102–122 s |
| **One full pass on this laptop** | **~65–78 years** |
| With `torch.compile` (~2x, if it fits in RAM) | **~33–39 years** |

These numbers come from a same-shape calibration, not a guess: an 8-layer
2048-wide model with the exact 16-head/4-KV-head/5504-FFN shapes was timed at
128 tokens, then the fixed embedding/lm-head cost was measured with a 0-layer
model and the per-layer time was extrapolated to 23 layers and 256 tokens.

For scale: one A100 finishes the same 5.14B tokens in roughly 3 days; 8x A100
in roughly 8–10 hours. Free Colab's T4 would need about 20 days of GPU time,
which is why it cannot finish the run inside its session limits.

#### One RTX 5090 (32 GB)

A desktop RTX 5090 is the smallest single-GPU setup that comfortably finishes
the full run:

| Metric | Estimate |
|---|---:|
| FP16 tensor peak | ~209 TFLOPS dense |
| Realistic training throughput | **11–16k tokens/s** |
| Full 5.14B-token pass | **~4–6 days** |
| VRAM with AdamW + checkpointing | ~20–24 GB of 32 GB |
| Electricity for the run | ~70 kWh, about $10–15 |

Run it with:

```bash
./scripts/train_1b_rtx5090.sh
```

The script uses bf16 autocast, fused AdamW, gradient clipping, gradient
checkpointing, FlashAttention, `torch.compile`, and checkpoints every 1000
steps to `checkpoints/scratch/scratch-1b-common-pile-5090`. A laptop 5090 has only
24 GB and much lower power limits; on that card use `--optimizer torch` and a
smaller batch, and expect roughly 10–15 days.

## Chat fine-tuning

### Small-model chat fine-tuning

Chat JSONL rows must contain a `messages` list:

```json
{"messages":[
  {"role":"system","content":"You are a helpful assistant."},
  {"role":"user","content":"Hello"},
  {"role":"assistant","content":"Hi! How can I help?"}
]}
```

For the small model:

```bash
python3 scratch_transformer/training/finetune_small.py \
  --data data/chat_sft_greet.jsonl \
  --pretrained checkpoints/scratch/scratch-17m/final.pt \
  --output checkpoints/scratch/scratch-chat \
  --steps 3000 \
  --seq-len 256
```

Training builds one example for each assistant message. It keeps the system block and recent conversation turns, pads batches, and computes loss only for assistant response tokens.

### ~1B chat fine-tuning

The default dataset list is:

```text
data/chat_sft_greet.jsonl
data/greet_fix.jsonl
data/chat_sft.jsonl
data/chat_polish.jsonl
data/smoltalk_everyday.jsonl
data/conversation_mix.jsonl
```

Run fine-tuning from the pretraining checkpoint:

```bash
python3 scratch_transformer/training/finetune_1b.py \
  --steps 300 \
  --seq-len 256 \
  --batch-size 2 \
  --threads 8 \
  --attention-backend auto
```

Defaults: the newest `scratch-1b-common-pile` checkpoint, `data/tokenizer_32k.json`,
and `checkpoints/scratch/scratch-1b-common-pile-chat`. To use selected/repeated datasets:

```bash
python3 scratch_transformer/training/finetune_1b.py \
  --data data/chat_sft_greet.jsonl \
  --data data/greet_fix.jsonl \
  --pretrained checkpoints/scratch/scratch-1b-common-pile/final.pt \
  --output checkpoints/scratch/scratch-chat-grounded \
  --steps 600
```

The 1B fine-tuner:

- Loads a 1B checkpoint with memory mapping.
- Holds out a small validation slice.
- Uses dropout 0.0.
- Uses the faster from-scratch AdafactorLite on CPU (or torch Adafactor when resuming an old checkpoint).
- Pins 8 threads to CPUs 0-7 by default.
- Saves `latest.pt` and can resume with `--resume`.
- Saves `final.pt` in the normal 1B fine-tune script's completion path.

## Knowledge grounding

`scratch_transformer/chat/knowledge_store.py` opens `data/squad_knowledge.sqlite3` read-only and searches its SQLite FTS table for a passage.

A retrieval is attempted for questions with at least three words and non-stopword terms. It:

1. Searches FTS for candidate passages.
2. Scores term overlap with the title and passage.
3. Rejects weak matches.
4. Truncates the selected passage to 900 characters.
5. Formats it as a question/reference block for the model.

The chat output also displays:

```text
Source: Wikipedia — <title>
```

The provenance for the existing 29,690-passage index is in `data/squad_knowledge.source.json`. That file identifies SQuAD 2.0, CC BY-SA 4.0, and the source JSON location.

No `prepare_grounded_qa.py` script is currently present in this checkout. The existing SQLite index can be used directly.

Disable grounding with:

```bash
python3 scratch_transformer/chat/interactive_chat.py --no-knowledge
```

## Conversation helpers

`--conversation-helpers` is optional and off by default. It bypasses Transformer generation for preset patterns including:

- Greetings and farewells.
- Name introduction and recall.
- Mood, support, and feeling prompts.
- Identity and capability questions.
- Basic arithmetic expressions.

Names are remembered only for the current process and are not written to disk.

Without `--no-relevance-filter`, helper mode also replaces an unrelated Transformer answer with a safer “unsure/can’t tell” style reply for information questions.

## Checkpoint format

Checkpoints are PyTorch dictionaries with this general shape:

```python
{
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),  # small-model training
    "config": config.to_dict(),
    "step": step,
    "seed": seed,
}
```

The 1B scripts use memory-map-friendly loading and store per-parameter optimizers as `optimizers` instead of one large AdamW state.

The chat loader:

- Maps checkpoints into CPU memory when supported.
- Reconstructs `ModelConfig` from the checkpoint.
- Reconstructs the model and loads `model`.
- Supports fallback loading for older/non-mmap checkpoints.

Do not rename or change the checkpoint dictionary's `model` or `config` keys when creating compatible checkpoints.

## Memory and performance

Important memory facts:

- A 1B fp32 model and checkpoint are about 4.1 GB each.
- Loading an ordinary 1B checkpoint in addition to the model can exceed an 8 GB machine.
- The 1B scripts use `torch.load(..., mmap=True)` and per-parameter Adafactor state.
- Chat model loading also uses memory mapping.
- The shell supervisor sets a low CPU priority and an OOM score that favors stopping the trainer over Chrome or desktop applications.

CPU thread tuning:

- The chat script defaults to 4 threads.
- The 1B trainer defaults to 8 threads and batch size 4 on this 12-logical-CPU
  laptop. Existing measurements found 8 threads more efficient than 12 at
  batch size 2; batch size 4 improved measured throughput to about 11 tokens/s
  at 12 threads. Adjust `--threads` and `--batch-size` for responsiveness or
  memory pressure.
- The `MALLOC_ARENA_MAX=2` and `OMP_NUM_THREADS` settings in `supervise_training.sh` reduce runtime memory fragmentation.

CUDA is used automatically for chat and training if available. The 1B CPU scripts are also coded to use CUDA when detected, even though the primary intended environment is low-RAM CPU training.

## Long-running training

### Resume-aware supervisor

The general supervisor supports pretraining or chat:

```bash
MODE=pretrain THREADS=8 TARGET=30530 \
  bash scripts/supervise_training.sh
```

```bash
MODE=chat THREADS=8 TARGET=3000 \
  bash scripts/supervise_training.sh
```

It:

- Waits for at least 2500 MB to be available before each attempt.
- Resumes from `latest.pt`.
- Uses low priority and idle I/O priority.
- Retries interrupted or OOM-killed runs.
- Gives up after 12 consecutive failed attempts.
- Resets the attempt counter after successful checkpoint progress.
- Reads status into `logs/train_status.log`.

Override its Python interpreter:

```bash
PY=/home/player6/venv/bin/python3 MODE=pretrain bash scripts/supervise_training.sh
```

### Overnight chat passes

```bash
bash scripts/supervise_chat_finetune.sh
```

It advances the `scratch-1b-chat/latest.pt` checkpoint toward step targets 600, 1000, and 1500, resumes after failures, and copies the last checkpoint to `final.pt`.

### Chat smoke test

After training is idle:

```bash
bash scripts/run_chat_smoke_test.sh
```

The script waits for active fine-tuning and the overnight supervisor, sends fixed prompts to `scratch-1b-chat/latest.pt`, and appends output to `logs/chat_sample.log`.

## Generation options

`interactive_chat.py` exposes:

| Option | Default | Purpose |
|---|---:|---|
| `--model` | Auto-selected chat checkpoint | Checkpoint path |
| `--tokenizer` | Auto: `data/tokenizer_32k.json`, then `data/scratch_tokenizer.json` | Tokenizer path |
| `--device` | `auto` | `auto`, `cpu`, or `cuda` |
| `--threads` | `8` | CPU thread count (pinned to the first N CPUs) |
| `--attention-backend` | `auto` | `auto`, `flash`, `efficient`, or `math` |
| `--history-turns` | `2` | Recent user/assistant exchanges retained |
| `--max-new-tokens` | `64` | Maximum generated tokens |
| `--temperature` | `0.35` | Sampling temperature; `0` chooses argmax |
| `--top-k` | `40` | Top-k sampling pool |
| `--conversation-helpers` | Off | Enable preset conversational replies |
| `--no-relevance-filter` | Off | Keep helper-mode Transformer answers without relevance softening |
| `--knowledge-db` | `data/squad_knowledge.sqlite3` | Local grounding database |
| `--no-knowledge` | Off | Disable knowledge retrieval |

Generation stops at `<|end|>` or `<|eos|>`. The same 512-token model context applies to input and generation.

## Troubleshooting

### `Model checkpoint not found`

No compatible chat checkpoint exists. Pass `--model` explicitly or train/restore a fine-tuned checkpoint.

### `Tokenizer not found`

Build the 32k tokenizer (or restore `data/tokenizer_32k.json`):

```bash
python3 scratch_transformer/tokenization/train_tokenizer.py \
  --text data/common-pile-mix \
  --output data/tokenizer_32k.json \
  --vocab-size 32768
```

Then rebuild the token cache with `scratch_transformer/tokenization/tokenize_corpus.py` if the corpus
changed.

### `CUDA was requested, but PyTorch cannot see a CUDA GPU`

The process cannot see a usable GPU. Use `--device cpu`, or install and select a CUDA-enabled PyTorch build and matching driver.

### `Missing text corpus`

Download or create the requested train/validation text pair:

```bash
python3 data_preparation/download_pretrain_data.py \
  --output data/pretrain-25m \
  --max-documents 12000 \
  --max-total-chars 25000000
```

### Out of memory during 1B training

- Stop interactive applications with large memory use.
- Use `scripts/supervise_training.sh`, which lowers the trainer's OOM priority.
- Lower `--batch-size`.
- Lower `--seq-len`.
- Reduce `--threads`; more threads do not always improve throughput.
- Resume from `latest.pt`; checkpoints are saved regularly.

### Local knowledge index does not load

Verify that `data/squad_knowledge.sqlite3` exists and can be opened. Use `--no-knowledge` to continue with pure Transformer generation.

### Poor or repetitive chat replies

- Fine-tune for more steps.
- Use a lower temperature, such as `0.2`.
- Set `--top-k 20`.
- Increase the recent history window with `--history-turns`.
- Enable `--conversation-helpers` for reliable everyday small-talk patterns.
- Treat the scratch model as a learning experiment: generated factual claims require knowledge grounding or independent verification.

---

**15M ✅ → 150M 🔨 → 1B 🎯** — building a language model from zero, in public. Star or watch the repo to follow the climb.
