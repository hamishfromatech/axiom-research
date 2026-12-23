UNTESTED — NOT RUN ON GPU

# Fine-tune Qwen2.5-7B-Instruct on one 16 GB card with Unsloth

A 4-bit QLoRA recipe for `unsloth/Qwen2.5-7B-Instruct` on one **RTX 5060 Ti 16 GB** (Blackwell,
`sm_120`): install, prepare the data, train, evaluate and export.

This is the recipe budgeted in the paper
[What fits in 16 GB is not the weights: a QLoRA memory budget for a 7B model on one Blackwell card](../../papers/2026-12-unsloth-qlora-16gb/paper.md).
Every memory number below is the paper's, with the same label — `estimated` or `reported`.
**Nothing in this directory has run on a GPU.** The measured cells in [RESULTS.md](RESULTS.md)
are `—` until a run fills them.

*Produced by Axiom Research, The A-Tech Corporation PTY LTD.*

## What you need

- One **RTX 5060 Ti 16 GB** (`sm_120`). 16 GiB = 17.18 decimal GB; the paper and this guide use
  decimal GB (10^9 bytes).
- Python 3.12 (Unsloth documents 3.11–3.13, `reported`), and CUDA 12.8 or newer for Blackwell
  (`reported`, Unsloth requirements [2]).
- About 7.48 GB of VRAM for the shipped path at 2,048 tokens (`estimated`, see the budget below),
  leaving at least 8.0 GB of headroom of the 17.18 GB card (`estimated`).

## The recipe at a glance

| Choice | Value | Basis |
|---|---|---|
| Model | `unsloth/Qwen2.5-7B-Instruct` @ `a75c9dc945567a9b6f568b8503a0307731607bee` | Apache-2.0; 7,615,616,512 parameters; 28 layers, hidden 3,584, 28 attention heads, 4 key/value heads, feed-forward width 18,944, vocabulary 152,064, context 32,768, untied head [11, 12] |
| Quantisation | NF4, double quantisation, bf16 compute; linear layers only | Quantise on load; skip list plus Linear-only substitution [7, 15, 16] |
| Adapter | r = 16, α = 32, dropout 0, all seven projections | 40,370,176 trainable parameters (0.53%) |
| Sequence / batch | 2,048 tokens, batch 1, gradient accumulation 8 | 16,384 tokens per optimiser step |
| Checkpointing | `unsloth` (offloaded) shipped; `true` for the A/B | 0.41 GB of stored inputs at 2,048 |
| Loss | Chunked fused CE, on by default | `UNSLOTH_CHUNKED_CE` defaults to `1` [7, 15] |
| Optimiser | AdamW 8-bit, learning rate 2e-4, cosine, 5% warmup, weight decay 0.01 | Unsloth's documented ranges [5] |
| Data | `yahma/alpaca-cleaned` @ `12567cab…`, 51,760 rows, CC-BY-4.0, 256-row held-out split | One epoch [14] |
| Seed / packing | 3407; packing on, with the boundary caveat below | Manifest; throughput |

## Install (GPU box only)

Python 3.12 (Unsloth documents 3.11–3.13, `reported`; the torch cu128 index publishes cp312
wheels). The pins in `requirements.txt` sit inside `unsloth==2026.11.13`'s declared ranges and are
the *intent*; `train_summary.json` records what actually resolved at run time.

```bash
cd guides/unsloth-qlora-16gb
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip wheel
pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0
pip install -r requirements.txt
```

`requirements.txt` repeats `torch==2.11.0`; because the already-installed `2.11.0+cu128`
satisfies `==2.11.0` under PEP 440, the second command does not replace it with a PyPI build.
Confirm the card is supported before training:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_arch_list())"
```

`sm_120` must appear in the arch list. If it does not, stop: the wheel is wrong. An importable
wheel is not evidence.

Target versions from the paper's Reproducibility section: `torch==2.11.0+cu128`,
`unsloth==2026.11.13`, `unsloth_zoo==2026.11.13`, `transformers==5.17.0`, `trl==1.15.0`,
`bitsandbytes==0.50.2`, `peft==0.22.0`, `accelerate==1.16.0`, `datasets==4.8.5`. Record what
actually imports, plus driver, CUDA and triton, at run time.

## Run order

```bash
# 0. pre-flight: record the card and the stack
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python -c "import torch, triton; print(torch.__version__, torch.version.cuda, triton.__version__)"

# 1. tokenise, mask and pack the dataset (writes <run>/data + manifest.json)
python prepare_data.py --config config.yaml

# 2. train (writes <run>/adapter + train_summary.json)
python train_qlora.py --config config.yaml

# 3. held-out eval, generation, measurement; prints the RESULTS.md row
python eval_and_measure.py --config config.yaml

# 4. export merged 16-bit and GGUF q4_k_m (writes <run>/export_summary.json)
python export.py --config config.yaml
```

`<run>` is `run.output_dir` = `runs/r1-qwen25-7b-r16-s2048`.

Offline or smoke variants:

```bash
python prepare_data.py --dry-run                       # no torch, fixture only
python prepare_data.py --config config.yaml --max-samples 500 --force
python train_qlora.py --config config.yaml --max-steps 20
```

What the data steps do:

- Each `yahma/alpaca-cleaned` row becomes a two-turn chat: user = `instruction`, then a blank line
  and `input` when `input` is non-empty; assistant = `output`.
- The tokenizer's own Jinja chat template is applied and its sha256 written to the manifest.
- `labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]` after asserting
  `full_ids[:len(prompt_ids)] == prompt_ids` — otherwise the build stops.
- Packing (`data.packing: true`) concatenates examples into blocks of at most `max_seq_length`
  tokens, no padding. Every block gets an all-ones `attention_mask`, so tokens after the first
  example attend to the previous one. Set `data.packing: false` and re-run `prepare_data.py` for
  strict per-example separation.

## The budget at 2,048 tokens

Batch 1, rank 16. All component sizes use decimal GB (10^9 bytes); the card's 16 GiB is 17.18 GB
on the same scale. No row is measured on the RTX 5060 Ti.

| Component | Arithmetic | GB | On card at peak? | Label |
|---|---|---:|---|---|
| NF4 linear weights | 6,525,621,760 × 4 bit ÷ 8 | 3.263 | yes | estimated |
| NF4 constants, double quantised | 6,525,621,760 × (8/64 + 32/(64×256)) bit ÷ 8 | 0.104 | yes | estimated |
| `embed_tokens`, unquantised bf16 | 544,997,376 × 2 B | 1.090 | yes | estimated |
| LM head, unquantised bf16 | 544,997,376 × 2 B | 1.090 | yes | estimated |
| Adapter weights (bf16) | 40,370,176 × 2 B | 0.081 | yes | estimated |
| Adapter gradients (bf16) | 40,370,176 × 2 B | 0.081 | yes | estimated |
| AdamW 8-bit moments | 40,370,176 × 2 × 1 B | 0.081 | yes | estimated |
| Checkpointed layer inputs | 2 B × 3,584 × 28 × 2,048 | 0.411 | only with `true`; offloaded with `unsloth` | estimated |
| SwiGLU pair, transient | 2 × 2 B × 18,944 × 2,048 | 0.155 | transient | estimated |
| q/k/v/o intermediates, transient | (3,584 + 2×512 + 3,584) × 2 B × 2,048 | 0.034 | transient | estimated |
| Logits and their gradient, unchunked | 2 × 2 B × 152,064 × 2,048 | 1.246 | only on the naive path | estimated |
| CUDA context + libraries | typical range, not measured on this card | 0.30–0.60 | yes | estimated |
| Allocator fragmentation | allowance | 1.00 | yes | estimated |
| **Total, shipped (`unsloth` checkpointing, chunked loss)** |  | **7.48** |  | **estimated** |
| **Total, inputs left on card (`true`, chunked loss)** |  | **7.89** |  | **estimated** |
| **Total, naive (inputs on card, unchunked loss)** |  | **9.13** |  | **estimated** |

Two flags set the context ceiling, and both can be chosen before the first step:

| Checkpointing | Loss | Ceiling (tokens, estimated) |
|---|---|---:|
| offloaded (`unsloth`, shipped) | chunked (default) | 94,524 |
| standard (`true`) | chunked | 29,745 |
| standard (`true`) | unchunked (`UNSLOTH_CHUNKED_CE=0`) | 9,667 |

The paper's `Evidence` section has the full sequence-length table and the cross-checks. The
vendors' numbers are `reported`, not reproduced here: Unsloth's QLoRA minimum for 7B is 5 GB, and
its 16-bit LoRA minimum is 19 GB [2]; HF + bitsandbytes on a 16 GB NVIDIA T4 reached 512 tokens
without gradient checkpointing and 1,024 with it [10].

## What to record, and where

| Value | Where it lands |
|---|---|
| driver, CUDA, torch, triton, unsloth, transformers, trl, bitsandbytes, peft, datasets, accelerate, Python | `train_summary.json → env` and `→ gpu` |
| GPU name, capability, total VRAM, `torch.cuda.get_arch_list()` | `train_summary.json → gpu` |
| peak VRAM (allocator + `nvidia-smi`) | `train_summary.json → measurements` |
| wall time, tokens seen, tokens/s | `train_summary.json → measurements` |
| final and mean train loss, logged curve | `train_summary.json → loss` |
| eval loss, derived perplexity, eval rows | `results.json → loss` |
| generation tokens/s and sample outputs | `results.json`, `eval_generations.json` |
| merged and GGUF sizes, export wall time | `export_summary.json` |

`eval_and_measure.py` prints the finished `RESULTS.md` row; paste it into
[RESULTS.md](RESULTS.md), replacing the `—` row.

## A/B arms over the two flags

`model.max_seq_length` and `lora.gradient_checkpointing` can be overridden on the command line.
Give every arm its own `--output-dir` and its block's `--data-dir`, and run each arm in its own
process: Unsloth's smart offloading is a process-wide patch, so a second checkpointing setting in
the same process flips the first.

```bash
# data, once per block length
python prepare_data.py --config config.yaml --max-seq-length 2048  --out-dir runs/ab-data-s2048/data  --force
python prepare_data.py --config config.yaml --max-seq-length 8192  --out-dir runs/ab-data-s8192/data  --force
python prepare_data.py --config config.yaml --max-seq-length 16384 --out-dir runs/ab-data-s16384/data --force

# 1. offloaded vs standard checkpointing, at 2,048 and 8,192
python train_qlora.py --config config.yaml --max-seq-length 2048  --gradient-checkpointing unsloth --data-dir runs/ab-data-s2048/data  --output-dir runs/ab-ckpt-s2048-unsloth
python train_qlora.py --config config.yaml --max-seq-length 2048  --gradient-checkpointing true    --data-dir runs/ab-data-s2048/data  --output-dir runs/ab-ckpt-s2048-standard
python train_qlora.py --config config.yaml --max-seq-length 8192  --gradient-checkpointing unsloth --data-dir runs/ab-data-s8192/data  --output-dir runs/ab-ckpt-s8192-unsloth
python train_qlora.py --config config.yaml --max-seq-length 8192  --gradient-checkpointing true    --data-dir runs/ab-data-s8192/data  --output-dir runs/ab-ckpt-s8192-standard

# 2. chunked loss on vs off, at 8,192 and 16,384
UNSLOTH_CHUNKED_CE=1 python train_qlora.py --config config.yaml --max-seq-length 8192  --data-dir runs/ab-data-s8192/data  --output-dir runs/ab-ce-s8192-chunked
UNSLOTH_CHUNKED_CE=0 python train_qlora.py --config config.yaml --max-seq-length 8192  --data-dir runs/ab-data-s8192/data  --output-dir runs/ab-ce-s8192-unchunked
UNSLOTH_CHUNKED_CE=1 python train_qlora.py --config config.yaml --max-seq-length 16384 --data-dir runs/ab-data-s16384/data --output-dir runs/ab-ce-s16384-chunked
UNSLOTH_CHUNKED_CE=0 python train_qlora.py --config config.yaml --max-seq-length 16384 --data-dir runs/ab-data-s16384/data --output-dir runs/ab-ce-s16384-unchunked
```

Predicted peak-VRAM differences (`estimated`): 0.41 GB for the checkpointing A/B at 2,048 and
1.64 GB at 8,192; 4.98 GB for the loss A/B at 8,192 and 9.97 GB at 16,384. A measured difference
well below the prediction means the term is not live as assumed — a result too. Each block length
needs its own data: `train_qlora.py` rejects a manifest of the wrong length.

## Known risks — read before the run

1. **Merged 16-bit export may not fit.** The merged weights are 15.23 GB (`estimated`). Unsloth
   merges shard by shard under `maximum_memory_usage=0.75`, staging the rest through host RAM, so
   it can work on 32 GB+ of system memory — but this is the most likely failure on a 16 GB card.
   `--gguf-only` avoids writing the merged tree.
2. **GGUF conversion needs llama.cpp.** Unsloth fetches and builds it if missing: that needs
   `cmake`, a C++ compiler and network access. The commit it used is recorded in
   `export_summary.json` when discoverable.
3. **`sm_120` kernel support is a runtime fact.** It is verified only by the
   `get_arch_list()` check above. A cu126 wheel can import and still refuse to run kernels on this
   card.
4. **Packing crosses example boundaries.** Do not compare a packed run with an unpacked one and
   call the difference an accuracy result.
5. **xformers is not pinned.** Unsloth falls back to PyTorch SDPA. A missing build changes speed
   and peak VRAM, not correctness. Record whichever path ran.
6. **One epoch on 51,760 rows is a pipeline demonstration, not a quality benchmark.** Treat the
   eval loss as a regression signal for the recipe, not a model quality claim.

## What is not verified

Any GPU behaviour, any timing, any VRAM figure, the merge, the GGUF conversion, and whether the
pinned wheel set resolves on the GPU box.

The recipe ships `selftest.py`, a Mac-side check that runs without torch (`python selftest.py`),
and `--dry-run` on each entry point. Those check the config, the label mask, packing and the
manifest — not the card.

## Files in this guide

| File | Purpose |
|---|---|
| `config.yaml` | every knob; parsed by the strict-subset parser in `qlora_common.py` |
| `qlora_common.py` | stdlib-only config parsing, validation, chat render, dry-run guard |
| `prepare_data.py` | dataset → tokenised, label-masked, packed Arrow set + manifest |
| `train_qlora.py` | Unsloth 4-bit QLoRA training + measurement |
| `eval_and_measure.py` | held-out loss, generation throughput, `results.json` + row |
| `export.py` | merged 16-bit and GGUF `q4_k_m` |
| `selftest.py` | Mac-side checks, no torch |
| `requirements.txt` | the pinned stack (the intent; the record is `train_summary.json`) |
| `fixtures/sample_raw.jsonl` | 8 verbatim Alpaca rows (rows 0–7) for the dry-run |
| `fixtures/eval_prompts.jsonl` | 3 held-out prompts for generation |
| `RESULTS.md` | run table; `—` until measured |

## References

Numbering follows the paper.

1. Dettmers, Pagnoni, Holtzman, Zettlemoyer. *QLoRA: Efficient Finetuning of Quantized LLMs.* arXiv:2305.14314v1, 23 May 2023. https://arxiv.org/abs/2305.14314
2. Unsloth. *Unsloth Requirements.* https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements.md (read 2026-12-03).
5. Unsloth. *LoRA fine-tuning Hyperparameters Guide.* https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide.md (read 2026-12-03).
7. Unsloth source: `unsloth/kernels/__init__.py`, `unsloth/models/_utils.py`, `unsloth/kernels/cross_entropy_loss.py`, `unsloth/models/llama.py`; `unsloth_zoo/gradient_checkpointing.py`, `unsloth_zoo/peft_utils.py`, `unsloth_zoo/fused_losses/cross_entropy_loss.py`. Inspected in the pinned wheels on 2026-12-03.
10. Hugging Face. *Making LLMs even more accessible with bitsandbytes, 4-bit quantization and QLoRA.* 24 May 2023. https://huggingface.co/blog/4bit-transformers-bitsandbytes
11. Qwen team. *Qwen2.5-7B-Instruct* model card and `config.json`, revision `a75c9dc945567a9b6f568b8503a0307731607bee`. https://huggingface.co/unsloth/Qwen2.5-7B-Instruct
12. Qwen2.5-7B-Instruct `model.safetensors.index.json` (total size 15,231,233,024 bytes). https://huggingface.co/unsloth/Qwen2.5-7B-Instruct/raw/main/model.safetensors.index.json
14. `yahma/alpaca-cleaned` dataset card, revision `12567cabf869d7c92e573c7c783905fc160e9639`. https://huggingface.co/datasets/yahma/alpaca-cleaned
15. `unsloth_zoo` package metadata and wheel, version 2026.11.13. https://pypi.org/pypi/unsloth_zoo/2026.11.13/json
16. Hugging Face. `transformers` `src/transformers/integrations/bitsandbytes.py`, tag v5.17.0 — `replace_with_bnb_linear` matches `Conv1D` or `type(module) is nn.Linear`, so `nn.Embedding` is never converted. https://github.com/huggingface/transformers/blob/v5.17.0/src/transformers/integrations/bitsandbytes.py (read 2026-12-03).

*Produced by Axiom Research, The A-Tech Corporation PTY LTD.*
