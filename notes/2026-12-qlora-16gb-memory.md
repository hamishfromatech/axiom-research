---
title: "The 16 GB QLoRA memory economics: what fits is not the weights"
slug: 2026-12-qlora-16gb-memory
created: 2026-12-23
authors: [The A-Tech Corporation PTY LTD]
contributors: [Cyrus, Arden]
source: papers/2026-12-unsloth-qlora-16gb/paper.md
target_hardware: RTX 5060 Ti 16 GB (sm_120)
---

# The 16 GB QLoRA memory economics

A research note cut from the paper
[What fits in 16 GB is not the weights: a QLoRA memory budget for a 7B model on one Blackwell card](../papers/2026-12-unsloth-qlora-16gb/paper.md).
Every fact and its source is in that paper's [sources table](../papers/2026-12-unsloth-qlora-16gb/sources.md).

**No number in this note was measured on the RTX 5060 Ti.** Every figure is `estimated` — from
the published model configuration, the quantisation scheme and the pinned loader source — or
`reported` by a cited vendor or paper. The recipe the paper budgets is
`UNTESTED — NOT RUN ON GPU`.

## The finding

> A 7.62B model in 4-bit NormalFloat has a 3.26 GB weight payload, or 5.55 GB once its
> quantisation constants and the two 545M-parameter matrices that stay in bf16 are counted.
> That is the number vendors quote, and why "7B quantised low-rank adaptation (QLoRA) on 16 GB"
> sounds solved. It is not the number that decides whether training fits.

"7B QLoRA needs 5 GB" is a floor with no sequence length, batch, rank, vocabulary or optimiser
attached: it says whether a model loads. The weights set the floor, not the wall.

## The weight term is 5.55 GB, not 3.81 GB

QLoRA stores the frozen base in 4-bit NormalFloat (NF4), whose levels sit at quantiles of a
standard normal, because trained weights are approximately zero-centred normal [1]. Each block of
64 weights gets an absolute-maximum scale, quantised again in blocks of 256, so the constants cost
`8/64 + 32/(64×256) = 0.127` bits per parameter instead of 0.5. Quantisation applies to the linear
layers: **6,525,621,760 parameters**, which is 7,615,616,512 less two 544,997,376-parameter
embedding matrices. That is **3.263 GB of payload** plus **0.104 GB of constants** (`estimated`).

The four-bit figure is still not the weight term, because two matrices never enter it:

- The pinned loader sets `llm_int8_skip_modules = SKIP_QUANTIZATION_MODULES`, whose first entry is
  `lm_head` [7, 13, 15].
- The substitution that actually replaces modules — transformers' `replace_with_bnb_linear` —
  matches `Conv1D` or `type(module) is nn.Linear`; an `nn.Embedding` is never converted, whichever
  list it appears in [16].

So `embed_tokens` stays in the load dtype as well, and `tie_word_embeddings` is false in the
published config, so both matrices are real and distinct [11]. At 2 bytes each that is 1.090 GB
twice: **2.180 GB, 29% of the shipped estimate**, none of it touched by quantisation. The weight
term is **5.546 GB, not 3.808** (`estimated`).

This is also why a vendor floor needs care. Unsloth's 5 GB for 7B sits below this model's weight
term, and cannot be compared with it: a 32k-vocabulary 7B has two 131M-parameter matrices
(0.52 GB in bf16 total) where Qwen2.5's 152k vocabulary has two 545M ones. The same arithmetic on
a Llama-7B shape gives a 3.87 GB weight term and about 5 GB with overhead, which is the floor the
requirements page states [2]. Floors are vocabulary-dependent (`estimated`).

## The adapter is the smallest term

LoRA replaces a weight update with a low-rank product, `W' = W + (α/r)BA`, where `A` is
`r × in`, `B` is `out × r`, and only `A` and `B` are trained [1]. At rank 16, α = 32 and all
seven projections in 28 layers, the adapter has **40,370,176 parameters — 0.53% of the model**.
In bf16 that is 0.081 GB of weights, 0.081 GB of gradients and 0.081 GB of two 8-bit AdamW
moments: **0.24 GB** for the whole trainable state (`estimated`).

## The term that sets the wall: logits and their gradient

The language-model head projects every token's hidden state to the vocabulary. For Qwen2.5-7B the
vocabulary is 152,064, so one bf16 `sequence × vocabulary` tensor at 2,048 tokens is
`2048 × 152064 × 2 = 622.9 MB`. A naive cross-entropy keeps that tensor for the backward pass and
writes an equal-sized gradient, so the peak carries two: **1.246 GB at 2,048, 9.97 GB at 16k,
19.93 GB at 32k** (`estimated`). Counting one would understate the naive path by 0.62 GB at
2,048 and 9.97 GB at 32k, and put the crossing at 14,592 tokens instead of 9,667.

Unsloth's chunked path computes `chunk(X) @ W + b` per row block, with the chunk count sized from
the VRAM left, bounding both the logits and their gradient [7, 15]. Whether the term is 1.25 GB
or a chunk is a property of the stack, not the model.

Gradient checkpointing keeps only each layer's input and recomputes one layer backward. The
stored term is `2 bytes × hidden × layers` per token: **200,704 bytes, or 0.41 GB at 2,048**
(`estimated`). Unsloth's offload moves that stored term to host RAM (`hidden_states.to("cpu",
non_blocking=True)` [7, 15]), where it is still paid for.

## The budget at 2,048 tokens

Batch 1, rank 16, Qwen2.5-7B-Instruct. All component sizes use decimal GB (10^9 bytes); the card's
16 GiB is 17.18 GB on the same scale. No row is measured on the RTX 5060 Ti.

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

At 2,048 tokens, batch 1, rank 16, all three paths fit against 17.18 GB; headroom is at least
8.0 GB on every path.

### How the budget moves with sequence length

All cells `estimated`.

| Sequence (batch 1) | Checkpointed inputs | Recompute transient | Logits + gradient | Total, shipped | Total, inputs on card | Total, naive |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 0.10 | 0.05 | 0.31 | 7.34 | 7.44 | 7.75 |
| 2,048 | 0.41 | 0.19 | 1.25 | 7.48 | 7.89 | 9.13 |
| 4,096 | 0.82 | 0.38 | 2.49 | 7.67 | 8.49 | 10.98 |
| 8,192 | 1.64 | 0.75 | 4.98 | 8.04 | 9.69 | 14.67 |
| 16,384 | 3.29 | 1.51 | 9.97 | 8.80 | 12.09 | 22.05 |
| 32,768 | 6.58 | 3.02 | 19.93 | 10.31 | 16.89 | 36.82 |

## Where the ceiling is

Two flags set the ceiling, and both can be chosen before the first step:

| Checkpointing | Loss | Ceiling (tokens, estimated) |
|---|---|---:|
| offloaded (`unsloth`, shipped) | chunked (default) | 94,524 |
| standard (`true`) | chunked | 29,745 |
| standard (`true`) | unchunked (`UNSLOTH_CHUNKED_CE=0`) | 9,667 |

Unsloth's chunked loss is the default in the pinned build: `_CHUNKED_CE =
os.environ.get("UNSLOTH_CHUNKED_CE", "1") != "0"` [7, 15]. Offloading keeps the stored inputs in
host RAM and reaches 94,524 tokens; standard checkpointing keeps them on the card and reaches
29,745. Forcing the unchunked loss costs everything above 9,667 tokens. On the shipped path at
32,768 tokens the budget is 10.31 GB, but the 6.58 GB of checkpointed inputs sits in host RAM, so
the binding constraint there is host memory and throughput, not VRAM.

## The boundary

Even 16-bit LoRA, which freezes the base, holds it at 15.23 GB — 89% of the card before
gradients, activations, logits or context (`estimated`). Full fine-tuning at 12 bytes per
parameter is 91.4 GB before one activation (`estimated`). Unsloth reports 7B in 16-bit LoRA at
19 GB (`reported`) [2]. QLoRA is the only one of the three that fits.

## The vendors' numbers, reported not reproduced

- Unsloth reports 2x speed, more than 70% VRAM reduction and 12x longer context versus Hugging
  Face plus FlashAttention 2 (HF + FA2) for an 8B QLoRA, and 40,724 tokens at 16 GB — `reported`,
  on hardware described only as "H100 and Blackwell" [3].
- The 40,724-token figure reconciles at 11.0 GB with the chunked loss and offloaded checkpointing
  both active, and is 19.2 GB, an out-of-memory, with the inputs left on the card (`estimated`).
- Hugging Face + bitsandbytes, 2023: a 7B model at 16 GB on an NVIDIA T4 reached 512 tokens
  without gradient checkpointing and 1,024 with it — `reported` [10].

## What was not measured

- Any GPU behaviour: kernels on `sm_120`, peak VRAM, reserved VRAM, wall time, tokens/s, loss,
  eval loss.
- The dtype of every parameter after `from_pretrained(load_in_4bit=True)` — the check that
  confirms both embedding matrices stay in bf16.
- The merged 16-bit export and the `q4_k_m` quantised conversion.
- The effect of a display on the card.
- Whether the pinned chunk-size heuristic picks a chunk small enough at 16k.

## References

Numbering follows the paper.

1. Dettmers, Pagnoni, Holtzman, Zettlemoyer. *QLoRA: Efficient Finetuning of Quantized LLMs.* arXiv:2305.14314v1, 23 May 2023. https://arxiv.org/abs/2305.14314
2. Unsloth. *Unsloth Requirements.* https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements.md (read 2026-12-03).
3. Unsloth. *Unsloth Benchmarks.* https://unsloth.ai/docs/basics/unsloth-benchmarks.md (read 2026-12-03).
7. Unsloth source: `unsloth/kernels/__init__.py`, `unsloth/models/_utils.py`, `unsloth/kernels/cross_entropy_loss.py`, `unsloth/models/llama.py`; `unsloth_zoo/gradient_checkpointing.py`, `unsloth_zoo/peft_utils.py`, `unsloth_zoo/fused_losses/cross_entropy_loss.py`. Inspected in the pinned wheels on 2026-12-03.
10. Hugging Face. *Making LLMs even more accessible with bitsandbytes, 4-bit quantization and QLoRA.* 24 May 2023. https://huggingface.co/blog/4bit-transformers-bitsandbytes
11. Qwen team. *Qwen2.5-7B-Instruct* model card and `config.json`, revision `a75c9dc945567a9b6f568b8503a0307731607bee`. https://huggingface.co/unsloth/Qwen2.5-7B-Instruct
13. Unsloth package metadata and wheel, version 2026.11.13, uploaded 2026-11-30. https://pypi.org/pypi/unsloth/2026.11.13/json
15. `unsloth_zoo` package metadata and wheel, version 2026.11.13. https://pypi.org/pypi/unsloth_zoo/2026.11.13/json
16. Hugging Face. `transformers` `src/transformers/integrations/bitsandbytes.py`, tag v5.17.0 — `replace_with_bnb_linear` matches `Conv1D` or `type(module) is nn.Linear`, so `nn.Embedding` is never converted. https://github.com/huggingface/transformers/blob/v5.17.0/src/transformers/integrations/bitsandbytes.py (read 2026-12-03).

*Produced by Axiom Research, The A-Tech Corporation PTY LTD.*
