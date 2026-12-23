---
title: "What fits in 16 GB is not the weights: a QLoRA memory budget for a 7B model on one Blackwell card"
slug: 2026-12-unsloth-qlora-16gb
status: published
created: 2026-12-03
updated: 2026-12-03
authors: [The A-Tech Corporation PTY LTD]
contributors: [Cyrus]
target_hardware: RTX 5060 Ti 16 GB (sm_120)
key_claims:
  - At sequence 2,048, batch 1, rank 16, the shipped recipe is estimated at 7.5 GB — 7.9 GB if checkpointed layer inputs stay on the card, 9.1 GB if the loss materialises the logits and their gradient — against 17.18 decimal GB of card, so the quantised weight term is not what decides where training stops.
  - The weight term is 5.55 GB, not 3.81 GB: 3.26 GB of four-bit payload over the linear layers, 0.10 GB of quantisation constants, and 2.18 GB from the two 544,997,376-parameter matrices that never enter it — `embed_tokens` and `lm_head` both stay in bf16, because the loader's skip list excludes the head and bitsandbytes converts only `nn.Linear`.
  - The term that sets the wall is logits plus their gradient: 1.25 GB at 2,048, 9.97 GB at 16k, 19.93 GB at 32k. The card's 17.18 GB limit is reached at about 9.7k tokens on the naive path, about 29.7k with Unsloth's chunked loss (on by default in the pinned build), and about 94.5k with offloaded checkpointing as well, where host RAM and throughput bind instead.
  - Hugging Face + bitsandbytes was reported in 2023 to train a 7B model at 512 tokens without gradient checkpointing and at 1,024 with it on a 16 GB NVIDIA T4; Unsloth reports 7B in 16-bit low-rank adaptation (LoRA) at 19 GB, so 16-bit LoRA does not fit this card at all.
  - Unsloth reports 2x speed, more than 70% VRAM reduction and 12x longer context versus Hugging Face plus FlashAttention 2 (HF + FA2) for an 8B QLoRA, and 40,724 tokens at 16 GB; those are vendor-reported, not reproduced here. The 40,724-token figure reconciles at 11.0 GB with the chunked loss and offloaded checkpointing both active, and is 19.2 GB, an out-of-memory, with the inputs left on the card. No number in this paper was measured on the RTX 5060 Ti.
---

## Abstract

A 7.62B model in 4-bit NormalFloat has a 3.26 GB weight payload, or 5.55 GB once its quantisation constants and the two 545M-parameter matrices that stay in bf16 are counted. That is the number vendors quote, and why "7B quantised low-rank adaptation (QLoRA) on 16 GB" sounds solved. It is not the number that decides whether training fits. This paper builds a component-resolved budget for Qwen2.5-7B-Instruct at sequence 2,048, batch 1, rank 16, with 8-bit AdamW and gradient checkpointing, from the model config, the quantisation scheme and the pinned Unsloth and transformers sources. Three paths are costed: the shipped recipe at 7.5 GB, checkpointed inputs left on the card at 7.9 GB, and a naive loss that materialises the logits and their gradient at 9.1 GB. The terms that grow with sequence length are the checkpointed inputs, the recompute transient and the logits; the last dominates, and it moves the card's 17.18 GB limit from about 29.7k tokens to about 9.7k. Nothing here was measured on the target card.

## What is new

First, a budget in which every line is derived from the published config, the quantisation scheme and the pinned loader, and can be recomputed by hand. "7B QLoRA needs 5 GB" is a floor with no sequence length, batch, rank, vocabulary or optimiser attached [2]: it says whether a model loads. At 2,048 the four-bit payload is 44% of the shipped estimate and the weight term is 74%; the weights set the floor, not the wall.

Second, three costed paths. Whether cross-entropy materialises the `sequence × vocabulary` logits and their gradient, and whether checkpointed inputs stay on the card, move the 2,048 budget from 7.5 to 7.9 to 9.1 GB, and the 17.18 GB card limit from about 29.7k tokens to about 9.7k — a factor of three from one flag.

Third, a boundary: 16-bit low-rank adaptation (LoRA) is 15.23 GB of weights before any training state and the vendor floor is 19 GB [2]; full fine-tuning is about 91 GB [1]. QLoRA is the only one of the three that fits.

## Why it works

### The term that has to go first

Full fine-tuning keeps a 16-bit weight, a 16-bit gradient and Adam moments plus, in many stacks, an fp32 master copy: 8–12 bytes per parameter. At 12 bytes — the convention reproducing the QLoRA paper's ">780 GB" for a 65B model — 7.62B parameters need 91.4 GB before one activation [1]. Even 16-bit LoRA, which freezes the base, holds it at 15.23 GB: the safetensors index totals 15,231,233,024 bytes, exactly 2 bytes for each of 7,615,616,512 parameters [12]. That is 89% of the card before gradients, activations, logits or context.

### NF4: 15.23 GB of bf16 to 3.26 GB of four-bit

QLoRA stores the frozen base in 4-bit NormalFloat (NF4), whose levels sit at quantiles of a standard normal, because trained weights are approximately zero-centred normal [1]. Each block of 64 weights gets an absolute-maximum scale, quantised again in blocks of 256, so the constants cost `8/64 + 32/(64×256) = 0.127` bits per parameter instead of 0.5. Quantisation applies to the linear layers: 6,525,621,760 parameters, which is 7,615,616,512 less two 544,997,376-parameter embedding matrices. That is 3.263 GB of payload plus 0.104 GB of constants. Weights are dequantised per matmul and discarded; no copy, gradient or optimiser state is kept. That removes 9.7 GB of the 15.23 GB base.

### The two matrices that stay in bf16

The four-bit figure is not the weight term, because two matrices never enter it. The pinned loader sets `llm_int8_skip_modules = SKIP_QUANTIZATION_MODULES`, whose first entry is `lm_head` [7, 13, 15]. And the substitution that actually replaces modules — transformers' `replace_with_bnb_linear` — matches `Conv1D` or `type(module) is nn.Linear`; an `nn.Embedding` is never converted, whichever list it appears in [16]. So `embed_tokens` stays in the load dtype as well, and `tie_word_embeddings` is false in the published config, so both matrices are real and distinct [11].

At 2 bytes each that is 1.090 GB twice: 2.180 GB, 29% of the shipped estimate, none of it touched by quantisation. The weight term is 5.546 GB, not 3.808.

This is also why the vendor floor needs care. Unsloth's 5 GB for 7B sits below this model's weight term, and cannot be compared with it: a 32k-vocabulary 7B has two 131M-parameter matrices (0.52 GB in bf16 total) where Qwen2.5's 152k vocabulary has two 545M ones. The same arithmetic on a Llama-7B shape gives a 3.87 GB weight term and about 5 GB with overhead, which is the floor the requirements page states [2]. Floors are vocabulary-dependent.

### LoRA: the smallest term in the budget

LoRA replaces a weight update with a low-rank product, `W' = W + (α/r)BA`, where `A` is `r × in`, `B` is `out × r`, and only `A` and `B` are trained [1]. At rank 16, α = 32 and all seven projections in 28 layers, the adapter has 40,370,176 parameters — 0.53% of the model. In bf16 that is 0.081 GB of weights, 0.081 GB of gradients and 0.081 GB of two 8-bit AdamW moments: 0.24 GB for the whole trainable state.

The QLoRA authors report a 5,048 MB base, 26 MB of LoRA parameters, 567 MB of input gradients without checkpointing and 18 MB per sequence with it for 7B at batch 1; their adapter was 0.2% of the weights against 0.53% here [1]. Take the ratios, not the absolutes.

### Activations, checkpointing and the transient

A layer's forward pass creates query, key, value, attention output, two SwiGLU (gated linear unit) projections and a down-projection; keeping them all for 28 layers at 2,048 tokens costs several gigabytes. Gradient checkpointing keeps only each layer's input and recomputes one layer backward. The stored term is `2 bytes × hidden × layers` per token: 200,704 bytes, or 0.41 GB at 2,048. The recompute transient is one layer's working set: the SwiGLU pair, `2 × 2 × 18944 = 75,776` bytes per token (0.16 GB), plus the q/k/v/o intermediates, `(3584 + 2×512 + 3584) × 2 = 16,384` bytes per token (0.03 GB) — 0.19 GB together.

Attention is the part this model does not carry: a materialised score matrix would be quadratic, and fused attention tiles it so the full matrix never exists. That is an assumption, not a measured term, and the one 16 GB anchor below is about 6 GB larger than the model predicts. Training keeps no key/value cache.

### Logits: two tensors, not one

The language-model head projects every token's hidden state to the vocabulary. For Qwen2.5-7B the vocabulary is 152,064, so one bf16 `sequence × vocabulary` tensor at 2,048 tokens is `2048 × 152064 × 2 = 622.9 MB`. A naive cross-entropy keeps that tensor for the backward pass and writes an equal-sized gradient, so the peak carries two: 1.246 GB at 2,048, 9.97 GB at 16k, 19.93 GB at 32k. Counting one would understate the naive path by 0.62 GB at 2,048 and 9.97 GB at 32k, and put the crossing at 14,592 tokens instead of 9,667. This is the largest term in the budget, and it is invisible in "the weights are 3.3 GB".

Cut Cross-Entropy computes the loss without materialising the matrix, evaluating the correct-token logit and the log-sum-exp over the vocabulary in a custom kernel [9]; the authors report cutting loss memory from 24 GB to 1 MB on Gemma 2 2B and the classifier head from 28 GB to 1 GB. Unsloth's chunked path computes `chunk(X) @ W + b` per row block, with the chunk count sized from the VRAM left, bounding both the logits and their gradient [7, 15]. Whether the term is 1.25 GB or a chunk is a property of the stack, not the model.

### What each Unsloth fast path changes

Unsloth's repository exposes fused Triton kernels for root-mean-square normalisation (RMSNorm), layer norm, rotary position embeddings (RoPE), SwiGLU/GeGLU and cross-entropy, plus a fast LoRA path [7].

- **Fused elementwise kernels and the fused LoRA matmul** remove intermediate tensors, launches and the dequantised weight copy inside each projection. They improve step time and shave the transient; they are peak-memory optimisations, not stored-state ones.
- **Smart gradient checkpointing** matters most. `apply_unsloth_gradient_checkpointing` falls back to standard checkpointing below roughly 512 tokens [7]. The offload is to host RAM: `Unsloth_Offloaded_Gradient_Checkpointer.forward` stores `hidden_states.to("cpu", non_blocking=True)`, its docstring is "Saves VRAM by smartly offloading to RAM", and buffers use `pin_memory=True` with a documented pageable fallback [7, 15]. There is no disk path in that module. Offloading moves the stored term — 0.41 GB at 2,048, 3.29 GB at 16k — to host RAM, where it is still paid for.
- **The chunked fused loss** is the default in the pinned wheel: `_CHUNKED_CE = os.environ.get("UNSLOTH_CHUNKED_CE", "1") != "0"`, and `UNSLOTH_CHUNKED_CE=0` forces the unchunked path [7, 15]. Unsloth credits its long-context advantage to its checkpointing algorithm "and Apple's CCE algorithm" [3].

Packing raises tokens per step, not bytes per token. Dynamic 4-bit quantisation is deliberately not used: Unsloth's guide says its `-bnb-4bit` builds use slightly more VRAM than standard bitsandbytes 4-bit [6]. The fast paths do not change the weight term; two are on by default, hence the "shipped" path.

## Method

The object of the budget is the recipe in `scripts/unsloth-qlora-16gb/`, which has not run on a GPU.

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

Commands and pins: the script's `README.md`. The card must show `sm_120` in `torch.cuda.get_arch_list()` and complete a step; an importable wheel is not evidence. Packing uses a per-token label mask, so the assistant boundary is correct, but every packed block gets an all-ones attention mask, so tokens after the first example attend to the previous one and any accuracy comparison against an unpacked run is confounded. The model is quantised on load rather than pulled from a `-bnb-4bit` repo, because the dynamic builds trade VRAM for accuracy and this card has none to trade [6].

## Evidence

All component sizes use decimal GB (10^9 bytes). The card's 16 GiB is 17.18 GB on the same scale, so comparing against 16 GB is conservative by 1.18 GB. No row is measured on the RTX 5060 Ti.

### The budget at 2,048 tokens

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

Two cross-checks. Unsloth's 19 GB for 16-bit LoRA compares with 18.63 GB from the same arithmetic — 15.23 GB of bf16 base, 0.24 GB of adapter state, 0.41 GB of stored inputs, 1.25 GB of logits and gradient, 0.5 GB of context, 1.0 GB of fragmentation — so the 2 GB the earlier draft called "more activation" is 0.37 GB. Full fine-tuning at 12 bytes per parameter is 91.4 GB [1]. And the vendor floor is vocabulary-dependent, as the section above shows: the same arithmetic on a 32k-vocabulary 7B gives 3.87 GB of weights and about 5 GB with overhead [2], while this model's two 152k-vocabulary matrices alone are 2.18 GB.

### How the budget moves with sequence length

| Sequence (batch 1) | Checkpointed inputs | Recompute transient | Logits + gradient | Total, shipped | Total, inputs on card | Total, naive |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 0.10 | 0.05 | 0.31 | 7.34 | 7.44 | 7.75 |
| 2,048 | 0.41 | 0.19 | 1.25 | 7.48 | 7.89 | 9.13 |
| 4,096 | 0.82 | 0.38 | 2.49 | 7.67 | 8.49 | 10.98 |
| 8,192 | 1.64 | 0.75 | 4.98 | 8.04 | 9.69 | 14.67 |
| 16,384 | 3.29 | 1.51 | 9.97 | 8.80 | 12.09 | 22.05 |
| 32,768 | 6.58 | 3.02 | 19.93 | 10.31 | 16.89 | 36.82 |

All cells `estimated`. Fixed terms excluding the inputs are 7.29 GB: linear weights, constants, both embedding matrices, adapter state, 0.5 GB of context and 1 GB of fragmentation. *Shipped* drops the inputs column (host RAM), *inputs on card* keeps it and drops the logits, *naive* keeps both; below 512 tokens the shipped path reverts to standard checkpointing and joins the middle column.

The crossings are 9,667 tokens on the naive path, 29,745 chunked with the inputs on the card, 94,524 with offloading as well — where the offloaded inputs alone need about 19 GB of host RAM. On the naive path, logits and their gradient are 67% of the increment from 2,048 to 16,384 (8.72 GB of 12.92 GB); on the inputs-on-card path there is no logits column and the same span costs 4.20 GB.

### What the vendors report

| Claim | Value | Label | Source, version, date read |
|---|---|---|---|
| QLoRA minimum VRAM | 7B: 5 GB; 8B: 6 GB; 14B: 8.5 GB | reported | Unsloth requirements page, read 2026-12-03; no sequence, batch, rank or optimiser stated [2] |
| 16-bit LoRA minimum VRAM | 7B: 19 GB; 8B: 22 GB | reported | same [2] |
| 8B QLoRA vs Hugging Face (HF) + FlashAttention 2 (FA2), 80 GB | 2x speed, >70% VRAM reduction, 12x longer context | reported | Unsloth benchmarks page, read 2026-12-03; Alpaca, batch 2, grad-accum 4, r = 32, all linear layers [3] |
| 8B QLoRA maximum context at 16 GB | 40,724 tokens (HF + FA2: 2,551) | reported | same; batch 1, r = 32, padded sequences [3] |
| QLoRA 65B on one GPU | >780 GB → <48 GB; double quantisation 0.373 bits/parameter | reported | Dettmers et al., arXiv:2305.14314v1, 23 May 2023 [1] |
| CCE loss memory | 24 GB → 1 MB on Gemma 2 2B; head 28 GB → 1 GB | reported | Wijmans et al., arXiv:2411.09009v2, 10 Mar 2025 [9] |
| HF + bitsandbytes 7B on a 16 GB NVIDIA T4 | NF4 bf16, batch 1: 512 tokens without gradient checkpointing; 1,024 out of memory without it, fits with it | reported | Hugging Face blog, 24 May 2023 [10] |

The floors have no configuration attached, and — as above — are vocabulary-dependent, so the 7B figure is not this model's floor. The README repeats 2x faster and 70% less VRAM as a library-wide claim [8]. The 40,724-token result is a single vendor number on hardware described only as "H100 and Blackwell", not a 5060 Ti [3]. It is not evidence about this card, but a check on the arithmetic: at 40,724 tokens the shipped path is 11.04 GB and the inputs-on-card path 19.22 GB. The vendor figure is reachable only when the chunked loss and the offloading are both active — a testable prediction, not a measurement.

### The alternative stack

Plain Hugging Face + bitsandbytes is the baseline the QLoRA paper used. On a 16 GB T4, a 7B Llama in 4-bit NF4 with bf16 compute, batch 1, gradient accumulation 4 and AdamW reached 512 tokens without gradient checkpointing; at 1,024 it went out of memory without checkpointing and fit with it [10]. A 13B model needed checkpointing plus nested quantisation to reach 1,024.

The same page gives a number the budget cannot reproduce. Unsloth reports HF + FA2 reaching 2,551 tokens on 8B at 16 GB [3]. This model applied to Llama-3.1-8B at 2,551 tokens on the naive path gives 9.63 GB: 8,030,261,248 parameters, hidden 4,096, 32 layers, feed-forward width 14,336, vocabulary 128,256, untied head, same adapter shape [7]. The reported run needs about 6.4 GB more, and the residual has to sit in the attention and loss path the model does not resolve. That is the largest open discrepancy here.

## What we did not measure

- Any GPU behaviour: kernels on `sm_120`, peak VRAM (video memory), reserved VRAM, wall time, tokens/s, loss, eval loss.
- The dtype of every parameter after `from_pretrained(load_in_4bit=True)` — the check that confirms both embedding matrices stay in bf16.
- The merged 16-bit export and the `q4_k_m` quantised conversion.
- The effect of a display on the card, which reduces free VRAM before the process starts.
- Any comparison against Axolotl.
- Whether the pinned chunk-size heuristic picks a chunk small enough at 16k.

## What it means for one 16 GB card

At 2,048 tokens, batch 1, rank 16, all three paths fit: 7.48 GB shipped, 7.89 GB with the checkpointed inputs on the card, 9.13 GB naive, against 17.18 GB. Headroom is at least 8.0 GB on every path, so the shipped recipe is not close to the wall at the sequence length it trains at. Two flags set the ceiling, and both can be chosen before the first step. The three costed ceilings are 94,524, 29,745 and 9,667 tokens:

| Checkpointing | Loss | Ceiling (tokens, estimated) |
|---|---|---:|
| offloaded (`unsloth`, shipped) | chunked (default) | 94,524 |
| standard (`true`) | chunked | 29,745 |
| standard (`true`) | unchunked (`UNSLOTH_CHUNKED_CE=0`) | 9,667 |

The choice is a trade of range against host traffic. Offloading keeps the stored inputs in host RAM and reaches 94,524 tokens; standard checkpointing keeps them on the card and reaches 29,745. Forcing the unchunked loss costs everything above 9,667 tokens. Offloading together with the unchunked loss is the fourth combination and is not costed here. On the shipped path at 32,768 tokens the budget is 10.31 GB, but the 6.58 GB of checkpointed inputs sits in host RAM, so the binding constraint there is host memory and throughput, not VRAM.

**Sequence length.** At 2k the sequence is cheap; at 10k the loss implementation stops you; at 30k the checkpointing implementation does. The 32k row with inputs on the card is 16.89 GB, 0.29 GB inside the card — marginal, and thinner than the fragmentation allowance's uncertainty, so offloading is the safe choice at 32k even though it is not the only arithmetic one.

**Batch and packing.** Every activation term is linear in `sequence × batch`, so batch 2 at 2,048 is the 4,096 row and batch 4 is the 8,192 row: 7.67, 8.49 and 10.98 GB for batch 2 across the three paths; 8.04, 9.69 and 14.67 GB for batch 4. One extra 2,048-token sequence costs 0.19 GB shipped, 0.60 GB with inputs on the card, 1.85 GB naive. Packing is the cheaper way to raise tokens per step because it fills the sequence already paid for.

**Model size and precision.** Qwen2.5-14B (48 layers, hidden 5,120, feed-forward width 13,824, 14,770,033,664 parameters) gives 12.01 GB shipped at 2,048, 13.01 GB with inputs on the card and 14.26 GB naive; at 8,192, 12.50, 16.52 and 21.51 GB. So 14B fits at 2k on every path, at 8k only with offloading. The 32B floor alone is 26 GB [2]. An 8B model is not uniformly worse: 0.14 GB heavier at 2,048, but 1.7 GB heavier at 32k with inputs on the card, because its stored-input term grows faster than its narrower feed-forward network shrinks the recompute. 16-bit LoRA is 15.23 GB of weights and full fine-tuning about 91 GB [1]; neither is a tuning choice here.

## Where it breaks

**Mixture of experts (MoE).** Total parameters set the budget, because every expert's weights must be resident even when few are routed. Quantisation shrinks that by four, not by the routing ratio, and expert offloading converts VRAM pressure into PCIe traffic — a throughput failure, not an out-of-memory failure.

**Multimodal.** A vision tower and connector add parameters and activations, and image tokens consume the same sequence budget as text, so the text context that fits is smaller than the table's. It needs its own component table.

**Loads is not trains.** A 4-bit 7B loads in under 5 GB, which says nothing about whether it trains at a useful rate. A run that fits in 15 GB but takes an implausible number of hours per epoch fails differently. The only honest test is a completed optimiser step with tokens/s, step time and `sm_120` in the arch list.

## Limitations

The budget assumes idealised allocator behaviour: no fragmentation beyond the 1 GB allowance, no other process holding memory, tiled attention, checkpointing that stores only layer inputs, and a bf16 adapter (fp32 state would add 0.24 GB). It assumes both embedding matrices are outside the four-bit payload — read from the pinned skip list and transformers' Linear-only substitution, not from a run. It uses decimal GB, so a GiB reading is 7% smaller. The model is one Qwen2.5 checkpoint; Llama, Mistral and Gemma differ in hidden size, layers, vocabulary and attention bias. The dataset is one 51k-row instruction set, the run is one epoch and one seed, and no quality claim is made. The Unsloth and HF figures are reported, not replicated, and the HF baseline is a 2023 T4 result. The 40,724-token claim is a vendor number on unspecified hardware. And the model over-predicts headroom on the one HF anchor: about 6.4 GB of that run is unexplained.

## Reproducibility

Target: one RTX 5060 Ti 16 GB, `sm_120`, Python 3.12, `torch==2.11.0+cu128`, `unsloth==2026.11.13`, `unsloth_zoo==2026.11.13`, `transformers==5.17.0`, `trl==1.15.0`, `bitsandbytes==0.50.2`, `peft==0.22.0`, `accelerate==1.16.0`, `datasets==4.8.5`; Blackwell support needs CUDA 12.8 or newer [2, 4]. Record what actually imports, plus driver, CUDA and triton, at run time.

```bash
cd scripts/unsloth-qlora-16gb
python prepare_data.py --config config.yaml
python train_qlora.py --config config.yaml
python eval_and_measure.py --config config.yaml
python export.py --config config.yaml
```

`prepare_data.py` writes the manifest, including the tokenizer template hash and the held-out split. `train_qlora.py` writes `train_summary.json` with the environment, GPU name, arch list, both peak-VRAM readings, the loss curve, the directory it wrote to, and a `run_id` taken from that directory's name rather than `run.id`, so each arm's file names itself. `eval_and_measure.py` reports held-out cross-entropy and generation throughput on three fixed prompts. `export.py` writes the merged and GGUF artefacts. The recipe stays `UNTESTED — NOT RUN ON GPU` until those files replace the `—` row in `RESULTS.md`.

The checkpointed-input and logits terms are both A/Bs against the shipped configuration. Each arm runs in its own process and directory: smart offloading is a process-wide patch, so a second checkpointing setting flips the first, and a shared `run.output_dir` would keep only the last arm's summary. Data is prepared once per block length, and each arm's `--data-dir` points at it.

```bash
# data, once per block length
python prepare_data.py --config config.yaml --max-seq-length 2048  --out-dir runs/ab-data-s2048/data  --force
python prepare_data.py --config config.yaml --max-seq-length 8192  --out-dir runs/ab-data-s8192/data  --force
python prepare_data.py --config config.yaml --max-seq-length 16384 --out-dir runs/ab-data-s16384/data --force

# 1. offloaded vs standard checkpointing, at 2,048 and 8,192 — one shell each
python train_qlora.py --config config.yaml --max-seq-length 2048  --gradient-checkpointing unsloth --data-dir runs/ab-data-s2048/data  --output-dir runs/ab-ckpt-s2048-unsloth
python train_qlora.py --config config.yaml --max-seq-length 2048  --gradient-checkpointing true    --data-dir runs/ab-data-s2048/data  --output-dir runs/ab-ckpt-s2048-standard
python train_qlora.py --config config.yaml --max-seq-length 8192  --gradient-checkpointing unsloth --data-dir runs/ab-data-s8192/data  --output-dir runs/ab-ckpt-s8192-unsloth
python train_qlora.py --config config.yaml --max-seq-length 8192  --gradient-checkpointing true    --data-dir runs/ab-data-s8192/data  --output-dir runs/ab-ckpt-s8192-standard

# 2. chunked loss on vs off, at 8,192 and 16,384 — one shell each
UNSLOTH_CHUNKED_CE=1 python train_qlora.py --config config.yaml --max-seq-length 8192  --data-dir runs/ab-data-s8192/data  --output-dir runs/ab-ce-s8192-chunked
UNSLOTH_CHUNKED_CE=0 python train_qlora.py --config config.yaml --max-seq-length 8192  --data-dir runs/ab-data-s8192/data  --output-dir runs/ab-ce-s8192-unchunked
UNSLOTH_CHUNKED_CE=1 python train_qlora.py --config config.yaml --max-seq-length 16384 --data-dir runs/ab-data-s16384/data --output-dir runs/ab-ce-s16384-chunked
UNSLOTH_CHUNKED_CE=0 python train_qlora.py --config config.yaml --max-seq-length 16384 --data-dir runs/ab-data-s16384/data --output-dir runs/ab-ce-s16384-unchunked
```

Predicted peak-VRAM differences: 0.41 GB for the checkpointing A/B at 2,048 and 1.64 GB at 8,192; 4.98 GB for the loss A/B at 8,192 and 9.97 GB at 16,384. A measured difference well below the prediction means the term is not live as assumed — a result too. Each block length needs its own data: `train_qlora.py` rejects a manifest of the wrong length.

## References

1. Dettmers, Pagnoni, Holtzman, Zettlemoyer. *QLoRA: Efficient Finetuning of Quantized LLMs.* arXiv:2305.14314v1, 23 May 2023. https://arxiv.org/abs/2305.14314
2. Unsloth. *Unsloth Requirements.* https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements.md (read 2026-12-03).
3. Unsloth. *Unsloth Benchmarks.* https://unsloth.ai/docs/basics/unsloth-benchmarks.md (read 2026-12-03).
4. Unsloth. *Fine-tuning LLMs with Blackwell, RTX 50 series & Unsloth.* https://unsloth.ai/docs/blog/fine-tuning-llms-with-blackwell-rtx-50-series-and-unsloth.md (read 2026-12-03).
5. Unsloth. *LoRA fine-tuning Hyperparameters Guide.* https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide.md (read 2026-12-03).
6. Unsloth. *Fine-tuning LLMs Guide.* https://unsloth.ai/docs/get-started/fine-tuning-llms-guide.md (read 2026-12-03).
7. Unsloth source: `unsloth/kernels/__init__.py`, `unsloth/models/_utils.py`, `unsloth/kernels/cross_entropy_loss.py`, `unsloth/models/llama.py`; `unsloth_zoo/gradient_checkpointing.py`, `unsloth_zoo/peft_utils.py`, `unsloth_zoo/fused_losses/cross_entropy_loss.py`. Inspected in the pinned wheels (sources 13 and 15) on 2026-12-03, not on a branch head.
8. Unsloth. *README* (main branch, read 2026-12-03). https://github.com/unslothai/unsloth
9. Wijmans, Huval, Hertzberg, Koltun, Krähenbühl. *Cut Your Losses in Large-Vocabulary Language Models.* arXiv:2411.09009v2, 10 Mar 2025. https://arxiv.org/abs/2411.09009
10. Hugging Face. *Making LLMs even more accessible with bitsandbytes, 4-bit quantization and QLoRA.* 24 May 2023. https://huggingface.co/blog/4bit-transformers-bitsandbytes
11. Qwen team. *Qwen2.5-7B-Instruct* model card and `config.json`, revision `a75c9dc945567a9b6f568b8503a0307731607bee`. https://huggingface.co/unsloth/Qwen2.5-7B-Instruct
12. Qwen2.5-7B-Instruct `model.safetensors.index.json` (total size 15,231,233,024 bytes). https://huggingface.co/unsloth/Qwen2.5-7B-Instruct/raw/main/model.safetensors.index.json
13. Unsloth package metadata and wheel, version 2026.11.13, uploaded 2026-11-30. https://pypi.org/pypi/unsloth/2026.11.13/json
14. `yahma/alpaca-cleaned` dataset card, revision `12567cabf869d7c92e573c7c783905fc160e9639`. https://huggingface.co/datasets/yahma/alpaca-cleaned
15. `unsloth_zoo` package metadata and wheel, version 2026.11.13. https://pypi.org/pypi/unsloth_zoo/2026.11.13/json
16. Hugging Face. `transformers` `src/transformers/integrations/bitsandbytes.py`, tag v5.17.0 — `replace_with_bnb_linear` matches `Conv1D` or `type(module) is nn.Linear`, so `nn.Embedding` is never converted. https://github.com/huggingface/transformers/blob/v5.17.0/src/transformers/integrations/bitsandbytes.py (read 2026-12-03).

*Produced by Axiom Research, The A-Tech Corporation PTY LTD.*
