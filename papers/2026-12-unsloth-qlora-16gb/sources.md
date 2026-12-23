# Sources — 2026-12-unsloth-qlora-16gb

Rule: a row exists for a claim that appears in the paper. `reported` means the source states it; `estimated` means we computed it and the arithmetic is in `paper.md`. All links were opened on 2026-12-03. The Unsloth documentation is live and unversioned; the package version read against is 2026.11.13 (uploaded 2026-11-30).

Three rows carry the revision's new findings, all read from the pinned artefacts rather than a branch head: the LM head is not quantised (rows for `SKIP_QUANTIZATION_MODULES` and the `BitsAndBytesConfig` call); `embed_tokens` is not quantised either, because transformers replaces only `Conv1D`/`nn.Linear` (row for `replace_with_bnb_linear` at v5.17.0); and the chunked cross-entropy is on by default. `unsloth_zoo` is a separate distribution from `unsloth`; both wheels were downloaded from PyPI and read as text, not installed.

| fact as used in the paper | value | label | source | read on |
|---|---|---|---|---|
| QLoRA fits a 65B model on one 48 GB GPU | >780 GB → <48 GB | reported | Dettmers et al., *QLoRA*, arXiv:2305.14314v1 — https://arxiv.org/abs/2305.14314 | 2026-12-03 |
| Double quantisation saves constants memory | 0.373 bits/parameter, ≈3 GB at 65B; 0.127 bits/parameter with block 64 / constants 256 | reported | same, §3 | 2026-12-03 |
| 7B QLoRA component sizes at batch 1 | 4-bit base 5,048 MB; LoRA parameters 26 MB; input gradients 567 MB; 18 MB per sequence with checkpointing; adapter ≈0.2% of weights | reported | same, §2 | 2026-12-03 |
| Full fine-tuning memory convention | 12 bytes/parameter (weights 2 + grads 2 + Adam moments 8) reproduces >780 GB at 65B | reported + estimated | same, §1; arithmetic in `paper.md` | 2026-12-03 |
| QLoRA VRAM floor, 7B, 8B and 14B | 7B: 5 GB; 8B: 6 GB; 14B: 8.5 GB | reported | Unsloth, *Unsloth Requirements* — https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements.md | 2026-12-03 |
| QLoRA VRAM floors, larger models | 32B: 26 GB; 70B: 41 GB | reported | same | 2026-12-03 |
| 16-bit LoRA VRAM floor | 7B: 19 GB; 8B: 22 GB | reported | same | 2026-12-03 |
| Python and CUDA for training | Python 3.11–3.13; CUDA 12.8+ for Blackwell | reported | same | 2026-12-03 |
| Blackwell / RTX 50 series support | a dedicated fine-tuning guide for the RTX 50 series and Blackwell; the CUDA 12.8+ requirement is taken from the requirements page above, not asserted from this page | reported | Unsloth, *Fine-tuning LLMs with Blackwell, RTX 50 series & Unsloth* — https://unsloth.ai/docs/blog/fine-tuning-llms-with-blackwell-rtx-50-series-and-unsloth.md | 2026-12-03 |
| Unsloth 8B QLoRA versus HF + FA2 at 80 GB | 2x speed, >70% VRAM reduction, 12x longer context | reported | Unsloth, *Unsloth Benchmarks* — https://unsloth.ai/docs/basics/unsloth-benchmarks.md | 2026-12-03 |
| Unsloth benchmark configuration | Alpaca, batch 2, gradient accumulation 4, rank 32, QLoRA on all linear layers; tested on H100 and Blackwell | reported | same | 2026-12-03 |
| 8B QLoRA maximum context at 16 GB | Unsloth 40,724 tokens; HF + FA2 2,551 tokens; batch 1, rank 32, padded sequences | reported | same | 2026-12-03 |
| Unsloth long-context mechanism | "our gradient checkpointing algorithm + Apple's CCE algorithm" | reported | same | 2026-12-03 |
| Unsloth headline training claim | 2x faster, 70% less VRAM, no accuracy loss | reported | Unsloth, *README* (main) — https://github.com/unslothai/unsloth | 2026-12-03 |
| `load_in_4bit` effect | reduces memory use 4x for fine-tuning | reported | Unsloth, *Fine-tuning LLMs Guide* — https://unsloth.ai/docs/get-started/fine-tuning-llms-guide.md | 2026-12-03 |
| Dynamic 4-bit quantisation versus standard bitsandbytes | "slightly more VRAM", higher accuracy | reported | same | 2026-12-03 |
| Recommended starting sequence length | 2,048 tokens for testing | reported | same | 2026-12-03 |
| LoRA hyperparameters used by the recipe | rank 16 (range 8–128); alpha = rank or 2× rank; dropout 0; all seven projections; LR 2e-4; warmup 5–10%; 1–3 epochs; weight decay 0.01 | reported | Unsloth, *LoRA fine-tuning Hyperparameters Guide* — https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide.md | 2026-12-03 |
| Fused kernels present in the stack | RMSNorm, layer norm, RoPE, SwiGLU, GeGLU, cross-entropy, fast LoRA, FP8, NVFP4, flex attention | reported (source) | `unsloth/kernels/__init__.py`, in the 2026.11.13 wheel | 2026-12-03 |
| Smart gradient checkpointing offloads to host RAM | `Unsloth_Offloaded_Gradient_Checkpointer` docstring "Saves VRAM by smartly offloading to RAM"; `forward` stores `hidden_states.to("cpu", non_blocking=True)`; buffers from `torch.empty(..., device="cpu", pin_memory=True)` with a documented pageable fallback; no disk or mmap path in the module | reported (source) | `unsloth_zoo/gradient_checkpointing.py` (class at §1257, buffer alloc at §207), in the 2026.11.13 `unsloth_zoo` wheel | 2026-12-03 |
| Standard checkpointing below a threshold | falls back to standard checkpointing below roughly 512 tokens | reported (source) | `apply_unsloth_gradient_checkpointing` in `unsloth/models/_utils.py`, in the 2026.11.13 wheel | 2026-12-03 |
| Chunked fused cross-entropy, and its default | computes `chunk(X) @ W + b` per row block; chunk count from `get_chunk_size(bsz, qlen, vocab, target_gb, fixed_gb, device)`, sized from VRAM left; `_CHUNKED_CE = os.environ.get("UNSLOTH_CHUNKED_CE", "1") != "0"` — chunked by default, `0` disables | reported (source) | `unsloth_zoo/fused_losses/cross_entropy_loss.py` (§303 `get_chunk_size`, §729 default), in the 2026.11.13 wheel | 2026-12-03 |
| Fused CE kernel still receives a logits tensor on one path | `Fast_CrossEntropyLoss.forward(logits, labels, …)` | reported (source) | `unsloth/kernels/cross_entropy_loss.py`, in the 2026.11.13 wheel | 2026-12-03 |
| The LM head is not quantised | `SKIP_QUANTIZATION_MODULES` begins with `lm_head`; the loader builds `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, llm_int8_skip_modules=llm_int8_skip_modules)` and passes that list | reported (source) | `unsloth_zoo/peft_utils.py` §121; `unsloth/models/llama.py` §4567–4576, in the 2026.11.13 wheels | 2026-12-03 |
| `embed_tokens` is not quantised either | `replace_with_bnb_linear` replaces a module only if `isinstance(module, Conv1D) or type(module) is nn.Linear`; `nn.Embedding` is never converted, whatever the skip list says | reported (source) | `transformers` `src/transformers/integrations/bitsandbytes.py` at tag v5.17.0 — https://github.com/huggingface/transformers/blob/v5.17.0/src/transformers/integrations/bitsandbytes.py | 2026-12-03 |
| No 4-bit embedding implementation is used | no `Embedding4bit`/`Embedding8bit` in the `unsloth` wheel; `embed_tokens` is called as a plain embedding | reported (source) | `unsloth` 2026.11.13 wheel, `unsloth/models/llama.py` §1595, §1965, §5413 | 2026-12-03 |
| CCE loss memory | 24 GB → 1 MB on Gemma 2 2B; classifier head 28 GB → 1 GB | reported | Wijmans, Huval, Hertzberg, Koltun, Krähenbühl, *Cut Your Losses in Large-Vocabulary Language Models*, arXiv:2411.09009v2 (10 Mar 2025) — https://arxiv.org/abs/2411.09009 | 2026-12-03 |
| HF + bitsandbytes 7B on a 16 GB T4 | 4-bit NF4 + bf16, batch 1, no GC, seq 512: no OOM; seq 1,024: OOM; with GC, seq 1,024: no OOM | reported | Hugging Face, *Making LLMs even more accessible with bitsandbytes, 4-bit quantization and QLoRA*, 24 May 2023 — https://huggingface.co/blog/4bit-transformers-bitsandbytes | 2026-12-03 |
| HF + bitsandbytes 13B on a 16 GB T4 | 4-bit NF4 + fp16 + GC + nested quantisation, seq 1,024: no OOM | reported | same | 2026-12-03 |
| Qwen2.5-7B-Instruct parameters | 7,615,616,512 (safetensors index total 15,231,233,024 bytes at 2 bytes/parameter) | reported | model repo — https://huggingface.co/unsloth/Qwen2.5-7B-Instruct/raw/main/model.safetensors.index.json | 2026-12-03 |
| Qwen2.5-7B-Instruct dimensions | hidden 3,584; 28 layers; 28 heads; 4 KV heads; FFN 18,944; vocab 152,064; context 32,768 | reported | `config.json` — https://huggingface.co/unsloth/Qwen2.5-7B-Instruct/raw/main/config.json | 2026-12-03 |
| Qwen2.5-7B-Instruct head is untied | `tie_word_embeddings: false`, so `lm_head` is a separate 152,064 × 3,584 = 544,997,376-parameter matrix | reported | same `config.json`; arithmetic in `paper.md` | 2026-12-03 |
| Qwen2.5-14B-Instruct dimensions and count | 48 layers; hidden 5,120; FFN 13,824; 14,770,033,664 parameters (index 29,540,067,328 bytes) | reported | https://huggingface.co/Qwen/Qwen2.5-14B-Instruct/raw/main/config.json and `model.safetensors.index.json` | 2026-12-03 |
| Llama-3.1-8B-Instruct dimensions and count | hidden 4,096; 32 layers; 32 heads; 8 KV heads; FFN 14,336; vocab 128,256; untied; 8,030,261,248 parameters | reported | ungated mirror `config.json` and index — https://huggingface.co/unsloth/Llama-3.1-8B-Instruct | 2026-12-03 |
| Qwen2.5-7B-Instruct licence | Apache-2.0; 7.61B parameters | reported | model card — https://huggingface.co/unsloth/Qwen2.5-7B-Instruct | 2026-12-03 |
| Unsloth package version and dependency bounds | 2026.11.13, uploaded 2026-11-30; torch <2.15, transformers ≤5.17.0, trl ≤1.15.0, datasets <5.0.0 | reported | PyPI JSON — https://pypi.org/pypi/unsloth/json | 2026-12-03 |
| `unsloth_zoo` package version | 2026.11.13; wheel `unsloth_zoo-2026.11.13-py3-none-any.whl` (3,788,271 bytes) | reported | PyPI JSON — https://pypi.org/pypi/unsloth_zoo/json | 2026-12-03 |
| Dataset identity | `yahma/alpaca-cleaned`, 51,760 rows, CC-BY-4.0, revision `12567cab…` | reported | dataset card — https://huggingface.co/datasets/yahma/alpaca-cleaned; row count — https://datasets-server.huggingface.co/size?dataset=yahma%2Falpaca-cleaned | 2026-12-03 |
| Four-bit linear payload and constants | 6,525,621,760 parameters (total less two 544,997,376-parameter matrices) → 3.263 GB payload + 0.104 GB constants | estimated | arithmetic in `paper.md#the-budget-at-2048-tokens`; parameter count and QLoRA block sizes above | 2026-12-03 |
| Weight term | 3.263 + 0.104 + 2.180 (two bf16 matrices) = 5.546 GB; 44% of the shipped estimate as payload alone, 74% as the weight term | estimated | same; skip-list and substitution rows above | 2026-12-03 |
| Adapter trainable state | 40,370,176 parameters; 0.081 GB weights + 0.081 GB grads + 0.081 GB AdamW 8-bit moments | estimated | same; dimensions above | 2026-12-03 |
| 2,048-token budget | 7.48 GB shipped (chunked loss, offloaded checkpointing); 7.89 GB with inputs on the card; 9.13 GB naive | estimated | same | 2026-12-03 |
| Sequence sensitivity | 16k: 8.80 / 12.09 / 22.05 GB; 32k: 10.31 / 16.89 / 36.82 GB | estimated | same | 2026-12-03 |
| 16 GB crossings | 9,667 tokens naive; 29,745 chunked with inputs on card; 94,524 with offloading | estimated | same | 2026-12-03 |
| 14B budget | 12.01 GB shipped at 2,048 / 13.01 on card / 14.26 naive; 12.50 / 16.52 / 21.51 at 8,192 | estimated | `paper.md`; Qwen2.5-14B dimensions above | 2026-12-03 |
| 8B comparison | 0.14 GB heavier than the 7B budget at 2,048 shipped; 1.7 GB heavier at 32k with inputs on card | estimated | `paper.md`; Llama-3.1-8B dimensions above | 2026-12-03 |
| 16-bit LoRA 7B arithmetic | 18.63 GB from components; vendor floor 19 GB | estimated + reported | `paper.md`; Unsloth requirements above | 2026-12-03 |
| Full fine-tuning 7B | 91.4 GB at 12 bytes/parameter | estimated | `paper.md`; 12-byte convention from QLoRA §1 | 2026-12-03 |
| Why the vendor 7B floor is below this model's weight term | floors are vocabulary-dependent: a 32k-vocabulary 7B's two 131M-parameter matrices are 0.52 GB in bf16, giving a 3.87 GB weight term and ≈5 GB with overhead, while Qwen2.5's 152k vocabulary makes them 2.18 GB | estimated + reported | `paper.md`; requirements page, Qwen and Llama configs above | 2026-12-03 |
| Reconciliation of 40,724 tokens at 16 GB | 11.04 GB shipped vs 19.22 GB with inputs on the card; reachable only with chunked loss and offloaded checkpointing | estimated | `paper.md`; Unsloth benchmark and source rows above | 2026-12-03 |
| HF + FA2 8B anchor versus this model | model gives 9.63 GB at 2,551 tokens; the reported run OOMs at 16 GB, leaving ≈6.4 GB unexplained | estimated + reported | `paper.md`; benchmark page and Llama-3.1-8B dimensions above | 2026-12-03 |

## Sources read but not used

| source | why dropped |
|---|---|
| Unsloth, *Long-context* blog, https://unsloth.ai/blog/long-context | Cloudflare challenge; no content retrieved. The benchmark page's statement about the checkpointing + CCE mechanism is used instead. |
| Unsloth repository, branch heads, https://github.com/unslothai/unsloth and https://github.com/unslothai/unsloth-zoo | Read first to locate the mechanism, then replaced by the pinned 2026.11.13 wheels wherever the paper makes a claim about behaviour. A branch head is not the artefact the recipe installs. |
| Axolotl documentation | Not opened. The paper compares against plain HF + bitsandbytes, which is the baseline the QLoRA paper used and which has a published 16 GB table; an Axolotl comparison is left for a later revision. |
| bitsandbytes documentation | Not opened. Block sizes and double-quantisation arithmetic are taken from the QLoRA paper, which defines them; the library's runtime defaults were not asserted. |
| Meta `meta-llama/Llama-3.1-8B` config and index | Gated (HTTP 401). The ungated `unsloth/Llama-3.1-8B-Instruct` mirror was read instead; it reports the same dimensions and parameter count. |
| Unsloth notebooks (Qwen2.5-7B-Alpaca) | Read by AXI-2 but not by this paper; the recipe is specified in `scripts/unsloth-qlora-16gb/config.yaml`, which is the artefact this paper budgets. |
