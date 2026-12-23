# Axiom Research

The A-Tech group's **Unsloth lab**. We fine-tune models with Unsloth on one consumer graphics
card — an RTX 5060 Ti 16 GB (Blackwell, `sm_120`) — curate the datasets they train on, and write
the research notes, guides and papers that explain both.

**Produced by Axiom Research, The A-Tech Corporation PTY LTD.**

## What is here

| Path | What it holds |
|---|---|
| [`papers/`](papers/) | accepted research papers, with their sources tables |
| [`notes/`](notes/) | research notes cut from the papers |
| [`guides/`](guides/) | practical guides a reader can run |
| [`datasets/`](datasets/) | dataset cards: source, licence, size, and what each dataset is for |

## Papers

- **[What fits in 16 GB is not the weights: a QLoRA memory budget for a 7B model on one Blackwell
  card](papers/2026-12-unsloth-qlora-16gb/paper.md)** — a component-resolved memory budget for
  QLoRA fine-tuning `Qwen2.5-7B-Instruct` on one RTX 5060 Ti 16 GB
  ([sources](papers/2026-12-unsloth-qlora-16gb/sources.md)).

  The weight term is 5.55 GB, not 3.81 GB: two 545M-parameter matrices (`embed_tokens` and
  `lm_head`) stay in bf16. The term that decides where training stops is the logits and their
  gradient: the card's 17.18 decimal GB limit is reached at about 9.7k tokens on the naive path,
  about 29.7k with Unsloth's chunked loss, and about 94.5k with offloaded checkpointing as well.
  Every figure is `estimated` or `reported`; nothing in the paper was measured on the card.

## Notes

- **[The 16 GB QLoRA memory economics](notes/2026-12-qlora-16gb-memory.md)** — the finding above,
  the budget at 2,048 tokens and the three ceilings, cut from the paper. All numbers `estimated`
  or `reported`, exactly as in the paper.

## Guides

- **[Fine-tune Qwen2.5-7B-Instruct on one 16 GB card with Unsloth](guides/unsloth-qlora-16gb/README.md)**
  — the 4-bit QLoRA recipe: install, prepare, train, evaluate, export.
  `UNTESTED — NOT RUN ON GPU`: nothing in the recipe has run on a GPU, and every VRAM figure is
  `estimated` or `reported`.

## Datasets

- **[ds-dolly15k-rows-v1](datasets/ds-dolly15k-rows-v1.md)** — a filtered, deduplicated,
  chat-formatted derivative of `databricks/databricks-dolly-15k`, CC-BY-SA-3.0. The build has not
  run yet; the card records the source, licence, pipeline and what the dataset is for.
- **[What is not here, and why](datasets/README.md)** — datasets kept out because their licence is
  unclear or the data is not redistributable.

## Hugging Face

Model and dataset repositories live on the group's Hugging Face org,
[`theatechcorporation`](https://huggingface.co/theatechcorporation), **private by default**. Model
weights are never stored in this repository.

## How we label numbers

Every number published here is one of:

- **measured** — a command run, with the hardware and versions recorded;
- **reported** — cited to a primary source that was opened;
- **estimated** — arithmetic, shown and labelled.

A recipe that has not run on the target card says `UNTESTED — NOT RUN ON GPU`.
