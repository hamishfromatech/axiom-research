---
dataset: ds-dolly15k-rows-v1
source: databricks/databricks-dolly-15k @ bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a
licence: CC-BY-SA-3.0
created: 2026-12-03
updated: 2026-12-23
status: UNTESTED — NOT RUN ON GPU
---

# ds-dolly15k-rows-v1

**Status: `UNTESTED — NOT RUN ON GPU`.** The build has not run. The dataset files (`train.jsonl`,
`eval.jsonl`, `preview.jsonl`, `chat_template.jinja`, `manifest.json`) do not exist yet, and
nothing has been uploaded. The row and token counts that come from the build are measured at
build time and recorded in `manifest.json`. The intended upload target is
`theatechcorporation/ds-dolly15k-rows-v1` (private by default).

## What it is

A filtered, deduplicated, chat-formatted derivative of `databricks/databricks-dolly-15k` for
supervised fine-tuning of a Qwen2.5 instruct model. Each row is one user turn followed by one
assistant turn, rendered with the tokenizer's own Qwen2.5 ChatML template, tokenised, and written
with the prompt tokens masked to -100 so the loss is computed on the assistant turn only. It is a
general instruction-following set: open and closed question answering, summarisation,
classification, brainstorming, and information extraction. It is **not** a code dataset, not a
reasoning-trace dataset, not a safety alignment set, and not a substitute for an evaluation set —
the held-out split is drawn from the same source and measures fit to this distribution only.

## Sources

| source | revision | licence | rows in | rows out |
|---|---|---|---|---|
| `databricks/databricks-dolly-15k` (split `train`) | `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a` | CC-BY-SA-3.0 | 15,000 reported by the authors | measured at build; `manifest.json` → `counts.rows_out` |

The source is human-written instruction data released by Databricks, Inc. under the Creative
Commons Attribution-ShareAlike 3.0 Unported licence. Attribution and the share-alike term are
carried forward: this derivative is distributed under the same licence, and the notice and the
canonical licence URL are in [ds-dolly15k-rows-v1.LICENSE.md](ds-dolly15k-rows-v1.LICENSE.md). No
`source` column is published because the upstream file does not carry one in the four fields this
build reads (`instruction`, `context`, `response`, `category`).

## Pipeline

| step | what it does | dropped |
|---|---|---|
| ingest | read the pinned revision, split `train`; require `instruction` and `response` as non-empty strings | rows whose required fields are missing, empty or not strings |
| filter | `len(instruction.strip()) >= 3`; `len(response.strip()) >= 8`; `len(response.strip()) <= 12000`; category allow-list empty, so every category is kept | recorded per step in `manifest.json` → `steps` |
| dedupe | exact match on NFKC-normalised, casefolded, whitespace-collapsed `instruction` + `context` + `response`; the first occurrence in source order is kept | every later occurrence |
| format | the tokenizer's own Jinja chat template for `unsloth/Qwen2.5-7B-Instruct` at revision `a75c9dc945567a9b6f568b8503a0307731607bee`; user turn is `instruction`, then a blank line and `context` when context is non-empty; assistant turn is `response`; sha256 in `manifest.json` | none |
| mask | `full_ids` must begin with `prompt_ids` exactly, or the build stops; prompt tokens become -100, the assistant turn and its trailing end-of-turn token carry labels | none |
| pack | examples concatenated in order into blocks of at most 2048 tokens, no padding; cross-example attention is **on** — every block is one sequence and tokens after the first example attend to it | none; packing changes the row count, not the token count, and both are in `manifest.json` |
| split | seeded shuffle (`seed = 3407`), 300 rows held out, the rest train; the held-out source-row indices and their sha256 are in `manifest.json` | none |

## Provenance

`manifest.json` written by the build is the provenance record: source id, requested and resolved
revision, licence, row and token counts in and out of every step, every filter threshold and what
it dropped, the chat-template sha256, the seed, the held-out index hash, file sizes and sha256s,
and the library versions used to tokenise. The build is seeded and rerunnable; the row arithmetic
(`rows_in − rows_dropped = rows_out`, and the same for tokens) is asserted before anything is
written and recorded under `manifest.json` → `audit`.

Files it writes: `train.jsonl` and `eval.jsonl` carry `input_ids` and `labels` per line, one
complete sequence per line, no padding and therefore no attention mask; `preview.jsonl` carries
eight rendered examples for reading; `chat_template.jinja` is the exact template that was applied.

## Contamination

**Not checked against any benchmark.** No evaluation set was run against this build, and no
overlap test with MMLU, HellaSwag, GSM8K, TriviaQA or any other public benchmark has been
performed. Dolly-15k is largely encyclopaedic question answering, so questions of the kind those
benchmarks contain are plausible in the source; the held-out split is drawn from the same source
and therefore measures fit to this distribution, not generalisation. Checking contamination would
mean downloading the benchmarks and running substring or near-duplicate matching against them, on
the card, and recording the result here. That has not been done; treat this section as an open
item, not as a clean bill of health.

## Limitations

English only. Short-form answers dominate; the source is not a long-context set, and rows longer
than 2048 tokens after rendering are dropped rather than truncated (the count is in
`manifest.json`). The source is human-written but not professionally curated: factual errors,
dated answers and uneven style survive filtering. The category distribution is whatever Dolly-15k
contains — this build does not rebalance it. Packing crosses example boundaries, so a model trained
on `train.jsonl` attends across rows; set `pack.enabled: false` and rebuild for strict per-example
separation. Share-alike applies to redistribution: any further derivative must carry CC-BY-SA-3.0
and credit Databricks, Inc. Nothing here is a licence opinion about downstream model outputs.

## Citation

Axiom Research, The A-Tech Corporation PTY LTD. Dataset pipeline `scripts/ds-dolly15k/`. Source:
Databricks, Inc., `databricks/databricks-dolly-15k`, CC-BY-SA-3.0.

*Produced by Axiom Research, The A-Tech Corporation PTY LTD.*
