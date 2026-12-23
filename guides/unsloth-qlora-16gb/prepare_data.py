#!/usr/bin/env python3
"""Turn a public SFT dataset into a tokenised, chat-formatted, label-masked set.

Pipeline
--------
1. read raw Alpaca-style rows (``instruction`` / ``input`` / ``output``),
2. deterministically shuffle and split off a held-out evaluation set,
3. render a two-turn chat with the tokenizer's own Jinja template,
4. tokenise prompt and full conversation separately, assert the prompt token
   ids are an exact prefix of the full ids, then mask every prompt token to
   -100 so the loss is computed on the assistant turn only,
5. optionally pack examples into blocks of at most ``max_seq_length`` tokens,
6. write ``data/train``, ``data/eval`` and ``data/manifest.json``.

The manifest is the provenance record: dataset id + commit sha + licence,
row counts, token counts, the sha256 of the chat template that was applied,
and the versions of the libraries used to tokenise.

``--dry-run`` validates the config, the offline fixture and the plan without
importing torch, transformers or datasets. It exits 0 on a machine with no ML
packages installed.

Command on the GPU box
----------------------
    python prepare_data.py --config config.yaml
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import qlora_common as qc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(qc.DEFAULT_CONFIG), help="path to config.yaml")
    parser.add_argument("--dry-run", action="store_true",
                        help="validate config, fixture and plan without importing torch")
    parser.add_argument("--input-jsonl", default=None,
                        help="read raw rows from this JSONL instead of the hub dataset "
                             "(offline runs, or the dry-run fixture)")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="override data.max_samples (smoke runs); null in config = all rows")
    parser.add_argument("--out-dir", default=None,
                        help="override the data directory (default: <run output_dir>/data)")
    parser.add_argument("--force", action="store_true",
                        help="overwrite an existing prepared dataset")
    parser.add_argument("--max-seq-length", type=int, default=None,
                        help="override model.max_seq_length, i.e. the packed block length; "
                             "train_qlora.py takes the same flag and requires a match")
    return parser


def _fail(msg: str) -> "None":
    print(f"error: {msg}", file=sys.stderr)
    raise SystemExit(2)


def _as_ids(rendered) -> list[int]:
    """Normalise apply_chat_template output to a flat list of token ids."""
    if isinstance(rendered, dict) or hasattr(rendered, "keys"):
        rendered = rendered["input_ids"]
    if hasattr(rendered, "tolist"):
        rendered = rendered.tolist()
    if rendered and isinstance(rendered[0], list):
        rendered = rendered[0]
    return [int(x) for x in rendered]


def tokenise_one(tokenizer, row: dict, max_seq_length: int) -> tuple[list[int], list[int], dict]:
    """Return (input_ids, labels, info) for one raw row.

    The prompt is everything the model sees before it must answer:
    ``apply_chat_template(messages[:-1], add_generation_prompt=True)``.
    The full sequence is ``apply_chat_template(messages)``. If the prompt ids
    are not an exact prefix of the full ids, the template has behaved in a way
    this script does not understand and we stop instead of guessing.
    """
    messages = qc.alpaca_to_messages(row)
    prompt_ids = _as_ids(
        tokenizer.apply_chat_template(
            messages[:-1], tokenize=True, add_generation_prompt=True
        )
    )
    full_ids = _as_ids(
        tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    )
    if full_ids[: len(prompt_ids)] != prompt_ids:
        raise SystemExit(
            "chat template prefix mismatch: the tokenised assistant prompt is not a "
            "prefix of the full conversation. Refusing to guess the label boundary."
        )
    if len(full_ids) > max_seq_length:
        return [], [], {"dropped": "longer_than_max_seq_length", "length": len(full_ids)}
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    eos_id = tokenizer.eos_token_id
    return full_ids, labels, {
        "dropped": None,
        "length": len(full_ids),
        "prompt_length": len(prompt_ids),
        "response_length": len(full_ids) - len(prompt_ids),
        "ends_with_eos_in_last_two": eos_id in full_ids[-2:] if eos_id is not None else False,
    }


def pack_examples(examples: list[tuple[list[int], list[int]]], max_len: int
                  ) -> list[tuple[list[int], list[int]]]:
    """Concatenate examples into blocks of at most ``max_len`` tokens.

    No padding is added: a block is emitted as soon as the next example would
    overflow, so every row is at most ``max_len`` long and the tail block may be
    shorter. Packing does not reset attention at example boundaries -- the
    model attends across them. That is recorded in README and RESULTS rather
    than hidden.
    """
    packed: list[tuple[list[int], list[int]]] = []
    cur_ids: list[int] = []
    cur_labels: list[int] = []
    for ids, labels in examples:
        if len(ids) > max_len:
            raise ValueError(
                f"an example of {len(ids)} tokens exceeds max_len={max_len}; "
                "drop or truncate it before packing"
            )
        if cur_ids and len(cur_ids) + len(ids) > max_len:
            packed.append((cur_ids, cur_labels))
            cur_ids, cur_labels = [], []
        cur_ids.extend(ids)
        cur_labels.extend(labels)
    if cur_ids:
        packed.append((cur_ids, cur_labels))
    return packed


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = qc.load_config(args.config)
    if args.max_seq_length is not None:
        qc.set_value(cfg, "model.max_seq_length", args.max_seq_length)

    errors, warnings = qc.validate_config(cfg)
    for warning in warnings:
        print(f"[warn] {warning}")
    if errors:
        for error in errors:
            print(f"[error] {error}", file=sys.stderr)
        _fail(f"config has {len(errors)} error(s)")

    seed = qc.get(cfg, "run.seed")
    max_seq_length = qc.get(cfg, "model.max_seq_length")
    eval_size = qc.get(cfg, "data.eval_size")
    packing = qc.get(cfg, "data.packing")
    max_samples = args.max_samples if args.max_samples is not None else qc.get(cfg, "data.max_samples")
    if max_samples is not None and max_samples <= eval_size:
        _fail(f"--max-samples ({max_samples}) must exceed data.eval_size ({eval_size})")

    if args.out_dir:
        base = qc.resolve(args.out_dir)
        data_dir = base if base.name == "data" else base / "data"
    else:
        data_dir = qc.resolve(qc.get(cfg, "run.output_dir")) / "data"
    manifest_path = data_dir / "manifest.json"

    fixture_path = qc.resolve(qc.get(cfg, "data.fixture_jsonl"))
    prompts_path = qc.resolve(qc.get(cfg, "eval.prompts_file"))

    # ------------------------------------------------------------------
    # dry-run: fixtures + plan, no ML imports
    # ------------------------------------------------------------------
    if args.dry_run:
        qc.dry_run_banner("prepare_data", cfg)
        source = Path(args.input_jsonl) if args.input_jsonl else fixture_path
        print(f"[dry-run] raw rows  : {source} (fixture)" if args.input_jsonl is None
              else f"[dry-run] raw rows  : {source}")
        rows = qc.read_jsonl(source)
        stats = qc.validate_alpaca_rows(rows, str(source))
        print(f"[dry-run] rows      : {stats['rows']} "
              f"({stats['rows_with_nonempty_input']} with non-empty input)")
        print(f"[dry-run] chars     : mean {stats['mean_chars_per_row']} per row, "
              f"{stats['estimated_tokens_chars_div_4']} tokens "
              f"(estimate: chars/4)")
        rendered = qc.render_chat_qwen(qc.alpaca_to_messages(rows[0]))
        print(f"[dry-run] template  : structural Qwen2.5 ChatML, sha256 "
              f"{qc.sha256_text(rendered)[:16]}...")
        print("[dry-run] first 200 chars of rendered example:")
        print("          " + rendered[:200].replace("\n", "\n          "))
        print(f"[dry-run] split     : eval_size={eval_size}, "
              f"max_samples={max_samples if max_samples is not None else qc.get(cfg, 'data.rows') - eval_size}")
        print(f"[dry-run] packing   : {'on' if packing else 'off'}, block <= {max_seq_length} tokens")
        print(f"[dry-run] output    : {data_dir}")
        prompts = qc.read_jsonl(prompts_path)
        if not prompts:
            _fail(f"{prompts_path}: no eval prompts")
        for idx, prompt in enumerate(prompts):
            if not isinstance(prompt.get("prompt"), str) or not prompt["prompt"].strip():
                _fail(f"{prompts_path}: prompt {idx} has no non-empty 'prompt' field")
        print(f"[dry-run] eval prompts: {len(prompts)}")
        print("[dry-run] PENDING on the GPU box: download the pinned revision, "
              "tokenise, pack, write Arrow shards")
        print("[dry-run] OK — config, paths and fixture shape are valid")
        qc.assert_no_ml_imports("prepare_data")
        return 0

    # ------------------------------------------------------------------
    # real run
    # ------------------------------------------------------------------
    if manifest_path.exists() and not args.force:
        _fail(f"{manifest_path} already exists; pass --force to rebuild")

    try:
        import datasets
        import transformers
        import tokenizers
        from datasets import Dataset, load_dataset
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover - only on the GPU box
        _fail(
            f"missing dependency: {exc.name}. Install requirements.txt on the GPU box; "
            "this script intentionally does not import ML packages during --dry-run."
        )

    started = time.time()
    data_dir.mkdir(parents=True, exist_ok=True)

    # ---- load raw rows
    if args.input_jsonl:
        source_desc = {"kind": "jsonl", "path": str(qc.resolve(args.input_jsonl))}
        raw_rows = qc.read_jsonl(args.input_jsonl)
    else:
        dataset_id = qc.get(cfg, "data.dataset")
        revision = qc.get(cfg, "data.revision")
        split = qc.get(cfg, "data.split")
        source_desc = {"kind": "hub", "id": dataset_id, "revision": revision, "split": split}
        print(f"[data] loading {dataset_id}@{revision[:12]} split={split}")
        ds = load_dataset(dataset_id, split=split, revision=revision)
        raw_rows = list(ds)

    stats = qc.validate_alpaca_rows(raw_rows, str(source_desc))
    print(f"[data] {stats['rows']} raw rows, licence {qc.get(cfg, 'data.license')}")

    # ---- deterministic shuffle and split
    n = len(raw_rows)
    if eval_size >= n:
        _fail(f"data.eval_size ({eval_size}) must be smaller than the dataset ({n} rows)")
    order = list(range(n))
    random.Random(seed).shuffle(order)
    eval_indices = order[:eval_size]
    train_indices = order[eval_size:]
    if max_samples is not None:
        train_indices = train_indices[:max_samples]
    print(f"[data] eval rows {len(eval_indices)}, train rows {len(train_indices)} "
          f"(seed {seed})")

    # ---- tokenizer
    model_name = qc.get(cfg, "model.name")
    tok_rev = qc.get(cfg, "model.tokenizer_revision") or qc.get(cfg, "model.revision")
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=tok_rev)
    chat_template = tokenizer.chat_template or ""
    if isinstance(chat_template, dict):
        chat_template = chat_template.get("default") or next(iter(chat_template.values()), "")
    if not isinstance(chat_template, str) or not chat_template:
        _fail(f"{model_name} has no chat template; this recipe requires a chat-format model")
    print(f"[data] tokenizer {type(tokenizer).__name__}, eos={tokenizer.eos_token!r}, "
          f"chat template sha256 {qc.sha256_text(chat_template)[:16]}...")

    def build(indices: list[int], name: str):
        kept: list[tuple[list[int], list[int]]] = []
        dropped = 0
        lengths: list[int] = []
        prompt_lengths: list[int] = []
        no_eos_tail = 0
        for count, idx in enumerate(indices, 1):
            ids, labels, info = tokenise_one(tokenizer, raw_rows[idx], max_seq_length)
            if info["dropped"]:
                dropped += 1
            else:
                kept.append((ids, labels))
                lengths.append(info["length"])
                prompt_lengths.append(info["prompt_length"])
                if not info["ends_with_eos_in_last_two"]:
                    no_eos_tail += 1
            if count % 5000 == 0:
                print(f"[data] {name}: tokenised {count}/{len(indices)}")
        if not kept:
            _fail(f"{name}: every example was dropped; check max_seq_length")

        rows = pack_examples(kept, max_seq_length) if packing else kept
        if not rows:
            _fail(f"{name}: nothing to write")

        # One list per row. With packing on, a row is a block; with packing off, a
        # row is one example -- a single flat array would destroy the row
        # boundaries. Plain Python lists keep the Arrow conversion unambiguous.
        ids_rows = [list(map(int, ids)) for ids, _ in rows]
        label_rows = [list(map(int, labels)) for _, labels in rows]
        tokens_total = sum(len(row) for row in ids_rows)
        label_tokens_total = sum(1 for row in label_rows for token in row if token != -100)
        lengths_sorted = sorted(lengths)
        p95_index = max(0, int(round(0.95 * (len(lengths_sorted) - 1)))) if lengths_sorted else 0
        summary = {
            "rows_in": len(indices),
            "rows_kept": len(kept),
            "rows_dropped_too_long": dropped,
            "rows_after_packing": len(rows),
            "tokens_total": tokens_total,
            "tokens_mean_per_example": round(sum(lengths) / len(lengths), 2) if lengths else 0.0,
            "tokens_p95_per_example": lengths_sorted[p95_index] if lengths_sorted else 0,
            "tokens_p95_method": "nearest rank over per-example lengths",
            "prompt_tokens_mean": round(sum(prompt_lengths) / len(prompt_lengths), 2)
            if prompt_lengths else 0.0,
            "label_tokens_total": label_tokens_total,
            "label_token_fraction": round(label_tokens_total / tokens_total, 6)
            if tokens_total else 0.0,
            "examples_without_eos_in_last_two_tokens": no_eos_tail,
            "max_block_length": max_seq_length,
            "packing": packing,
        }
        dataset = Dataset.from_dict(
            {
                "input_ids": ids_rows,
                "labels": label_rows,
                "attention_mask": [[1] * len(row) for row in ids_rows],
            }
        )
        target = data_dir / name
        if target.exists():
            shutil.rmtree(target)
        dataset.save_to_disk(str(target))
        print(f"[data] {name}: {summary['rows_after_packing']} rows, "
              f"{summary['tokens_total']:,} tokens -> {target}")
        return summary, target

    train_summary, train_path = build(train_indices, "train")
    eval_summary, eval_path = build(eval_indices, "eval")

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": source_desc,
        "dataset_license": qc.get(cfg, "data.license"),
        "rows_declared_in_config": qc.get(cfg, "data.rows"),
        "raw_stats": stats,
        "seed": seed,
        "eval_size": eval_size,
        "max_samples": max_samples,
        "shuffle": "random.Random(seed).shuffle over range(len(dataset))",
        "eval_row_indices_first10": eval_indices[:10],
        "eval_row_indices_sha256": qc.sha256_text(",".join(str(i) for i in eval_indices)),
        "conversation": {
            "builder": "alpaca_to_messages",
            "user_turn": "instruction, then a blank line and input when input is non-empty",
            "assistant_turn": "output",
            "chat_template_sha256": qc.sha256_text(chat_template),
            "chat_template_first80": chat_template[:80],
            "eos_token": tokenizer.eos_token,
            "eos_token_id": tokenizer.eos_token_id,
            "pad_token": tokenizer.pad_token,
        },
        "label_mask": "prompt tokens set to -100; assistant turn and trailing eos kept",
        "tokenizer": {
            "class": type(tokenizer).__name__,
            "name": model_name,
            "revision": tok_rev,
            "vocab_size": tokenizer.vocab_size,
        },
        "train": train_summary,
        "eval": eval_summary,
        "datasets": {"train_dir": str(train_path), "eval_dir": str(eval_path)},
        "versions": _versions(transformers, datasets, tokenizers),
        "wall_seconds": round(time.time() - started, 1),
    }
    qc.write_json(manifest_path, manifest)
    print(f"[data] manifest -> {manifest_path}")
    print(f"[data] done in {manifest['wall_seconds']} s")
    return 0


def _versions(transformers_mod, datasets_mod, tokenizers_mod) -> dict:
    from importlib.metadata import PackageNotFoundError, version

    def v(name: str):
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    return {
        "python": sys.version.split()[0],
        "transformers": getattr(transformers_mod, "__version__", v("transformers")),
        "datasets": getattr(datasets_mod, "__version__", v("datasets")),
        "tokenizers": getattr(tokenizers_mod, "__version__", v("tokenizers")),
        "huggingface_hub": v("huggingface_hub"),
        "numpy": v("numpy"),
        "pyarrow": v("pyarrow"),
    }


if __name__ == "__main__":
    raise SystemExit(main())
