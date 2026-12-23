#!/usr/bin/env python3
"""Held-out evaluation and the measurement pass for the QLoRA run.

Two independent readings of memory are taken:

* ``torch.cuda.max_memory_allocated`` / ``max_memory_reserved`` -- exact for
  this process, reset before each phase;
* a background ``nvidia-smi`` sampler -- includes the CUDA context and any
  other process, but samples at a fixed interval rather than catching every
  transient peak.

It reports held-out cross-entropy (``eval_loss``) and the derived perplexity,
greedy generation throughput on the prompts in ``fixtures/eval_prompts.jsonl``,
and consolidates everything with ``train_summary.json`` into ``results.json``
plus a ready-to-paste RESULTS.md row.

``--dry-run`` validates config, the adapter directory, the eval set shape and
the prompt file without importing torch.

Command on the GPU box
----------------------
    python eval_and_measure.py --config config.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import qlora_common as qc
from train_qlora import GpuSampler, check_dataset_dir, _fail


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(qc.DEFAULT_CONFIG))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run-dir", default=None, help="run directory (default: run.output_dir)")
    parser.add_argument("--data-dir", default=None, help="prepared data directory")
    parser.add_argument("--adapter-dir", default=None, help="adapter directory (default: <run>/adapter)")
    return parser


def _dirs(cfg: dict, args) -> tuple[Path, Path, Path]:
    run_dir = qc.resolve(args.run_dir) if args.run_dir else qc.resolve(qc.get(cfg, "run.output_dir"))
    data_dir = qc.resolve(args.data_dir) if args.data_dir else run_dir / "data"
    adapter_dir = qc.resolve(args.adapter_dir) if args.adapter_dir else run_dir / "adapter"
    return run_dir, data_dir, adapter_dir


def _load_prompts(cfg: dict) -> list[dict]:
    path = qc.resolve(qc.get(cfg, "eval.prompts_file"))
    prompts = qc.read_jsonl(path)
    if not prompts:
        raise qc.ConfigError(f"{path}: no prompts")
    for idx, row in enumerate(prompts):
        if not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
            raise qc.ConfigError(f"{path}: prompt {idx} has no non-empty 'prompt' field")
    return prompts


def dry_run(cfg: dict, args) -> int:
    run_dir, data_dir, adapter_dir = _dirs(cfg, args)
    qc.dry_run_banner("eval_and_measure", cfg)
    print(f"[dry-run] run dir   : {run_dir}")
    print(f"[dry-run] adapter   : {adapter_dir} "
          f"({'present' if adapter_dir.is_dir() else 'PENDING — produced by train_qlora.py'})")
    prompts = _load_prompts(cfg)
    print(f"[dry-run] prompts   : {len(prompts)} from {qc.get(cfg, 'eval.prompts_file')}")
    print(f"[dry-run] generation: greedy={qc.get(cfg, 'eval.temperature') == 0}, "
          f"max_new_tokens={qc.get(cfg, 'eval.max_new_tokens')}")
    try:
        shape = check_dataset_dir(data_dir / "eval")
    except qc.ConfigError as exc:
        print(f"[dry-run] eval set  : PENDING — {exc}")
    else:
        print(f"[dry-run] eval set  : {shape['rows']} rows, columns {shape['columns']}")
    summary = qc.read_json(run_dir / "train_summary.json")
    print(f"[dry-run] train summary: "
          f"{'present' if summary else 'PENDING — results will show — for untrained fields'}")
    print("[dry-run] measures  : peak VRAM (torch allocated + nvidia-smi), eval loss, "
          "generation tokens/s, wall time")
    print("[dry-run] OK — config and paths are valid")
    qc.assert_no_ml_imports("eval_and_measure")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = qc.load_config(args.config)
    errors, warnings = qc.validate_config(cfg)
    for warning in warnings:
        print(f"[warn] {warning}")
    if errors:
        for error in errors:
            print(f"[error] {error}", file=sys.stderr)
        _fail(f"config has {len(errors)} error(s)")

    if args.dry_run:
        return dry_run(cfg, args)

    run_dir, data_dir, adapter_dir = _dirs(cfg, args)
    if not adapter_dir.is_dir():
        _fail(f"adapter directory not found: {adapter_dir}; run train_qlora.py first")
    prompts = _load_prompts(cfg)
    eval_shape = check_dataset_dir(data_dir / "eval")

    try:
        import torch
        from datasets import load_from_disk
        from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments
        from unsloth import FastLanguageModel
    except ImportError as exc:  # pragma: no cover - only on the GPU box
        _fail(f"missing dependency: {exc.name}. Install requirements.txt on the GPU box.")

    seq_len = qc.get(cfg, "model.max_seq_length")
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16,
             "float32": torch.float32, "auto": None}[qc.get(cfg, "model.dtype")]

    started = time.time()
    load_started = time.perf_counter()
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(adapter_dir),
        max_seq_length=seq_len,
        dtype=dtype,
        load_in_4bit=bool(qc.get(cfg, "model.load_in_4bit")),
    )
    load_seconds = time.perf_counter() - load_started
    print(f"[eval] adapter loaded in {load_seconds:.1f} s")

    sampler = GpuSampler(interval_s=0.5)
    sampler.start()

    # ---- held-out cross-entropy
    eval_ds = load_from_disk(str(data_dir / "eval"))
    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=None, padding=False,
                                      label_pad_token_id=-100)
    eval_args = TrainingArguments(
        output_dir=str(run_dir / "eval"),
        per_device_eval_batch_size=1,
        bf16=bool(qc.get(cfg, "training.bf16")),
        fp16=bool(qc.get(cfg, "training.fp16")),
        report_to="none",
        remove_unused_columns=False,
        seed=qc.get(cfg, "run.seed"),
    )
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    eval_started = time.perf_counter()
    trainer = Trainer(
        model=model,
        args=eval_args,
        eval_dataset=eval_ds,
        data_collator=collator,
        processing_class=tokenizer,
    )
    eval_metrics = trainer.evaluate()
    eval_seconds = time.perf_counter() - eval_started
    torch.cuda.synchronize()
    eval_peak_allocated = int(torch.cuda.max_memory_allocated())
    eval_peak_reserved = int(torch.cuda.max_memory_reserved())
    eval_loss = eval_metrics.get("eval_loss")
    print(f"[eval] eval_loss {eval_loss} on {eval_shape['rows']} held-out rows "
          f"in {eval_seconds:.1f} s")
    del trainer

    # ---- greedy generation throughput
    # Switch to the inference path only after the held-out loss pass, so the
    # evaluation runs on the same model state that training produced.
    FastLanguageModel.for_inference(model)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    generations = []
    gen_started = time.perf_counter()
    total_prompt_tokens = 0
    total_new_tokens = 0
    temperature = float(qc.get(cfg, "eval.temperature"))
    do_sample = temperature > 0
    for row in prompts:
        messages = [{"role": "user", "content": row["prompt"]}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer([text], return_tensors="pt").to(model.device)
        prompt_tokens = int(inputs["input_ids"].shape[1])
        torch.cuda.synchronize()
        tick = time.perf_counter()
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=int(qc.get(cfg, "eval.max_new_tokens")),
                do_sample=do_sample,
                temperature=temperature if do_sample else None,
                top_p=0.95 if do_sample else None,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id,
            )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - tick
        new_ids = output[0, prompt_tokens:]
        new_tokens = int(new_ids.shape[0])
        decoded = tokenizer.decode(new_ids, skip_special_tokens=True)
        total_prompt_tokens += prompt_tokens
        total_new_tokens += new_tokens
        generations.append({
            "id": row.get("id"),
            "prompt": row["prompt"],
            "prompt_tokens": prompt_tokens,
            "new_tokens": new_tokens,
            "seconds": round(elapsed, 3),
            "tokens_per_second": round(new_tokens / elapsed, 1) if elapsed else None,
            "text": decoded,
        })
        print(f"[eval] generated {new_tokens} tokens in {elapsed:.2f} s "
              f"({new_tokens / elapsed:.1f} tok/s) for {row.get('id')}")
    gen_seconds = time.perf_counter() - gen_started
    torch.cuda.synchronize()
    gen_peak_allocated = int(torch.cuda.max_memory_allocated())
    gen_peak_reserved = int(torch.cuda.max_memory_reserved())
    sampler.stop()

    peak_allocated = max(eval_peak_allocated, gen_peak_allocated)
    peak_reserved = max(eval_peak_reserved, gen_peak_reserved)

    print(f"[eval] peak VRAM {peak_allocated / 1e9:.2f} GB allocated; "
          f"nvidia-smi peak {sampler.peak_used_mib} MiB")

    train = qc.read_json(run_dir / "train_summary.json", {}) or {}
    result = consolidate(cfg, train, eval_metrics, {
        "eval_seconds": round(eval_seconds, 2),
        "eval_peak_vram_allocated_bytes": eval_peak_allocated,
        "eval_peak_vram_reserved_bytes": eval_peak_reserved,
        "generation_seconds": round(gen_seconds, 2),
        "generation_peak_vram_allocated_bytes": gen_peak_allocated,
        "generation_peak_vram_reserved_bytes": gen_peak_reserved,
        "generation_prompt_tokens_total": total_prompt_tokens,
        "generation_new_tokens_total": total_new_tokens,
        "generation_tokens_per_second": round(total_new_tokens / gen_seconds, 1)
        if gen_seconds else None,
        "nvidia_smi_peak_used_mib": sampler.peak_used_mib,
        "nvidia_smi_peak_util_pct": sampler.peak_util_pct,
        "load_seconds": round(load_seconds, 2),
    }, eval_shape, prompts)

    results_path = run_dir / "results.json"
    qc.write_json(results_path, result)
    qc.write_json(run_dir / "eval_generations.json", generations)
    print(f"[eval] results -> {results_path}")
    print(f"[eval] generations -> {run_dir / 'eval_generations.json'}")

    header, row = results_row(result)
    row_path = run_dir / "results_row.md"
    row_path.write_text(header + "\n" + row + "\n", encoding="utf-8")
    print("\nPaste into RESULTS.md:\n")
    print(header)
    print(row)
    return 0


def _dash(value, digits: int | None = None) -> str:
    if value is None:
        return "—"
    if isinstance(value, float) and digits is not None:
        return f"{value:.{digits}f}"
    return str(value)


def consolidate(cfg: dict, train: dict, eval_metrics: dict, eval_measures: dict,
                eval_shape: dict, prompts: list[dict]) -> dict:
    env = train.get("env", {})
    gpu = train.get("gpu", {})
    m = train.get("measurements", {})
    eval_loss = eval_metrics.get("eval_loss")
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_id": train.get("run_id") or qc.get(cfg, "run.id"),
        "provenance": {
            "config": train.get("config_path") or str(qc.resolve("config.yaml")),
            "train_summary_present": bool(train),
            "adapter_dir": train.get("artifacts", {}).get("adapter_dir"),
        },
        "hardware": {
            "gpu": gpu.get("name"),
            "capability": gpu.get("capability"),
            "total_vram_gb": gpu.get("total_vram_gb"),
            "driver": gpu.get("nvidia_smi_driver"),
            "cuda": env.get("torch_cuda"),
        },
        "versions": env,
        "model": {
            "name": qc.get(cfg, "model.name"),
            "revision": qc.get(cfg, "model.revision"),
            "license": qc.get(cfg, "model.license"),
            "params": qc.get(cfg, "model.params"),
            "trainable_params": train.get("model", {}).get("trainable_params"),
            "lora_r": qc.get(cfg, "lora.r"),
            "lora_alpha": qc.get(cfg, "lora.alpha"),
            "max_seq_length": qc.get(cfg, "model.max_seq_length"),
        },
        "training": train.get("training", {}),
        "measurements": {
            "peak_vram_allocated_gb": round(max(
                m.get("peak_vram_allocated_bytes") or 0, eval_measures["eval_peak_vram_allocated_bytes"]
            ) / 1e9, 2),
            "peak_vram_reserved_gb": round(max(
                m.get("peak_vram_reserved_bytes") or 0, eval_measures["eval_peak_vram_reserved_bytes"]
            ) / 1e9, 2),
            "train_wall_seconds": m.get("wall_train_seconds"),
            "eval_wall_seconds": eval_measures["eval_seconds"],
            "generation_wall_seconds": eval_measures["generation_seconds"],
            "train_tokens_per_second": m.get("tokens_per_second"),
            "train_tokens_seen": train.get("training", {}).get("tokens_seen"),
            "generation_tokens_per_second": eval_measures["generation_tokens_per_second"],
            "generation_new_tokens_total": eval_measures["generation_new_tokens_total"],
            "nvidia_smi_peak_used_mib": eval_measures["nvidia_smi_peak_used_mib"],
            "nvidia_smi_peak_util_pct": eval_measures["nvidia_smi_peak_util_pct"],
        },
        "loss": {
            "final_train_loss": train.get("loss", {}).get("final_logged_loss"),
            "mean_train_loss": train.get("loss", {}).get("mean_train_loss"),
            "train_curve": train.get("loss", {}).get("curve"),
            "eval_loss": eval_loss,
            "eval_perplexity": math.exp(eval_loss) if isinstance(eval_loss, (int, float)) else None,
            "eval_rows": eval_shape["rows"],
        },
        "generation": {
            "prompts": len(prompts),
            "temperature": qc.get(cfg, "eval.temperature"),
            "max_new_tokens": qc.get(cfg, "eval.max_new_tokens"),
            "note": "tokens/s counts decoded tokens per prompt and includes prefill",
        },
    }


def results_row(result: dict) -> tuple[str, str]:
    header = (
        "| run id | date | card | driver | CUDA | torch | unsloth | model | rank | seq len | "
        "batch | grad-accum | peak VRAM | wall time | final loss | eval loss |"
    )
    sep = (
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
    )
    m = result["measurements"]
    hw = result["hardware"]
    v = result["versions"]
    model = result["model"]
    loss = result["loss"]
    row = "| " + " | ".join([
        _dash(result.get("run_id")),
        _dash((result.get("created_utc") or "")[:10]),
        _dash(hw.get("gpu")),
        _dash(hw.get("driver")),
        _dash(hw.get("cuda")),
        _dash(v.get("torch")),
        _dash(v.get("unsloth")),
        _dash(model.get("name")),
        _dash(model.get("lora_r")),
        _dash(model.get("max_seq_length")),
        _dash(result["training"].get("per_device_train_batch_size")),
        _dash(result["training"].get("gradient_accumulation_steps")),
        f"{_dash(m.get('peak_vram_allocated_gb'), 2)} GB" if m.get("peak_vram_allocated_gb") else "—",
        f"{_dash(m.get('train_wall_seconds'), 1)} s" if m.get("train_wall_seconds") else "—",
        _dash(loss.get("final_train_loss"), 4),
        _dash(loss.get("eval_loss"), 4),
    ]) + " |"
    return header + "\n" + sep, row


if __name__ == "__main__":
    raise SystemExit(main())
