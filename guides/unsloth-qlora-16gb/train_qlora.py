#!/usr/bin/env python3
"""QLoRA fine-tune of a 7-8B instruct model with Unsloth on one 16 GB GPU.

Reads the tokenised, label-masked dataset written by ``prepare_data.py``, loads
the pinned checkpoint in 4-bit, attaches a LoRA adapter, trains with bf16 and
8-bit AdamW, then writes ``<run>/adapter`` and ``<run>/train_summary.json``.

What ``train_summary.json`` records that RESULTS.md needs
--------------------------------------------------------
peak VRAM from ``torch.cuda.max_memory_allocated`` / ``reserved`` and from a
background ``nvidia-smi`` sampler, wall time, tokens seen, tokens/s, final and
mean training loss, the logged loss curve, and every version string that the
run actually resolved (driver, CUDA, torch, triton, unsloth, transformers, trl,
bitsandbytes, peft, datasets, accelerate, Python).

``--dry-run`` validates the config and the prepared dataset's shape without
importing torch. It exits 0 on a machine with no CUDA and no ML wheels.

Command on the GPU box
----------------------
    python train_qlora.py --config config.yaml
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import qlora_common as qc

REQUIRED_COLUMNS = ("input_ids", "labels", "attention_mask")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(qc.DEFAULT_CONFIG))
    parser.add_argument("--dry-run", action="store_true",
                        help="validate config and prepared dataset without importing torch")
    parser.add_argument("--data-dir", default=None,
                        help="prepared data directory (default: <run>/data)")
    parser.add_argument("--output-dir", default=None,
                        help="run directory (default: run.output_dir)")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="override training.max_steps for a smoke run")
    parser.add_argument("--seed", type=int, default=None, help="override run.seed")
    parser.add_argument("--max-seq-length", type=int, default=None,
                        help="override model.max_seq_length; the prepared data must have "
                             "been built at the same block length (prepare_data.py has the "
                             "same flag)")
    parser.add_argument("--gradient-checkpointing", default=None,
                        choices=("unsloth", "true", "false"),
                        help="override lora.gradient_checkpointing: 'unsloth' = offloaded "
                             "checkpointer, 'true' = standard (inputs stay on the card), "
                             "'false' = off")
    return parser


def apply_overrides(cfg: dict, args) -> None:
    """Fold CLI overrides into the config before validation.

    The A/B in the paper (offloaded vs standard checkpointing, chunked vs
    unchunked loss) is otherwise not runnable against the shipped scripts.
    """
    if args.max_seq_length is not None:
        qc.set_value(cfg, "model.max_seq_length", args.max_seq_length)
    if args.gradient_checkpointing is not None:
        value = {"unsloth": "unsloth", "true": True, "false": False}[args.gradient_checkpointing]
        qc.set_value(cfg, "lora.gradient_checkpointing", value)


def _fail(msg: str) -> "None":
    print(f"error: {msg}", file=sys.stderr)
    raise SystemExit(2)


def _dirs(cfg: dict, args) -> tuple[Path, Path]:
    run_dir = qc.resolve(args.output_dir) if args.output_dir else qc.resolve(qc.get(cfg, "run.output_dir"))
    if args.data_dir:
        data_dir = qc.resolve(args.data_dir)
    else:
        data_dir = run_dir / "data"
    return run_dir, data_dir


def _run_id(cfg: dict, run_dir: Path) -> str:
    """Arm identity for the run record.

    A/B arms share ``run.id`` in ``config.yaml``; only their ``--output-dir``
    differs. A constant id would make every arm's summary claim to be the
    shipped run, so the record is named after the directory that holds it.
    That name equals ``run.id`` for the default ``run.output_dir``.
    """
    return run_dir.name or qc.get(cfg, "run.id")


def nvidia_smi(query: str) -> str | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=False,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return None
    text = out.stdout.strip()
    return text if out.returncode == 0 and text else None


class GpuSampler(threading.Thread):
    """Sample nvidia-smi memory.used / utilization.gpu while training runs.

    torch's allocator peak is exact for this process; nvidia-smi also counts
    other processes and the driver context, and samples at a fixed interval, so
    it is a second, independent reading rather than a replacement.
    """

    def __init__(self, interval_s: float = 0.5):
        super().__init__(daemon=True)
        self.interval_s = interval_s
        self._stop = threading.Event()
        self.peak_used_mib: int | None = None
        self.peak_util_pct: int | None = None
        self.samples = 0

    def run(self) -> None:  # pragma: no cover - needs a GPU
        while not self._stop.is_set():
            raw = nvidia_smi("memory.used,utilization.gpu")
            if raw:
                try:
                    used, util = [int(x.strip()) for x in raw.splitlines()[0].split(",")]
                except (ValueError, IndexError):
                    pass
                else:
                    self.samples += 1
                    self.peak_used_mib = used if self.peak_used_mib is None else max(self.peak_used_mib, used)
                    self.peak_util_pct = util if self.peak_util_pct is None else max(self.peak_util_pct, util)
            self._stop.wait(self.interval_s)

    def stop(self) -> None:
        self._stop.set()
        self.join(timeout=5)


def _safe(fn):
    try:
        return fn()
    except Exception:
        return None


def capture_env(torch) -> dict:
    """Version strings resolved by this interpreter, not asserted in advance."""
    from importlib.metadata import PackageNotFoundError, version

    def v(*names: str):
        for name in names:
            try:
                return version(name)
            except PackageNotFoundError:
                continue
        return None

    env = {
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "torch": getattr(torch, "__version__", None),
        "torch_cuda": getattr(torch.version, "cuda", None),
        "torch_cudnn": _safe(lambda: torch.backends.cudnn.version()),
        "triton": v("triton", "pytorch-triton"),
        "unsloth": v("unsloth"),
        "unsloth_zoo": v("unsloth_zoo"),
        "transformers": v("transformers"),
        "trl": v("trl"),
        "datasets": v("datasets"),
        "bitsandbytes": v("bitsandbytes"),
        "peft": v("peft"),
        "accelerate": v("accelerate"),
        "tokenizers": v("tokenizers"),
        "huggingface_hub": v("huggingface_hub"),
        "numpy": v("numpy"),
    }
    return env


def capture_gpu(torch) -> dict:
    if not torch.cuda.is_available():
        return {"available": False}
    props = torch.cuda.get_device_properties(0)
    capability = torch.cuda.get_device_capability(0)
    try:
        arch_list = torch.cuda.get_arch_list()
    except Exception:
        arch_list = None
    try:
        cudnn_version = torch.backends.cudnn.version()
    except Exception:
        cudnn_version = None
    driver = nvidia_smi("driver_version")
    return {
        "available": True,
        "name": torch.cuda.get_device_name(0),
        "capability": f"{capability[0]}.{capability[1]}",
        "total_vram_gb": round(props.total_memory / 1e9, 2),
        "multi_processor_count": getattr(props, "multi_processor_count", None),
        "cudnn": cudnn_version,
        "torch_arch_list": arch_list,
        "nvidia_smi_gpu": nvidia_smi("name,driver_version,memory.total"),
        "nvidia_smi_driver": driver.splitlines()[0] if driver else None,
    }


def check_dataset_dir(root: Path) -> dict:
    """Validate a save_to_disk() directory using its JSON sidecars only."""
    info_path = root / "dataset_info.json"
    state_path = root / "state.json"
    if not info_path.is_file():
        raise qc.ConfigError(f"{info_path} missing: run prepare_data.py first")
    if not state_path.is_file():
        raise qc.ConfigError(f"{state_path} missing: the dataset directory is incomplete")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    features = info.get("features") or {}
    missing = [c for c in REQUIRED_COLUMNS if c not in features]
    if missing:
        raise qc.ConfigError(f"{root}: missing columns {missing}; found {sorted(features)}")
    num_rows = None
    splits = info.get("splits") or {}
    if isinstance(splits, dict) and splits:
        first = next(iter(splits.values()))
        num_rows = first.get("num_examples")
    if num_rows is None:
        num_rows = info.get("num_rows")
    if not isinstance(num_rows, int) or num_rows < 1:
        raise qc.ConfigError(f"{root}: could not read a positive row count from dataset_info.json")
    return {"path": str(root), "rows": num_rows, "columns": sorted(features),
            "features": features}


def dry_run(cfg: dict, args) -> int:
    run_dir, data_dir = _dirs(cfg, args)
    qc.dry_run_banner("train_qlora", cfg)
    print(f"[dry-run] run dir   : {run_dir}")
    print(f"[dry-run] record id : {_run_id(cfg, run_dir)}")
    print(f"[dry-run] data dir  : {data_dir}")
    print(f"[dry-run] batch     : {qc.get(cfg, 'training.per_device_train_batch_size')} x grad-accum "
          f"{qc.get(cfg, 'training.gradient_accumulation_steps')} "
          f"= {qc.get(cfg, 'training.per_device_train_batch_size') * qc.get(cfg, 'training.gradient_accumulation_steps')} sequences/step")
    print(f"[dry-run] schedule  : {qc.get(cfg, 'training.lr_scheduler_type')}, "
          f"lr {qc.get(cfg, 'training.learning_rate')}, warmup {qc.get(cfg, 'training.warmup_ratio')}, "
          f"{qc.get(cfg, 'training.num_train_epochs')} epoch(s)")
    print(f"[dry-run] precision : bf16={qc.get(cfg, 'training.bf16')} fp16={qc.get(cfg, 'training.fp16')}, "
          f"optim={qc.get(cfg, 'training.optim')}")
    print(f"[dry-run] checkpointing: {qc.get(cfg, 'lora.gradient_checkpointing')}")

    manifest_path = data_dir / "manifest.json"
    manifest = qc.read_json(manifest_path)
    if manifest is None:
        print("[dry-run] PENDING: no prepared dataset at this path.")
        print(f"[dry-run]   produce it on the GPU box with: python prepare_data.py --config {args.config}")
        print("[dry-run]   (this is a prerequisite, not a config error)")
    else:
        checks = []
        checks.append(("manifest max_block_length",
                       manifest.get("train", {}).get("max_block_length"),
                       qc.get(cfg, "model.max_seq_length")))
        checks.append(("manifest packing",
                       manifest.get("train", {}).get("packing"),
                       qc.get(cfg, "data.packing")))
        for label, found, expected in checks:
            mark = "ok" if found == expected else "MISMATCH"
            print(f"[dry-run] {label}: {found!r} vs config {expected!r} [{mark}]")
            if found != expected:
                _fail(f"{label} disagrees with config.yaml; re-run prepare_data.py")
        for name in ("train", "eval"):
            try:
                shape = check_dataset_dir(data_dir / name)
            except qc.ConfigError as exc:
                _fail(str(exc))
            print(f"[dry-run] {name}: {shape['rows']} rows, columns {shape['columns']}")
        print(f"[dry-run] tokens    : train {manifest['train']['tokens_total']:,}, "
              f"label tokens {manifest['train']['label_tokens_total']:,} "
              f"({manifest['train']['label_token_fraction']:.1%})")
        print(f"[dry-run] eval rows : {manifest['eval']['rows_after_packing']}")
        print(f"[dry-run] template  : sha256 {manifest['conversation']['chat_template_sha256'][:16]}...")

    print("[dry-run] steps     : (unknown until the dataset exists) "
          "= ceil(train_rows / (batch*accum)) * epochs")
    print("[dry-run] PENDING on the GPU box: download weights, load in 4-bit, train")
    print("[dry-run] OK — config and paths are valid")
    qc.assert_no_ml_imports("train_qlora")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = qc.load_config(args.config)
    apply_overrides(cfg, args)
    errors, warnings = qc.validate_config(cfg)
    for warning in warnings:
        print(f"[warn] {warning}")
    if errors:
        for error in errors:
            print(f"[error] {error}", file=sys.stderr)
        _fail(f"config has {len(errors)} error(s)")

    if args.dry_run:
        return dry_run(cfg, args)

    run_dir, data_dir = _dirs(cfg, args)
    run_id = _run_id(cfg, run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = run_dir / "adapter"
    summary_path = run_dir / "train_summary.json"
    failure_path = run_dir / "train_failure.json"
    if failure_path.exists():
        failure_path.unlink()

    try:
        import torch
        from datasets import load_from_disk
        from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed
        from unsloth import FastLanguageModel
    except ImportError as exc:  # pragma: no cover - only on the GPU box
        _fail(f"missing dependency: {exc.name}. Install requirements.txt on the GPU box.")

    seed = args.seed if args.seed is not None else qc.get(cfg, "run.seed")
    seq_len = qc.get(cfg, "model.max_seq_length")
    started = time.time()

    print(f"[run] torch {torch.__version__} cuda {torch.version.cuda}")
    gpu = capture_gpu(torch)
    if gpu.get("available"):
        print(f"[run] GPU {gpu['name']} cc {gpu['capability']} "
              f"{gpu['total_vram_gb']} GB")
        if gpu["capability"] != "12.0":
            print(f"[warn] this recipe targets sm_120 (12.0); found {gpu['capability']}. "
                  "Results are only comparable on the same architecture.")
    else:
        _fail("torch reports no CUDA device; this entry point needs the GPU box")

    shape = {}
    for name in ("train", "eval"):
        shape[name] = check_dataset_dir(data_dir / name)
        print(f"[run] {name}: {shape[name]['rows']} rows")
    manifest = qc.read_json(data_dir / "manifest.json", {}) or {}
    if manifest:
        prepared_len = (manifest.get("train") or {}).get("max_block_length")
        prepared_packing = (manifest.get("train") or {}).get("packing")
        if prepared_len != seq_len:
            _fail(f"prepared data uses max_block_length {prepared_len!r} but config says "
                  f"{seq_len!r}; re-run prepare_data.py")
        if prepared_packing != qc.get(cfg, "data.packing"):
            _fail("prepared data packing policy disagrees with config; re-run prepare_data.py")

    set_seed(seed)
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16,
             "float32": torch.float32, "auto": None}[qc.get(cfg, "model.dtype")]

    load_started = time.perf_counter()
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=qc.get(cfg, "model.name"),
        revision=qc.get(cfg, "model.revision"),
        tokenizer_revision=qc.get(cfg, "model.tokenizer_revision") or qc.get(cfg, "model.revision"),
        max_seq_length=seq_len,
        dtype=dtype,
        load_in_4bit=bool(qc.get(cfg, "model.load_in_4bit")),
    )
    load_seconds = time.perf_counter() - load_started
    print(f"[run] loaded in {load_seconds:.1f} s")

    model = FastLanguageModel.get_peft_model(
        model,
        r=qc.get(cfg, "lora.r"),
        target_modules=qc.get(cfg, "lora.target_modules"),
        lora_alpha=qc.get(cfg, "lora.alpha"),
        lora_dropout=qc.get(cfg, "lora.dropout"),
        bias=qc.get(cfg, "lora.bias"),
        use_gradient_checkpointing=qc.get(cfg, "lora.gradient_checkpointing"),
        random_state=seed,
        use_rslora=bool(qc.get(cfg, "lora.use_rslora")),
        loftq_config=None,
    )
    model.config.use_cache = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[run] trainable params {trainable:,} ({trainable / total_params:.2%} of {total_params:,})")

    train_ds = load_from_disk(str(data_dir / "train"))
    eval_ds = load_from_disk(str(data_dir / "eval"))
    missing = [c for c in REQUIRED_COLUMNS if c not in train_ds.column_names]
    if missing:
        _fail(f"prepared train set missing columns {missing}")

    batch = qc.get(cfg, "training.per_device_train_batch_size")
    accum = qc.get(cfg, "training.gradient_accumulation_steps")
    training_args = TrainingArguments(
        output_dir=str(run_dir / "trainer"),
        per_device_train_batch_size=batch,
        gradient_accumulation_steps=accum,
        num_train_epochs=qc.get(cfg, "training.num_train_epochs"),
        max_steps=args.max_steps if args.max_steps is not None else -1,
        learning_rate=qc.get(cfg, "training.learning_rate"),
        lr_scheduler_type=qc.get(cfg, "training.lr_scheduler_type"),
        warmup_ratio=qc.get(cfg, "training.warmup_ratio"),
        weight_decay=qc.get(cfg, "training.weight_decay"),
        max_grad_norm=qc.get(cfg, "training.max_grad_norm"),
        optim=qc.get(cfg, "training.optim"),
        logging_steps=qc.get(cfg, "training.logging_steps"),
        logging_first_step=True,
        save_strategy="no",
        eval_strategy="no",
        report_to="none",
        bf16=bool(qc.get(cfg, "training.bf16")),
        fp16=bool(qc.get(cfg, "training.fp16")),
        seed=seed,
        data_seed=seed,
        dataloader_num_workers=qc.get(cfg, "data.num_workers"),
        remove_unused_columns=False,
        gradient_checkpointing=False,  # Unsloth installs its own checkpointing
    )

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer, model=None, padding=False, label_pad_token_id=-100
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        data_collator=collator,
        processing_class=tokenizer,
    )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    sampler = GpuSampler(interval_s=0.5)
    sampler.start()
    train_started = time.perf_counter()
    try:
        result = trainer.train()
    except torch.cuda.OutOfMemoryError:
        sampler.stop()
        payload = _failure_payload(cfg, run_dir, gpu, "CUDA out of memory", traceback.format_exc(),
                                   torch, load_seconds, time.perf_counter() - started)
        qc.write_json(failure_path, payload)
        print(f"[error] CUDA OOM. Wrote {failure_path}.", file=sys.stderr)
        print("[error] First levers: lower model.max_seq_length, packing: false, "
              "or per_device_train_batch_size: 1 with gradient_accumulation_steps raised.",
              file=sys.stderr)
        return 1
    except Exception:
        sampler.stop()
        payload = _failure_payload(cfg, run_dir, gpu, "training raised", traceback.format_exc(),
                                   torch, load_seconds, time.perf_counter() - started)
        qc.write_json(failure_path, payload)
        raise
    finally:
        sampler.stop()
    train_seconds = time.perf_counter() - train_started
    torch.cuda.synchronize()

    peak_allocated = int(torch.cuda.max_memory_allocated())
    peak_reserved = int(torch.cuda.max_memory_reserved())
    end_allocated = int(torch.cuda.memory_allocated())

    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print(f"[run] adapter -> {adapter_dir}")

    metrics = dict(result.metrics or {})
    log_history = list(getattr(trainer.state, "log_history", []) or [])
    loss_curve = [
        {"step": entry.get("step"), "loss": entry.get("loss"),
         "learning_rate": entry.get("learning_rate")}
        for entry in log_history if entry.get("loss") is not None
    ]
    final_loss = loss_curve[-1]["loss"] if loss_curve else None
    tokens_seen = getattr(trainer.state, "num_input_tokens_seen", None)
    if tokens_seen is None:
        tokens_seen = int(getattr(trainer.state, "global_step", 0) * batch * accum * seq_len)
        tokens_seen_source = "steps x batch x grad-accum x max_seq_length (upper bound)"
    else:
        tokens_seen_source = "trainer.state.num_input_tokens_seen (exact)"

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_id": run_id,
        "run_dir": str(run_dir),
        "config": cfg,
        "config_path": str(qc.resolve(args.config)),
        "env": capture_env(torch),
        "gpu": gpu,
        "model": {
            "name": qc.get(cfg, "model.name"),
            "revision": qc.get(cfg, "model.revision"),
            "license": qc.get(cfg, "model.license"),
            "total_params": total_params,
            "trainable_params": trainable,
            "trainable_fraction": trainable / total_params,
            "max_seq_length": seq_len,
            "load_in_4bit": bool(qc.get(cfg, "model.load_in_4bit")),
        },
        "data": {
            "dir": str(data_dir),
            "manifest_sha256": qc.sha256_file(data_dir / "manifest.json")
            if (data_dir / "manifest.json").is_file() else None,
            "train_rows": shape["train"]["rows"],
            "eval_rows": shape["eval"]["rows"],
            "tokens_total": (manifest.get("train") or {}).get("tokens_total"),
            "chat_template_sha256": (manifest.get("conversation") or {}).get("chat_template_sha256"),
            "packing": (manifest.get("train") or {}).get("packing"),
        },
        "training": {
            "per_device_train_batch_size": batch,
            "gradient_accumulation_steps": accum,
            "num_train_epochs": qc.get(cfg, "training.num_train_epochs"),
            "max_steps": args.max_steps,
            "learning_rate": qc.get(cfg, "training.learning_rate"),
            "lr_scheduler_type": qc.get(cfg, "training.lr_scheduler_type"),
            "warmup_ratio": qc.get(cfg, "training.warmup_ratio"),
            "optim": qc.get(cfg, "training.optim"),
            "bf16": qc.get(cfg, "training.bf16"),
            "fp16": qc.get(cfg, "training.fp16"),
            "global_step": getattr(trainer.state, "global_step", None),
            "epochs_completed": getattr(trainer.state, "epoch", None),
            "tokens_seen": tokens_seen,
            "tokens_seen_source": tokens_seen_source,
        },
        "measurements": {
            "wall_train_seconds": round(train_seconds, 2),
            "wall_load_seconds": round(load_seconds, 2),
            "wall_total_seconds": round(time.time() - started, 2),
            "tokens_per_second": round(tokens_seen / train_seconds, 1) if train_seconds else None,
            "peak_vram_allocated_bytes": peak_allocated,
            "peak_vram_reserved_bytes": peak_reserved,
            "end_vram_allocated_bytes": end_allocated,
            "peak_vram_allocated_gb": round(peak_allocated / 1e9, 2),
            "peak_vram_reserved_gb": round(peak_reserved / 1e9, 2),
            "nvidia_smi_peak_used_mib": sampler.peak_used_mib,
            "nvidia_smi_peak_used_gb": round(sampler.peak_used_mib / 1024, 2)
            if sampler.peak_used_mib is not None else None,
            "nvidia_smi_peak_util_pct": sampler.peak_util_pct,
            "nvidia_smi_samples": sampler.samples,
            "nvidia_smi_interval_seconds": sampler.interval_s,
        },
        "loss": {
            "final_logged_loss": final_loss,
            "mean_train_loss": metrics.get("train_loss"),
            "curve": loss_curve,
        },
        "trainer_metrics": metrics,
        "artifacts": {"adapter_dir": str(adapter_dir), "trainer_dir": str(run_dir / "trainer")},
        "notes": [
            "nvidia-smi peak is sampled, not exact; torch allocator peaks are exact for this process.",
            "tokens/s is derived from tokens_seen / wall_train_seconds and is therefore measured.",
        ],
    }
    qc.write_json(summary_path, summary)
    print(f"[run] summary -> {summary_path}")
    print(f"[run] peak VRAM {summary['measurements']['peak_vram_allocated_gb']} GB allocated / "
          f"{summary['measurements']['peak_vram_reserved_gb']} GB reserved; "
          f"{summary['measurements']['tokens_per_second']} tokens/s; "
          f"final loss {final_loss}")
    return 0


def _failure_payload(cfg, run_dir, gpu, headline, tb, torch, load_seconds, elapsed) -> dict:
    peak = None
    try:
        peak = int(torch.cuda.max_memory_allocated())
    except Exception:
        pass
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_id": _run_id(cfg, run_dir),
        "headline": headline,
        "traceback": tb,
        "gpu": gpu,
        "env": capture_env(torch),
        "wall_load_seconds": round(load_seconds, 2),
        "wall_seconds_before_failure": round(elapsed, 1),
        "peak_vram_allocated_bytes": peak,
        "run_dir": str(run_dir),
    }


if __name__ == "__main__":
    raise SystemExit(main())
