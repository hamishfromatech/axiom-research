#!/usr/bin/env python3
"""Export the trained adapter: a merged 16-bit checkpoint and a GGUF q4_k_m.

Both paths go through Unsloth:

* ``save_pretrained_merged(..., save_method="merged_16bit")`` writes the LoRA
  back into bf16 weights, sharded at 5 GB;
* ``save_pretrained_gguf(..., quantization_method="q4_k_m")`` merges to 16-bit
  and then converts with llama.cpp. Unsloth fetches and builds llama.cpp if it
  is not already available.

Memory note that matters on a 16 GB card: the merged 16-bit weights alone are
``params x 2 bytes`` (about 15.2 GB for this model), which does not fit in
16 GB of VRAM. Unsloth's merge is written shard by shard and bounded by
``maximum_memory_usage``; it relies on host RAM for the remainder. This is the
step most likely to fail on this card and is recorded, not assumed.

``--dry-run`` validates config and paths, prints the disk arithmetic, and
reports whether a llama.cpp build can be found -- without importing torch.

Command on the GPU box
----------------------
    python export.py --config config.yaml
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import qlora_common as qc
from train_qlora import GpuSampler, _fail


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(qc.DEFAULT_CONFIG))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--adapter-dir", default=None)
    parser.add_argument("--merged-only", action="store_true")
    parser.add_argument("--gguf-only", action="store_true")
    parser.add_argument("--force", action="store_true", help="overwrite a non-empty target")
    return parser


def _paths(cfg: dict, args) -> tuple[Path, Path, Path, Path]:
    run_dir = qc.resolve(args.run_dir) if args.run_dir else qc.resolve(qc.get(cfg, "run.output_dir"))
    adapter_dir = qc.resolve(args.adapter_dir) if args.adapter_dir else run_dir / "adapter"
    return (
        run_dir,
        adapter_dir,
        qc.resolve(qc.get(cfg, "export.merged_dir")),
        qc.resolve(qc.get(cfg, "export.gguf_dir")),
    )


def _dir_size_bytes(root: Path) -> int:
    total = 0
    if not root.exists():
        return 0
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            try:
                total += os.path.getsize(os.path.join(dirpath, name))
            except OSError:
                pass
    return total


def _find_llama_cpp() -> dict | None:
    candidates = []
    exe = shutil.which("llama-quantize") or shutil.which("quantize")
    if exe:
        candidates.append(Path(exe).resolve().parent.parent)
    for guess in (Path.cwd() / "llama.cpp", Path.home() / "llama.cpp"):
        if guess.is_dir():
            candidates.append(guess)
    seen = set()
    for root in candidates:
        if str(root) in seen:
            continue
        seen.add(str(root))
        head = None
        if (root / ".git").exists():
            try:
                out = subprocess.run(
                    ["git", "-C", str(root), "rev-parse", "HEAD"],
                    capture_output=True, text=True, timeout=10, check=False,
                )
                if out.returncode == 0:
                    head = out.stdout.strip()
            except (FileNotFoundError, subprocess.SubprocessError):
                pass
        return {"path": str(root), "git_head": head}
    return None


def _estimate(params: int, bits_per_weight: float) -> float:
    return params * bits_per_weight / 8 / 1e9


def dry_run(cfg: dict, args) -> int:
    run_dir, adapter_dir, merged_dir, gguf_dir = _paths(cfg, args)
    params = int(qc.get(cfg, "model.params"))
    qc.dry_run_banner("export", cfg)
    print(f"[dry-run] adapter   : {adapter_dir} "
          f"({'present' if adapter_dir.is_dir() else 'PENDING — produced by train_qlora.py'})")
    print(f"[dry-run] merged 16-bit -> {merged_dir}")
    print(f"[dry-run] gguf {qc.get(cfg, 'export.quantization_method')} -> {gguf_dir}")
    print(f"[dry-run] disk estimate (params = {params:,}):")
    print(f"[dry-run]   merged 16-bit : {params} x 2 B = {_estimate(params, 16):.1f} GB "
          "(estimate, plus a tokenizer and config)")
    print(f"[dry-run]   q4_k_m       : {params} x ~4.5 bits = {_estimate(params, 4.5):.1f} GB "
          "(estimate; exact bpw depends on the llama.cpp mix)")
    print(f"[dry-run] merge bound : maximum_memory_usage={qc.get(cfg, 'export.maximum_memory_usage')} "
          "of free VRAM; the rest is staged through host RAM")
    print(f"[dry-run] VRAM warning: 16-bit weights alone are {_estimate(params, 16):.1f} GB, "
          "more than the card's 16 GB. Export may fail here; that is a recorded risk.")
    llama = _find_llama_cpp()
    if llama:
        print(f"[dry-run] llama.cpp   : {llama['path']} "
              f"(HEAD {llama['git_head'] or 'unknown'})")
    else:
        print("[dry-run] llama.cpp   : not found; Unsloth will fetch and build it "
              "(needs cmake + a C++ compiler, and network access)")
    print("[dry-run] PENDING on the GPU box: merge, convert, record sizes and wall time")
    print("[dry-run] OK — config and paths are valid")
    qc.assert_no_ml_imports("export")
    return 0


def _require_empty(path: Path, force: bool) -> None:
    if path.exists() and any(path.iterdir()) and not force:
        _fail(f"{path} is not empty; pass --force to overwrite")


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
    if args.merged_only and args.gguf_only:
        _fail("--merged-only and --gguf-only are mutually exclusive")

    if args.dry_run:
        return dry_run(cfg, args)

    run_dir, adapter_dir, merged_dir, gguf_dir = _paths(cfg, args)
    if not adapter_dir.is_dir():
        _fail(f"adapter directory not found: {adapter_dir}; run train_qlora.py first")
    do_merged = not args.gguf_only
    do_gguf = not args.merged_only
    if do_merged:
        _require_empty(merged_dir, args.force)
    if do_gguf:
        _require_empty(gguf_dir, args.force)

    try:
        import torch
        from unsloth import FastLanguageModel
    except ImportError as exc:  # pragma: no cover - only on the GPU box
        _fail(f"missing dependency: {exc.name}. Install requirements.txt on the GPU box.")

    seq_len = qc.get(cfg, "model.max_seq_length")
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16,
             "float32": torch.float32, "auto": None}[qc.get(cfg, "model.dtype")]

    load_started = time.perf_counter()
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(adapter_dir),
        max_seq_length=seq_len,
        dtype=dtype,
        load_in_4bit=bool(qc.get(cfg, "model.load_in_4bit")),
    )
    load_seconds = time.perf_counter() - load_started
    print(f"[export] adapter loaded in {load_seconds:.1f} s")

    sampler = GpuSampler(interval_s=0.5)
    sampler.start()
    summary: dict = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_id": qc.get(cfg, "run.id"),
        "adapter_dir": str(adapter_dir),
        "load_seconds": round(load_seconds, 2),
        "maximum_memory_usage": qc.get(cfg, "export.maximum_memory_usage"),
        "llama_cpp": _find_llama_cpp(),
        "paths": {},
        "peaks": {},
    }

    try:
        if do_merged:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            merged_dir.mkdir(parents=True, exist_ok=True)
            tick = time.perf_counter()
            model.save_pretrained_merged(
                str(merged_dir),
                tokenizer,
                save_method="merged_16bit",
                maximum_memory_usage=float(qc.get(cfg, "export.maximum_memory_usage")),
            )
            torch.cuda.synchronize()
            summary["paths"]["merged_16bit"] = {
                "dir": str(merged_dir),
                "seconds": round(time.perf_counter() - tick, 1),
                "bytes": _dir_size_bytes(merged_dir),
                "peak_vram_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            }
            print(f"[export] merged 16-bit -> {merged_dir} "
                  f"({summary['paths']['merged_16bit']['bytes'] / 1e9:.1f} GB, "
                  f"{summary['paths']['merged_16bit']['seconds']} s)")

        if do_gguf:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            gguf_dir.mkdir(parents=True, exist_ok=True)
            tick = time.perf_counter()
            model.save_pretrained_gguf(
                str(gguf_dir),
                tokenizer,
                quantization_method=qc.get(cfg, "export.quantization_method"),
                maximum_memory_usage=float(qc.get(cfg, "export.maximum_memory_usage")),
            )
            torch.cuda.synchronize()
            summary["paths"]["gguf"] = {
                "dir": str(gguf_dir),
                "quantization_method": qc.get(cfg, "export.quantization_method"),
                "seconds": round(time.perf_counter() - tick, 1),
                "bytes": _dir_size_bytes(gguf_dir),
                "peak_vram_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            }
            print(f"[export] gguf {qc.get(cfg, 'export.quantization_method')} -> {gguf_dir} "
                  f"({summary['paths']['gguf']['bytes'] / 1e9:.1f} GB, "
                  f"{summary['paths']['gguf']['seconds']} s)")
    finally:
        sampler.stop()

    summary["peaks"] = {
        "nvidia_smi_peak_used_mib": sampler.peak_used_mib,
        "nvidia_smi_peak_util_pct": sampler.peak_util_pct,
        "nvidia_smi_samples": sampler.samples,
    }
    summary["total_seconds"] = round(
        sum(v.get("seconds", 0) for v in summary["paths"].values()) + load_seconds, 1
    )
    out = qc.write_json(run_dir / "export_summary.json", summary)
    print(f"[export] summary -> {out}")
    print("[export] NOTE: a GGUF file that exists on disk is not proof it loads; "
          "run it through llama.cpp before quoting it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
