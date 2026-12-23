UNTESTED — NOT RUN ON GPU

# RESULTS — AXI-2 R1

No row here is a measurement. The card has not run this recipe. Every measured
cell is `—` by design; `eval_and_measure.py` prints a completed row when the GPU
box reports numbers.

## Runs

| run id | date | card | driver | CUDA | torch | unsloth | model | rank | seq len | batch | grad-accum | peak VRAM | wall time | final loss | eval loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r1-qwen25-7b-r16-s2048 | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |

## Definition of each column

| Column | Source |
|---|---|
| run id | `run.id` in `config.yaml`; when `--output-dir` / `--run-dir` is overridden, the run directory's name (`run_id` in `train_summary.json` / `results.json`) |
| date | `results.json → created_utc` (UTC) |
| card | `torch.cuda.get_device_name(0)` |
| driver | `nvidia-smi --query-gpu=driver_version` |
| CUDA | `torch.version.cuda` |
| torch | `torch.__version__` |
| unsloth | `importlib.metadata.version("unsloth")` |
| model | `model.name` |
| rank | `lora.r` |
| seq len | `model.max_seq_length` |
| batch | `training.per_device_train_batch_size` |
| grad-accum | `training.gradient_accumulation_steps` |
| peak VRAM | max of `torch.cuda.max_memory_allocated()` across train/eval/generation, in GB |
| wall time | `wall_train_seconds` only (load and eval are in `train_summary.json` / `results.json`) |
| final loss | last logged training-step loss |
| eval loss | held-out cross-entropy on the 256-row split |

Full provenance, including `nvidia-smi` peak, reserved VRAM, tokens/s, the loss
curve and every version string, is in `runs/<run id>/train_summary.json` and
`runs/<run id>/results.json`. Those files are gitignored artefacts, so copy the
numbers into this table and attach the JSON to the issue.

## What is verified so far (no GPU)

* `python selftest.py` — 14/14 checks pass on macOS, Python 3.15.2, no torch,
  including a full run of `prepare_data.py`'s real path against stubbed ML modules
  and a check that an A/B arm's record names its own directory.
* `python prepare_data.py --dry-run`, `train_qlora.py --dry-run`,
  `eval_and_measure.py --dry-run`, `export.py --dry-run` — each exits 0 and prints
  `torch NOT imported`.
* The VRAM arithmetic in `README.md` totals 6.5–7.2 GB and is consistent with
  Unsloth's published 5 GB absolute minimum for 7B QLoRA.

## What is not verified

* Any GPU behaviour: kernels on `sm_120`, real VRAM, wall time, tokens/s, losses.
* The merged 16-bit export (15.2 GB of weights on a 16 GB card).
* The GGUF conversion and whether the resulting file loads in llama.cpp.
* Whether the pinned wheel set resolves cleanly on the GPU box.

## To fill this in

On the GPU box, from `scripts/unsloth-qlora-16gb`:

```bash
python prepare_data.py --config config.yaml
python train_qlora.py --config config.yaml
python eval_and_measure.py --config config.yaml
python export.py --config config.yaml
```

`eval_and_measure.py` prints the row. Replace the `—` row above with it, paste
`runs/r1-qwen25-7b-r16-s2048/train_summary.json` and `results.json` into the issue,
and remove the `UNTESTED` line from `README.md` only when the run has actually
happened.
