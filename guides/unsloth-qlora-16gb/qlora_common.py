#!/usr/bin/env python3
"""Shared helpers for the AXI-2 R1 Unsloth QLoRA recipe.

Standard library only. Importing this module must never pull in torch,
unsloth, transformers, datasets or any other ML package: every entry point's
``--dry-run`` path goes through this file so that the whole plan can be
validated on a machine with no CUDA and no ML wheels installed.

Config parsing is deliberately self-contained (a strict YAML subset) instead of
using PyYAML, so that the Mac dry-run and the GPU run parse ``config.yaml``
identically and the dry-run does not depend on any package being installed.

Supported YAML subset
----------------------
* nested mappings by indentation (spaces only, no tabs)
* sequences of scalars written as ``- item``
* scalars: quoted strings, integers, floats, ``true``/``false``, ``null``/``~``
* comments starting with ``#`` at line start or after whitespace
* empty flow values ``[]`` and ``{}``

Not supported (rejected with an error rather than silently misread): anchors,
aliases, multi-line scalars, flow mappings, and ``- key: value`` list items.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"

# Packages that must never be imported while --dry-run is in effect.
FORBIDDEN_IN_DRY_RUN = (
    "torch",
    "unsloth",
    "unsloth_zoo",
    "transformers",
    "trl",
    "datasets",
    "bitsandbytes",
    "peft",
    "accelerate",
    "safetensors",
    "tokenizers",
)

QWEN_DEFAULT_SYSTEM = (
    "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
)


class ConfigError(Exception):
    """Raised when config.yaml is malformed or fails validation."""


# ---------------------------------------------------------------------------
# Strict YAML subset parser
# ---------------------------------------------------------------------------

_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+(?=[eE]))(?:[eE][+-]?\d+)?$")


def _strip_comment(line: str) -> str:
    out: list[str] = []
    quote: str | None = None
    for i, ch in enumerate(line):
        if quote is not None:
            out.append(ch)
            if ch == quote and (i == 0 or line[i - 1] != "\\"):
                quote = None
        elif ch in ("'", '"'):
            quote = ch
            out.append(ch)
        elif ch == "#" and (i == 0 or line[i - 1] in " \t"):
            break
        else:
            out.append(ch)
    if quote is not None:
        raise ConfigError(f"unterminated quote in line: {line!r}")
    return "".join(out).rstrip()


def _lines(text: str) -> list[tuple[int, str]]:
    rows: list[tuple[int, str]] = []
    for raw in text.splitlines():
        stripped = raw.lstrip(" ")
        if stripped and raw[: len(raw) - len(stripped)].find("\t") >= 0:
            raise ConfigError("tabs are not allowed for indentation")
        line = _strip_comment(raw)
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        rows.append((indent, line.strip()))
    return rows


def _parse_scalar(token: str) -> Any:
    if token == "[]":
        return []
    if token == "{}":
        return {}
    if len(token) >= 2 and token[0] == token[-1] and token[0] in ("'", '"'):
        return token[1:-1]
    low = token.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("null", "~"):
        return None
    if _INT_RE.match(token):
        return int(token)
    if _FLOAT_RE.match(token):
        return float(token)
    return token


def _parse_block(rows: list[tuple[int, str]], i: int, indent: int) -> tuple[Any, int]:
    if i >= len(rows):
        return None, i
    if rows[i][1].startswith("- "):
        return _parse_list(rows, i, indent)
    return _parse_map(rows, i, indent)


def _parse_map(rows: list[tuple[int, str]], i: int, indent: int) -> tuple[dict, int]:
    out: dict[str, Any] = {}
    while i < len(rows):
        ind, content = rows[i]
        if ind < indent:
            break
        if ind > indent:
            raise ConfigError(
                f"unexpected indentation at line content {content!r} "
                f"(indent {ind}, expected {indent})"
            )
        if content.startswith("- "):
            raise ConfigError(f"list item inside a mapping: {content!r}")
        if ":" not in content:
            raise ConfigError(f"expected 'key: value', got {content!r}")
        key, _, rest = content.partition(":")
        key = key.strip()
        rest = rest.strip()
        if not key:
            raise ConfigError(f"empty key in line {content!r}")
        if key in out:
            raise ConfigError(f"duplicate key {key!r}")
        if rest:
            out[key] = _parse_scalar(rest)
            i += 1
            continue
        i += 1
        if i < len(rows) and rows[i][0] > indent:
            value, i = _parse_block(rows, i, rows[i][0])
        else:
            value = None
        out[key] = value
    return out, i


def _parse_list(rows: list[tuple[int, str]], i: int, indent: int) -> tuple[list, int]:
    out: list[Any] = []
    while i < len(rows):
        ind, content = rows[i]
        if ind < indent:
            break
        if ind > indent:
            raise ConfigError(
                f"unexpected indentation in list at {content!r} "
                f"(indent {ind}, expected {indent})"
            )
        if not content.startswith("- "):
            break
        item = content[2:].strip()
        i += 1
        if not item:
            if i < len(rows) and rows[i][0] > indent:
                value, i = _parse_block(rows, i, rows[i][0])
            else:
                value = None
            out.append(value)
        elif ":" in item and item[0] not in ("'", '"'):
            raise ConfigError(
                "mapping list items ('- key: value') are not supported; "
                f"rewrite {item!r} as a mapping under a named key"
            )
        else:
            out.append(_parse_scalar(item))
    return out, i


def parse_config_text(text: str) -> dict:
    rows = _lines(text)
    if not rows:
        return {}
    if rows[0][0] != 0:
        raise ConfigError("top-level keys must start at column 0")
    value, i = _parse_block(rows, 0, 0)
    if i != len(rows):
        raise ConfigError(f"could not consume config from line {i + 1}: {rows[i]!r}")
    if not isinstance(value, dict):
        raise ConfigError("config root must be a mapping")
    return value


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    p = Path(path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    if not p.is_file():
        raise ConfigError(f"config file not found: {p}")
    return parse_config_text(p.read_text(encoding="utf-8"))


def get(cfg: dict, dotted: str, default: Any = None) -> Any:
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def set_value(cfg: dict, dotted: str, value: Any) -> None:
    """Set a dotted key in place, creating intermediate mappings.

    Used by the CLI overrides in train_qlora.py and prepare_data.py, which have
    to land on ``cfg`` before ``validate_config`` runs so that the same rules
    apply to an A/B variant as to the checked-in config.
    """
    parts = dotted.split(".")
    node = cfg
    for part in parts[:-1]:
        nxt = node.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            node[part] = nxt
        node = nxt
    node[parts[-1]] = value


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

_ALLOWED_TARGETS = {
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "embed_tokens",
    "lm_head",
}
_ALLOWED_OPTIMS = {"adamw_torch", "adamw_torch_fused", "adamw_8bit", "paged_adamw_8bit"}
_ALLOWED_SCHEDULERS = {"linear", "cosine", "cosine_with_restarts", "constant", "constant_with_warmup"}


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_config(cfg: dict) -> tuple[list[str], list[str]]:
    """Return (errors, warnings). Empty errors means the plan is runnable."""
    errors: list[str] = []
    warnings: list[str] = []

    def need(dotted: str, predicate, msg: str) -> Any:
        value = get(cfg, dotted, _MISSING)
        if value is _MISSING:
            errors.append(f"missing key: {dotted}")
            return None
        if not predicate(value):
            errors.append(f"{dotted}: {msg} (got {value!r})")
        return value

    def present(value: Any) -> bool:
        return value is not None and value != ""

    # run
    need("run.id", lambda v: isinstance(v, str) and re.match(r"^[A-Za-z0-9._-]+$", v) is not None,
         "must be a non-empty slug matching [A-Za-z0-9._-]")
    need("run.seed", _is_int, "must be an integer")
    need("run.output_dir", present, "must be a path")

    # model
    need("model.name", present, "must be a Hugging Face repo id")
    need("model.revision", present, "must be a commit sha or ref; pin a sha for reproducibility")
    need("model.license", present, "record the licence of the checkpoint")
    need("model.params", _is_int, "must be the parameter count from the checkpoint metadata")
    need("model.load_in_4bit", lambda v: isinstance(v, bool), "must be true or false")
    need("model.dtype", lambda v: v in ("bfloat16", "float16", "float32", "auto"),
         "must be bfloat16, float16, float32 or auto")
    seq = need("model.max_seq_length", _is_int, "must be an integer")
    if _is_int(seq) and not (256 <= seq <= 32768):
        errors.append("model.max_seq_length: must be between 256 and 32768")
    if _is_int(seq) and seq % 8 != 0:
        warnings.append("model.max_seq_length is not a multiple of 8; some kernels pad it")

    # quantization
    need("quantization.quant_type", lambda v: v in ("nf4", "fp4"), "must be nf4 or fp4")
    need("quantization.use_double_quant", lambda v: isinstance(v, bool), "must be true or false")

    # lora
    r = need("lora.r", _is_int, "must be an integer")
    alpha = need("lora.alpha", _is_number, "must be a number")
    if _is_int(r) and r < 1:
        errors.append("lora.r: must be >= 1")
    if _is_number(alpha) and _is_int(r) and alpha < r:
        warnings.append("lora.alpha < lora.r: the LoRA scale alpha/r is below 1")
    need("lora.dropout", lambda v: _is_number(v) and 0.0 <= v <= 1.0, "must be in [0, 1]")
    need("lora.bias", lambda v: v in ("none", "all", "lora_only"), "must be none, all or lora_only")
    targets = need("lora.target_modules", lambda v: isinstance(v, list) and len(v) > 0,
                   "must be a non-empty list")
    if isinstance(targets, list):
        unknown = [t for t in targets if t not in _ALLOWED_TARGETS]
        if unknown:
            errors.append(f"lora.target_modules: unsupported module names {unknown}")
    need("lora.gradient_checkpointing",
         lambda v: v in ("unsloth", True, False),
         "must be 'unsloth', true or false")

    # data
    need("data.dataset", present, "must be a dataset id or a path")
    need("data.revision", present, "pin the dataset commit for reproducibility")
    need("data.split", present, "must name a split")
    need("data.license", present, "record the dataset licence")
    rows_declared = need("data.rows", _is_int, "must be the row count you verified")
    eval_size = need("data.eval_size", _is_int, "must be an integer >= 1")
    if _is_int(eval_size) and eval_size < 1:
        errors.append("data.eval_size: must be >= 1")
    max_samples = get(cfg, "data.max_samples", _MISSING)
    if max_samples is _MISSING:
        errors.append("missing key: data.max_samples (use null for the full declared row count)")
    elif max_samples is not None:
        if not _is_int(max_samples) or max_samples < 1:
            errors.append("data.max_samples: must be null or a positive integer")
        elif _is_int(eval_size) and max_samples <= eval_size:
            errors.append("data.max_samples must exceed data.eval_size")
    if _is_int(rows_declared) and _is_int(max_samples) and max_samples > rows_declared:
        errors.append("data.max_samples exceeds data.rows")
    need("data.packing", lambda v: isinstance(v, bool), "must be true or false")
    need("data.fixture_jsonl", present, "must be a path to the offline dry-run fixture")
    need("data.num_workers", lambda v: _is_int(v) and v >= 0, "must be an integer >= 0")

    # training
    bs = need("training.per_device_train_batch_size", _is_int, "must be an integer")
    ga = need("training.gradient_accumulation_steps", _is_int, "must be an integer")
    if _is_int(bs) and bs < 1:
        errors.append("training.per_device_train_batch_size: must be >= 1")
    if _is_int(ga) and ga < 1:
        errors.append("training.gradient_accumulation_steps: must be >= 1")
    need("training.num_train_epochs", lambda v: _is_number(v) and v > 0, "must be > 0")
    need("training.learning_rate", lambda v: _is_number(v) and 0 < v <= 1, "must be in (0, 1]")
    need("training.lr_scheduler_type", lambda v: v in _ALLOWED_SCHEDULERS,
         f"must be one of {sorted(_ALLOWED_SCHEDULERS)}")
    need("training.warmup_ratio", lambda v: _is_number(v) and 0.0 <= v <= 1.0, "must be in [0, 1]")
    need("training.weight_decay", lambda v: _is_number(v) and 0.0 <= v <= 1.0, "must be in [0, 1]")
    need("training.optim", lambda v: v in _ALLOWED_OPTIMS, f"must be one of {sorted(_ALLOWED_OPTIMS)}")
    need("training.logging_steps", lambda v: _is_int(v) and v >= 1, "must be an integer >= 1")
    bf16 = get(cfg, "training.bf16", _MISSING)
    fp16 = get(cfg, "training.fp16", _MISSING)
    if bf16 is _MISSING or fp16 is _MISSING:
        errors.append("missing key: training.bf16 / training.fp16")
    elif bf16 == fp16:
        errors.append("training.bf16 and training.fp16: exactly one must be true")

    # eval
    need("eval.max_new_tokens", lambda v: _is_int(v) and v > 0, "must be an integer > 0")
    need("eval.prompts_file", present, "must be a path")
    need("eval.temperature", lambda v: _is_number(v) and v >= 0, "must be >= 0 (0 = greedy)")

    # export
    need("export.merged_dir", present, "must be a path")
    need("export.gguf_dir", present, "must be a path")
    need("export.quantization_method", present, "must be a llama.cpp quantisation name")
    need("export.maximum_memory_usage",
         lambda v: _is_number(v) and 0.1 <= v <= 1.0, "must be in [0.1, 1.0]")

    # cross-checks
    dtype = get(cfg, "model.dtype")
    if dtype == "float16" and get(cfg, "training.bf16") is True:
        errors.append("model.dtype float16 with training.bf16 true: pick one precision")
    if get(cfg, "model.load_in_4bit") is False:
        warnings.append(
            "load_in_4bit is false: this recipe is specified for QLoRA, not 16-bit LoRA"
        )
    if get(cfg, "data.packing") is True and seq:
        warnings.append(
            "packing is on: examples are concatenated into blocks with no cross-example "
            "attention mask; document that when reporting results"
        )

    return errors, warnings


_MISSING = object()


# ---------------------------------------------------------------------------
# Paths, IO, formatting
# ---------------------------------------------------------------------------


def resolve(path: str | Path) -> Path:
    p = Path(path).expanduser()
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def read_jsonl(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    if not p.is_file():
        raise ConfigError(f"file not found: {p}")
    rows: list[dict] = []
    with p.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ConfigError(f"{p}:{lineno}: invalid JSON ({exc.msg})") from exc
            if not isinstance(value, dict):
                raise ConfigError(f"{p}:{lineno}: expected a JSON object")
            rows.append(value)
    return rows


def write_json(path: str | Path, payload: Any) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2, sort_keys=False, default=str) + "\n", encoding="utf-8")
    return p


def read_json(path: str | Path, default: Any = None) -> Any:
    p = Path(path)
    if not p.is_file():
        return default
    return json.loads(p.read_text(encoding="utf-8"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def gb(num_bytes: float) -> float:
    return num_bytes / 1e9


def fmt_gb(num_bytes: float) -> str:
    return f"{gb(num_bytes):.2f} GB"


# ---------------------------------------------------------------------------
# Chat formatting (structural mirror of the Qwen2.5 Jinja template)
# ---------------------------------------------------------------------------


def render_chat_qwen(
    messages: list[dict],
    add_generation_prompt: bool = False,
    default_system: str = QWEN_DEFAULT_SYSTEM,
) -> str:
    """Render plain-text messages the way Qwen2.5's tokenizer template does.

    This is a *structural* renderer for dry-run inspection and fixture tests.
    The training run uses ``tokenizer.apply_chat_template`` and asserts that the
    tokenised assistant prefix is exactly the prefix of the full conversation,
    so a drift between this function and the Jinja template cannot silently
    change the labels.
    """
    if not messages:
        raise ValueError("messages must not be empty")
    parts: list[str] = []
    start = 0
    if messages[0].get("role") == "system":
        parts.append(f"<|im_start|>system\n{messages[0]['content']}<|im_end|>\n")
        start = 1
    else:
        parts.append(f"<|im_start|>system\n{default_system}<|im_end|>\n")
    for message in messages[start:]:
        role = message.get("role")
        content = message.get("content", "")
        if role not in ("user", "assistant", "system"):
            raise ValueError(f"unsupported role in fixture: {role!r}")
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    if add_generation_prompt:
        parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def alpaca_to_messages(row: dict) -> list[dict]:
    """Convert one Alpaca-style row to a two-turn chat.

    The optional ``input`` is appended to the user turn after a blank line,
    which is the same information the Alpaca prompt places in its ### Input
    block. Recorded in README so the transformation is auditable.
    """
    instruction = str(row.get("instruction", "")).strip()
    extra = str(row.get("input", "")).strip()
    output = str(row.get("output", "")).strip()
    user = instruction if not extra else f"{instruction}\n\n{extra}"
    return [
        {"role": "user", "content": user},
        {"role": "assistant", "content": output},
    ]


def validate_alpaca_rows(rows: list[dict], source: str) -> dict:
    """Validate raw SFT rows and return summary statistics."""
    if not rows:
        raise ConfigError(f"{source}: no rows found")
    problems: list[str] = []
    total_chars = 0
    with_input = 0
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            problems.append(f"row {idx}: not an object")
            continue
        for field in ("instruction", "output"):
            value = row.get(field)
            if not isinstance(value, str) or not value.strip():
                problems.append(f"row {idx}: {field!r} must be a non-empty string")
        extra = row.get("input", "")
        if not isinstance(extra, str):
            problems.append(f"row {idx}: 'input' must be a string (may be empty)")
        if isinstance(extra, str) and extra.strip():
            with_input += 1
        total_chars += sum(
            len(row.get(f, "")) for f in ("instruction", "input", "output")
            if isinstance(row.get(f), str)
        )
        if len(problems) >= 10:
            break
    if problems:
        raise ConfigError(
            f"{source}: {len(problems)} invalid row(s):\n  " + "\n  ".join(problems)
        )
    return {
        "rows": len(rows),
        "rows_with_nonempty_input": with_input,
        "total_instruction_chars": total_chars,
        "mean_chars_per_row": round(total_chars / len(rows), 1),
        # rough token proxy: ~4 characters per token for English chat text.
        "estimated_tokens_chars_div_4": int(round(total_chars / 4)),
        "estimated_tokens_note": "estimate from characters/4; the run reports tokenizer counts",
    }


def assert_no_ml_imports(stage: str) -> None:
    """Fail loudly if a dry-run has imported an ML package."""
    loaded = [name for name in FORBIDDEN_IN_DRY_RUN if name in sys.modules]
    if loaded:
        raise SystemExit(
            f"dry-run violated its contract at {stage}: imported {loaded}. "
            "Move the import inside the non-dry-run branch."
        )


def dry_run_banner(entry: str, cfg: dict) -> None:
    print(f"[dry-run] {entry}: config parsed, torch NOT imported")
    print(f"[dry-run] model   : {get(cfg, 'model.name')} @ {get(cfg, 'model.revision')}")
    print(f"[dry-run] run id  : {get(cfg, 'run.id')}")
    print(f"[dry-run] seq len : {get(cfg, 'model.max_seq_length')}")
    print(f"[dry-run] lora    : r={get(cfg, 'lora.r')} alpha={get(cfg, 'lora.alpha')} "
          f"targets={len(get(cfg, 'lora.target_modules') or [])}")
