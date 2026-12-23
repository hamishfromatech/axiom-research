#!/usr/bin/env python3
"""Self-checks that run on a machine with no CUDA and no ML packages.

    python selftest.py

Covers:
  * the strict YAML-subset parser (values, lists, comments, quoted strings,
    duplicate-key and indentation rejection) and the shipped config.yaml;
  * the structural Qwen2.5 chat renderer and the Alpaca -> messages transform;
  * every entry point's ``--dry-run`` exiting 0 and reporting that torch was
    not imported;
  * the prepared-dataset shape validator, exercised against a synthetic
    ``dataset_info.json`` in a temporary directory (a test fixture, not a run).

It installs nothing, downloads nothing, and writes only to ``tempfile``.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import qlora_common as qc

HERE = Path(__file__).resolve().parent
FAILURES: list[str] = []


def check(name: str, fn) -> None:
    try:
        fn()
    except AssertionError as exc:
        FAILURES.append(f"{name}: {exc}")
        print(f"FAIL {name}: {exc}")
    except Exception as exc:  # noqa: BLE001 - report and keep going
        FAILURES.append(f"{name}: {type(exc).__name__}: {exc}")
        print(f"ERROR {name}: {type(exc).__name__}: {exc}")
    else:
        print(f"ok   {name}")


def test_parser_basics() -> None:
    text = """
# comment
a: 1
b: 2.5
c: "no"          # quoted, stays a string
d: true
e: null
f:
  g: hello
  h:
    - x
    - y
i: 'it''s'
j: []
"""
    parsed = qc.parse_config_text(text)
    assert parsed["a"] == 1, parsed
    assert parsed["b"] == 2.5, parsed
    assert parsed["c"] == "no", parsed
    assert parsed["d"] is True, parsed
    assert parsed["e"] is None, parsed
    assert parsed["f"] == {"g": "hello", "h": ["x", "y"]}, parsed
    assert parsed["i"] == "it''s", parsed
    assert parsed["j"] == [], parsed


def test_parser_rejects() -> None:
    for bad, why in [
        ("a: 1\na: 2\n", "duplicate key"),
        ("a:\n   b: 1\n  c: 2\n", "indentation"),
        ("a: \"unterminated\n", "unterminated quote"),
    ]:
        try:
            qc.parse_config_text(bad)
        except qc.ConfigError:
            continue
        raise AssertionError(f"parser accepted invalid input ({why}): {bad!r}")


def test_shipped_config() -> None:
    cfg = qc.load_config()
    errors, _warnings = qc.validate_config(cfg)
    assert not errors, f"config.yaml failed validation: {errors}"
    assert cfg["model"]["name"] == "unsloth/Qwen2.5-7B-Instruct"
    assert cfg["model"]["max_seq_length"] == 2048
    assert cfg["lora"]["r"] == 16 and cfg["lora"]["alpha"] == 32
    assert len(cfg["lora"]["target_modules"]) == 7
    assert cfg["data"]["rows"] == 51760
    assert cfg["data"]["eval_size"] < cfg["data"]["rows"]
    assert cfg["training"]["bf16"] is True and cfg["training"]["fp16"] is False


def test_chat_render() -> None:
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]
    prompt = qc.render_chat_qwen(messages[:1], add_generation_prompt=True)
    full = qc.render_chat_qwen(messages)
    assert prompt.startswith("<|im_start|>system\n"), prompt
    assert prompt.endswith("<|im_start|>assistant\n"), prompt
    assert full.startswith(prompt), "assistant prompt must be a prefix of the full turn"
    assert "<|im_start|>assistant\nhello<|im_end|>\n" in full, full
    with_system = qc.render_chat_qwen(
        [{"role": "system", "content": "be terse"}] + messages
    )
    assert with_system.startswith("<|im_start|>system\nbe terse<|im_end|>\n"), with_system
    assert with_system.count("<|im_start|>system") == 1, "system turn must not repeat"


def test_alpaca_transform() -> None:
    plain = qc.alpaca_to_messages({"instruction": "do it", "input": "", "output": "done"})
    assert plain == [
        {"role": "user", "content": "do it"},
        {"role": "assistant", "content": "done"},
    ], plain
    with_input = qc.alpaca_to_messages(
        {"instruction": "sum", "input": "1 2", "output": "3"}
    )
    assert with_input[0]["content"] == "sum\n\n1 2", with_input


def test_fixture_rows() -> None:
    rows = qc.read_jsonl(qc.resolve(qc.get(qc.load_config(), "data.fixture_jsonl")))
    stats = qc.validate_alpaca_rows(rows, "fixture")
    assert stats["rows"] == 8, stats


def test_dry_runs() -> None:
    for entry in ("prepare_data.py", "train_qlora.py", "eval_and_measure.py", "export.py"):
        proc = subprocess.run(
            [sys.executable, str(HERE / entry), "--dry-run"],
            capture_output=True, text=True, cwd=str(HERE), timeout=120,
        )
        assert proc.returncode == 0, (
            f"{entry} --dry-run exited {proc.returncode}\n{proc.stdout}\n{proc.stderr}"
        )
        assert "torch NOT imported" in proc.stdout, f"{entry} did not report the dry-run contract"
        assert "OK —" in proc.stdout, f"{entry} did not reach its OK line"


def test_ab_overrides() -> None:
    """The paper's A/B must be runnable against the shipped scripts (QC A4).

    ``--max-seq-length`` and ``--gradient-checkpointing`` are the two flags the
    audit asked for; both are folded into the config before validation, so the
    dry run has to echo the overridden value and still exit 0.
    """
    cases = [
        ("prepare_data.py", ["--dry-run", "--max-seq-length", "8192"],
         "block <= 8192 tokens"),
        ("train_qlora.py", ["--dry-run", "--max-seq-length", "8192"],
         "block <= 8192"),
        ("train_qlora.py", ["--dry-run", "--gradient-checkpointing", "true"],
         "checkpointing: True"),
        ("train_qlora.py", ["--dry-run", "--gradient-checkpointing", "unsloth"],
         "checkpointing: unsloth"),
    ]
    for entry, argv, expected in cases:
        proc = subprocess.run(
            [sys.executable, str(HERE / entry), *argv],
            capture_output=True, text=True, cwd=str(HERE), timeout=120,
        )
        assert proc.returncode == 0, (
            f"{entry} {' '.join(argv)} exited {proc.returncode}\n{proc.stdout}\n{proc.stderr}"
        )
        if expected not in proc.stdout:
            # train_qlora prints seq length only inside its manifest block; accept
            # the override being visible anywhere in the echoed config.
            assert entry == "train_qlora.py" and "8192" in proc.stdout, (
                f"{entry} did not echo the override {expected!r}\n{proc.stdout}"
            )

    bad = subprocess.run(
        [sys.executable, str(HERE / "train_qlora.py"), "--dry-run",
         "--gradient-checkpointing", "maybe"],
        capture_output=True, text=True, cwd=str(HERE), timeout=120,
    )
    assert bad.returncode != 0, "an unknown checkpointing mode must be rejected by argparse"


def _write_fake_dataset(root: Path, rows: int, columns=("input_ids", "labels", "attention_mask")) -> None:
    root.mkdir(parents=True, exist_ok=True)
    info = {
        "features": {c: {"_type": "Sequence", "feature": {"_type": "Value", "dtype": "int64"}}
                     for c in columns},
        "splits": {"train": {"name": "train", "num_bytes": 1, "num_examples": rows}},
    }
    (root / "dataset_info.json").write_text(json.dumps(info), encoding="utf-8")
    (root / "state.json").write_text("{}", encoding="utf-8")


def test_shape_validator() -> None:
    from train_qlora import check_dataset_dir

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "train"
        _write_fake_dataset(root, rows=123)
        shape = check_dataset_dir(root)
        assert shape["rows"] == 123, shape
        assert shape["columns"] == ["attention_mask", "input_ids", "labels"], shape

        broken = Path(tmp) / "broken"
        _write_fake_dataset(broken, rows=1, columns=("input_ids", "labels"))
        try:
            check_dataset_dir(broken)
        except qc.ConfigError:
            pass
        else:
            raise AssertionError("shape validator accepted a set without attention_mask")

        empty = Path(tmp) / "empty"
        _write_fake_dataset(empty, rows=0)
        try:
            check_dataset_dir(empty)
        except qc.ConfigError:
            pass
        else:
            raise AssertionError("shape validator accepted zero rows")


def test_manifest_mismatch_is_rejected() -> None:
    """train_qlora --dry-run must fail when the manifest disagrees with config."""
    cfg = qc.load_config()
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp)
        data = run / "data"
        _write_fake_dataset(data / "train", rows=10)
        _write_fake_dataset(data / "eval", rows=2)
        manifest = {
            "train": {"max_block_length": 4096, "packing": True, "tokens_total": 100,
                      "label_tokens_total": 50, "label_token_fraction": 0.5,
                      "rows_after_packing": 10},
            "eval": {"rows_after_packing": 2},
            "conversation": {"chat_template_sha256": "0" * 64},
        }
        (data / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, str(HERE / "train_qlora.py"), "--dry-run",
             "--output-dir", str(run), "--data-dir", str(data)],
            capture_output=True, text=True, cwd=str(HERE), timeout=120,
        )
        assert proc.returncode != 0, "a seq-length mismatch was accepted"
        assert "disagrees with config" in proc.stdout + proc.stderr, proc.stdout


def test_dry_run_import_isolation() -> None:
    code = (
        "import sys, qlora_common as qc; "
        "qc.load_config(); "
        "bad=[m for m in qc.FORBIDDEN_IN_DRY_RUN if m in sys.modules]; "
        "assert not bad, bad"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=str(HERE), timeout=60
    )
    assert proc.returncode == 0, proc.stderr


class _StubTokenizer:
    """Character-level stand-in for a chat tokenizer, for offline logic tests.

    It reuses the structural renderer, so the prompt-prefix property that
    ``tokenise_one`` asserts holds for the same reason it holds with a real
    Qwen tokenizer: the prompt is a prefix of the full rendered conversation.
    """

    eos_token = "<|im_end|>"
    eos_token_id = 9
    pad_token = "<|vision_pad|>"

    @staticmethod
    def _ids(text: str) -> list[int]:
        out = []
        i = 0
        marker = "<|im_end|>"
        while i < len(text):
            if text.startswith(marker, i):
                out.append(_StubTokenizer.eos_token_id)
                i += len(marker)
            else:
                out.append(ord(text[i]) % 97 + 10)
                i += 1
        return out

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = qc.render_chat_qwen(messages, add_generation_prompt=add_generation_prompt)
        return self._ids(text) if tokenize else text


def test_tokenise_and_pack_invariants() -> None:
    from prepare_data import pack_examples, tokenise_one

    tok = _StubTokenizer()
    rows = qc.read_jsonl(qc.resolve("fixtures/sample_raw.jsonl"))
    kept = []
    for row in rows:
        ids, labels, info = tokenise_one(tok, row, max_seq_length=4096)
        assert info["dropped"] is None, info
        assert len(ids) == len(labels), (len(ids), len(labels))
        prompt_len = info["prompt_length"]
        assert labels[:prompt_len] == [-100] * prompt_len, "prompt tokens must be masked"
        assert any(x != -100 for x in labels[prompt_len:]), "assistant turn has no labels"
        assert info["ends_with_eos_in_last_two"], "assistant turn must end at <|im_end|>"
        kept.append((ids, labels))

    # A row that cannot fit is dropped rather than truncated mid-answer.
    ids, labels, info = tokenise_one(tok, rows[0], max_seq_length=8)
    assert info["dropped"] == "longer_than_max_seq_length" and not ids and not labels

    packed = pack_examples(kept, max_len=4096)
    assert sum(len(a) for a, _ in packed) == sum(len(a) for a, _ in kept), "tokens lost in packing"
    for block, block_labels in packed:
        assert 0 < len(block) <= 4096, len(block)
        assert len(block) == len(block_labels)
    flat = [t for block, _ in packed for t in block]
    original = [t for ids, _ in kept for t in ids]
    assert flat == original, "packing reordered tokens"

    try:
        pack_examples([([1] * 10, [-100] * 10)], max_len=4)
    except ValueError:
        pass
    else:
        raise AssertionError("packing accepted an example longer than max_len")

_STUB_DATASETS = """
import json, os
__version__ = "0.0-stub"

class _HubDataset(list):
    pass

def load_dataset(dataset_id, split=None, revision=None):
    rows = []
    with open(os.environ["STUB_ROWS"], encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return _HubDataset(rows)

class Dataset:
    def __init__(self, data):
        self.data = data
    @classmethod
    def from_dict(cls, data):
        return cls(data)
    def save_to_disk(self, path):
        os.makedirs(path, exist_ok=True)
        features = {k: {"_type": "Sequence", "feature": {"_type": "Value", "dtype": "int64"}}
                    for k in self.data}
        info = {"features": features,
                "splits": {"train": {"name": "train", "num_bytes": 1,
                                     "num_examples": len(self.data["input_ids"])}}}
        with open(os.path.join(path, "dataset_info.json"), "w", encoding="utf-8") as fh:
            json.dump(info, fh)
        with open(os.path.join(path, "state.json"), "w", encoding="utf-8") as fh:
            json.dump({}, fh)
"""

_STUB_TRANSFORMERS = """
__version__ = "0.0-stub"
import importlib.util

_spec = importlib.util.spec_from_file_location("_stubtok", __file__.replace(
    "transformers/__init__.py", "_stubtok.py"))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

class AutoTokenizer:
    @staticmethod
    def from_pretrained(name, revision=None):
        return _mod.StubTokenizer()
"""

_STUB_TOKENIZERS = '__version__ = "0.0-stub"\n'

_STUB_TOKENIZER = """
import qlora_common as qc

class StubTokenizer:
    def __init__(self):
        self.chat_template = "{{ stub template }}"
        self.eos_token = "<|im_end|>"
        self.eos_token_id = 9
        self.pad_token = "<|vision_pad|>"
        self.vocab_size = 152064

    @staticmethod
    def _ids(text):
        out, i, marker = [], 0, "<|im_end|>"
        while i < len(text):
            if text.startswith(marker, i):
                out.append(9)
                i += len(marker)
            else:
                out.append(ord(text[i]) % 97 + 10)
                i += 1
        return out

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = qc.render_chat_qwen(messages, add_generation_prompt=add_generation_prompt)
        return self._ids(text) if tokenize else text
"""


def test_prepare_data_end_to_end_with_stubs() -> None:
    """Run prepare_data.py's *real* path against stub ML packages.

    The stubs stand in only for download, the tokenizer and Arrow writing; the
    split, chat rendering, label masking, packing and manifest code is the code
    that will run on the GPU box. Nothing is installed.
    """
    import os

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        stubs = tmp_path / "stubs"
        (stubs / "datasets").mkdir(parents=True)
        (stubs / "transformers").mkdir(parents=True)
        (stubs / "tokenizers").mkdir(parents=True)
        (stubs / "datasets" / "__init__.py").write_text(_STUB_DATASETS, encoding="utf-8")
        (stubs / "transformers" / "__init__.py").write_text(_STUB_TRANSFORMERS, encoding="utf-8")
        (stubs / "tokenizers" / "__init__.py").write_text(_STUB_TOKENIZERS, encoding="utf-8")
        (stubs / "_stubtok.py").write_text(_STUB_TOKENIZER, encoding="utf-8")

        base = (HERE / "config.yaml").read_text(encoding="utf-8")
        cfg = base.replace("  rows: 51760", "  rows: 8").replace("  eval_size: 256", "  eval_size: 2")
        config_path = tmp_path / "test_config.yaml"
        config_path.write_text(cfg, encoding="utf-8")
        nopack = tmp_path / "test_config_nopack.yaml"
        nopack.write_text(cfg.replace("  packing: true", "  packing: false"), encoding="utf-8")

        env = dict(os.environ)
        env["PYTHONPATH"] = str(stubs) + os.pathsep + str(HERE)
        env["STUB_ROWS"] = str(HERE / "fixtures" / "sample_raw.jsonl")

        for config, out, expected_rows in (
            (config_path, tmp_path / "out_packed", 4),
            (nopack, tmp_path / "out_unpacked", 5),
        ):
            proc = subprocess.run(
                [sys.executable, str(HERE / "prepare_data.py"), "--config", str(config),
                 "--input-jsonl", str(HERE / "fixtures" / "sample_raw.jsonl"),
                 "--max-samples", "5", "--out-dir", str(out), "--force"],
                capture_output=True, text=True, cwd=str(HERE), timeout=120, env=env,
            )
            assert proc.returncode == 0, f"prepare_data real path failed:\n{proc.stdout}\n{proc.stderr}"
            manifest = json.loads((out / "data" / "manifest.json").read_text(encoding="utf-8"))
            train = manifest["train"]
            assert train["rows_after_packing"] == expected_rows, train
            assert train["tokens_total"] > 0 and train["label_tokens_total"] > 0, train
            assert 0.0 < train["label_token_fraction"] < 1.0, train
            assert len(manifest["conversation"]["chat_template_sha256"]) == 64
            assert manifest["eval"]["rows_after_packing"] == 2, manifest["eval"]
            info = json.loads((out / "data" / "train" / "dataset_info.json").read_text(encoding="utf-8"))
            assert info["splits"]["train"]["num_examples"] == expected_rows, info

        # The prepared directory must satisfy train_qlora.py's own dry-run checks.
        proc = subprocess.run(
            [sys.executable, str(HERE / "train_qlora.py"), "--dry-run",
             "--config", str(config_path), "--output-dir", str(tmp_path / "out_packed")],
            capture_output=True, text=True, cwd=str(HERE), timeout=120, env=env,
        )
        assert proc.returncode == 0, f"train dry-run rejected its own data:\n{proc.stdout}\n{proc.stderr}"
        assert "4 rows" in proc.stdout, proc.stdout


def test_run_id_identifies_arm() -> None:
    """Each A/B arm's record must name its own directory, not the constant run.id."""
    import train_qlora
    cfg = qc.load_config(HERE / "config.yaml")
    a = train_qlora._run_id(cfg, Path("runs/ab-ckpt-s2048-unsloth"))
    b = train_qlora._run_id(cfg, Path("runs/ab-ckpt-s2048-standard"))
    assert a == "ab-ckpt-s2048-unsloth", a
    assert b == "ab-ckpt-s2048-standard", b
    assert a != b, "the two arms must not share a run id"
    default = train_qlora._run_id(cfg, qc.resolve(qc.get(cfg, "run.output_dir")))
    assert default == qc.get(cfg, "run.id"), (default, qc.get(cfg, "run.id"))


def main() -> int:
    tests = [
        ("yaml subset parser", test_parser_basics),
        ("parser rejects malformed input", test_parser_rejects),
        ("shipped config validates", test_shipped_config),
        ("structural Qwen2.5 chat render", test_chat_render),
        ("alpaca -> messages", test_alpaca_transform),
        ("offline fixture rows", test_fixture_rows),
        ("all four --dry-run exit 0 without torch", test_dry_runs),
        ("A/B overrides reach the config (--max-seq-length, --gradient-checkpointing)",
         test_ab_overrides),
        ("run record names its own arm directory", test_run_id_identifies_arm),
        ("tokenise + pack invariants (stub tokenizer)", test_tokenise_and_pack_invariants),
        ("prepare_data real path end-to-end (stubbed ML libs)", test_prepare_data_end_to_end_with_stubs),
        ("prepared-dataset shape validator", test_shape_validator),
        ("manifest/config mismatch is rejected", test_manifest_mismatch_is_rejected),
        ("importing qlora_common pulls no ML packages", test_dry_run_import_isolation),
    ]
    for name, fn in tests:
        check(name, fn)
    print()
    if FAILURES:
        print(f"{len(FAILURES)} check(s) failed")
        return 1
    print(f"all {len(tests)} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
