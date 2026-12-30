"""CLI input validation, file handling and configuration overrides."""

import dataclasses
import hashlib
import json
import os
import traceback
from pathlib import Path

import pandas as pd

EXIT_OK, EXIT_FAIL, EXIT_INPUT, EXIT_ERROR = 0, 1, 2, 3
MAX_JSON_BYTES = 16 * 2**20  # largest run record, report or prep.json that is read


class InputError(Exception):
    def __init__(self, msg, column=None):
        super().__init__(msg)
        self.column = column


def read_json(path, name=None):
    """The JSON object in the file at path; InputError if the file is larger than
    MAX_JSON_BYTES, is not valid JSON or its root is not an object."""
    name = name or path
    if Path(path).stat().st_size > MAX_JSON_BYTES:
        raise InputError(f"{name}: larger than {MAX_JSON_BYTES} bytes")
    try:
        obj = json.loads(Path(path).read_text())
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise InputError(f"{name}: not a JSON file ({e})") from e
    if not isinstance(obj, dict):
        raise InputError(
            f"{name}: the JSON root must be an object, not a list or value"
        )
    return obj


def read_run_record(path, name=None):
    """The run record at path (read_json); InputError if a part that the checks read
    has another shape: 'protection' an object with a numeric teacher weight, the
    counts numbers, and coverage and local_data_coverage valid when present."""
    from .support import coverage_problems, data_problems

    name = name or path
    rec = read_json(path, name)
    prot = rec.get("protection")
    if prot is not None and not (
        isinstance(prot, dict) and _number_or_none(prot.get("teacher_weight"))
    ):
        raise InputError(f"{name}: 'protection' is not an object with a teacher weight")
    for k in ("n_train_blocks", "n_train_windows"):
        if not _number_or_none(rec.get(k)):
            raise InputError(f"{name}: '{k}' is not a number")
    for k, fn in (
        ("coverage", coverage_problems),
        ("local_data_coverage", data_problems),
    ):
        if rec.get(k) is not None and fn(rec[k]):
            raise InputError(f"{name}: '{k}' is not complete: " + "; ".join(fn(rec[k])))
    return rec


def _number_or_none(v):
    return v is None or (isinstance(v, (int, float)) and not isinstance(v, bool))


def same_file(a, b) -> bool:
    """True if the paths a and b name the same file (resolved paths; samefile for
    existing files)."""
    a, b = Path(a), Path(b)
    try:
        if a.exists() and b.exists():
            return a.samefile(b)
    except OSError:
        pass
    return a.resolve() == b.resolve()


def check_outputs(outputs, inputs):
    """InputError if an output file is one of the input files (before any work)."""
    for o in outputs:
        for i in inputs:
            if i is not None and same_file(o, i):
                raise InputError(
                    f"the output {o} is the input file {i}; give another output path"
                )


def prep_files(d):
    return [Path(d) / n for n in ("blocks.parquet", "windows.parquet", "prep.json")]


def _named_in(source, key) -> bool:
    """True if key is a column name of the schema or a string literal in the file
    source (the column names that an adapter asks for)."""
    from .schema import BY_NAME

    if key in BY_NAME:
        return True
    try:
        text = Path(source).read_text()
    except (OSError, TypeError, UnicodeDecodeError):
        return False
    return f'"{key}"' in text or f"'{key}'" in text


def data_error(e, operation, source=None):
    """InputError for an exception raised while reading or converting the user data.
    The message holds the class of the exception, the operation and the place (the
    function and line of the innermost frame in the file `source`, else of the
    innermost frame), never the message of the exception, which can hold a value of
    the data. A KeyError names its key (a missing column) only if the key is a column
    name of the schema or a string literal in `source`, so never a value that only
    the data holds."""
    frames = traceback.extract_tb(e.__traceback__)
    src = os.path.realpath(source) if source else None
    inner = [f for f in frames if src and os.path.realpath(f.filename) == src]
    if inner:
        where = f" in {inner[-1].name}, line {inner[-1].lineno} of the adapter"
    elif frames:
        f = frames[-1]
        where = f" in {f.name}, line {f.lineno} of {Path(f.filename).name}"
    else:
        where = ""
    column = None
    if isinstance(e, KeyError) and e.args and isinstance(e.args[0], str):
        if source is not None and _named_in(source, e.args[0]):
            column = e.args[0]
    msg = f"{operation} failed: {type(e).__name__}{where}"
    if column is not None:
        msg += f": column '{column}' not found"
    msg += " (the message of the error is not shown: it can hold a value of the data)"
    return InputError(msg, column)


# ---------------------------------------------------------------- helpers
def load_samples(args, raw=False):
    from .adapters import get_adapter, read_table
    from .config import resolve

    data, adapter = resolve(args.data, args.adapter)
    if not data:
        raise InputError(
            "no data path: give DATA, set NEURALFUEL_DATA or write local.toml"
        )
    if not Path(data).exists():
        raise InputError(f"data file not found: {data}")
    if raw:
        try:
            return read_table(data), "raw"
        except Exception as e:  # noqa: BLE001
            raise data_error(e, "reading the raw file") from None
    try:
        fn = get_adapter(adapter)
    except KeyError as e:
        raise InputError(e.args[0]) from e
    except (ImportError, AttributeError) as e:
        raise InputError(str(e)) from e
    try:
        return fn(data), adapter
    except Exception as e:  # noqa: BLE001
        source = getattr(getattr(fn, "__code__", None), "co_filename", None)
        raise data_error(e, f"adapter '{adapter}'", source) from None


def load_prepared(d):
    """(blocks, windows, PrepConfig) of a folder written by 'prep'; the preparation
    settings come from its prep.json."""
    from .prep import PrepConfig

    d = Path(d)
    if not (d / "blocks.parquet").exists():
        raise InputError(f"{d}: no blocks.parquet; run 'neuralfuel prep' first")
    if not (d / "prep.json").exists():
        raise InputError(
            f"{d}: no prep.json (it records the preparation settings); run "
            "'neuralfuel prep' again"
        )
    cfg = read_json(d / "prep.json").get("config")
    try:
        cfg = PrepConfig(
            **{k: tuple(v) if isinstance(v, list) else v for k, v in cfg.items()}
        )
    except (TypeError, AttributeError) as e:
        raise InputError(f"{d}/prep.json: invalid preparation settings ({e})") from e
    blocks = pd.read_parquet(d / "blocks.parquet")
    return blocks, pd.read_parquet(d / "windows.parquet"), cfg


def load_weights(path):
    """Load a file or select the default model for an ICAO type."""
    from .model import load

    try:
        return load(path)
    except (FileNotFoundError, ValueError) as e:
        raise InputError(str(e)) from e


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _typed(cur, v, text, key):
    """The value v (JSON-decoded text) in the type of the current value cur."""

    def bad(kind):
        return InputError(f"--set {key}: needs {kind}, got '{text}'")

    def number(x):
        return isinstance(x, (int, float)) and not isinstance(x, bool)

    if dataclasses.is_dataclass(cur):
        raise InputError(f"--set {key}: a group of settings; give one of its fields")
    if isinstance(cur, bool):
        if not isinstance(v, bool):
            raise bad("true or false")
        return v
    if isinstance(cur, int) or cur is None:
        if v is None and cur is None:
            return None
        if isinstance(v, int) and not isinstance(v, bool):
            return v
        raise bad("an integer")
    if isinstance(cur, float):
        if not number(v):
            raise bad("a number")
        return float(v)
    if isinstance(cur, str):
        return text
    if isinstance(cur, tuple):
        if not (isinstance(v, list) and len(v) == len(cur) and all(map(number, v))):
            raise bad(f"a list of {len(cur)} numbers")
        return tuple(float(x) for x in v)
    raise bad(type(cur).__name__)


def set_field(obj, key, value):
    """Set a (nested, dot-separated) dataclass field from a text value; InputError for
    an unknown field or a value of the wrong type."""
    *parents, last = key.split(".")
    for name in [*parents, last]:
        if not dataclasses.is_dataclass(obj) or name not in {
            f.name for f in dataclasses.fields(obj)
        }:
            raise InputError(f"unknown setting '{key}'")
        if name != last:
            obj = getattr(obj, name)
    try:
        v = json.loads(value)
    except json.JSONDecodeError:
        v = value
    setattr(obj, last, _typed(getattr(obj, last), v, value, key))


def set_fields(obj, items):
    """Apply the KEY=VALUE items of --set to the dataclass obj."""
    for kv in items or []:
        if "=" not in kv:
            raise InputError(f"--set needs key=value, got '{kv}'")
        set_field(obj, *kv.split("=", 1))


def positive(name, v):
    if v is not None and v < 1:
        raise InputError(f"{name} must be 1 or more, got {v}")


def fmt_number(v):
    return f"{v:.4g}" if isinstance(v, float) else str(v)


# ---------------------------------------------------------------- commands
