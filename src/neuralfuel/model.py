"""Checkpoint storage and model selection.

Each model has a tier and an accuracy statement (`tier`, `accuracy`):

  recorder  trained on flight-recorder data
  osint     trained from open data with a required accuracy statement
  acropole  experimental student trained on predictions from DGAC Acropole

The accuracy statement is None or a dict with the keys of ACCURACY: the estimated
cruise fuel error in per cent (the error of the cruise fuel flow at one state, or None),
the systematic uncertainty in per cent (one factor for all states, or None)
and the phases in which the model is valid (a list from PHASES).
The statement holds inside the data coverage.

`load` takes the path of a model file, or an ICAO type designator that it looks up in
the models folder (`models_dir`): the folder `models/<type>/` holds the model files
of the type. The tier, the engine family and the size come from the metadata of each
file, not from its name; `list_models` lists them. With `tier=None`, `load` takes the
pooled OSINT model first, then recorder, then engine-specific OSINT.
Select Acropole explicitly with tier="acropole".

`load` reads only files of WEIGHTS_FORMAT. It refuses a file larger than
MAX_FILE_BYTES, an architecture outside MAX_LAYERS and MAX_HIDDEN and a coverage that
neuralfuel.support.coverage_problems refuses before it builds the network.
"""

import hashlib
import io
import math
import os
import re
from pathlib import Path

import numpy as np
import torch

from .aircraft import SIZES, from_dict, size_of
from .network import TEMPERATURE_RULES, FuelFlowNet
from .prep import FEATURES
from .privacy import NUM, enum
from .support import coverage_problems

WEIGHTS_FORMAT = "neuralfuel-weights-1"

MAX_FILE_BYTES = 64 * 2**20  # the standard size is about 0.1 MB
MAX_LAYERS, MAX_HIDDEN = 8, 1024
TIERS = ("recorder", "osint", "acropole")
PHASES = ("climb", "cruise", "descent")
# the accuracy statement (format of neuralfuel.privacy.allowed; accuracy_problems
# checks the types strictly)
ACCURACY = {
    "cruise_fuel_error_pct": NUM,
    "systematic_uncertainty_pct": NUM,
    "valid_phases": [enum(*PHASES)],
}
MODELS_ENV = "NEURALFUEL_MODELS"  # environment variable of the models folder
REPOSITORY = "https://github.com/open-aviation/neuralfuel"


def accuracy_problems(tier, accuracy) -> list:
    """What is wrong with a tier and an accuracy statement (empty if nothing): the
    tier one of TIERS; the statement None (not for 'osint') or a dict with exactly the
    keys of ACCURACY, a nullable nonnegative cruise fuel error, a systematic
    uncertainty that is None or a finite number of 0 or more, and a non-empty list of
    distinct PHASES."""

    def pct(v):
        return (
            isinstance(v, (int, float))
            and not isinstance(v, bool)
            and math.isfinite(v)
            and v >= 0
        )

    if tier not in TIERS:
        return [f"tier must be one of {TIERS}, got {tier!r}"]
    if accuracy is None:
        return ["an OSINT-tier model needs an accuracy statement"] * (tier == "osint")
    if not isinstance(accuracy, dict) or set(accuracy) != set(ACCURACY):
        return [f"the accuracy statement must be a dict with the keys {list(ACCURACY)}"]
    out = []
    if accuracy["cruise_fuel_error_pct"] is not None and not pct(
        accuracy["cruise_fuel_error_pct"]
    ):
        out.append("cruise_fuel_error_pct must be None or a finite number of 0 or more")
    su = accuracy["systematic_uncertainty_pct"]
    if su is not None and not pct(su):
        out.append(
            "systematic_uncertainty_pct must be None or a finite number of 0 or more"
        )
    ph = accuracy["valid_phases"]
    if not (
        isinstance(ph, list)
        and ph
        and all(isinstance(v, str) and v in PHASES for v in ph)
        and len(set(ph)) == len(ph)
    ):
        out.append(f"valid_phases must be a non-empty list of distinct {PHASES}")
    return out


def save(model: FuelFlowNet, path, meta=None):
    """Weights file: architecture, input names, temperature rule, aircraft settings,
    coverage, tier, accuracy statement and the state (with
    standardization). ValueError for a tier or accuracy statement that
    accuracy_problems refuses and for a coverage that
    neuralfuel.support.coverage_problems refuses."""
    problems = accuracy_problems(model.tier, model.accuracy)
    if model.coverage is not None:
        problems += coverage_problems(model.coverage)
    if problems:
        raise ValueError("; ".join(problems))
    torch.save(
        {
            "format": WEIGHTS_FORMAT,
            "features": model.features,
            "hidden": model.hidden,
            "layers": model.layers,
            "temperature": model.temperature,
            "theta_exp": model.exponent(),
            "aircraft": model.aircraft.as_dict() if model.aircraft else None,
            "coverage": model.coverage,
            "constraints": model.constraints,
            "tier": model.tier,
            "accuracy": model.accuracy,
            "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "meta": meta or {},
        },
        path,
    )


def _read(path) -> dict:
    """The checkpoint dict of a weights file; ValueError for a file that is too large
    or not a weights file, of another format or with an invalid tier, accuracy
    statement or coverage."""
    if os.path.getsize(path) > MAX_FILE_BYTES:
        raise ValueError(f"{path}: larger than {MAX_FILE_BYTES} bytes")
    try:
        ck = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:  # pickle, zip and torch errors
        raise ValueError(f"{path}: not a {WEIGHTS_FORMAT} file ({e})") from e
    if not isinstance(ck, dict):
        raise ValueError(f"{path}: not a {WEIGHTS_FORMAT} file")  # noqa: TRY004
    fmt = ck.get("format")
    if fmt != WEIGHTS_FORMAT:
        raise ValueError(f"{path}: format '{fmt}' is not {WEIGHTS_FORMAT}")
    if "architecture" in ck:
        raise ValueError(f"{path}: unsupported checkpoint architecture")
    problems = accuracy_problems(ck.get("tier"), ck.get("accuracy"))
    if ck.get("teacher") is not None:
        problems.append("unsupported archived teacher metadata")
    if ck.get("coverage") is not None:
        problems += coverage_problems(ck["coverage"])
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems))
    return ck


def _load_file(path, device="cpu") -> FuelFlowNet:
    ck = _read(path)
    rule = ck.get("temperature")
    if list(ck.get("features") or []) != list(FEATURES):
        raise ValueError(f"{path}: inputs {ck.get('features')} differ from {FEATURES}")
    if rule not in TEMPERATURE_RULES:
        raise ValueError(f"{path}: unknown temperature rule '{rule}'")
    hidden, layers = ck.get("hidden"), ck.get("layers")
    if not (
        isinstance(hidden, int)
        and isinstance(layers, int)
        and 1 <= hidden <= MAX_HIDDEN
        and 1 <= layers <= MAX_LAYERS
    ):
        raise ValueError(
            f"{path}: architecture {layers} x {hidden} outside 1 to {MAX_LAYERS} "
            f"layers and 1 to {MAX_HIDDEN} units"
        )
    n = len(FEATURES) - (rule != "free")
    try:
        ac = from_dict(ck.get("aircraft"))
        model = FuelFlowNet(
            np.zeros(n), np.ones(n), 0.0, 1.0, hidden, layers, rule, 0.5, ac
        )
        model.load_state_dict(ck["state"])
    except (KeyError, TypeError, RuntimeError) as e:
        raise ValueError(f"{path}: invalid {WEIGHTS_FORMAT} file ({e})") from e
    model.coverage = ck.get("coverage")
    model.constraints = ck.get("constraints")
    model.tier = ck["tier"]
    model.accuracy = ck.get("accuracy")
    return model.to(device).eval()


def models_dir(models=None) -> Path:
    """The models folder: `models` if given, else the environment variable
    NEURALFUEL_MODELS, else the shared models of the installed package
    (neuralfuel/models), else the folder 'models' of the repository that holds this
    source file (an editable install of a clone). Does not depend on the current
    working directory."""
    if models or os.environ.get(MODELS_ENV):
        return Path(models or os.environ[MODELS_ENV])
    packaged = Path(__file__).parent / "models"
    return packaged if packaged.is_dir() else Path(__file__).parents[2] / "models"


def read_info(path) -> dict:
    """Type, engine family, tier, size, accuracy statement and data source of the
    coverage of a model file (from its metadata), and its path; type and engine are
    None for a file without aircraft settings, the data source None for a file
    without a coverage. Does not build the network."""
    ck = _read(path)
    ac = ck.get("aircraft")
    hidden, layers = ck.get("hidden"), ck.get("layers")
    try:
        t, e = (ac["type"], ac.get("engine") or "") if ac is not None else (None, None)
    except (KeyError, TypeError, AttributeError) as err:
        raise ValueError(f"{path}: invalid aircraft settings ({err})") from err
    return {
        "type": t,
        "engine": e,
        "tier": ck["tier"],
        "size": size_of(hidden, layers),
        "accuracy": ck.get("accuracy"),
        "data_source": (ck.get("coverage") or {}).get("data_source"),
        "path": str(path),
    }


def _no_models(folder) -> FileNotFoundError:
    return FileNotFoundError(
        f"no models folder {folder}: give an existing folder with models=... or the "
        f"environment variable {MODELS_ENV}. The shared models are part of the "
        f"package and of {REPOSITORY}"
    )


def list_models(models=None, type_=None) -> list:
    """read_info of every model file models/<type>/*.pt in the models folder
    (models_dir), sorted by type, engine, tier and size; only the type `type_`
    (case-insensitive) if it is given. Files without aircraft settings and files of
    another type than `type_` are left out. FileNotFoundError without the folder."""
    folder = models_dir(models)
    if not folder.is_dir():
        raise _no_models(folder)
    t = type_.lower() if type_ else "*"
    out = [read_info(p) for p in sorted(folder.glob(f"{t}/*.pt"))]
    out = [i for i in out if i["type"] is not None and (not type_ or i["type"] == t)]
    sizes = (*SIZES, "custom")
    return sorted(
        out,
        key=lambda i: (
            i["type"],
            i["engine"],
            TIERS.index(i["tier"]),
            sizes.index(i["size"]),
        ),
    )


def _describe(infos) -> str:
    return ", ".join(
        f"{i['engine'] or '(all engines)'} {i['tier']} {i['size']}" for i in infos
    )


def find(name, tier=None, engine=None, *, models=None) -> dict:
    """read_info of the model file that `load` takes for the type designator `name`
    (see load); ValueError if the tier or engine family is not
    available or the choice is ambiguous, FileNotFoundError without the models
    folder or without a model of the type."""
    folder = models_dir(models)
    if not folder.is_dir():
        raise _no_models(folder)
    t = name.lower()
    infos = list_models(folder, t)
    if not infos:
        types = sorted({i["type"] for i in list_models(folder)})
        raise FileNotFoundError(
            f"no model of type {t.upper()} in {folder}; available types: "
            + (", ".join(types) or "none")
        )
    if tier is not None and tier not in TIERS:
        raise ValueError(f"tier must be one of {TIERS} or None, got {tier!r}")
    found = infos
    if engine is not None:
        found = [i for i in found if i["engine"] == engine.lower()]
        if not found:
            raise ValueError(
                f"no {t.upper()} model with engine '{engine.lower()}'; available: "
                + _describe(infos)
            )
    if tier is None:
        if all(i["tier"] == "acropole" for i in found):
            raise ValueError(
                f"{t.upper()} has an experimental student; give tier='acropole'"
            )
        pooled = any(i["tier"] == "osint" and not i["engine"] for i in found)
        tier = (
            "osint"
            if pooled or not any(i["tier"] == "recorder" for i in found)
            else "recorder"
        )
    found = [i for i in found if i["tier"] == tier]
    if not found:
        raise ValueError(
            f"no {t.upper()} model of tier '{tier}'"
            + (f" with engine '{engine.lower()}'" if engine is not None else "")
            + "; available: "
            + _describe(infos)
        )
    if engine is None:  # the engine families of the chosen tier
        engines = sorted({i["engine"] for i in found})
        if len(engines) > 1 and "" in engines:  # the model for all engines
            found = [i for i in found if i["engine"] == ""]
        elif len(engines) > 1:
            raise ValueError(
                f"{t.upper()} has {tier} models of several engine families ("
                + ", ".join(e or "(all engines)" for e in engines)
                + "); give engine=...; available: "
                + _describe(infos)
            )
    if len(found) > 1:
        raise ValueError(
            "several model files with the same type, engine and tier: "
            + ", ".join(i["path"] for i in found)
        )
    return found[0]


def load(name, tier=None, engine=None, *, models=None, device="cpu") -> FuelFlowNet:
    """Load a file or look up an ICAO type in the models directory.

    By default prefer pooled OSINT, then recorder, then engine-specific OSINT.
    Select Acropole explicitly. Use engine="" for pooled models. For a path,
    supplied tier and engine must match the file. Architecture comes from the file.
    """
    p = Path(name)
    if p.is_file():
        model = _load_file(p, device)
        info = {"tier": model.tier, "engine": getattr(model.aircraft, "engine", None)}
        want = {"tier": tier, "engine": engine}
        for k, v in want.items():
            if v is not None and str(v).lower() != (info[k] or ""):
                raise ValueError(f"{p}: {k} is '{info[k]}', not '{v}'")
        return model
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_]{1,16}", name):
        raise FileNotFoundError(f"weights file not found: {name}")
    info = find(name, tier, engine, models=models)
    return _load_file(info["path"], device)


def read_meta(path) -> dict:
    """The 'meta' entry of a weights file (empty for a file without one)."""
    return _read(path).get("meta") or {}


def state_hash(model: FuelFlowNet) -> str:
    """SHA-256 of the parameters and buffers (independent of the file container)."""
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        buf = io.BytesIO()
        np.save(buf, v.detach().cpu().numpy())
        h.update(k.encode())
        h.update(buf.getvalue())
    return h.hexdigest()
