"""The fuel-flow network.

Inputs (in this order): Mach, ln delta, ln mass (kg), sin_gamma, acc_in, ln theta,
with delta the ISA pressure ratio at pressure altitude and theta = SAT / 288.15 K.
Output: ln(total fuel flow in kg/h). The fixed standardization constants of inputs
and output are buffers of the model, so they travel with the weights.

Temperature rule (setting `temperature`):
  fixed  ln F = c ln theta + g(M, ln delta, ln m, sin_gamma, acc_in), c = theta_exp
         (default 0.5), not trained;
  learn  the same with c a trained parameter that starts at theta_exp;
  free   ln F = g(all six inputs), ln theta is a network input.
All settings take the same six inputs.

The model also holds the aircraft-type settings (`aircraft`, neuralfuel.aircraft:
type, engine family and the aircraft limits of the constraints), the coverage
(`coverage`, neuralfuel.support: the data coverage, where measurements support the
model, its data source, and the model coverage, where the physical constraints hold)
and the settings of the physical constraints that the training used (`constraints`,
CONSTRAINT_SETTINGS of neuralfuel.losses.LossConfig: the region of the collocation
states and the limits of P1 to P6, and the P7 settings in 'drag_rise' when the
training used P7), so that the validation and the quality check test
the constraints that the model was trained with. `train` sets all three. A network
made in code (for example FuelFlowNet.from_data) has `coverage` and `constraints`
None, and `aircraft` None unless it is given; `save` and `load` keep these None
values. Without `constraints`, the validation and the quality check use the defaults
of LossConfig.

Each model also has a tier and an accuracy statement (`tier`, `accuracy`):

  recorder  trained on flight-recorder data (the default; a file without `tier` is a
            recorder model)
  osint     trained from open data; it needs an
            accuracy statement
  acropole  experimental student trained on predictions from DGAC Acropole

The accuracy statement is None or a dict with the keys of ACCURACY: the estimated
cruise fuel error in per cent (the error of the cruise fuel flow at one state, or None),
the
systematic uncertainty in per cent (the uncertainty of the fuel-flow level, one factor
for all states; or None) and the phases in which the model is valid (a list from
PHASES). The statement holds inside the data coverage.

Archived distilled networks retain their teacher metadata; other models have None. A
model trained further from it keeps them, as it keeps the tier and the accuracy
statement.

`load` takes the path of a model file, or an ICAO type designator that it looks up in
the models folder (`models_dir`): the folder `models/<type>/` holds the model files
of the type. The tier, the engine family and the size come from the metadata of each
file, not from its name; `list_models` lists them. With `tier=None`, `load` takes the
recorder model first, then an available OSINT fit with an OsintTierWarning once per
file. Acropole models require explicit selection.

`load` reads only files of WEIGHTS_FORMAT. It refuses a file larger than
MAX_FILE_BYTES, an architecture outside MAX_LAYERS and MAX_HIDDEN and a coverage that
neuralfuel.support.coverage_problems refuses before it builds the network.
"""

import hashlib
import io
import math
import os
import re
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import OsintTierWarning
from .aircraft import SIZES, Aircraft, from_dict, size_of
from .prep import FEATURES
from .privacy import CODE, NUM, VERSION, allowed, enum
from .support import coverage_problems

WEIGHTS_FORMAT = "neuralfuel-weights-1"
TEMPERATURE_RULES = ("fixed", "learn", "free")
MAX_FILE_BYTES = 64 * 2**20  # the standard size is about 0.1 MB
MAX_LAYERS, MAX_HIDDEN = 8, 1024
# a spread of an input below this share of its magnitude is a constant input
CONSTANT_RTOL = 1e-9
assert FEATURES[-1] == "ln_theta"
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


class FuelFlowNet(nn.Module):
    """MLP (by default 3 hidden layers of 64 softplus units) on standardized inputs.

    For 'fixed' and 'learn', x_mean and x_std hold the constants of the first five
    inputs and y_mean, y_std those of ln F - theta_exp ln theta.
    """

    def __init__(
        self,
        x_mean,
        x_std,
        y_mean,
        y_std,
        hidden=64,
        layers=3,
        temperature="fixed",
        theta_exp=0.5,
        aircraft: Aircraft | None = None,
    ):
        super().__init__()
        self.aircraft = aircraft
        self.coverage = None  # coverage (dict, neuralfuel.support) or None
        self.constraints = None  # constraint settings (dict) of the training or None
        self.tier = "recorder"  # one of TIERS
        self.accuracy = None  # accuracy statement (dict, ACCURACY) or None
        self.teacher = None  # settings of the grey-box teacher
        if temperature not in TEMPERATURE_RULES:
            raise ValueError(
                f"temperature must be one of {TEMPERATURE_RULES}, got '{temperature}'"
            )
        self.features = list(FEATURES)
        self.hidden, self.layers = hidden, layers
        self.temperature = temperature
        n_in = len(self.features) - (temperature != "free")
        mods, width = [], n_in
        for _ in range(layers):
            mods += [nn.Linear(width, hidden), nn.Softplus()]
            width = hidden
        mods.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*mods)
        for name, v in [
            ("x_mean", x_mean),
            ("x_std", x_std),
            ("y_mean", y_mean),
            ("y_std", y_std),
        ]:
            self.register_buffer(name, torch.as_tensor(v, dtype=torch.float32))
        c = torch.tensor(float(theta_exp))
        if temperature == "learn":
            self.theta_exp = nn.Parameter(c)
        elif temperature == "fixed":
            self.register_buffer("theta_exp", c)

    @classmethod
    def from_data(
        cls,
        blocks,
        hidden=64,
        layers=3,
        temperature="fixed",
        theta_exp=0.5,
        aircraft=None,
    ):
        """New network with standardization constants from the training blocks."""
        x = blocks[FEATURES].to_numpy(dtype=float)
        y = blocks["ln_ff"].to_numpy(dtype=float)
        if temperature != "free":
            y = y - theta_exp * x[:, -1]
            x = x[:, :-1]
        mean, sd = x.mean(0), x.std(0)
        # a constant input (also one with a spread from rounding only) stays finite
        # after standardization
        sd[sd <= CONSTANT_RTOL * np.maximum(np.abs(mean), 1.0)] = 1.0
        return cls(
            mean,
            sd,
            y.mean(),
            y.std(),
            hidden,
            layers,
            temperature,
            theta_exp,
            aircraft,
        )

    @property
    def size(self):
        """'standard' or 'custom' (see neuralfuel.aircraft.SIZES)."""
        return size_of(self.hidden, self.layers)

    def exponent(self):
        """The temperature exponent c (float), None for the 'free' setting."""
        return None if self.temperature == "free" else float(self.theta_exp.detach())

    def forward(self, x):
        """x: (..., 6) inputs -> ln fuel flow (kg/h), shape (...)."""
        if self.temperature == "free":
            z = self.net((x - self.x_mean) / self.x_std)
            return self.y_mean + self.y_std * z.squeeze(-1)
        z = self.net((x[..., :-1] - self.x_mean) / self.x_std)
        return self.theta_exp * x[..., -1] + (self.y_mean + self.y_std * z.squeeze(-1))

    def ln_ff_state(self, p):
        """ln fuel flow at flight states p = (M, ln delta, ln m, eps, ln theta).

        Still air: the energy rate eps is realized by the flight-path angle, so
        sin_gamma = eps and acc_in = 0.
        """
        m, lnd, lnm, eps, lnth = p.unbind(-1)
        return self.forward(
            torch.stack([m, lnd, lnm, eps, torch.zeros_like(eps), lnth], -1)
        )


GREYBOX_FORMAT = "neuralfuel-greybox-1"
# the settings of a grey box (format of neuralfuel.privacy.allowed)
TEACHER = {
    "format": enum(GREYBOX_FORMAT),
    "type": CODE,
    "aerox_version": VERSION,
    "n_engines": NUM,
    "tsfc_cruise": NUM,  # kg/(N s), one engine at the cruise point
    "cruise_thrust_n": NUM,  # one engine
    "cruise_mach": NUM,
    "cruise_alt_ft": NUM,
    "idle_ff_kgs": NUM,  # one engine
    "level": NUM,
    "mach_exp": NUM,
    "thrust_exp": NUM,
    "drag_scale": NUM,
}
ENGINE_KEYS = (
    "tsfc_cruise",
    "cruise_thrust_n",
    "cruise_mach",
    "cruise_alt_ft",
    "idle_ff_kgs",
)


def _number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def teacher_problems(t) -> list:
    """What is wrong with grey-box settings (empty if nothing): a dict with exactly
    the keys of TEACHER, the format GREYBOX_FORMAT, a type code, finite numbers,
    positive engine constants and drag scale, and an integer number of engines of 1
    or more."""
    if not isinstance(t, dict) or set(t) != set(TEACHER):
        return [f"the teacher settings must be a dict with the keys {list(TEACHER)}"]
    kept, dropped = allowed(t, TEACHER, "teacher")
    out = [f"{p} has another shape" for p in dropped]
    if t["format"] != GREYBOX_FORMAT:
        out.append(f"teacher format must be {GREYBOX_FORMAT}")
    nums = [k for k in TEACHER if TEACHER[k] == NUM]
    bad = [k for k in nums if not _number(t[k])]
    out += [f"teacher {k} must be a finite number" for k in bad]
    if not bad:
        pos = [*ENGINE_KEYS, "drag_scale", "n_engines"]
        out += [f"teacher {k} must be positive" for k in pos if t[k] <= 0]
        if not float(t["n_engines"]).is_integer():
            out.append("teacher n_engines must be an integer")
    return out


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
    coverage, tier, accuracy statement, teacher settings and the state (with
    standardization). ValueError for a tier or accuracy statement that
    accuracy_problems refuses, for teacher settings that
    teacher_problems refuses and for a coverage that
    neuralfuel.support.coverage_problems refuses."""
    problems = accuracy_problems(model.tier, model.accuracy)
    if model.teacher is not None:
        problems += teacher_problems(model.teacher)
    if model.coverage is not None:
        problems += coverage_problems(model.coverage)
    if problems:
        raise ValueError("; ".join(problems))
    torch.save(
        {
            "format": WEIGHTS_FORMAT,
            **(
                {"architecture": model.architecture, "size": model.size}
                if hasattr(model, "architecture")
                else {}
            ),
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
            "teacher": model.teacher,
            "state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "meta": meta or {},
        },
        path,
    )


def _read(path) -> dict:
    """The checkpoint dict of a weights file; ValueError for a file that is too large
    or not a weights file, of another format or with an invalid tier, accuracy
    statement, teacher settings or coverage."""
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
        from .joint import JointFuelFlowNet

        if (
            ck["architecture"] != JointFuelFlowNet.architecture
            or not isinstance(ck.get("size"), str)
            or ck["size"] not in SIZES
            or (ck.get("hidden"), ck.get("layers"), ck.get("temperature"))
            != (12, 1, "fixed")
        ):
            raise ValueError(f"{path}: invalid structured architecture or size")
    problems = accuracy_problems(ck.get("tier", "recorder"), ck.get("accuracy"))
    if ck.get("teacher") is not None:
        problems += teacher_problems(ck["teacher"])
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
        if "architecture" in ck:
            from .joint import JointFuelFlowNet

            model = JointFuelFlowNet(ck["size"], ac)
        else:
            model = FuelFlowNet(
                np.zeros(n), np.ones(n), 0.0, 1.0, hidden, layers, rule, 0.5, ac
            )
        model.load_state_dict(ck["state"])
    except (KeyError, TypeError, RuntimeError) as e:
        raise ValueError(f"{path}: invalid {WEIGHTS_FORMAT} file ({e})") from e
    model.coverage = ck.get("coverage")
    model.constraints = ck.get("constraints")
    model.tier = ck.get("tier", "recorder")
    model.accuracy = ck.get("accuracy")
    model.teacher = ck.get("teacher")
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
        "tier": ck.get("tier", "recorder"),
        "size": ck["size"] if "architecture" in ck else size_of(hidden, layers),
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


_WARNED = set()  # files of an OsintTierWarning


def osint_tier_warning(info) -> str:
    """The text of the OsintTierWarning of the model file `info` (read_info)."""
    acc = info["accuracy"]
    cruise = acc["cruise_fuel_error_pct"]
    cruise_text = f"{cruise:g} %" if cruise is not None else "unmeasured"
    su = acc["systematic_uncertainty_pct"]
    invalid = [p for p in PHASES if p not in acc["valid_phases"]]
    return (
        f"using the OSINT-tier model for {info['type'].upper()}"
        + (f" {info['engine']}" if info["engine"] else "")
        + f" ({Path(info['path']).name}): estimated cruise fuel error "
        f"{cruise_text}, systematic uncertainty "
        + (f"{su:g} %" if su is not None else "not given")
        + f", valid phases: {', '.join(acc['valid_phases'])}"
        + (f"; not valid: {', '.join(invalid)}" if invalid else "")
        + ". Give tier='osint' to load it without this warning."
    )


def find(name, tier=None, engine=None, size=None, models=None) -> dict:
    """read_info of the model file that `load` takes for the type designator `name`
    (see load); ValueError if the tier, the engine family or the size is not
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
        tier = "recorder" if any(i["tier"] == "recorder" for i in found) else "osint"
    found = [i for i in found if i["tier"] == tier]
    if not found:
        raise ValueError(
            f"no {t.upper()} model of tier '{tier}'"
            + (f" with engine '{engine.lower()}'" if engine is not None else "")
            + "; available: "
            + _describe(infos)
        )
    if size is None:
        sizes = {i["size"] for i in found}
        size = sizes.pop() if tier == "acropole" and len(sizes) == 1 else "standard"
    sized = [i for i in found if i["size"] == size]
    if not sized:
        eng = engine.lower() if engine is not None else found[0]["engine"]
        raise ValueError(
            f"no {t.upper()} model of size '{size}' and tier '{tier}'"
            + (
                f" with engine '{eng}'"
                if len({i["engine"] for i in found}) == 1
                else ""
            )
            + "; available: "
            + _describe(infos)
        )
    found = sized
    if engine is None:  # the engine families of the chosen tier and size
        engines = sorted({i["engine"] for i in found})
        if len(engines) > 1 and "" in engines:  # the model for all engines
            found = [i for i in found if i["engine"] == ""]
        elif len(engines) > 1:
            raise ValueError(
                f"{t.upper()} has {tier} {size} models of several engine families ("
                + ", ".join(e or "(all engines)" for e in engines)
                + "); give engine=...; available: "
                + _describe(infos)
            )
    if len(found) > 1:
        raise ValueError(
            "several model files with the same type, engine, tier and size: "
            + ", ".join(i["path"] for i in found)
        )
    return found[0]


def load(
    name, tier=None, engine=None, size=None, models=None, device="cpu"
) -> FuelFlowNet:
    """A model from a file path or an ICAO type designator.

    name: the path of an existing model file, or a type designator such as "a320"
    (case-insensitive, letters, digits and '_'). Another name that is not an
    existing file raises FileNotFoundError.

    For a path, tier, engine and size are checks: a given value that differs from
    the metadata of the file raises ValueError.

    For a type designator, the model is chosen among the files models/<type>/*.pt of
    the models folder (models_dir: `models`, else NEURALFUEL_MODELS, else the
    shared models of the package)
    by their metadata:
      tier    None: the recorder model, else the OSINT-tier model with an
              OsintTierWarning once per file. Select experimental Acropole students
              explicitly with tier='acropole' or by checkpoint path.
      engine  None: the only engine family of the chosen tier; with several, the
              model for all engines of the type (no engine family), and
              ValueError if the tier has no such model; a code such as
              'cfm56_5b', or '' for the model for all engines of the type
    The model that load(<type>) gives with the default arguments is the main model
    of the type.
      size    None selects the shared architecture. An explicit size checks the model.
    A tier, engine or size that the type does not have raises ValueError with the
    list of the available models; there is no fallback.
    """
    p = Path(name)
    if p.is_file():
        info = read_info(p)
        want = {"tier": tier, "engine": engine, "size": size}
        for k, v in want.items():
            if v is not None and str(v).lower() != (info[k] or ""):
                raise ValueError(f"{p}: {k} is '{info[k]}', not '{v}'")
        return _load_file(p, device)
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_]{1,16}", name):
        raise FileNotFoundError(f"weights file not found: {name}")
    info = find(name, tier, engine, size, models)
    if tier is None and info["tier"] == "osint":
        key = str(Path(info["path"]).resolve())
        if key not in _WARNED:
            # marked after warn returns: a filter that makes the warning an error
            # raises at each load
            warnings.warn(osint_tier_warning(info), OsintTierWarning, stacklevel=2)
            _WARNED.add(key)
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
