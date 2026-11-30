"""Grey-box fuel-flow model: aerox drag and a corrected engine law.

Required thrust in the still-air form of the model inputs (eps = sin_gamma + acc_in):

    T = k_D D + m g eps,  D = 0.5 gamma p0 delta M^2 S CD(CL, M, h)

CD is the closed-form drag model of aerox for the type (aerox.models.drag,
build_drag_model(...).expression(), with wave drag), evaluated in torch. CL is that of
level flight (lift = weight) with the aerox wing area S, and h is the ISA pressure
altitude, so D at a fixed Mach, pressure altitude and mass does not depend on the
temperature.

Engine law in corrected form (Tc = T / delta, Fc = F / (delta sqrt(theta))):

    Tp     = s softplus(Tc / s),  s = 0.02 T_ref            (thrust kept positive)
    Fc_pow = c0 exp(level) Tp (M / M_ref)^b (Tp / T_ref)^q
    Fc     = (Fc_pow^4 + F_idle^4)^(1/4)                    (smooth idle floor)
    ln F   = ln delta + 0.5 ln theta + ln Fc

computed in logarithms (ln Tp linear in Tc below Tc / s = SOFT_THRUST_TAIL, where it
equals ln s + Tc / s to float rounding), so the output and its gradient stay finite far
below idle thrust in float32 and float64. Here c0 = TSFC at the cruise point /
sqrt(theta at the cruise altitude, ISA), T_ref = n x cruise thrust of one engine / delta
at the cruise altitude, M_ref the cruise Mach and F_idle = n x idle fuel flow of one
engine (n engines). The engine constants come from the ICAO engine databank table of
aerox (`engine_constants`) or from the caller. Parameters: `level` (ln of a factor on
c0; it is fitted outside the package, for example to sparse fuel totals from open data,
and is an input number here), `mach_exp` b, `thrust_exp` q and `drag_scale` k_D. The
temperature rule is the fixed rule of neuralfuel (exponent 0.5), so the model takes the
same six inputs as the network (neuralfuel.prep.FEATURES).

The settings of a grey box (TEACHER) are a JSON-ready dict; a network distilled from
it (neuralfuel.train.distil) stores them in the model file (FuelFlowNet.teacher) and
the run record, so the deviation from the teacher can be checked later
(`teacher_deviation`).

`read_settings` reads the settings file of an OSINT-tier model (TOML): the aircraft
type, the grey box, the assumed operation, the accuracy statement and the data
coverage of the evidence of the level (`data_coverage_box`).
`operation_blocks` draws states of the assumed operation; they give a part of the
distillation pool, the lift-coefficient bound of P7 and the standardization of a
distilled network. The assumed operation is a training input only, not a coverage.
"""

import math
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from . import atmos
from .aircraft import Aircraft, aircraft
from .losses import LossConfig, envelope, sample_collocation, still_air_inputs
from .privacy import CODE, NUM, VERSION, allowed, enum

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
PARAMETERS = ("level", "mach_exp", "thrust_exp", "drag_scale")
DEFAULTS = {"mach_exp": 0.47, "thrust_exp": 0.0, "drag_scale": 1.0}
SOFT_THRUST = 0.02  # scale of the smooth thrust floor, share of T_ref
# lower bound of Tc / s in the smooth thrust floor: below it ln Tp is linear in Tc
# (softplus(-30) = 9.4e-14, so ln softplus(u) = u to 5e-14; float32 does not underflow)
SOFT_THRUST_TAIL = -30.0
IDLE_POWER = 4.0  # exponent of the smooth maximum of the powered and idle flows
# teacher deviation: still-air states over the type envelope at powered states
DEVIATION_EPS = (-0.005, 0.08)
DEVIATION_STATES = 200_000
DEVIATION_SEED = 991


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


def engine_constants(name: str) -> dict:
    """Constants of one engine from the ICAO engine databank table of aerox
    (aerox/data/engines/engines.csv): the cruise TSFC (kg/(N s)), cruise thrust (N),
    cruise Mach and altitude (ft) and the idle fuel flow (kg/s). A value that the
    table does not have is None. ValueError for an engine name that is not in it."""
    import aerox

    path = Path(aerox.__file__).parent / "data" / "engines" / "engines.csv"
    t = pd.read_csv(path)
    row = t[t["name"] == name]
    if row.empty:
        raise ValueError(f"aerox has no engine '{name}' in its engine table")
    r = row.iloc[-1]

    def num(k, f=1.0):
        v = r.get(k)
        return float(v) * f if v is not None and np.isfinite(float(v)) else None

    return {
        "tsfc_cruise": num("cruise_sfc", 1e-3),  # the table gives g/(N s)
        "cruise_thrust_n": num("cruise_thrust"),
        "cruise_mach": num("cruise_mach"),
        "cruise_alt_ft": num("cruise_alt"),
        "idle_ff_kgs": num("ff_idl"),
    }


def settings(type_: str, level: float, engine: str | None = None, **values) -> dict:
    """Grey-box settings (TEACHER) for the aircraft type `type_` (an aerox type code).
    The engine constants come from the aerox engine table for the engine name
    `engine` (engine_constants) and the number of engines from aerox; a value given in
    `values` (keys of TEACHER) overrides them. mach_exp, thrust_exp and drag_scale
    default to DEFAULTS. ValueError for a missing or invalid value."""
    from .drag import aerox_version

    unknown = set(values) - set(TEACHER)
    if unknown:
        raise ValueError(f"unknown grey-box settings {sorted(unknown)}")
    # a bool or a string is not a number (float() would accept both)
    nums = {"level": level, **values}
    bad = [k for k, v in nums.items() if TEACHER[k] == NUM and not _number(v)]
    if bad:
        raise ValueError("; ".join(f"teacher {k} must be a finite number" for k in bad))
    out = {
        "format": GREYBOX_FORMAT,
        "type": type_.lower(),
        "aerox_version": aerox_version(),
        "n_engines": None,
        **dict.fromkeys(ENGINE_KEYS),
        "level": level,
        **DEFAULTS,
    }
    if engine is not None:
        out.update(engine_constants(engine))
    if "n_engines" not in values:
        from aerox import get_available_aircraft, load_aircraft

        code = type_.upper()
        if code in get_available_aircraft():
            eng = getattr(load_aircraft(code), "engine", None)
            n = getattr(eng, "number", None)
            out["n_engines"] = int(n) if n else None
    out.update(values)
    missing = [k for k in TEACHER if out[k] is None]
    if missing:
        raise ValueError(
            "grey-box values missing (aerox does not have them for this type or "
            f"engine): give {', '.join(missing)}"
        )
    out = {k: (float(v) if TEACHER[k] == NUM else v) for k, v in out.items()}
    problems = teacher_problems(out)
    if problems:
        raise ValueError("; ".join(problems))
    return out


def _alt_m(delta):
    """ISA pressure altitude (m) from delta (torch, both layers)."""
    tropo = (1.0 - delta ** (1.0 / atmos.EXP_P)) * atmos.T0 / atmos.LAPSE
    strato = atmos.H_TROP - atmos.R_GAS * atmos.T_TROP / atmos.G0 * torch.log(
        delta / atmos.DELTA_TROP
    )
    return torch.where(delta > atmos.DELTA_TROP, tropo, strato)


class _TorchXP:
    """The array functions that the aerox drag expression uses, in torch."""

    log, sqrt, exp, sin = torch.log, torch.sqrt, torch.exp, torch.sin
    where, logaddexp = torch.where, torch.logaddexp

    @staticmethod
    def maximum(a, b):
        if torch.is_tensor(b):
            return torch.maximum(a, b)
        return torch.clamp(a, min=b)


def _aerox_fuel(airframe, settings):
    """Use archived coefficients with the native AeroX fuel model when available."""
    try:
        from aerox.models.fuel import FuelParameters, build_fuel_model
    except ModuleNotFoundError as exc:
        if exc.name == "aerox.models.fuel":
            return None  # AeroX 0.7.1
        raise
    params = FuelParameters(
        n_engines=settings["n_engines"],
        tsfc_cruise=settings["tsfc_cruise"],
        cruise_thrust_n=settings["cruise_thrust_n"],
        cruise_mach=settings["cruise_mach"],
        cruise_alt_m=settings["cruise_alt_ft"] * atmos.FT,
        idle_ff_kgs=settings["idle_ff_kgs"],
        **{k: settings[k] for k in PARAMETERS},
    )
    return build_fuel_model(airframe, parameters=params)


class GreyBox(nn.Module):
    """The grey box of `settings` (TEACHER) as a torch module with the inputs of the
    network. It has the attributes that neuralfuel.validate and neuralfuel.quality
    read (temperature, exponent, ln_ff_state, aircraft, coverage, constraints, tier),
    so the validation code runs on it."""

    def __init__(self, settings: dict, aircraft: Aircraft | None = None):
        super().__init__()
        problems = teacher_problems(settings)
        if problems:
            raise ValueError("; ".join(problems))
        from aerox import load_aircraft
        from aerox.models.drag import build_drag_model

        from .drag import aerox_drag_model

        aerox_drag_model(settings["type"])  # drag.Unavailable without wave drag
        rec = load_aircraft(settings["type"].upper())
        self._fuel = _aerox_fuel(rec, settings)
        self.expr = (
            self._fuel.drag if self._fuel else build_drag_model(rec).expression()
        )
        self.area = float(rec.wing.area)
        self.teacher = dict(settings)
        s = settings
        n = s["n_engines"]
        theta_cr = float(atmos.isa_temperature(s["cruise_alt_ft"])) / atmos.T0
        delta_cr = float(atmos.isa_delta(s["cruise_alt_ft"]))
        self.ln_c0 = math.log(s["tsfc_cruise"] * 3600.0 / math.sqrt(theta_cr))
        self.t_ref = n * s["cruise_thrust_n"] / delta_cr  # corrected, N
        self.m_ref = s["cruise_mach"]
        self.ln_idle = math.log(n * s["idle_ff_kgs"] * 3600.0)  # kg/h
        self.register_buffer(
            "params", torch.tensor([s[k] for k in PARAMETERS], dtype=torch.float64)
        )
        self.register_buffer("theta_exp", torch.tensor(0.5, dtype=torch.float64))
        self.temperature = "fixed"
        self.hidden, self.layers = 0, 0
        self.aircraft = aircraft
        self.coverage = None
        self.constraints = None
        self.tier = "osint"
        self.accuracy = None

    @property
    def size(self):
        return "custom"

    def exponent(self):
        return 0.5

    def drag_n(self, mach, ln_delta, ln_m):
        """Drag (N) in level flight (lift = weight)."""
        if self._fuel is not None:
            return self._fuel.drag_n(mach, ln_delta, ln_m, xp=_TorchXP)
        delta = torch.exp(ln_delta)
        q_s = 0.5 * atmos.GAMMA * atmos.P0 * delta * mach**2 * self.area
        cl = torch.exp(ln_m) * atmos.G0 / q_s
        cd = self.expr.drag_coefficient(cl, mach, h=_alt_m(delta), xp=_TorchXP)
        return q_s * cd

    def parts(self, x):
        """(ln F, ln F of the powered branch, ln F of the idle floor) at inputs x
        (..., 6); the state is powered where the powered branch is above the
        floor."""
        if self._fuel is not None:
            logs = self._fuel.log_flow_parts(
                *x.unbind(-1),
                xp=_TorchXP,
                coefficients=self.params.to(x.dtype).unbind(),
            )
            return tuple(value + math.log(3600.0) for value in logs)
        mach, lnd, lnm, sg, acc, lnth = x.unbind(-1)
        level, b, q, k_d = self.params.to(x.dtype).unbind()
        t = k_d * self.drag_n(mach, lnd, lnm) + torch.exp(lnm) * atmos.G0 * (sg + acc)
        s = SOFT_THRUST * self.t_ref
        u = t / torch.exp(lnd) / s
        # below SOFT_THRUST_TAIL, ln Tp = ln s + u to float rounding: Tp is taken at
        # the tail bound and ln Tp continued linearly, so Tp does not underflow to 0
        # (log(0) and 0 x log(0) for thrust_exp 0); above it the formula, the output
        # and the gradient are unchanged
        uc = torch.clamp(u, min=SOFT_THRUST_TAIL)
        tp = s * nn.functional.softplus(uc)
        lnp = (
            self.ln_c0
            + level
            + torch.log(tp)
            + b * torch.log(mach / self.m_ref)
            + q * torch.log(tp / self.t_ref)
        )
        tail = u < SOFT_THRUST_TAIL
        lnp = torch.where(tail, lnp + (1 + q) * (u - uc), lnp)
        lni = torch.full_like(lnp, self.ln_idle)
        lnfc = torch.logaddexp(IDLE_POWER * lnp, IDLE_POWER * lni) / IDLE_POWER
        base = lnd + self.theta_exp.to(x.dtype) * lnth
        return base + lnfc, base + lnp, base + lni

    def forward(self, x):
        """x: (..., 6) inputs -> ln fuel flow (kg/h), shape (...)."""
        return self.parts(x)[0]

    def ln_ff_state(self, p):
        """ln fuel flow at states p = (M, ln delta, ln m, eps, ln theta), still air."""
        m, lnd, lnm, eps, lnth = p.unbind(-1)
        return self.forward(
            torch.stack([m, lnd, lnm, eps, torch.zeros_like(eps), lnth], -1)
        )


def ln_ff(model, x, chunk=1 << 18) -> np.ndarray:
    """ln F of a model at inputs x (n, 6), float64 numpy (a float64 copy on the CPU)."""
    import copy

    m = copy.deepcopy(model).cpu().double().eval()
    x = torch.as_tensor(np.asarray(x, dtype=float))
    with torch.no_grad():
        return torch.cat([m(x[i : i + chunk]) for i in range(0, len(x), chunk)]).numpy()


def deviation_states(ac: Aircraft, lc: LossConfig | None = None, n=DEVIATION_STATES):
    """Still-air states (n, 6) over the type envelope at powered states: collocation
    states (neuralfuel.losses.envelope, CAS limits) with eps from -0.005 to 0.08."""
    env = envelope(ac, lc or LossConfig())
    env.eps = DEVIATION_EPS
    gen = torch.Generator().manual_seed(DEVIATION_SEED)
    return still_air_inputs(sample_collocation(n, gen, "cpu", env, torch.float64))


def deviation(a, b) -> dict:
    """Mean and 99 % quantile of 100 |a - b| (ln F, so per cent of fuel flow)."""
    d = 100 * np.abs(np.asarray(a) - np.asarray(b))
    return {
        "states": len(d),
        "mean_pct": float(d.mean()),
        "p99_pct": float(np.quantile(d, 0.99)),
    }


def teacher_deviation(model, teacher, ac, lc=None, x=None) -> dict:
    """Deviation of the model from the teacher (`deviation`) at the inputs x, by
    default at deviation_states of the aircraft settings ac."""
    x = deviation_states(ac, lc) if x is None else x
    return deviation(ln_ff(model, x), ln_ff(teacher, x))


# ---------------------------------------------------------------- settings file
OPERATION_DEFAULTS = {
    "climb": {"cas_kt": 300.0, "sin_gamma": [0.01, 0.07]},
    "descent": {"cas_kt": 290.0, "sin_gamma": [-0.07, -0.01]},
}
OPERATION_STATES = 60_000


def _pair(v, name):
    if not (
        isinstance(v, list) and len(v) == 2 and all(map(_number, v)) and v[0] <= v[1]
    ):
        raise ValueError(f"{name} must be [low, high] with low <= high")
    return [float(v[0]), float(v[1])]


def _known(table, keys, name):
    unknown = set(table) - set(keys)
    if unknown:
        raise ValueError(f"unknown keys in [{name}]: {', '.join(sorted(unknown))}")


def operation(op: dict) -> dict:
    """The assumed operation with its defaults, checked; ValueError for a missing or
    invalid value. Keys: mass_kg, dT_isa_k ([low, high]); climb and descent (optional)
    with alt_ft, cas_kt, sin_gamma; cruise with alt_ft, mach and cl."""
    _known(op, ("mass_kg", "dT_isa_k", "climb", "descent", "cruise"), "operation")
    for k in ("mass_kg", "dT_isa_k", "climb", "cruise"):
        if k not in op:
            raise ValueError(f"[operation] needs {k}")
    out = {k: _pair(op[k], f"operation.{k}") for k in ("mass_kg", "dT_isa_k")}
    for ph in ("climb", "descent"):
        if ph not in op:
            continue
        if not isinstance(op[ph], dict):
            raise ValueError(f"operation.{ph} must be a table")
        t = {**OPERATION_DEFAULTS[ph], **op[ph]}
        _known(t, ("alt_ft", "cas_kt", "sin_gamma"), f"operation.{ph}")
        if "alt_ft" not in t or not _number(t["cas_kt"]) or t["cas_kt"] <= 0:
            raise ValueError(f"operation.{ph} needs alt_ft and a positive cas_kt")
        out[ph] = {
            "alt_ft": _pair(t["alt_ft"], f"operation.{ph}.alt_ft"),
            "cas_kt": float(t["cas_kt"]),
            "sin_gamma": _pair(t["sin_gamma"], f"operation.{ph}.sin_gamma"),
        }
    c = op["cruise"]
    if not isinstance(c, dict):
        raise ValueError("operation.cruise must be a table")
    _known(c, ("alt_ft", "mach", "cl"), "operation.cruise")
    out["cruise"] = {k: _pair(c.get(k), f"operation.cruise.{k}") for k in c}
    if set(out["cruise"]) != {"alt_ft", "mach", "cl"}:
        raise ValueError("operation.cruise needs alt_ft, mach and cl")
    return out


def operation_blocks(op: dict, teacher, ac: Aircraft, n=OPERATION_STATES, seed=0):
    """(blocks, windows) of the assumed operation `op` (see `operation`), with the
    columns of neuralfuel.prep that neuralfuel.support.data_coverage and
    FuelFlowNet.from_data read, and ln_ff of the teacher. A quarter of the n states is
    climb and a quarter descent (if given): altitude uniform, CAS fixed (Mach capped at
    the MMO), sin_gamma uniform, acc_in uniform from -0.005 to 0.01. Half is cruise:
    altitude, Mach and mass uniform, lift coefficient (with the wing area of ac)
    inside the cruise range, sin_gamma and acc_in normal with SD 0.001 and 0.003. The
    mass is uniform in mass_kg and the ISA deviation in dT_isa_k for all states. The
    windows are the cruise states."""
    rng = np.random.default_rng(seed)
    parts = []
    for ph in ("climb", "descent"):
        if ph not in op:
            continue
        k = n // 4
        alt = rng.uniform(*op[ph]["alt_ft"], k)
        mach = np.minimum(atmos.mach_from_cas(op[ph]["cas_kt"], alt), ac.mmo)
        parts.append(
            pd.DataFrame(
                {
                    "phase": ph,
                    "mach": mach,
                    "alt_ft": alt,
                    "mass_kg": rng.uniform(*op["mass_kg"], k),
                    "sin_gamma": rng.uniform(*op[ph]["sin_gamma"], k),
                    "acc_in": rng.uniform(-0.005, 0.01, k),
                }
            )
        )
    c, k, cr = op["cruise"], n // 2, []
    if not math.isfinite(ac.wing_area_m2):
        raise ValueError("the assumed operation needs the wing area of the aircraft")
    have = 0
    for _ in range(100):
        alt = rng.uniform(*c["alt_ft"], 4 * k)
        m = rng.uniform(*c["mach"], 4 * k)
        w = rng.uniform(*op["mass_kg"], 4 * k)
        cl = (
            2
            * w
            * atmos.G0
            / (atmos.GAMMA * atmos.P0 * atmos.isa_delta(alt) * m**2 * ac.wing_area_m2)
        )
        ok = (cl >= c["cl"][0]) & (cl <= c["cl"][1])
        cr.append(pd.DataFrame({"mach": m[ok], "alt_ft": alt[ok], "mass_kg": w[ok]}))
        have += int(ok.sum())
        if have >= k:
            break
    else:
        raise ValueError(
            "the cruise lift-coefficient range of the operation leaves too few states "
            "for the cruise altitudes, Mach numbers and masses"
        )
    cr = pd.concat(cr, ignore_index=True).iloc[:k]
    cr["phase"] = "level"
    cr["sin_gamma"] = rng.normal(0.0, 0.001, k)
    cr["acc_in"] = rng.normal(0.0, 0.003, k)
    b = pd.concat([*parts, cr], ignore_index=True)
    b["dT_isa"] = rng.uniform(*op["dT_isa_k"], len(b))
    alt = b["alt_ft"].to_numpy()
    b["delta"] = atmos.isa_delta(alt)
    b["sat_k"] = atmos.isa_temperature(alt) + b["dT_isa"].to_numpy()
    b["ln_delta"] = np.log(b["delta"])
    b["ln_m"] = np.log(b["mass_kg"])
    b["ln_theta"] = np.log(b["sat_k"] / atmos.T0)
    b["split"] = "train"
    from .prep import FEATURES

    b["ln_ff"] = ln_ff(teacher, b[FEATURES].to_numpy(dtype=float))
    return b, b[b.phase == "level"].reset_index(drop=True)


SETTINGS_TABLES = ("aircraft", "teacher", "operation", "accuracy", "data_coverage")
AIRCRAFT_KEYS = ("type", "engine", "mmo", "vmo_kt", "mass_kg", "alt_ft", "wing_area_m2")
TEACHER_KEYS = ("engine", "level", "n_engines", *ENGINE_KEYS, *DEFAULTS)


def read_settings(path) -> dict:
    """The settings file of an OSINT-tier model (TOML, see docs/training.md):
    {'aircraft': Aircraft, 'teacher': grey-box settings (TEACHER), 'operation': the
    assumed operation (`operation`), 'accuracy': the accuracy statement,
    'data_coverage': the data coverage of the evidence (`data_coverage_box`)}. The
    aircraft settings come from aerox with the values of [aircraft] as overrides.
    ValueError for a missing, unknown or invalid value."""
    from .model import PHASES, accuracy_problems

    try:
        s = tomllib.loads(Path(path).read_text())
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
        raise ValueError(f"{path}: not a TOML file ({e})") from e
    _known(s, SETTINGS_TABLES, "the settings file")
    for k in SETTINGS_TABLES:
        if not isinstance(s.get(k), dict):
            raise ValueError(f"the settings file needs the table [{k}]")
    a = s["aircraft"]
    _known(a, AIRCRAFT_KEYS, "aircraft")
    if not isinstance(a.get("type"), str):
        raise ValueError('[aircraft] needs type, for example type = "a320"')
    if not isinstance(a.get("engine", ""), str):
        raise ValueError('aircraft.engine must be a string, for example "cfm56_5b"')
    ac = aircraft(a["type"], a.get("engine", ""))
    for k in ("mass_kg", "alt_ft"):
        if k in a:
            setattr(ac, k, tuple(_pair(a[k], f"aircraft.{k}")))
    for k in ("mmo", "vmo_kt", "wing_area_m2"):
        if k in a:
            if not _number(a[k]):
                raise ValueError(f"aircraft.{k} must be a number")
            setattr(ac, k, float(a[k]))
    ac.check()
    t = dict(s["teacher"])
    _known(t, TEACHER_KEYS, "teacher")
    if "level" not in t or not _number(t["level"]):
        raise ValueError("[teacher] needs the level (a number)")
    engine = t.pop("engine", None)
    if engine is not None and not isinstance(engine, str):
        raise ValueError('teacher.engine must be a string, for example "CFM56-5B4"')
    teacher = settings(ac.type, t.pop("level"), engine, **t)
    acc = dict(s["accuracy"])
    acc.setdefault("systematic_uncertainty_pct", None)
    acc.setdefault("valid_phases", ["climb", "cruise"])
    _known(
        acc,
        ("cruise_fuel_error_pct", "systematic_uncertainty_pct", "valid_phases"),
        "accuracy",
    )
    if "cruise_fuel_error_pct" not in acc:
        raise ValueError("[accuracy] needs cruise_fuel_error_pct")
    problems = accuracy_problems("osint", acc)
    if problems:
        raise ValueError("[accuracy]: " + "; ".join(problems))
    acc["valid_phases"] = [p for p in PHASES if p in acc["valid_phases"]]
    return {
        "aircraft": ac,
        "teacher": teacher,
        "operation": operation(s["operation"]),
        "accuracy": acc,
        "data_coverage": data_coverage_box(s["data_coverage"], ac),
    }


# [data_coverage]: the variables of the level range and their lowest and highest
# allowed values
DATA_LEVEL = {
    "mach": (0.0, 1.0),
    "alt_ft": (-2000.0, 60000.0),
    "mass_kg": (0.0, 1e6),
    "wd_t": (0.0, 1e5),
    "dT_isa_k": (-60.0, 60.0),
}
DATA_KEYS = ("quantiles", "runs", "level", "share_with_temperature", "cruise")
# publication rule of [data_coverage]: every value is a multiple of its increment
# (the ranges rounded outward, the maxima and the share rounded), and runs has at
# most two significant digits, so that no exact count or unrounded bound of the
# evidence is published
DATA_STEPS = {
    "mach": 0.005,
    "alt_ft": 500.0,
    "mass_kg": 1000.0,
    "wd_t": 1.0,
    "dT_isa_k": 1.0,
    "max_wd_t": 1.0,
    "max_cl": 0.01,
    "share_with_temperature": 0.01,
}


def _in_range(v, lo, hi, name):
    if not _number(v) or not lo <= v <= hi:
        raise ValueError(f"{name} must be a number from {lo:g} to {hi:g}")
    return float(v)


def _on_step(v, key, name):
    """v, if it is a multiple of DATA_STEPS[key]; else ValueError."""
    step = DATA_STEPS[key]
    if abs(v / step - round(v / step)) > 1e-6:
        raise ValueError(
            f"{name} = {v:g} is not a multiple of {step:g}: round the published "
            "values (docs/training.md, section [data_coverage])"
        )
    return v


def data_coverage_box(t: dict, ac: Aircraft) -> dict:
    """The data coverage (neuralfuel.support.DATA) of the table [data_coverage] of a
    settings file: the evidence of the level, cruise only. Keys:

      quantiles   [low, high] of the ranges, from 0 to 1, for example [0.01, 0.99]
      runs        number of runs (an integer of 1 or more)
      level       ranges [low, high] of mach, alt_ft, mass_kg and wd_t (W/delta, t),
                  and of dT_isa_k if the evidence has temperatures (optional)
      share_with_temperature
                  share of the runs with a temperature, from 0 to 1
      cruise      max_wd_t (t) and max_cl: the high quantile of W/delta and of the
                  lift coefficient of the runs

    The box has the level range in the phases 'level' and 'all' (block count = runs,
    no range of sin_gamma and acc_in), no climb and no descent ('blocks' 0), the
    phase rule of the defaults of neuralfuel.prep.PrepConfig and the wing area of
    ac. A level range without dT_isa_k sets no limit of the ISA deviation.
    The values must follow the publication rule (DATA_STEPS: Mach on 0.005, altitude
    on 500 ft, mass on 1,000 kg, W/delta on 1 t, ISA deviation on 1 K,
    share_with_temperature and max_cl on 0.01; runs with at most two significant
    digits). ValueError for a missing, unknown, invalid or unrounded value."""
    from .prep import PrepConfig
    from .support import DATA_VARS

    if not isinstance(t, dict):
        raise ValueError("[data_coverage] must be a table")
    _known(t, DATA_KEYS, "data_coverage")
    missing = [k for k in DATA_KEYS if k not in t]
    if missing:
        raise ValueError(f"[data_coverage] needs {', '.join(missing)}")
    q = _pair(t["quantiles"], "data_coverage.quantiles")
    if not 0 <= q[0] < q[1] <= 1:
        raise ValueError("data_coverage.quantiles must be [low, high] from 0 to 1")
    runs = t["runs"]
    if not (isinstance(runs, int) and not isinstance(runs, bool) and runs >= 1):
        raise ValueError("data_coverage.runs must be an integer of 1 or more")
    if runs != int(float(f"{runs:.2g}")):
        raise ValueError(
            f"data_coverage.runs = {runs} has more than two significant digits: "
            "round it down (docs/training.md, section [data_coverage])"
        )
    share = _in_range(
        t["share_with_temperature"], 0.0, 1.0, "data_coverage.share_with_temperature"
    )
    _on_step(share, "share_with_temperature", "data_coverage.share_with_temperature")
    lv = t["level"]
    if not isinstance(lv, dict):
        raise ValueError("data_coverage.level must be a table")
    _known(lv, DATA_LEVEL, "data_coverage.level")
    level = {}
    for k, (lo, hi) in DATA_LEVEL.items():
        if k not in lv:
            if k != "dT_isa_k":
                raise ValueError(f"data_coverage.level needs {k}")
            level[k] = None
            continue
        r = _pair(lv[k], f"data_coverage.level.{k}")
        for v in r:
            _in_range(v, lo, hi, f"data_coverage.level.{k}")
            _on_step(v, k, f"data_coverage.level.{k}")
        level[k] = r
    c = t["cruise"]
    if not isinstance(c, dict):
        raise ValueError("data_coverage.cruise must be a table")
    _known(c, ("max_wd_t", "max_cl"), "data_coverage.cruise")
    if set(c) != {"max_wd_t", "max_cl"}:
        raise ValueError("data_coverage.cruise needs max_wd_t and max_cl")
    cruise = {
        "windows": runs,
        "max_wd_t": _in_range(
            c["max_wd_t"], 1e-6, 1e5, "data_coverage.cruise.max_wd_t"
        ),
        "max_cl": _in_range(c["max_cl"], 1e-6, 5.0, "data_coverage.cruise.max_cl"),
    }
    for k in ("max_wd_t", "max_cl"):
        _on_step(cruise[k], k, f"data_coverage.cruise.{k}")
    if not math.isfinite(ac.wing_area_m2):
        raise ValueError("the data coverage needs the wing area of the aircraft")
    box = {"blocks": runs, **{k: level.get(k) for k in DATA_VARS}}
    none = {"blocks": 0, **dict.fromkeys(DATA_VARS)}
    pc = PrepConfig()
    return {
        "quantiles": q,
        "phase_rule": {
            "level_fpm": float(pc.level_fpm),
            "cruise_alt_ft": float(pc.cruise_alt_ft),
        },
        "phases": {
            "all": dict(box),
            "climb": dict(none),
            "level": dict(box),
            "descent": dict(none),
        },
        "cruise": cruise,
        "wing_area_m2": float(ac.wing_area_m2),
        "runs": runs,
        "share_with_temperature": share,
    }
