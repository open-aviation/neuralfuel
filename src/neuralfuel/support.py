"""Coverage of a model: where it has data and where the physics supports it.

Each model file stores one coverage (format COVERAGE_FORMAT), a JSON-ready dict that
is also in the run record, the validation report and the ONNX metadata (entry
'neuralfuel_coverage'), so that a tool such as a trajectory optimizer can read it
without the package:

  data         the data coverage: the region supported by measurements, a box per
               phase (see below), or None. The accuracy statement of a model holds
               here.
  data_source  'ACARS intervals' (midpoints of directly fitted flight intervals),
               'training data' (recorder or snapshot-based training) or 'fuel
               totals' (the cruise fuel totals that the level of an OSINT-tier model
               was fitted to)
  model        the model coverage: the region where the physical constraints of the
               training hold, bounded by the aircraft limits. Mach from mach_min to
               the MMO, CAS from min_cas_kt to the VMO, the pressure-altitude and mass
               ranges of the aircraft settings, the ISA deviation of the constraint
               settings and the energy rate eps = sin_gamma + acc_in in the eps range
               of the constraint settings (for the OSINT tier only its part from
               eps_powered up because descent is outside the supported phases).
               sin_gamma and acc_in each lie in the eps range of the
               constraint settings, extended to 0, so that every network input is
               bounded. min_vs_fpm is the lowest geometric vertical speed (ft/min):
               for the OSINT tier minus level_fpm of the phase rule, so that no state
               is a descent; None (no limit) for the recorder tier. It is the region
               of the collocation states (neuralfuel.losses.envelope) and
               `model_region` derives it. The model there is physically consistent,
               but not tested by data.

`coverage_of` gives for each state 'data', 'model' or 'outside'. For a recorder model
(data source 'training data') the data coverage takes precedence: a state inside the
data coverage is 'data' also where the constraints do not apply (for example below
10,000 ft). For either ACARS data source a state is 'data'
only if it is also inside the model coverage: the model envelope restricts descent.
A state with a non-finite input is 'outside'. Use `in_model_coverage` for the
bounds of a search or an optimizer, regardless of the data coverage.

Data coverage (a box per phase, `data_coverage` from blocks and windows):
  phases   for 'all', 'climb', 'level' and 'descent': the number of blocks and the
           range from the 1 % to the 99 % quantile of Mach, pressure altitude (ft),
           mass (kg), W/delta (t), ISA deviation (K), sin_gamma and acc_in
  cruise   from the steady cruise windows: the number of windows, the largest W/delta
           (t) and the largest lift coefficient (only with the wing area of the
           aircraft settings)
  phase_rule
           the rule that gives the phase of a state: climb above +level_fpm, descent
           below -level_fpm geometric vertical speed, else level; 'cruise' is level
           flight above cruise_alt_ft
  runs, share_with_temperature
           (fuel totals only) the number of runs (rounded down) and the share of runs
           with a measured temperature
For fuel totals the counts of a phase are runs, and the cruise maxima are 99 %
quantiles. A variable of a phase with blocks that is None sets no limit (for example
the ISA deviation of fuel totals without temperature).

`union_data` joins data coverages (per phase the lowest minimum and the highest
maximum); a model that continued from shared weights gets the union of the shared
data coverage and that of its local data. The union is a box per phase: it can span
gaps between the joined boxes. Its block and window counts are sums: over rounds of
aggregation they count the training exposures of the data, not unique observations.

A state is inside the data coverage if every variable lies inside the range of its
phase and, for level flight above cruise_alt_ft, W/delta and the lift coefficient are
not larger than the cruise maxima. The comparisons allow a relative tolerance of
BOX_RTOL, so that a value at a bound stays inside after the log and exp transforms of
the model inputs (for example a constant mass).

The lift coefficient is that of level flight, lift = weight:
CL = 2 m g / (gamma p0 delta M^2 S).
"""

import copy
import math

import numpy as np
import pandas as pd

from . import atmos
from .atmos import FT, G0, GAMMA, P0, T0
from .prep import FEATURES
from .privacy import NUM, Nums, allowed, enum

COVERAGE_FORMAT = "neuralfuel-coverage-1"
DATA_SOURCES = ("training data", "fuel totals", "ACARS intervals")
DATA_VARS = ("mach", "alt_ft", "mass_kg", "wd_t", "dT_isa_k", "sin_gamma", "acc_in")
MODEL_VARS = (
    "mach",
    "cas_kt",
    "alt_ft",
    "mass_kg",
    "dT_isa_k",
    "eps",
    "sin_gamma",
    "acc_in",
)
CODES = ("data", "model", "outside")
PHASES = ("all", "climb", "level", "descent")
BOX_RTOL = 1e-9  # tolerance of the box bounds, relative to max(1, |bound|)
# the keys of a data coverage (format of neuralfuel.privacy.allowed)
DATA = {
    "quantiles": Nums(2, exact=True),
    "phase_rule": {"level_fpm": NUM, "cruise_alt_ft": NUM},
    "phases": {
        p: {"blocks": NUM, **dict.fromkeys(DATA_VARS, Nums(2, exact=True))}
        for p in PHASES
    },
    "cruise": {"windows": NUM, "max_wd_t": NUM, "max_cl": NUM},
    "wing_area_m2": NUM,
    "runs": NUM,
    "share_with_temperature": NUM,
}
# the keys of a coverage
COVERAGE = {
    "format": enum(COVERAGE_FORMAT),
    "data": DATA,
    "data_source": enum(*DATA_SOURCES),
    "model": {**dict.fromkeys(MODEL_VARS, Nums(2, exact=True)), "min_vs_fpm": NUM},
}


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _pair_ok(v) -> bool:
    return isinstance(v, list) and len(v) == 2 and all(map(_finite, v)) and v[0] <= v[1]


def _count_ok(v, low=0) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= low


def _positive_or_none(v) -> bool:
    return v is None or (_finite(v) and v > 0)


def data_problems(box) -> list:
    """Reasons why box is not a complete data coverage of DATA (empty if it is): the
    keys of DATA; quantiles [low, high] with 0 <= low < high <= 1; a finite phase rule
    (level_fpm 0 or more); per phase an integer block count of 0 or more and, for a
    phase with blocks, finite ranges [low, high] or None; integer window and run
    counts; cruise maxima and wing area None or finite and positive; a share with
    temperature None or from 0 to 1."""
    if not isinstance(box, dict):
        return ["the data coverage is not an object"]
    out = [f"{p} has another shape" for p in allowed(box, DATA, "data")[1]]
    q = box.get("quantiles")
    if not (_pair_ok(q) and 0 <= q[0] < q[1] <= 1):
        out.append("quantiles must be [low, high] with 0 <= low < high <= 1")
    rule, cruise = box.get("phase_rule"), box.get("cruise")
    if not isinstance(rule, dict) or not all(
        _finite(rule.get(k)) for k in DATA["phase_rule"]
    ):
        out.append("phase_rule is missing")
    elif rule["level_fpm"] < 0:
        out.append("phase_rule.level_fpm must be 0 or more")
    if not isinstance(box.get("phases"), dict):
        out.append("phases is missing")
    else:
        for p in PHASES:
            ph = box["phases"].get(p)
            if not isinstance(ph, dict) or any(
                k not in ph for k in DATA["phases"]["all"]
            ):
                out.append(f"phases.{p} is incomplete")
            elif not _count_ok(ph["blocks"]):
                out.append(f"phases.{p}.blocks must be an integer of 0 or more")
            elif ph["blocks"] and any(
                ph[k] is not None and not _pair_ok(ph[k]) for k in DATA_VARS
            ):
                out.append(f"phases.{p} has a range that is not [low, high]")
    if not isinstance(cruise, dict) or any(k not in cruise for k in DATA["cruise"]):
        out.append("cruise is missing")
    else:
        if not _count_ok(cruise["windows"]):
            out.append("cruise.windows must be an integer of 0 or more")
        for k in ("max_wd_t", "max_cl"):
            if not _positive_or_none(cruise[k]):
                out.append(f"cruise.{k} must be None or a finite positive number")
    if not _positive_or_none(box.get("wing_area_m2")):
        out.append("wing_area_m2 must be None or a finite positive number")
    if box.get("runs") is not None and not _count_ok(box["runs"], 1):
        out.append("runs must be None or an integer of 1 or more")
    share = box.get("share_with_temperature")
    if share is not None and not (_finite(share) and 0 <= share <= 1):
        out.append("share_with_temperature must be None or from 0 to 1")
    return out


def coverage_problems(cov) -> list:
    """Reasons why cov is not a complete coverage of COVERAGE (empty if it is): the
    format, a data source of DATA_SOURCES, a data coverage that is None or complete
    (data_problems) and a model coverage with a finite [low, high] range of every
    variable of MODEL_VARS and a min_vs_fpm that is None or a finite number."""
    if not isinstance(cov, dict):
        return ["the coverage is not an object"]
    out = [f"{p} has another shape" for p in allowed(cov, COVERAGE, "coverage")[1]]
    if cov.get("format") != COVERAGE_FORMAT:
        out.append(f"the format is not {COVERAGE_FORMAT}")
    if cov.get("data_source") not in DATA_SOURCES:
        out.append(f"data_source must be one of {DATA_SOURCES}")
    if cov.get("data") is not None:
        out += data_problems(cov["data"])
    reg = cov.get("model")
    if not isinstance(reg, dict) or any(not _pair_ok(reg.get(k)) for k in MODEL_VARS):
        out.append(
            "the model coverage needs a [low, high] range of " + ", ".join(MODEL_VARS)
        )
    elif "min_vs_fpm" not in reg or not (
        reg["min_vs_fpm"] is None or _finite(reg["min_vs_fpm"])
    ):
        out.append("the model coverage needs min_vs_fpm (None or a finite number)")
    return out


def lift_coefficient(mass_kg, mach, delta, wing_area_m2):
    """Lift coefficient of level flight (lift = weight)."""
    m, mach, d = (np.asarray(v, dtype=float) for v in (mass_kg, mach, delta))
    return 2 * m * G0 / (GAMMA * P0 * d * mach**2 * wing_area_m2)


def _states(t: pd.DataFrame) -> dict:
    """Variables of the data coverage of blocks or windows (columns of
    neuralfuel.prep)."""
    return {
        "mach": t["mach"].to_numpy(dtype=float),
        "alt_ft": t["alt_ft"].to_numpy(dtype=float),
        "mass_kg": t["mass_kg"].to_numpy(dtype=float),
        "wd_t": t["mass_kg"].to_numpy(dtype=float)
        / t["delta"].to_numpy(dtype=float)
        / 1000.0,
        "dT_isa_k": t["dT_isa"].to_numpy(dtype=float),
        "sin_gamma": t["sin_gamma"].to_numpy(dtype=float),
        "acc_in": t["acc_in"].to_numpy(dtype=float),
    }


def data_coverage(
    blocks: pd.DataFrame,
    windows: pd.DataFrame,
    wing_area_m2: float = math.nan,
    quantiles=(0.01, 0.99),
    level_fpm: float = 300.0,
    cruise_alt_ft: float = 25000.0,
) -> dict:
    """Data coverage (dict) of the given blocks and steady windows, normally the
    training split. level_fpm and cruise_alt_ft are the phase settings of the
    preparation."""
    v = _states(blocks)
    ph = blocks["phase"].to_numpy()
    out = {
        "quantiles": list(quantiles),
        "phase_rule": {"level_fpm": level_fpm, "cruise_alt_ft": cruise_alt_ft},
        "phases": {},
    }
    for p in PHASES:
        sel = np.ones(len(ph), bool) if p == "all" else ph == p
        r = {"blocks": int(sel.sum())}
        for k in DATA_VARS:
            r[k] = (
                [float(x) for x in np.quantile(v[k][sel], quantiles)]
                if sel.any()
                else None
            )
        out["phases"][p] = r
    c = {"windows": len(windows), "max_wd_t": None, "max_cl": None}
    if len(windows):
        w = _states(windows)
        c["max_wd_t"] = float(w["wd_t"].max())
        if math.isfinite(wing_area_m2):
            cl = lift_coefficient(
                w["mass_kg"], w["mach"], windows["delta"].to_numpy(), wing_area_m2
            )
            c["max_cl"] = float(cl.max())
    out["cruise"] = c
    out["wing_area_m2"] = wing_area_m2 if math.isfinite(wing_area_m2) else None
    return out


def _has_cruise(box) -> bool:
    """True if the data coverage can hold level blocks above the cruise altitude, so
    that its cruise limits apply to some states: level blocks with an altitude range
    above the cruise altitude, or without an altitude range (no limit)."""
    lv = box["phases"].get("level")
    if not lv or not lv.get("blocks"):
        return False
    if lv.get("alt_ft") is None:
        return True
    return lv["alt_ft"][1] > box["phase_rule"]["cruise_alt_ft"]


def union_data(*boxes) -> dict | None:
    """Data coverage that covers all given data coverages (None entries are skipped):
    per phase the lowest minimum and the highest maximum of every variable and the
    sum of the block counts; for cruise the largest W/delta and lift coefficient and
    the sum of the window counts. A variable None of a phase with blocks, and a
    cruise limit None of a box with level blocks above the cruise altitude, mean no
    limit: the union has no limit either. All boxes must have the same quantiles,
    phase rule and wing area, and none may be a box of fuel totals (runs)."""
    boxes = [b for b in boxes if b is not None]
    if not boxes:
        return None
    if len(boxes) > 1 and any(b.get("runs") is not None for b in boxes):
        raise ValueError(
            "a data coverage of fuel totals cannot be joined with another data coverage"
        )
    for b in boxes[1:]:
        for k in ("quantiles", "phase_rule", "wing_area_m2"):
            if b.get(k) != boxes[0].get(k):
                raise ValueError(
                    f"data coverages with different {k.replace('_', ' ')} cannot be "
                    "joined"
                )
    no_limit = {
        k: any(_has_cruise(b) and b["cruise"].get(k) is None for b in boxes)
        for k in ("max_wd_t", "max_cl")
    }
    free = {
        (p, k)
        for b in boxes
        for p in PHASES
        for k in DATA_VARS
        if (b["phases"].get(p) or {}).get("blocks") and b["phases"][p].get(k) is None
    }
    out = copy.deepcopy(boxes[0])
    for e in boxes[1:]:
        for p in PHASES:
            a, b = out["phases"].get(p), e["phases"].get(p)
            if b is None:
                continue
            if a is None:
                out["phases"][p] = copy.deepcopy(b)
                continue
            a["blocks"] = int(a.get("blocks", 0)) + int(b.get("blocks", 0))
            for k in DATA_VARS:
                if b.get(k) is None:
                    continue
                if a.get(k) is None:
                    a[k] = list(b[k])
                else:
                    a[k] = [min(a[k][0], b[k][0]), max(a[k][1], b[k][1])]
        ca, cb = out["cruise"], e["cruise"]
        ca["windows"] = int(ca.get("windows", 0)) + int(cb.get("windows", 0))
        for k in ("max_wd_t", "max_cl"):
            v = [x for x in (ca.get(k), cb.get(k)) if x is not None]
            ca[k] = max(v) if v else None
    for p, k in free:
        out["phases"][p][k] = None
    for k, f in no_limit.items():
        if f:
            out["cruise"][k] = None
    return out


def input_states(x) -> dict:
    """Coverage variables and the phase of model inputs x: an (n, 6) array in the
    order of FEATURES, or a DataFrame with these columns. 'finite' is True for the
    states with six finite inputs."""
    if isinstance(x, pd.DataFrame):
        x = x[FEATURES].to_numpy(dtype=float)
    x = np.atleast_2d(np.asarray(x, dtype=float))
    mach, lnd, lnm, sg, acc, lnth = x.T
    with np.errstate(all="ignore"):  # non-finite inputs give 'finite' False
        delta, sat = np.exp(lnd), T0 * np.exp(lnth)
        alt = atmos.alt_from_delta(delta)
        mass = np.exp(lnm)
        vs_fpm = sg * mach * atmos.sound_speed(sat) / FT * 60.0
        cas = atmos.cas_from_mach(mach, alt)
        dT = sat - atmos.isa_temperature(alt)
    return {
        "finite": np.isfinite(x).all(axis=1),
        "mach": mach,
        "alt_ft": alt,
        "mass_kg": mass,
        "wd_t": mass / delta / 1000.0,
        "dT_isa_k": dT,
        "sin_gamma": sg,
        "acc_in": acc,
        "eps": sg + acc,
        "cas_kt": cas,
        "delta": delta,
        "vs_fpm": vs_fpm,
    }


def phase_of(vs_fpm, level_fpm=300.0):
    """'climb', 'level' or 'descent' from the geometric vertical speed (ft/min)."""
    vs = np.asarray(vs_fpm, dtype=float)
    return np.where(
        vs > level_fpm, "climb", np.where(vs < -level_fpm, "descent", "level")
    )


def _within(v, rng):
    lo, hi = rng
    tol = BOX_RTOL * max(1.0, abs(lo), abs(hi))
    return (v >= lo - tol) & (v <= hi + tol)


def _in_data(box: dict, x, s=None) -> np.ndarray:
    """True for the model inputs x (see input_states) that lie inside the data
    coverage `box` (internal: the users read coverage_of)."""
    if box is None:
        raise ValueError("no data coverage: the model file has no data coverage")
    s = input_states(x) if s is None else s
    rule = box["phase_rule"]
    ph = phase_of(s["vs_fpm"], rule["level_fpm"])
    ok = np.zeros(len(ph), bool)
    ph = np.where(s["finite"], ph, "")  # a non-finite state is in no phase
    for p in ("climb", "level", "descent"):
        b = box["phases"].get(p)
        sel = ph == p
        if b is None or not b["blocks"] or not sel.any():
            continue
        inside = np.ones(int(sel.sum()), bool)
        for k in DATA_VARS:
            if b[k] is not None:
                inside &= _within(s[k][sel], b[k])
        ok[sel] = inside
    cr = box["cruise"]
    cruise = (ph == "level") & (s["alt_ft"] > rule["cruise_alt_ft"])
    if cr["max_wd_t"] is not None:
        ok &= ~cruise | (s["wd_t"] <= cr["max_wd_t"] * (1 + BOX_RTOL))
    if cr["max_cl"] is not None and box.get("wing_area_m2"):
        cl = lift_coefficient(s["mass_kg"], s["mach"], s["delta"], box["wing_area_m2"])
        ok &= ~cruise | (cl <= cr["max_cl"] * (1 + BOX_RTOL))
    return ok


def _in_model(region: dict, x, s=None) -> np.ndarray:
    """True for the model inputs x that lie inside the model coverage `region`
    (internal: the users read coverage_of and in_model_coverage)."""
    s = input_states(x) if s is None else s
    ok = s["finite"].copy()
    for k in MODEL_VARS:
        ok &= _within(s[k], region[k])
    lo = region["min_vs_fpm"]
    if lo is not None:
        ok &= s["vs_fpm"] >= lo - BOX_RTOL * max(1.0, abs(lo))
    return ok


def _in_data_coverage(coverage: dict, x, s=None, in_model=None) -> np.ndarray:
    """True for the model inputs x that have the code 'data' of coverage_of: inside
    the data coverage and, for models with a vertical speed floor or interval
    or fuel-total data, also inside the model coverage. False without data."""
    s = input_states(x) if s is None else s
    if coverage.get("data") is None:
        return np.zeros(len(s["finite"]), bool)
    ok = _in_data(coverage["data"], x, s)
    if (
        coverage.get("data_source") in ("fuel totals", "ACARS intervals")
        or coverage["model"].get("min_vs_fpm") is not None
    ):
        ok &= _in_model(coverage["model"], x, s) if in_model is None else in_model
    return ok


def coverage_of(coverage: dict, x) -> np.ndarray:
    """For each model input of x (an (n, 6) array in the order of FEATURES, or a
    DataFrame with these columns): 'data' inside the data coverage, else 'model'
    inside the model coverage, else 'outside'. For the data source 'training data'
    the data coverage takes precedence for recorder models. With a
    vertical speed floor or interval or fuel-total data a state is
    'data' only if it is also inside the model coverage. A state with a non-finite
    input is 'outside'."""
    if coverage is None:
        raise ValueError("no coverage: the model file has no coverage")
    s = input_states(x)
    in_model = _in_model(coverage["model"], x, s)
    out = np.where(in_model, "model", "outside")
    out = np.where(_in_data_coverage(coverage, x, s, in_model), "data", out)
    return out.astype("<U7")


def in_model_coverage(coverage: dict, x) -> np.ndarray:
    """True for each model input of x (as in coverage_of) that lies inside the model
    coverage of `coverage`. Unlike coverage_of, the data coverage plays no part: a
    state with the code 'data' of a recorder model can be outside the model coverage
    (for example below 10,000 ft). Use it for the bounds of a search or an optimizer."""
    if coverage is None:
        raise ValueError("no coverage: the model file has no coverage")
    return _in_model(coverage["model"], x)


def model_region(ac, cfg=None, tier="recorder") -> dict:
    """The model coverage (dict of MODEL_VARS and min_vs_fpm) of the aircraft
    settings ac and the constraint settings cfg (neuralfuel.losses.LossConfig, the
    defaults if None): the region of the collocation states
    (neuralfuel.losses.envelope), with sin_gamma and acc_in each in the eps range of
    cfg extended to 0 (the collocation states have acc_in = 0). For the tier 'osint',
    eps is the part of that range from cfg.eps_powered up (ValueError if it is
    empty), and min_vs_fpm is minus the level_fpm of the phase rule
    (neuralfuel.prep.PrepConfig): no descent; None for the tier 'recorder'."""
    from .losses import LossConfig, envelope
    from .prep import PrepConfig

    cfg = cfg or LossConfig()
    e = envelope(ac, cfg)
    eps, min_vs = e.eps, None
    part = (min(e.eps[0], 0.0), max(e.eps[1], 0.0))  # still air: acc_in = 0
    if tier == "osint":
        eps = (max(e.eps[0], cfg.eps_powered), e.eps[1])
        if eps[0] > eps[1]:
            raise ValueError(
                f"the eps range {list(e.eps)} of the constraint settings has no "
                f"powered state (eps >= eps_powered = {cfg.eps_powered:g})"
            )
        min_vs = -float(PrepConfig().level_fpm)
    out = {
        "mach": e.mach,
        "cas_kt": e.cas_kt,
        "alt_ft": e.alt_ft,
        "mass_kg": e.mass_kg,
        "dT_isa_k": e.dT_isa,
        "eps": eps,
        "sin_gamma": part,
        "acc_in": part,
    }
    out = {k: [float(v[0]), float(v[1])] for k, v in out.items()}
    out["min_vs_fpm"] = min_vs
    return out


def make_coverage(data, data_source, region) -> dict:
    """A coverage of COVERAGE: the data coverage `data` (or None), its source (one of
    DATA_SOURCES) and the model coverage `region` (model_region)."""
    if data_source not in DATA_SOURCES:
        raise ValueError(f"data_source must be one of {DATA_SOURCES}")
    return {
        "format": COVERAGE_FORMAT,
        "data": copy.deepcopy(data),
        "data_source": data_source,
        "model": copy.deepcopy(region),
    }


def _to_inputs(mach, alt, mass, dt, sg, acc):
    sat = atmos.isa_temperature(alt) + dt
    return np.column_stack(
        [mach, np.log(atmos.isa_delta(alt)), np.log(mass), sg, acc, np.log(sat / T0)]
    )


def random_inputs(box: dict, n: int, seed: int = 0, phase: str = "all", fill=None):
    """n model inputs (n, 6), uniform in the ranges of `phase` and inside the data
    coverage `box` (rejection sampling, stratified by phase block count when a
    phase has a constant dimension within a variable combined range). A named
    phase uses only states of that phase. A variable without a range takes the range
    of the model coverage `fill` (sin_gamma and acc_in: 0, steady flight);
    ValueError without `fill`, for a phase without blocks and when the rejection
    sampling finds too few states (ranges that do not fit together)."""
    b = box["phases"][phase]
    if not b.get("blocks"):
        raise ValueError(f"the data coverage has no blocks of the phase '{phase}'")
    rng = np.random.default_rng(seed)
    keys = ("mach", "alt_ft", "mass_kg", "dT_isa_k", "sin_gamma", "acc_in")
    # Level ACARS intervals have exactly zero vertical speed and acceleration.
    # A draw from the combined continuous range cannot reach that phase.
    phases = box["phases"]
    populated = [p for p in ("climb", "level", "descent") if phases[p]["blocks"]]
    if phase == "all" and any(
        phases[p].get(k) is not None
        and phases[p][k][0] == phases[p][k][1]
        and b.get(k) is not None
        and b[k][0] < b[k][1]
        for p in populated
        for k in keys
    ):
        weights = np.array([phases[p]["blocks"] for p in populated], dtype=float)
        sizes = rng.multinomial(n, weights / weights.sum())
        samples = [
            random_inputs(box, count, int(rng.integers(2**31)), p, fill)
            for p, count in zip(populated, sizes, strict=True)
            if count
        ]
        return rng.permutation(np.concatenate(samples)) if samples else np.empty((0, 6))
    rngs = []
    for k in keys:
        if b.get(k) is not None:
            rngs.append(b[k])
        elif k in ("sin_gamma", "acc_in"):
            rngs.append([0.0, 0.0])
        elif fill is not None:
            rngs.append(fill[k])
        else:
            raise ValueError(
                f"the data coverage has no range of {k}: give the model coverage"
            )
    lo = np.array([r[0] for r in rngs], dtype=float)
    hi = np.array([r[1] for r in rngs], dtype=float)
    out, have = [], 0
    for _ in range(1000):
        x = _to_inputs(*(lo + rng.random((4 * n, 6)) * (hi - lo)).T)
        s = input_states(x)
        ok = _in_data(box, x, s)
        if phase != "all":
            ok &= phase_of(s["vs_fpm"], box["phase_rule"]["level_fpm"]) == phase
        x = x[ok]
        out.append(x)
        have += len(x)
        if have >= n:
            return np.concatenate(out)[:n]
    raise ValueError(f"could not draw {n} states inside the data coverage")


def random_model_inputs(region: dict, n: int, seed: int = 0, still_air=True):
    """n model inputs (n, 6), uniform in the Mach, altitude, mass, ISA-deviation and
    energy-rate ranges of the model coverage `region` and inside it (CAS limits,
    min_vs_fpm). still_air=True: sin_gamma = eps, acc_in = 0; False: sin_gamma and
    acc_in uniform in their own ranges, with eps inside its range."""
    rng = np.random.default_rng(seed)
    keys = ("mach", "alt_ft", "mass_kg", "dT_isa_k")
    keys += ("eps",) if still_air else ("sin_gamma", "acc_in")
    lo = np.array([region[k][0] for k in keys], dtype=float)
    hi = np.array([region[k][1] for k in keys], dtype=float)
    out, have = [], 0
    for _ in range(1000):
        v = (lo + rng.random((4 * n, len(keys))) * (hi - lo)).T
        acc = np.zeros(len(v[0])) if still_air else v[5]
        x = _to_inputs(*v[:5], acc)
        x = x[_in_model(region, x)]
        out.append(x)
        have += len(x)
        if have >= n:
            return np.concatenate(out)[:n]
    raise ValueError(f"could not draw {n} states inside the model coverage")
