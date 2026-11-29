"""Quality check of a contribution against the shared model it continued from.

A maintainer runs it without any flight data. Inputs: the contribution, the base
model (the shared model that the contribution continued from) and the run record of
the contribution. The run record holds the declared region of the contribution: the
data coverage of its local training data ('local_data_coverage'). A run record must
belong to the contribution (weights_sha256) and name the base (init_weights_sha256);
otherwise check_model raises ValueError (weights) or the check 'base' fails. The run
record is checked with neuralfuel.aggregate.record_problems, the same check as in
`contribute` and `merge`.

This is a check for honest mistakes: wrong units or scale factors in the adapter,
training without the protection against forgetting, diverged training. It is not a
security barrier. It cannot detect training on inaccurate airspeed, and it cannot
detect a false statement of the data region. The maintainers review each pull request
and compare the model with reference models (neuralfuel.reference).

Checks (value, limits, pass / warn / fail):
  finite             all parameters and outputs finite and the input scales (x_std)
                     positive (yes or no)
  compatible         architecture, inputs, temperature rule, aircraft settings and
                     standardization constants equal to those of the base (yes or no)
  base               the run record names the base, and the meta entry of the model
                     file names the same base (only with a run record)
  declared_region    the run record has the declared region, its counts agree with
                     the run record and the data coverage of the contribution is the
                     union of the base data coverage and the declared region (only
                     with a run record)
  protection         teacher weight of the protection against forgetting in the run
                     record; 0 fails (only with a run record)
  drag_table         the contribution has the P7 settings of the base
                     (constraints.drag_rise, without 'aerox_version', which continued
                     training sets to the installed version), and the installed aerox
                     rebuilds the stored drag-slope table of P7 of the base
                     (table_sha256); with the same settings the contribution has the
                     same table. Otherwise the P7 values of constraint_delta use a
                     table or settings that the models were not trained with (only
                     for a model with P7 settings). The settings are compared first,
                     so the table of the contribution is never built
  constraint_delta   largest increase (contribution - base, percentage points) of the
                     violation rates of P1, P2, P3 on the regular constraint grid of
                     the library (neuralfuel.validate, the whole grid), of P6 at
                     the MMO and, for a base trained with the drag-rise term, of P7
                     on its grid
  fuel_level         |median(fuel flow of the contribution / fuel flow of the base)
                     - 1| (%) on the cruise grid (CRUISE_GRID) inside the data coverage
                     of the base and inside the declared region (without a run record:
                     inside the data coverage of the base); a wrong unit or a scale
                     factor
                     moves the level. The row gives the number of these states
                     ('states'); with none, the check is not measured (no value, a
                     warning)
  region_type        share of states drawn from the declared region (or, without a
                     run record, the data coverage of the contribution) with a mass
                     outside
                     0.9 x lowest to 1.1 x highest mass of the type or a Mach above
                     MMO + 0.02
  change_outside_mean, change_outside_max
                     100 |contribution / base - 1| (%) of the fuel flow at the states
                     inside the data coverage of the base and outside the declared
                     region (65,536 collocation states over the model coverage and
                     32,768 states drawn inside the data coverage of the base); needs
                     the run
                     record; fewer than MIN_OUTSIDE_STATES such states warn, because
                     then the two values say little
  mach_mean          |mean(delta s)|: the absolute value of the mean of the signed
                     change delta s of s = d ln F / dM on the cruise grid (CRUISE_GRID)
                     inside the data coverage of the base (changes of opposite sign
                     cancel)
  mach_max           max |delta s|: the largest absolute change on the same grid
  best_mach          largest absolute change of the Mach of maximum specific air range
                     (search MMO - 0.22 to MMO, step 0.001) at the (altitude, mass)
                     points of the grid whose state at MMO - 0.06 is inside the data
                     coverage of the base; the row gives their number ('points')
  smoothness         ratio contribution / base of the mean Frobenius norm of the
                     Hessian of ln F (standardized state coordinates) on the
                     constraint grid states inside the data coverage of the base

Limits: LIMITS, one place. 'warn' and 'fail' are upper limits; a value above 'fail'
fails, above 'warn' warns. A non-finite value (NaN or infinite) fails. A check without
a value (a quantity that could not be measured, for example the change outside the
declared region without a run record) warns. The limits are the two rules of the
acceptance gate applied to 51 good simulated contributions on the A320 dataset,
trained and checked with this package (with the statistics above, for mach_mean
the absolute value of the signed mean): 'fail' = 1.25 x the largest good value (rule
'max', the loose limits), 'warn' = 1.25 x the 90 % quantile (rule 'q90'). They are
limits for that dataset and model size; another type or data source may need other
limits.

`cache`: a dict that keeps the results of the base model between calls with the same
base (for several contributions against one base).

`check_new` checks a model of a new type, which has no base model (a model from
scratch, or a model distilled from a grey box): the checks above that need no base,
the violation rates of the constraints and, for a model with teacher settings, the
deviation from the teacher. It names the checks that it skipped. Rows with the status
'info' are report-only: they have no limits and never fail.
"""

import copy

import numpy as np
import pandas as pd
import torch

from . import atmos
from . import drag as dragmod
from .aggregate import differences, finite_state, record_problems
from .greybox import DEVIATION_SEED
from .losses import envelope, model_loss_config, sample_collocation, still_air_inputs
from .model import FuelFlowNet, state_hash
from .support import (
    _in_data,
    _in_data_coverage,
    _in_model,
    coverage_problems,
    model_region,
    random_inputs,
    random_model_inputs,
)
from .validate import (
    ValidationConfig,
    constraint_grid,
    constraints,
    hessian,
    stored_drag_table,
)

# name: (warn, fail), upper limits. The two rules of the acceptance gate on 51 good
# simulated contributions (A320 dataset, six scenarios, three seeds, trained and
# checked with this package): fail = 1.25 x the largest good value (rule 'max', the
# loose limits), warn = 1.25 x the 90 % quantile (rule 'q90'). region_type: the fixed
# gate limit.
LIMITS = {
    "constraint_delta": (2.393, 9.436),
    "fuel_level": (0.4046, 1.102),
    "region_type": (None, 0.05),
    "change_outside_mean": (0.7576, 0.9621),
    "change_outside_max": (20.11, 29.49),
    "mach_mean": (0.08061, 0.1395),
    "mach_max": (0.2558, 0.7488),
    "best_mach": (0.01125, 0.01625),
    "smoothness": (1.27, 1.285),
}
# lower limit: fewer states inside the base data coverage and outside the declared
# region
# make the change_outside_* checks warn (about 1 % of the 98,304 test states)
MIN_OUTSIDE_STATES = 1000
LIMITS["outside_states"] = (MIN_OUTSIDE_STATES, None)
# lower limits of best_mach of a model of a new type (points used: the optimum of
# the teacher inside the box and not on a search bound): fewer than
# MIN_BEST_MACH_SHARE of the points evaluated make a value below the warning limit
# warn; fewer than MIN_BEST_MACH_POINTS (less than the 6 masses of one altitude of
# the cruise grid) leave the check not measured (a warning)
MIN_BEST_MACH_SHARE = 0.5
MIN_BEST_MACH_POINTS = 5
# cruise grid as fractions of the aircraft settings, at the ISA deviation in the
# middle of the level-flight range of the base data coverage (rounded to 1 K); for the
# stored settings of the shared A320 models (MMO 0.82, 42.6 to 78 t, up to 39,800 ft)
# it is Mach 0.70 to 0.80, 29,000 to 39,000 ft, 47.9 to 74.8 t, at ISA + 10 K. The
# limits above were measured on this grid.
CRUISE_GRID = {
    "dmach_below_mmo": (0.12, 0.02),
    "mach_step": 0.01,
    "alt_below_max_ft": (10800.0, 800.0),
    "alt_step_ft": 1000.0,
    "mass_fraction": (0.15, 0.91),
    "mass_points": 6,
    "best_mach_span": 0.22,
    "best_mach_test": 0.06,
}
N_POOL, N_SHARED, N_REGION, SEED = 65536, 32768, 2000, 4242


def _m64(model):
    return copy.deepcopy(model).cpu().double().eval()


def _ln(model64, x):
    with torch.no_grad():
        return model64(torch.as_tensor(np.asarray(x, dtype=float))).numpy()


def _status(name, value):
    warn, fail = LIMITS[name]
    if value is None:  # not measured
        return "warn"
    if not np.isfinite(value):  # measured, not finite
        return "fail"
    if fail is not None and value > fail:
        return "fail"
    if warn is not None and value > warn:
        return "warn"
    return "pass"


def _row(name, value, note=""):
    warn, fail = LIMITS[name]
    return {
        "check": name,
        "value": None if value is None else float(value),
        "warn": warn,
        "fail": fail,
        "status": _status(name, value),
        "note": note,
    }


def cruise_grid(ac):
    g = CRUISE_GRID
    lo, hi = ac.mmo - g["dmach_below_mmo"][0], ac.mmo - g["dmach_below_mmo"][1]
    mach = np.round(np.arange(lo, hi + 1e-9, g["mach_step"]), 4)
    a_hi = ac.alt_ft[1] - g["alt_below_max_ft"][1]
    a_lo = ac.alt_ft[1] - g["alt_below_max_ft"][0]
    alt = np.arange(a_lo, a_hi + 1e-6, g["alt_step_ft"])
    m0, m1 = ac.mass_kg
    f0, f1 = g["mass_fraction"]
    mass = np.round(np.linspace(m0 + f0 * (m1 - m0), m0 + f1 * (m1 - m0), 6), -2)
    return mach, alt, mass


def level_inputs(mach, alt, mass, dT, sg=0.0, acc=0.0):
    """Model inputs of steady level flight (n, 6); sg and acc are the values of
    sin_gamma and acc_in (0, or the nearest value inside the level-flight range of
    a box)."""
    mach, alt, mass = (np.asarray(v, dtype=float).ravel() for v in (mach, alt, mass))
    sat = atmos.isa_temperature(alt) + dT
    z = np.ones(len(mach))
    return np.column_stack(
        [
            mach,
            np.log(atmos.isa_delta(alt)),
            np.log(mass),
            sg * z,
            acc * z,
            np.log(sat / atmos.T0),
        ]
    )


def dlnf_dm(model64, x):
    q = torch.tensor(np.asarray(x, dtype=float), requires_grad=True)
    return torch.autograd.grad(model64(q).sum(), q)[0][:, 0].numpy()


def search_mach(ac):
    """The Mach numbers of the search of best_mach: MMO - best_mach_span to MMO."""
    g = CRUISE_GRID
    return np.round(np.arange(ac.mmo - g["best_mach_span"], ac.mmo + 1e-9, 0.001), 6)


def best_mach(model64, ac, alt, mass, dT, sg=0.0, acc=0.0):
    mg = search_mach(ac)
    x = level_inputs(
        np.tile(mg, len(alt)),
        np.repeat(alt, len(mg)),
        np.repeat(mass, len(mg)),
        dT,
        sg,
        acc,
    )
    f = _ln(model64, x).reshape(len(alt), len(mg))
    i = np.argmax(np.log(mg)[None, :] - f, axis=1)
    return mg[i], i == len(mg) - 1, i == 0


def _grid():
    """States of the library constraint grid (the whole grid, no support flag)."""
    cols = ["mach", "alt_ft", "mass_kg", "sin_gamma", "acc_in", "dT_isa"]
    return pd.DataFrame({c: np.zeros(0) for c in cols})


def _violations(model64, p, h, g, ac, lc, drag=None):
    c = constraints(
        model64,
        p,
        np.zeros(len(p), bool),
        g,
        h,
        ValidationConfig(),
        lc,
        ac,
        drag,
    )
    out = {
        k: c["all"][f"{k}_violation_pct"] or 0.0
        for k in ("mach_convexity", "mass_monotone", "energy_monotone")
    }
    out["range_boundary"] = c["range_boundary"]["violation_pct"]
    if drag:
        out["drag_rise"] = c["drag_rise"]["violation_pct"]
    return out


def region_type_share(region, ac, n=N_REGION, fill=None):
    """Share of n states drawn from the box `region` (a data coverage; a variable
    without a range from the model coverage `fill`) with a mass outside 0.9 x lowest
    to 1.1 x highest mass of the type or a Mach above MMO + 0.02."""
    x = random_inputs(region, n, seed=0, phase="all", fill=fill)
    mass = np.exp(x[:, 2])
    bad = (mass < 0.9 * ac.mass_kg[0]) | (mass > 1.1 * ac.mass_kg[1])
    bad |= x[:, 0] > ac.mmo + 0.02
    return float(bad.mean())


def p7_settings(d):
    """The P7 settings (constraints.drag_rise) without 'aerox_version': continued
    training records the installed aerox version, and table_sha256 already tells
    that the table is the same."""
    return {k: v for k, v in d.items() if k != "aerox_version"} if d else None


def _flag(name, ok, note, value=None):
    return {
        "check": name,
        "value": bool(ok) if value is None else value,
        "warn": None,
        "fail": None,
        "status": "pass" if ok else "fail",
        "note": note,
    }


def _finite_row(model):
    """Row 'finite' of the parameters and buffers: all finite, and input scales
    (x_std) positive (a scale of 0 gives NaN outputs)."""
    if not finite_state(model):
        return _flag("finite", False, "parameters with NaN or infinite values")
    if not bool((model.x_std > 0).all()):
        return _flag("finite", False, "input scales (x_std) of 0 or less")
    return _flag("finite", True, "")


NAMES = {"model": "contribution", "ref": "base", "env": "the base data coverage"}


def _box_test(box):
    """The test 'inside' (model inputs -> bool) of a data coverage or box."""
    return lambda x: _in_data(box, x)


def _coverage_test(cov):
    """The test 'inside' of the data coverage of a coverage (the code 'data' of
    neuralfuel.support.coverage_of)."""
    return lambda x: _in_data_coverage(cov, x)


def _region_test(region):
    """The test 'inside' of a model coverage."""
    return lambda x: _in_model(region, x)


def _middle(r):
    """The middle of the ISA range r, rounded to 1 K; the unrounded middle if the
    rounded value is outside r (a narrow range)."""
    mid = 0.5 * (r[0] + r[1])
    return float(np.round(mid)) if r[0] <= np.round(mid) <= r[1] else float(mid)


def _box_level(box):
    """(ISA deviation, sin_gamma, acc_in) of the cruise grid of a box: the middle of
    the level-flight ISA range (_middle; 0 without a range) and the values of
    sin_gamma and acc_in nearest to 0 inside the level-flight ranges (0 without a
    range)."""
    lv = box["phases"].get("level") or {}
    dT = _middle(lv["dT_isa_k"]) if lv.get("dT_isa_k") else 0.0
    sg = float(np.clip(0.0, *lv["sin_gamma"])) if lv.get("sin_gamma") else 0.0
    acc = float(np.clip(0.0, *lv["acc_in"])) if lv.get("acc_in") else 0.0
    return dT, sg, acc


def _region_level(region):
    """(ISA deviation, sin_gamma, acc_in) of the cruise grid of a model coverage: the
    middle of its ISA range (_middle), steady level flight."""
    return _middle(region["dT_isa_k"]), 0.0, 0.0


def _fuel_level(c64, s64, ac, inside, level, declared, of_ref, names=NAMES):
    """(row fuel_level, cruise grid, outputs finite) of the model c64 against the
    reference s64 on the cruise grid at `level` (_box_level) where `inside` holds
    (and inside the data coverage `declared` if given). The row names the ISA
    deviation of the grid ('dT_isa_k')."""
    dT, sg, acc = level
    mach, alt, mass = cruise_grid(ac)
    M, A, W = np.meshgrid(mach, alt, mass, indexing="ij")
    xc = level_inputs(M, A, W, dT, sg, acc)
    ins = inside(xc)
    sel = ins & _in_data(declared, xc) if declared is not None else ins
    ratio = np.exp(_ln(c64, xc) - of_ref("ln_cruise", lambda: _ln(s64, xc)))
    where = names["env"] + (" and the declared region" if declared is not None else "")
    if sel.any():
        med = float(np.median(ratio[sel]))
        note = (
            f"median fuel flow {names['model']} / {names['ref']} {med:.4f} at "
            f"{int(sel.sum())} cruise grid states inside {where}, ISA {dT:+g} K"
        )
        row = _row("fuel_level", 100 * abs(med - 1), note)
    else:
        row = _row(
            "fuel_level", None, f"not measured: no cruise grid state inside {where}"
        )
    row["states"], row["dT_isa_k"] = int(sel.sum()), dT
    cruise = {"x": xc, "inside": ins, "alt": alt, "mass": mass, "level": (dT, sg, acc)}
    return row, cruise, bool(np.isfinite(ratio).all())


def _mach_rows(c64, s64, ac, inside, cruise, of_ref, names=NAMES, support=False):
    """Rows mach_mean, mach_max and best_mach of the model c64 against the reference
    s64 on the cruise grid `cruise` of _fuel_level. best_mach: with `support` (a
    model of a new type against its teacher) at the points where the optimum of the
    reference is supported (_best_mach_support), else at all points whose state at
    MMO - best_mach_test is inside (`inside`). Each row names the ISA deviation of
    the grid ('dT_isa_k')."""
    rows, xc, ins = [], cruise["x"], cruise["inside"]
    dT, sg, acc = cruise["level"]
    if ins.any():
        # the same at any sg, acc
        ds = dlnf_dm(c64, xc[ins]) - of_ref("s_cruise", lambda: dlnf_dm(s64, xc[ins]))
        n = int(ins.sum())
        j = int(np.argmax(np.abs(ds)))
        rows.append(
            _row(
                "mach_mean", abs(ds.mean()), f"mean change {ds.mean():+.4f}, {n} states"
            )
        )
        rows.append(
            _row("mach_max", abs(ds[j]), f"largest change {ds[j]:+.4f}, {n} states")
        )
    else:
        for k in ("mach_mean", "mach_max"):
            rows.append(_row(k, None, f"no cruise grid state inside {names['env']}"))
    A2, W2 = (
        v.ravel() for v in np.meshgrid(cruise["alt"], cruise["mass"], indexing="ij")
    )
    if support:
        rows.append(_best_mach_support(c64, s64, ac, inside, A2, W2, cruise, names))
        for r in rows:
            r["dT_isa_k"] = dT
        return rows
    # against a base: the points whose state at MMO - best_mach_test is inside the
    # data coverage, all of them (the gate on which the limits were measured)
    test = level_inputs(
        np.full(len(A2), ac.mmo - CRUISE_GRID["best_mach_test"]), A2, W2, dT, sg, acc
    )
    ok = inside(test)
    if ok.any():
        bc, lim, _ = best_mach(c64, ac, A2[ok], W2[ok], dT, sg, acc)
        bs, _, _ = of_ref(
            "best_mach", lambda: best_mach(s64, ac, A2[ok], W2[ok], dT, sg, acc)
        )
        row = _row(
            "best_mach",
            np.abs(bc - bs).max(),
            f"{int(ok.sum())} points, {int(lim.sum())} of the {names['model']} at "
            "the MMO",
        )
    else:
        row = _row("best_mach", None, f"no cruise point inside {names['env']}")
    row["points"] = int(ok.sum())
    rows.append(row)
    for r in rows:
        r["dT_isa_k"] = dT
    return rows


def _best_mach_support(c64, s64, ac, inside, A, W, cruise, names):
    """Row best_mach of a model of a new type against its teacher. Evaluated: the
    points (A, W) of the cruise grid with a state of level flight inside (`inside`)
    at a Mach of the search. Used: the evaluated points where the optimum of the
    teacher is supported, inside (level flight at that Mach) and not on a search
    bound."""
    dT, sg, acc = cruise["level"]
    mg = search_mach(ac)
    x = level_inputs(
        np.tile(mg, len(A)), np.repeat(A, len(mg)), np.repeat(W, len(mg)), dT, sg, acc
    )
    ev = inside(x).reshape(len(A), len(mg)).any(1)
    n = int(ev.sum())
    excluded = {
        "no_state_inside": int((~ev).sum()),
        "reference_outside": 0,
        "reference_at_search_bound": 0,
    }
    k, value, note = 0, None, f"no cruise point inside {names['env']}"
    if n:
        A, W = A[ev], W[ev]
        bc, lim, _ = best_mach(c64, ac, A, W, dT, sg, acc)
        bs, up, lo = best_mach(s64, ac, A, W, dT, sg, acc)
        out = ~inside(level_inputs(bs, A, W, dT, sg, acc))
        bound = (up | lo) & ~out
        use = ~out & ~bound
        k = int(use.sum())
        excluded["reference_outside"] = int(out.sum())
        excluded["reference_at_search_bound"] = int(bound.sum())
        note = (
            f"{k} of {n} points evaluated; left out: {int(out.sum())} with the "
            f"optimum of the {names['ref']} outside {names['env']}, "
            f"{int(bound.sum())} on a search bound; {int(lim[use].sum())} of the "
            f"{names['model']} at the MMO"
        )
        if k >= MIN_BEST_MACH_POINTS:
            value = np.abs(bc[use] - bs[use]).max()
    if value is not None:
        row = _row("best_mach", value, note)
        if k < MIN_BEST_MACH_SHARE * n and row["status"] == "pass":
            row["status"] = "warn"
            row["note"] += (
                f"; fewer than {MIN_BEST_MACH_SHARE:.0%} of the points: the value "
                "says little"
            )
    else:
        if n:
            note += f"; fewer than {MIN_BEST_MACH_POINTS} points"
        row = _row("best_mach", None, "not measured: " + note)
    row["points"], row["evaluated"], row["excluded"] = k, n, excluded
    return row


def check_model(
    contrib: FuelFlowNet,
    base: FuelFlowNet,
    run_record=None,
    declared=None,
    meta=None,
    cache=None,
) -> dict:
    """Run the checks. Returns {'checks': [...], 'ok': no check failed, ...}.

    run_record: the run record of the contribution; its 'local_data_coverage' is the
    declared region. A record of other weights raises ValueError. declared: a
    declared region without a run record (for example the union of the regions of
    merged contributions). meta: the meta entry of the contribution file
    (neuralfuel.model.read_meta), compared with the run record. cache: a dict that
    keeps the results of the base between calls (see the module docstring).
    """
    rows = []
    out = {
        "contribution_weights_sha256": state_hash(contrib),
        "base_weights_sha256": state_hash(base),
        "checks": rows,
    }
    if run_record is not None:
        problems = record_problems(contrib, run_record, base, meta)
        if problems["weights"]:
            raise ValueError("; ".join(problems["weights"]))
        declared = run_record.get("local_data_coverage")
    rows.append(_finite_row(contrib))
    finite = rows[-1]["value"]
    diff = differences(base, contrib)
    rows.append(_flag("compatible", not diff, "; ".join(diff)))
    if run_record is not None:
        init = run_record.get("init_weights_sha256")
        note = "; ".join(problems["base"])
        rows.append(_flag("base", not note, note))
        note = "; ".join(problems["region"])
        rows.append(_flag("declared_region", not note, note))
        tw = float((run_record.get("protection") or {}).get("teacher_weight") or 0.0)
        if init is not None:  # a continued model
            rows.append(
                _flag(
                    "protection",
                    tw > 0,
                    f"teacher weight {tw:g}"
                    + ("" if tw > 0 else ": the protection against forgetting was off"),
                    value=tw,
                )
            )
    # results of the base: kept in `cache` between calls with the same base
    memo = {}
    if cache is not None:
        memo = cache.setdefault(out["base_weights_sha256"], {})

    def of_base(key, fn):
        if key not in memo:
            memo[key] = fn()
        return memo[key]

    bd, cd = ((m.constraints or {}).get("drag_rise") for m in (base, contrib))
    if bd or cd:
        for name, d in (("base", bd), ("contribution", cd)):
            if d and not d.get("table_sha256"):
                raise ValueError(
                    f"the drag-slope table of P7 of the {name} model cannot be "
                    "checked: its P7 settings (constraints.drag_rise) have no "
                    "table_sha256"
                )
        # the settings of the contribution are compared first: only the table of the
        # base is rebuilt, so the contribution does not set the size of a table
        kept = p7_settings(cd) == p7_settings(bd)
        installed = f" with the installed aerox {dragmod.aerox_version()}"
        notes, base_ok = [], True
        if bd:
            base_ok = of_base(
                "drag_table", lambda: stored_drag_table(bd, "base model")[1]
            )
            notes.append(
                f"base: table of aerox {bd.get('aerox_version')} "
                + ("reproduced" if base_ok else "not reproduced")
                + installed
            )
        same = kept and base_ok
        if kept:  # the same table as the base (same grid and table_sha256)
            notes.append(
                f"contribution: table of aerox {cd.get('aerox_version')} "
                + ("reproduced" if same else "not reproduced")
                + installed
            )
        else:
            notes.append(
                "the P7 settings of the contribution (constraints.drag_rise) "
                "differ from those of the base; its table was not rebuilt"
            )
        rows.append(_flag("drag_table", same, "; ".join(notes)))
    if not finite or diff:
        out["ok"] = False
        out["warnings"] = 0
        return out
    ac = base.aircraft
    env_s = (base.coverage or {}).get("data")
    if ac is None or env_s is None:
        raise ValueError("the base model needs aircraft settings and a data coverage")
    c64, s64 = _m64(contrib), _m64(base)
    fill = base.coverage["model"]
    lc = model_loss_config(base)
    drag = bd

    # constraint grid: violations and smoothness
    p, _ = constraint_grid(_grid(), ValidationConfig(), envelope(ac, lc))
    _, gc, hc = hessian(c64, p)
    _, gs, hs = of_base("hessian", lambda: hessian(s64, p))
    vc = _violations(c64, p, hc, gc, ac, lc, drag)
    vs = of_base("violations", lambda: _violations(s64, p, hs, gs, ac, lc, drag))
    d = {k: vc[k] - vs[k] for k in vc}
    rows.append(
        _row(
            "constraint_delta",
            max(d.values()),
            ", ".join(f"{k} {v:+.2f}" for k, v in d.items()),
        )
    )
    x_grid = still_air_inputs(p.numpy())
    inside = _coverage_test(base.coverage)  # the data coverage of the base
    ins_grid = inside(x_grid)
    sd = np.ones(5)
    sd[:4] = base.x_std.detach().cpu().numpy().astype(float)[:4]
    fro_c = np.sqrt(((hc * sd[None, :, None] * sd[None, None, :]) ** 2).sum((1, 2)))
    fro_s = of_base(
        "fro",
        lambda: np.sqrt(
            ((hs * sd[None, :, None] * sd[None, None, :]) ** 2).sum((1, 2))
        ),
    )
    if ins_grid.any():
        rows.append(
            _row(
                "smoothness",
                fro_c[ins_grid].mean() / fro_s[ins_grid].mean(),
                f"{int(ins_grid.sum())} grid states inside the data coverage of the "
                "base",
            )
        )
    else:
        rows.append(
            _row("smoothness", None, "no grid state inside the base data coverage")
        )

    # fuel level in steady cruise inside the data coverage of the base (and the
    # declared region)
    level = _box_level(env_s)
    row, cruise, finite_out = _fuel_level(
        c64, s64, ac, inside, level, declared, of_base
    )
    out["finite_outputs"] = finite_out
    if not finite_out:
        rows[0].update(
            value=False, status="fail", note="outputs with NaN or infinite values"
        )
    rows.append(row)

    # declared region
    region = declared if declared is not None else (contrib.coverage or {}).get("data")
    if region is not None:
        rows.append(
            _row(
                "region_type",
                region_type_share(region, ac, fill=fill),
                "declared region"
                if declared is not None
                else "data coverage of the contribution",
            )
        )
    else:
        rows.append(
            _row("region_type", None, "no declared region and no data coverage")
        )

    # change outside the declared region
    def pool():
        gen = torch.Generator().manual_seed(SEED)
        pts = sample_collocation(N_POOL, gen, "cpu", envelope(ac, lc))
        x = np.concatenate(
            [
                still_air_inputs(pts.numpy()),
                random_inputs(env_s, N_SHARED, seed=SEED, phase="all", fill=fill),
            ]
        )
        return x, inside(x), _ln(s64, x)

    if declared is not None:
        xp, in_base, ln_s = of_base("pool", pool)
        mask = in_base & ~_in_data(declared, xp)
        dd = 100 * np.abs(np.expm1(_ln(c64, xp[mask]) - ln_s[mask]))
        n_out = int(mask.sum())
        note = (
            f"{n_out} states inside the base data coverage, outside the declared region"
        )
        mean = float(dd.mean()) if len(dd) else 0.0
        mx = float(dd.max()) if len(dd) else 0.0
        rows.append(_row("change_outside_mean", mean, note))
        rows.append(_row("change_outside_max", mx, note))
        few = n_out < MIN_OUTSIDE_STATES
        rows.append(
            {
                "check": "outside_states",
                "value": float(n_out),
                "warn": float(MIN_OUTSIDE_STATES),
                "fail": None,
                "status": "warn" if few else "pass",
                "note": (
                    f"lower limit: below {MIN_OUTSIDE_STATES} states the "
                    "change_outside checks say little"
                    if few
                    else ""
                ),
            }
        )
    else:
        for k in ("change_outside_mean", "change_outside_max"):
            rows.append(_row(k, None, "no run record: the declared region is unknown"))

    # Mach sensitivity and best-range Mach in cruise
    rows += _mach_rows(c64, s64, ac, inside, cruise, of_base)
    out["ok"] = not any(r["status"] == "fail" for r in rows)
    out["warnings"] = sum(r["status"] == "warn" for r in rows)
    return out


# ---------------------------------------------------------------- new type
# checks of a model without a base model (check_new): the largest violation rate of
# P1, P2, P3, P6 and P7 on the constraint grid (%; fail: 1.25 x the largest rate of
# the shared A320 recorder models, P3 of the standard size, 12.68 %), and the
# deviation from the grey-box teacher at powered states over the type envelope (%;
# for the A320 the distillation gives a mean of 0.17 % (standard) to 0.39 % (xs))
LIMITS["constraints"] = (1.0, 15.85)
LIMITS["teacher_mean"] = (0.5, 1.0)
LIMITS["teacher_p99"] = (2.0, 5.0)
NEEDS_BASE = (
    "compatible",
    "base",
    "protection",
    "constraint_delta",
    "change_outside_mean",
    "change_outside_max",
    "outside_states",
    "smoothness",
)
NEEDS_TEACHER = (
    "teacher_mean",
    "teacher_p99",
    "fuel_level",
    "mach_mean",
    "mach_max",
    "best_mach",
)
# checks of a distilled model that use the box of the assumed operation of the
# distillation (distil_operation of the run record)
NEEDS_OPERATION = ("region_type", "fuel_level", "mach_mean", "mach_max", "best_mach")
# report-only rows of a model with teacher settings (status 'info', no limits): the
# deviation from the teacher and the cruise-grid rows over the data coverage and
# over the whole model coverage
INFO_CHECKS = ("teacher_mean", "teacher_p99", *NEEDS_OPERATION[1:])
INFO_STATES = 50_000  # states of the report-only teacher deviation
CONSTRAINT_NAMES = {
    "mach_convexity": "P1",
    "mass_monotone": "P2",
    "energy_monotone": "P3",
    "range_boundary": "P6",
    "drag_rise": "P7",
}


def _info(row, suffix):
    """A report-only copy of a row: the name with the suffix, no limits, status
    'info'."""
    return {**row, "check": f"{row['check']}_{suffix}", "warn": None, "fail": None,
            "status": "info"}  # fmt: skip


def _teacher_rows(m64, t64, ac, inside, level, x, names):
    """Rows teacher_mean, teacher_p99 (at the inputs x), fuel_level, mach_mean,
    mach_max and best_mach of the model m64 against its teacher t64 over a region
    (`inside`, `level`, see _fuel_level), and whether the outputs are finite."""
    from .greybox import deviation

    def of_ref(_, fn):
        return fn()

    rows = []
    if len(x):
        dev = deviation(_ln(m64, x), _ln(t64, x))
        note = f"{dev['states']} states inside {names['env']}"
        rows += [
            _row("teacher_mean", dev["mean_pct"], note),
            _row("teacher_p99", dev["p99_pct"], note),
        ]
    else:
        rows += [
            _row(k, None, f"no state inside {names['env']}")
            for k in ("teacher_mean", "teacher_p99")
        ]
    row, cruise, fin = _fuel_level(m64, t64, ac, inside, level, None, of_ref, names)
    fin = fin and bool(np.isfinite(dlnf_dm(m64, cruise["x"])).all())
    rows.append(row)
    rows += _mach_rows(m64, t64, ac, inside, cruise, of_ref, names, support=True)
    return rows, fin


def check_new(model: FuelFlowNet, run_record=None, meta=None) -> dict:
    """Checks of a model of a new type without a base model, for example a model
    distilled from a grey box (neuralfuel.train.distil). Returns {'checks': [...],
    'skipped': [...], 'ok': no check failed, ...}; 'skipped' names each check that
    needs a base model, a teacher or the run record, with the reason. 'complete' is
    False when a check that the verdict needs could not run; then 'ok' is False.

      declared_region  (with a run record) the run record belongs to the model and
                       its declared region is the data coverage of the model
      finite           all parameters and outputs finite
      coverage         the model has a complete coverage, and its model coverage is
                       that of its aircraft and constraint settings
                       (neuralfuel.support.model_region)
      operation_box    (a model with teacher settings, only when it fails) the run
                       record has no box of the assumed operation
      region_type      share of the box with a mass or Mach outside the type
      drag_table       (a model with P7 settings) the installed aerox rebuilds the
                       stored drag-slope table of P7
      constraints      largest violation rate of P1, P2, P3, P6 and P7 (the P7
                       settings of the model) on the constraint grid (%)
      teacher_mean, teacher_p99
                       (a model with teacher settings) mean and 99 % quantile of the
                       deviation from the teacher at powered states over the type
                       envelope, rebuilt with the installed aerox
                       (neuralfuel.greybox.teacher_deviation, %)
      fuel_level, mach_mean, mach_max, best_mach
                       (with teacher settings) as in check_model, with the teacher in
                       place of the base; best_mach at the points of the grid where
                       the optimum of the teacher is inside the box (level flight)
                       and not on a search bound ('points' used of 'evaluated',
                       'excluded' by reason): below MIN_BEST_MACH_POINTS not measured
                       (a warning), below MIN_BEST_MACH_SHARE of the points a passing
                       value warns; each row names the ISA deviation of the grid
                       ('dT_isa_k')

    The box of region_type and of the cruise-grid checks is the data coverage of the
    model, and for a model with teacher settings the box of the assumed operation of
    the distillation ('distil_operation' of the run record). The limits were set on
    that box. A model with teacher settings without that box (no run record, or a
    run record without distil_operation) cannot pass: these checks are skipped, the
    row 'operation_box' fails, 'complete' is False and 'ok' is False.

    Report-only rows (status 'info', no limits) of a model with teacher settings:
    the INFO_CHECKS with the suffix '_data' over the data coverage (a variable
    without a range takes the range of the model coverage) and with the suffix
    '_model' over the whole model coverage. They show where the network deviates
    from the physics model.

    'finite' also fails for input scales (x_std) of 0 or less and for NaN or infinite
    outputs or derivatives on the constraint grid and the cruise grid.

    ValueError for a run record of other weights, a run record or a meta entry
    (`meta`) of a continued model (give the base model to check_model), a model
    without aircraft settings, and P7 settings without table_sha256.
    """
    from .greybox import GreyBox, teacher_deviation

    rows, skipped = [], []
    out = {
        "weights_sha256": state_hash(model),
        "checks": rows,
        "skipped": skipped,
        "complete": True,
    }
    if model.aircraft is None:
        raise ValueError("the model has no aircraft settings")
    if (meta or {}).get("init_weights_sha256") is not None:
        raise ValueError(
            "the model file names a base model (init_weights_sha256 in its meta "
            "entry): check the model against its base model (--base)"
        )
    if run_record is not None:
        if run_record.get("init_weights_sha256") is not None:
            raise ValueError(
                "the run record names a base model: check the model against its base "
                "model (--base)"
            )
        problems = record_problems(model, run_record, None, meta, need_base=False)
        if problems["weights"]:
            raise ValueError("; ".join(problems["weights"]))
        note = "; ".join(problems["base"] + problems["region"])
        rows.append(_flag("declared_region", not note, note))
    else:
        skipped.append({"check": "declared_region", "reason": "needs the run record"})
    rows.append(_finite_row(model))
    finite = rows[-1]["value"]
    ac = model.aircraft
    lc = model_loss_config(model)
    cov = model.coverage
    cov_problems = coverage_problems(cov) if cov is not None else ["no coverage"]
    if not cov_problems and cov["model"] != model_region(ac, lc, model.tier):
        cov_problems.append(
            "the model coverage is not that of the aircraft and constraint settings"
        )
    rows.append(_flag("coverage", not cov_problems, "; ".join(cov_problems)))
    distilled = model.teacher is not None
    if distilled:
        box = (run_record or {}).get("distil_operation")
        names = {"model": "model", "ref": "teacher", "env": "the operation box"}
        box_why = "needs the run record (distil_operation)"
    else:
        box = cov["data"] if not cov_problems else None
        names = {"model": "model", "ref": "teacher", "env": "the data coverage"}
        box_why = "needs a data coverage"
    fill = cov["model"] if not cov_problems else None
    if distilled and box is None:  # the verdict needs the operation box
        out["complete"] = False
        rows.append(
            _flag(
                "operation_box",
                False,
                "no box of the assumed operation (distil_operation of the run "
                "record): region_type and the cruise-grid checks cannot run, the "
                "result is incomplete",
            )
        )
    if box is not None:
        rows.append(
            _row(
                "region_type",
                region_type_share(box, ac, fill=fill),
                names["env"],
            )
        )
    else:
        skipped.append({"check": "region_type", "reason": box_why})
    d = (model.constraints or {}).get("drag_rise")
    if d:
        same = stored_drag_table(d)[1]
        rows.append(
            _flag(
                "drag_table",
                same,
                f"table of aerox {d.get('aerox_version')} "
                + ("reproduced" if same else "not reproduced")
                + f" with the installed aerox {dragmod.aerox_version()}",
            )
        )
    if not finite:
        out["ok"], out["warnings"] = False, 0
        return out
    m64 = _m64(model)
    p, _ = constraint_grid(_grid(), ValidationConfig(), envelope(ac, lc))
    f, g, h = hessian(m64, p)
    v = _violations(m64, p, h, g, ac, lc, d)
    # outputs and derivatives on the check grids (with a teacher also the cruise grid)
    finite_out = all(np.isfinite(a).all() for a in (f, g, h))
    rows.append(
        _row(
            "constraints",
            max(v.values()),
            ", ".join(f"{CONSTRAINT_NAMES[k]} {x:.2f}" for k, x in v.items())
            + ("" if d else "; no P7 settings"),
        )
    )
    if distilled and not cov_problems:
        t = GreyBox(model.teacher, ac)
        dev = teacher_deviation(model, t, ac, lc)
        note = (
            f"{dev['states']} powered states over the type envelope; teacher of aerox "
            f"{model.teacher['aerox_version']} rebuilt with the installed aerox "
            f"{dragmod.aerox_version()}"
        )
        rows.append(_row("teacher_mean", dev["mean_pct"], note))
        rows.append(_row("teacher_p99", dev["p99_pct"], note))
        t64 = _m64(t)

        def of_ref(_, fn):
            return fn()

        if box is not None:
            row, cruise, fin = _fuel_level(
                m64, t64, ac, _box_test(box), _box_level(box), None, of_ref, names
            )
            finite_out = (
                finite_out
                and fin
                and bool(np.isfinite(dlnf_dm(m64, cruise["x"])).all())
            )
            rows.append(row)
            rows += _mach_rows(
                m64, t64, ac, _box_test(box), cruise, of_ref, names, support=True
            )
        else:
            skipped += [{"check": k, "reason": box_why} for k in NEEDS_OPERATION[1:]]
        # report-only rows: over the data coverage and over the model coverage
        regions = []
        if cov["data"] is not None:
            data, in_data = cov["data"], _coverage_test(cov)
            x = random_inputs(data, INFO_STATES, DEVIATION_SEED, "all", fill)
            regions.append(
                ("data", in_data, _box_level(data), x[in_data(x)], "the data coverage")
            )
        regions.append(
            (
                "model",
                _region_test(cov["model"]),
                _region_level(cov["model"]),
                random_model_inputs(cov["model"], INFO_STATES, DEVIATION_SEED),
                "the model coverage",
            )
        )
        for suffix, inside, level, x, where in regions:
            info, fin = _teacher_rows(
                m64, t64, ac, inside, level, x, {**names, "env": where}
            )
            finite_out = finite_out and fin
            rows += [_info(r, suffix) for r in info]
        if cov["data"] is None:
            skipped += [
                {"check": f"{k}_data", "reason": "needs a data coverage"}
                for k in INFO_CHECKS
            ]
    else:
        why = (
            "needs the teacher settings in the model file"
            if not distilled
            else "needs a valid coverage"
        )
        skipped += [{"check": k, "reason": why} for k in NEEDS_TEACHER]
    skipped += [{"check": k, "reason": "needs a base model"} for k in NEEDS_BASE]
    out["finite_outputs"] = finite_out
    if not finite_out:
        frow = next(r for r in rows if r["check"] == "finite")
        frow.update(
            value=False,
            status="fail",
            note="outputs or derivatives with NaN or infinite values on the check "
            "grids",
        )
    out["ok"] = not any(r["status"] == "fail" for r in rows)
    out["warnings"] = sum(r["status"] == "warn" for r in rows)
    return out
