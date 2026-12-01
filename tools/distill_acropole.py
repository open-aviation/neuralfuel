"""Fit constrained NeuralFuel MLPs to a pinned DGAC Acropole release.

See docs/acropole.md for units, sampling assumptions and the experiment command.
"""

import argparse
import csv
import hashlib
import json
import math
from importlib.resources import files
from pathlib import Path

import numpy as np
import torch
from _acropole_deep import certified_mmo_slope, fit_deep
from torch.nn import functional as F

from neuralfuel import drag
from neuralfuel.aircraft import Aircraft, aircraft
from neuralfuel.atmos import (
    FT,
    G0,
    GAMMA,
    KT,
    P0,
    T0,
    cas_from_mach,
    isa_delta,
    isa_temperature,
    mach_from_cas,
    sound_speed,
)
from neuralfuel.inference import export_onnx
from neuralfuel.losses import LossConfig, constraint_settings
from neuralfuel.model import FuelFlowNet, load, save

UPSTREAM = "b317584a63ded4a26325e951323c9ba36348a7f9"
MODEL_SHA = "8f49a3ad589e75156260573023a220a3f93a604392e597b42a5b24effc4215ab"
TABLE_SHA = "d7ca577001dcd16022d621e3c8200337746a17dec42a42b7a9e906e9b843354a"
CL_MAX = 0.85
WIDTH = 96


def envelope(row):
    t = row["ACFT_ICAO_TYPE"].lower()
    prop = row["TYPE"] == "TURBOPROP"
    vmo = aircraft(t).vmo_kt
    fallback = not math.isfinite(vmo)
    if fallback:
        # Acropole's MAX_OPE_SPEED is not calibrated airspeed.
        vmo = 220.0 if prop else 310.0
    return Aircraft(
        t,
        mmo=float(row["MAX_OPE_MACH_NUM"]),
        vmo_kt=vmo,
        mass_kg=(float(row["OPE_EMPTY_WEIGHT"]), float(row["MAX_TO_WEIGHT"])),
        alt_ft=(10000.0, float(row["MAX_OPE_ALTI"])),
        wing_area_m2=float(row["SURFACE"]),
    ).check(), fallback


def examples(teacher, ac, prop, n, seed):
    rng = np.random.default_rng(seed)
    xs, ys, phases = [], [], []
    count = rejected = queried = 0
    while count < n:
        k = n - count + 128
        alt = rng.uniform(*ac.alt_ft, k)
        sat = isa_temperature(alt) + rng.uniform(-12, 18, k)
        delta = isa_delta(alt)
        mass = ac.mass_kg[0] + rng.uniform(0.10, 1, k) * (ac.mass_kg[1] - ac.mass_kg[0])
        lo = np.maximum(
            mach_from_cas(145 if prop else 185, alt),
            np.sqrt(2 * mass * G0 / (GAMMA * P0 * delta * ac.wing_area_m2 * CL_MAX)),
        )
        hi = np.minimum(ac.mmo, mach_from_cas(ac.vmo_kt, alt))
        m = lo + rng.random(k) * (hi - lo)
        tas = m * sound_speed(sat)
        # Near-level, climb and descent according to pressure vertical speed.
        phase = rng.integers(0, 3, k)
        max_vr = 1800 if prop else 3200
        mag = rng.uniform(300, max_vr, k)
        vr = np.choose(phase, [rng.uniform(-180, 180, k), mag, -mag])
        accel = rng.uniform(-0.020, 0.020, k)
        accel[phase == 0] *= 0.35
        sin_gamma = vr * FT / 60 * sat / isa_temperature(alt) / tas
        valid = (hi > lo) & (tas / KT >= 200) & (np.abs(sin_gamma) <= 0.09)
        if not valid.any():
            if k > 1024:
                raise ValueError(f"No feasible states for {ac.type}")
            continue
        tas_kt = tas[valid] / KT
        v = vr[valid]
        a = accel[valid] * G0 / KT
        y = 3600.0 * teacher.estimate(
            tas_kt,
            alt[valid],
            v,
            airspeed=tas_kt,
            mass=mass[valid],
            d_altitude=v / 60,
            d_groundspeed=a,
            d_airspeed=a,
        )
        x = np.column_stack(
            (m, np.log(delta), np.log(mass), sin_gamma, accel, np.log(sat / T0))
        )[valid]
        good = np.isfinite(y) & (y > 0)
        rejected += int((~good).sum())
        queried += len(y)
        xs.append(x[good])
        ys.append(y[good])
        phases.append(phase[valid][good])
        count += int(good.sum())
        if queried > 10 * n and count < n:
            raise ValueError(f"Too few positive finite targets for {ac.type}")
    x, y, phase = (np.concatenate(parts)[:n] for parts in (xs, ys, phases))
    return (
        torch.from_numpy(x).float(),
        torch.from_numpy(np.log(y)).float(),
        phase,
        rejected / queried,
    )


@torch.no_grad()
def project(model):
    # Units in the second group subtract a softplus. They may describe
    # saturation in climb, but may not contribute negative Mach curvature.
    w, out = model.net[0].weight, model.net[2].weight[0]
    split = WIDTH // 2
    out[:split].clamp_(min=0)
    out[split:].clamp_(max=0)
    w[:split, 2:5].clamp_(min=0)
    w[split:, 2:5].clamp_(max=0)
    w[split:, 0].zero_()
    # Reserve independent Mach units for the MMO and high-speed drag conditions.
    out[:2] = 0


@torch.no_grad()
def set_range_boundary(model, ac):
    """Bound the level-flight Mach derivative at MMO over the full top altitude band."""
    first, last = model.net[0], model.net[2]
    w, out = first.weight.double(), last.weight[0].double()
    xm, sd = model.x_mean.double(), model.x_std.double()
    lower_alt = min(30000.0, 0.85 * ac.alt_ft[1])
    lo = [ac.mmo, math.log(isa_delta(ac.alt_ft[1])), math.log(ac.mass_kg[0]), 0, 0]
    hi = [ac.mmo, math.log(isa_delta(lower_alt)), math.log(ac.mass_kg[1]), 0, 0]
    zlo = (torch.tensor(lo, dtype=torch.float64) - xm) / sd
    zhi = (torch.tensor(hi, dtype=torch.float64) - xm) / sd
    contrib = model.y_std * out * w[:, 0] / sd[0]
    lo_pre = first.bias.double() + torch.minimum(w * zlo, w * zhi).sum(1)
    hi_pre = first.bias.double() + torch.maximum(w * zlo, w * zhi).sum(1)
    min_slope = (
        (contrib * torch.sigmoid(torch.where(contrib >= 0, lo_pre, hi_pre)))
        .sum()
        .item()
    )
    # softplus(150 * (M-MMO)) has derivative 75 at MMO, localized near the limit.
    first.weight[0].zero_()
    first.weight[0, 0] = 150 * sd[0]
    first.bias[0] = 150 * (xm[0] - ac.mmo)
    last.weight[0, 0] = max(0.0, 1.101 / ac.mmo - min_slope) / (75 * model.y_std)
    return lower_alt


def drag_reference(ac):
    if ac.mmo <= 0.70:
        return None
    try:
        spec = drag.table_spec(ac, 0.70, CL_MAX)
        table = drag.build_table(spec)
    except drag.Unavailable:
        return None
    return spec, table


def level_drag_points(ac, x, ref):
    if ref is None:
        return None
    spec, table = ref
    p = x[x[:, 0] >= spec["mach"][0]].clone()
    p[:, 3:5] = 0
    cl = drag.level_cl(p[:, 0], p[:, 1], p[:, 2], ac.wing_area_m2)
    slope = drag.lookup(table, spec, p[:, 0], cl, p[:, 1])
    return p, slope


def mach_slope(model, x):
    # Analytic derivative of the one-hidden-layer network, kept differentiable
    # so the drag-rise penalty can update both layers.
    first, last = model.net[0], model.net[2]
    z = (x[:, :5] - model.x_mean) / model.x_std
    return (
        model.y_std
        / model.x_std[0]
        * (torch.sigmoid(first(z)) @ (last.weight[0] * first.weight[:, 0]))
    )


def fit_shallow(ac, train, val, steps, drag_points):
    x, y = train[:2]
    vx, vy = val[:2]
    corrected = y - 0.5 * x[:, 5]
    model = FuelFlowNet(
        x[:, :5].mean(0),
        x[:, :5].std(0),
        corrected.mean(),
        corrected.std(),
        WIDTH,
        1,
        aircraft=ac,
    )
    model.tier = "acropole"
    opt = torch.optim.Adam(model.parameters(), lr=0.015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0008)
    project(model)
    best_loss = math.inf
    for step in range(steps):
        ix = torch.randint(len(x), (512,))
        loss = F.mse_loss(model(x[ix]), y[ix])
        if drag_points is not None and step % 4 == 0:
            level, slopes = drag_points
            subset = torch.randint(len(level), (96,))
            shortfall = F.relu(slopes[subset] + 0.10 - mach_slope(model, level[subset]))
            loss = loss + 0.20 * shortfall.square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        project(model)
        schedule.step()
        if (step + 1) % 100 == 0 or step + 1 == steps:
            with torch.no_grad():
                error = F.mse_loss(model(vx), vy).item()
            if error < best_loss:
                best = {k: v.detach().clone() for k, v in model.state_dict().items()}
                best_loss = error
    model.load_state_dict(best)
    if drag_points is not None:
        # Cover the remaining drag-slope deficit on the training grid with a
        # smooth high-Mach term. Reserve an independent unit for the MMO bound.
        level, slopes = drag_points
        with torch.no_grad():
            sharpness = 90.0
            onset = 0.68
            derivative = sharpness * torch.sigmoid(sharpness * (level[:, 0] - onset))
            amplitude = (
                ((slopes + 0.15 - mach_slope(model, level)) / derivative)
                .max()
                .clamp_min(0)
            )
            first, last = model.net[0], model.net[2]
            first.weight[1].zero_()
            first.weight[1, 0] = sharpness * model.x_std[0]
            first.bias[1] = sharpness * (model.x_mean[0] - onset)
            last.weight[0, 1] = amplitude / model.y_std
            mean_change = amplitude * F.softplus(sharpness * (x[:, 0] - onset)).mean()
            last.bias.sub_(mean_change / model.y_std)
    return model, set_range_boundary(model, ac)


def audit(model, x, lower_alt):
    x = x.clone().requires_grad_()
    f = model(x)
    g = torch.autograd.grad(f.sum(), x, create_graph=True)[0]
    h = torch.autograd.grad(g[:, 0].sum(), x)[0][:, 0]
    z = x.detach().clone()
    ac = model.aircraft
    z[:, 0] = ac.mmo
    z[:, 1] = torch.linspace(
        math.log(isa_delta(lower_alt)), math.log(isa_delta(ac.alt_ft[1])), len(z)
    )
    z[:, 3:5] = 0
    z.requires_grad_()
    gm = torch.autograd.grad(model(z).sum(), z)[0][:, 0] * ac.mmo
    minima = {
        "linear_flow_mach_curvature_over_flow": float(
            (h + g[:, 0] ** 2).detach().min()
        ),
        "log_mass_slope": float(g[:, 2].detach().min()),
        "flight_path_slope": float(g[:, 3].detach().min()),
        "acceleration_slope": float(g[:, 4].detach().min()),
        "mmo_speed_elasticity": float(gm.min()),
    }
    if (
        not all(math.isfinite(v) and v >= -1e-6 for v in minima.values())
        or float(gm.min()) < 1.0999
    ):
        raise ValueError(f"Shape failure for {ac.type}: {minima}")
    return minima


def metrics(yhat, y):
    ratio = np.exp(yhat - y)
    return {
        "n": len(y),
        "wape_pct": float(
            100 * np.sum(np.exp(y) * np.abs(ratio - 1)) / np.exp(y).sum()
        ),
        "bias_pct": float(100 * (np.exp(yhat).sum() / np.exp(y).sum() - 1)),
        "p90_abs_pct": float(100 * np.quantile(np.abs(ratio - 1), 0.9)),
    }


def check_drag(model, x, ref):
    points = level_drag_points(model.aircraft, x, ref)
    if points is None:
        return None
    level, slopes = points
    level.requires_grad_()
    grad = torch.autograd.grad(model(level).sum(), level)[0][:, 0]
    short = (slopes - grad).clamp_min(0)
    return {
        "n": len(level),
        "violation_fraction": float((short > 1e-4).float().mean()),
        "maximum_slope_shortfall": float(short.max()),
    }


def drag_boundary_audit(model, ref):
    """Include the edges of the level-flight envelope in the P7 audit."""
    if ref is None:
        return None
    ac = model.aircraft
    mass_low, mass_high = ac.mass_kg
    mach, alt, mass = (
        axis.ravel()
        for axis in np.meshgrid(
            np.linspace(0.70, ac.mmo, 61),
            np.linspace(*ac.alt_ft, 41),
            np.linspace(mass_low + 0.1 * (mass_high - mass_low), mass_high, 31),
            indexing="ij",
        )
    )
    lnd, lnm = np.log(isa_delta(alt)), np.log(mass)
    cl = drag.level_cl(mach, lnd, lnm, ac.wing_area_m2)
    cas = cas_from_mach(mach, alt)
    valid = (cl <= CL_MAX) & (cas >= 185) & (cas <= ac.vmo_kt)
    zero = np.zeros_like(mach)
    x = np.column_stack((mach, lnd, lnm, zero, zero, np.log(isa_temperature(alt) / T0)))
    return check_drag(model, torch.from_numpy(x[valid]).float(), ref)


def run(teacher, row, dest, steps):
    ac, fallback = envelope(row)
    prop = row["TYPE"] == "TURBOPROP"
    torch.manual_seed(715)
    train = examples(teacher, ac, prop, 65536, 152)
    val = examples(teacher, ac, prop, 4096, 285)

    ref = drag_reference(ac)
    drag_points = level_drag_points(ac, train[0], ref)
    shallow, lower_alt = fit_shallow(ac, train, val, 4000, drag_points)
    torch.manual_seed(715)
    deep, _ = fit_deep(ac, train, steps, drag_points)
    comparison = {}
    candidates = []
    for label, candidate in (("one_layer", shallow), ("three_layers", deep)):
        with torch.no_grad():
            validation = metrics(candidate(val[0]).numpy(), val[1].numpy())
        drag_check = check_drag(candidate, val[0], ref)
        good = drag_check is None or drag_check["violation_fraction"] == 0
        comparison[label] = {
            "validation_wape_pct": validation["wape_pct"],
            "validation_drag_check": drag_check,
        }
        if good:
            candidates.append((validation["wape_pct"], label, candidate))
    if not candidates:
        raise ValueError(f"No candidate passed the validation drag check for {ac.type}")
    _, selected, model = min(candidates, key=lambda item: item[0])
    test = examples(teacher, ac, prop, 16384, 40937)
    config = LossConfig(
        p6_alt_min_ft=lower_alt,
        mach_min=0.0,
        min_cas_kt=145 if prop else 185,
        dT_isa=(-12.0, 18.0),
        eps=(-0.09, 0.09),
    )
    model.constraints = constraint_settings(config)
    if ref is not None:
        spec, table = ref
        model.constraints["drag_rise"] = {
            "weight": 0.012 if selected == "three_layers" else 0.20,
            "mach_min": 0.70,
            "mach_max": ac.mmo,
            "cl_factor": 1.0,
            "cl_max": CL_MAX,
            "aerox_version": drag.aerox_version(),
            "table": spec,
            "table_sha256": drag.table_hash(table),
        }
    directory = dest / ac.type
    directory.mkdir(exist_ok=True, parents=True)
    path = directory / f"nf-{ac.type}-acropole.pt"
    provenance = {
        "source": "DGAC/Acropole",
        "revision": UPSTREAM,
        "onnx_sha256": MODEL_SHA,
        "aircraft_table_sha256": TABLE_SHA,
        "reference_engine": row["ENGINE_ICAO"],
        "teacher_trained_on_type": bool(int(row["TRAIN_ON"])),
    }
    save(model, path, meta=provenance)
    restored = load(path)
    x, y, phase, _ = test
    shape = audit(restored, x, lower_alt)
    if selected == "three_layers":
        shape["certified_mmo_elasticity_lower_bound"] = (
            certified_mmo_slope(restored, lower_alt) * ac.mmo
        )
    drag_audit = check_drag(restored, x, ref)
    with torch.no_grad():
        pred = restored(x).numpy()
    y = y.numpy()
    scores = {"all": metrics(pred, y)}
    for i, name in enumerate(("cruise", "climb", "descent")):
        ix = phase == i
        scores[name] = metrics(pred[ix], y[ix])
    parity = export_onnx(restored, path.with_suffix(".onnx"))
    if not parity["max_rel_diff_ff"] < 1e-4:
        raise ValueError(f"ONNX parity failed: {parity}")
    record = {
        **provenance,
        "type": ac.type,
        "selected_student": selected,
        "steps": steps if selected == "three_layers" else 4000,
        "candidate_comparison": comparison,
        "seeds": {"training": 152, "validation": 285, "test": 40937, "weights": 715},
        "sampling_envelope": ac.as_dict(),
        "assumed_cas_cap": fallback,
        "mmo_constraint_alt_min_ft": lower_alt,
        "teacher_nonpositive_or_nonfinite_fraction": [s[3] for s in (train, val, test)],
        "teacher_agreement": scores,
        "shape_minima": shape,
        "drag_rise_audit": drag_audit,
        "drag_boundary_grid": drag_boundary_audit(restored, ref),
        "onnx_max_rel_diff": parity["max_rel_diff_ff"],
    }
    path.with_suffix(".json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n"
    )
    print(ac.type, scores["all"], flush=True)


def main():
    from acropole import FuelEstimator

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--types",
        nargs="+",
        help="ICAO types from the Acropole QAR training fleet (default: all eight)",
    )
    parser.add_argument("--steps", type=int, default=10000)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    torch.set_num_threads(1)
    root = files("acropole")
    table = root / "data/aircraft_params.csv"
    for path, digest in [
        (table, TABLE_SHA),
        (root / "models/acropole_fuel_model.onnx", MODEL_SHA),
    ]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            parser.error(
                f"unexpected teacher asset {path.name}, use revision {UPSTREAM}"
            )
    with table.open() as f:
        rows = {
            r["ACFT_ICAO_TYPE"]: r for r in csv.DictReader(f) if r["TRAIN_ON"] == "1"
        }
    codes = [t.upper() for t in args.types] if args.types else list(rows)
    excluded = sorted(set(codes) - rows.keys())
    if excluded:
        parser.error(
            f"{', '.join(excluded)} outside Acropole’s QAR training fleet. "
            f"Eligible types: {', '.join(rows)}"
        )
    teacher = FuelEstimator()
    for code in codes:
        run(teacher.for_aircraft(code), rows[code], args.out, args.steps)


if __name__ == "__main__":
    main()
