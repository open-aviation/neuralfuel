"""Fit interval-only research MLPs to measured fuel changes in public ACARS intervals.

Run with package/.venv/bin/python. The curated data stay local. Each checkpoint
is selected on validation aircraft and evaluated on separate test aircraft.
"""

import argparse
import copy
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from neuralfuel import atmos
from neuralfuel.aircraft import SIZES, aircraft, model_name
from neuralfuel.losses import LossConfig, constraint_settings
from neuralfuel.model import FuelFlowNet, list_models, save, state_hash
from neuralfuel.prep import FEATURES
from neuralfuel.support import (
    data_coverage,
    input_states,
    make_coverage,
    model_region,
    random_model_inputs,
)

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent
STEPS = 19500
PHASES = ("climb", "cruise", "descent")
SCREENS = (
    "scr_unit",
    "scr_time_reliable",
    "scr_time_same_source",
    "scr_time_pos",
    "scr_feed_delay",
    "scr_mass_range",
    "scr_mass_known",
    "scr_mass_link",
    "scr_burn",
)
FAMILIES = {
    "cfm56_5b": "CFM56-5B",
    "cfm56_7b": "CFM56-7B",
    "pw1100g": "PW1100G",
    "v2500": "V2500",
    "leap_1a": "LEAP-1A",
    "trent_xwb": "Trent XWB",
    "ge90_115b": "GE90",
}
DATA: pd.DataFrame
TRACKS = None


def read_intervals(path, *, with_interval_id=False):
    cols = [
        "type",
        "engine_family",
        "airframe_id",
        "use",
        "dt_min",
        "ff_type_ratio",
        "burn_kg",
        "mass1_kg",
        "mass2_kg",
        "zfw_src",
    ]
    cols += [
        f"{v}{i}{unit}"
        for v, unit in [("mach", ""), ("alt", "_ft"), ("sat", "_c")]
        for i in (1, 2)
    ]
    if with_interval_id:
        cols.append("interval_id")
    d = pd.read_parquet(path, columns=cols, filters=[(s, "==", True) for s in SCREENS])
    vs = (d.alt2_ft - d.alt1_ft) / d.dt_min
    moving = (
        d.dt_min.between(3, 20)
        & d[["alt1_ft", "alt2_ft"]].min(axis=1).ge(10000)
        & d.ff_type_ratio.between(0.08, 4)
        & vs.abs().between(300.00001, 4500)
    )
    d = d[d.use | moving].copy()
    d["phase"] = np.where(
        d.use, "cruise", np.where(vs[d.index] > 0, "climb", "descent")
    )
    return d


def tensors(d):
    """Integrate a linearly interpolated interval by a three-point Simpson rule."""
    n = len(d)
    alt = d[["alt1_ft", "alt2_ft"]].to_numpy(float)
    mach = d[["mach1", "mach2"]].to_numpy(float)
    temp = d[["sat1_c", "sat2_c"]].to_numpy(float) + 273.15
    isa = atmos.isa_temperature(alt)
    dev = np.where(np.isfinite(temp), temp - isa, np.nan)
    # Use the other report's ISA deviation if only one temperature is available.
    dev = np.where(np.isfinite(dev), dev, np.nan_to_num(dev[:, ::-1]))
    tas = mach * atmos.sound_speed(isa + dev)
    seconds = d.dt_min.to_numpy() * 60
    climb = np.diff(alt, axis=1)[:, 0] * atmos.FT / seconds
    acc = np.diff(tas, axis=1)[:, 0] / seconds / atmos.G0
    steady = d.use.to_numpy()
    climb[steady] = 0
    acc[steady] = 0
    mass = d[["mass1_kg", "mass2_kg"]].to_numpy(float)
    x = np.empty((n, 3, len(FEATURES)), dtype="float32")
    for j, t in enumerate((0.0, 0.5, 1.0)):

        def interp(v, t=t):
            return v[:, 0] * (1 - t) + v[:, 1] * t

        h = interp(alt)
        m = interp(mach)
        sat = atmos.isa_temperature(h) + interp(dev)
        x[:, j] = np.column_stack(
            [
                m,
                np.log(atmos.isa_delta(h)),
                np.log(interp(mass)),
                climb / (m * atmos.sound_speed(sat)),
                acc,
                np.log(sat / atmos.T0),
            ]
        )
    y = np.log(d.burn_kg.to_numpy() * 3600 / seconds)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("non-finite interval states or fuel rates")
    return torch.from_numpy(x), torch.tensor(y, dtype=torch.float32)


def split_aircraft(d):
    # Balance phase counts across whole aircraft without using fuel labels.
    counts = pd.crosstab(d.airframe_id, d.phase).reindex(columns=PHASES, fill_value=0)
    if ((counts > 0).sum() < 3).any():
        raise ValueError("Each phase needs at least three distinct aircraft")
    totals = counts.sum().to_numpy()
    rng = np.random.default_rng(2026)
    groups = rng.permutation(counts.index.to_numpy())
    n = max(1, round(0.15 * len(groups)))
    best = None
    for _ in range(300):
        rng.shuffle(groups)
        folds = np.split(groups, [n, 2 * n])
        fractions = np.stack([counts.loc[a].sum().to_numpy() / totals for a in folds])
        cost = np.square(fractions - np.array([0.15, 0.15, 0.7])[:, None]).mean()
        if (fractions == 0).any():
            continue
        if best is None or cost < best[0]:
            best = cost, [a.copy() for a in folds]
    if best is None:
        raise ValueError("Insufficient phase coverage across aircraft splits")
    return {
        name: d[d.airframe_id.isin(ids)].reset_index(drop=True)
        for name, ids in zip(("test", "val", "train"), best[1], strict=True)
    }


def interval_rate(m, x):
    w = x.new_tensor([1 / 6, 4 / 6, 1 / 6])
    return torch.logsumexp(m(x) + w.log(), 1)


class TrackedIntervals:
    """Equal-time quadrature on observed paths aligned by the curated interval ID."""

    def __init__(self, path):
        index = pd.read_parquet(
            path / "frame.parquet",
            columns=["interval_id", "airframe_id", "type", "dt_min"],
        )
        self.index = index
        self.ids = pd.Index(index.interval_id)
        self.states = np.load(path / "x.npy", mmap_mode="r", allow_pickle=False)
        if self.ids.hasnans or not self.ids.is_unique:
            raise ValueError("Tracked interval IDs must be present and unique")
        if (
            self.states.ndim != 3
            or self.states.shape[0] != len(self.ids)
            or self.states.shape[1] < 1
            or self.states.shape[2] != len(FEATURES)
            or self.states.dtype != np.float32
        ):
            raise ValueError(
                "Expected float32 tracked states (interval, time, feature)"
            )
        for start in range(0, len(self.ids), 8192):
            if not np.isfinite(self.states[start : start + 8192]).all():
                raise ValueError("Nonfinite tracked states")

    def align(self, frame):
        rows = self.ids.get_indexer(frame.interval_id)
        found = rows >= 0
        metadata = self.index.iloc[rows[found]]
        original = frame.loc[found]
        if not (
            np.array_equal(metadata.airframe_id, original.airframe_id)
            and np.array_equal(metadata.type, original.type)
            and np.allclose(metadata.dt_min, original.dt_min, rtol=0, atol=1e-6)
        ):
            raise ValueError("Tracked interval IDs disagree with the fuel dataset")
        return rows

    def rate(self, model, endpoints, rows, *, sample=False):
        tracked = rows >= 0
        if not tracked.any():
            return interval_rate(model, endpoints)
        indices = rows[tracked]
        count = self.states.shape[1]
        if sample and count >= 8 and count % 8 == 0:
            # An equal-probability node in each stratum preserves time weighting.
            width = count // 8
            nodes = width * torch.arange(8) + torch.randint(width, (len(indices), 8))
            states = self.states[indices[:, None], nodes.numpy()]
        else:
            states = self.states[indices]
        flow = model(torch.from_numpy(states))
        result = flow.new_empty(len(rows))
        result[tracked] = torch.logsumexp(flow, 1) - np.log(states.shape[1])
        if not tracked.all():
            result[~tracked] = interval_rate(model, endpoints[~tracked])
        return result


def scores(p, y):
    e = 100 * torch.expm1(p - y)
    return {
        "interval_mape_pct": e.abs().mean().item(),
        "interval_median_ape_pct": e.abs().median().item(),
        "interval_bias_pct": e.mean().item(),
    }


def bounds(x, d, ac):
    st = input_states(x[:, 1].numpy())
    frame = pd.DataFrame(
        {
            k: st[k]
            for k in ("mach", "alt_ft", "mass_kg", "delta", "sin_gamma", "acc_in")
        }
    )
    frame["dT_isa"] = st["dT_isa_k"]
    frame["phase"] = d.phase.replace({"cruise": "level"}).to_numpy()
    return data_coverage(frame, frame[frame.phase == "level"], ac.wing_area_m2)


def penalties(m, q, mmo, floor, descent, mach_margin):
    # Vectorized finite differences of the same network, independent of any teacher.
    z = q.unsqueeze(0).repeat(8, 1, 1)
    z[1, :, 0] -= 0.0075
    z[2, :, 0] += 0.0075
    z[3, :, 2] += 0.02
    z[4, :, 3] += 0.005
    z[5, :, 0] = mmo - 0.01
    z[6, :, 0] = mmo
    z[5:7, :, 3:5] = 0
    z[7, :, 3] = -0.065
    z[7, :, 4] = 0
    f, left, right, heavy, up, slow, fast, down = m(z).unbind()
    powered = q[:, 3] >= -0.005
    curvature = torch.expm1(left - f) + torch.expm1(right - f)
    convex = F.relu(mach_margin - curvature) * 100
    mass = F.relu(0.001 - (heavy - f)) * 5
    loss = ((convex.square() + mass.square()) * powered).mean()
    loss += F.relu(0.002 - (up - f)).square().mean() * 12
    loss += F.relu(0.013 / mmo - (fast - slow)).square().mean() * 16
    if descent:
        # A soft lower bound from the target type's measured descending intervals.
        # It guards steep-descent extrapolation without imposing certified idle flow.
        loss += F.relu(floor - down).square().mean() * 0.1
    return loss


def write_json(p, v):
    p.write_text(json.dumps(v, indent=2, allow_nan=False) + "\n")


def train_one(task):
    ty, engine, size, outdir, regularized, mach_margin = task
    ac = aircraft(ty, engine).check()
    stem = model_name(ty, engine, size, "osint")
    if mach_margin is None:
        # The sparse B744 standard fit needs a larger margin to pass the Mach check.
        mach_margin = 0.0004 if stem == "nf-b744-osint" else 0.00004
    out = outdir / ty
    out.mkdir(exist_ok=True, parents=True)
    d = DATA[DATA.type == ty.upper()]
    if engine:
        d = d[d.engine_family == FAMILIES[engine]]
    groups = split_aircraft(d)
    arrays = {k: tensors(g) for k, g in groups.items()}
    track_rows = (
        {k: TRACKS.align(g) for k, g in groups.items()} if TRACKS is not None else {}
    )

    def predict_group(group, x, rows, *, sample=False):
        if TRACKS is None:
            return interval_rate(m, x[rows])
        return TRACKS.rate(m, x[rows], track_rows[group][rows.numpy()], sample=sample)

    def predict_all(group, x):
        return torch.cat(
            [predict_group(group, x, rows) for rows in torch.arange(len(x)).split(1024)]
        )

    indices = {
        k: [torch.tensor(np.flatnonzero(g.phase == ph)) for ph in PHASES]
        for k, g in groups.items()
    }
    if min(len(i) for v in indices.values() for i in v) == 0:
        raise ValueError(f"{stem}: a split has no observations of a phase")
    x, y = arrays["train"]
    xv, yv = arrays["val"]
    torch.manual_seed(17)
    mid = x[:, 1, :5]
    mu = mid.mean(0)
    sd = torch.maximum(mid.std(0), torch.tensor([0.04, 0.18, 0.1, 0.03, 0.03]))
    mu[3:5] = 0
    sd[3:5] = 0.035
    m = FuelFlowNet(
        mu,
        sd,
        (y - 0.5 * x[:, 1, 5]).median(),
        0.4,
        hidden=SIZES[size][0],
        layers=3,
        aircraft=ac,
    )
    m.tier = "osint"
    m.constraints = constraint_settings(LossConfig())
    region = model_region(ac)
    box = bounds(x, groups["train"], ac)
    m.coverage = make_coverage(box, "ACARS intervals", model_region(ac, tier="osint"))
    m.accuracy = {
        "cruise_fuel_error_pct": None,
        "systematic_uncertainty_pct": None,
        "valid_phases": ["climb", "cruise"],
    }
    coll = torch.from_numpy(
        random_model_inputs(region, 8192, seed=59).astype("float32")
    )
    coll[:, 4] = 0
    opt = torch.optim.AdamW(m.parameters(), lr=0.0015, weight_decay=0.04)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=0.00004)
    iw = indices["train"]
    floor = torch.quantile(y[iw[2]], 0.05) - 0.25
    best = float("inf")
    for step in range(1, STEPS + 1):
        sel = torch.cat([ii[torch.randint(len(ii), (24,))] for ii in iw])
        loss = F.huber_loss(
            predict_group("train", x, sel, sample=True), y[sel], delta=0.15
        )
        q = coll[torch.randint(len(coll), (32,))]
        loss = loss + penalties(m, q, ac.mmo, floor, regularized, mach_margin)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if regularized:
            # Both components contribute to excess power through their sum.
            with torch.no_grad():
                weight = m.net[0].weight
                weight[:, 3:5] = weight[:, 3:5].mean(1, keepdim=True)
        if step % 500 == 0:
            with torch.no_grad():
                pv = (
                    predict_all("val", xv)
                    if TRACKS is not None
                    else torch.cat([interval_rate(m, a) for a in xv.split(4096)])
                )
                score = (
                    sum(
                        F.huber_loss(pv[i], yv[i], delta=0.15).item()
                        for i in indices["val"]
                    )
                    / 3
                )
                score += penalties(
                    m, coll[:512], ac.mmo, floor, regularized, mach_margin
                ).item()
            if score < best:
                best, best_step, state = score, step, copy.deepcopy(m.state_dict())
    m.load_state_dict(state)
    m.eval()
    xt, yt = arrays["test"]
    report = {}
    with torch.no_grad():
        for ph, i in zip(PHASES, indices["test"], strict=True):
            p = interval_rate(m, xt[i])
            flat = xt[i].clone()
            flat[:, :, 3:5] = 0
            report[ph] = {
                **scores(p, yt[i]),
                "level_only_mape_pct": scores(interval_rate(m, flat), yt[i])[
                    "interval_mape_pct"
                ],
            }
    if TRACKS is not None:
        with torch.no_grad():
            predictions = predict_all("test", xt)
        for ph, i in zip(PHASES, indices["test"], strict=True):
            matched = i[track_rows["test"][i.numpy()] >= 0]
            if len(matched):
                report[ph]["tracked_intervals"] = {
                    "n": len(matched),
                    "tracked": scores(predictions[matched], yt[matched]),
                    "endpoint": scores(
                        interval_rate(m, xt[matched]).detach(), yt[matched]
                    ),
                }
    counts = {
        s: {
            ph: {
                "intervals": int(len(v)),
                "aircraft": int(v.airframe_id.nunique()),
                "known_mass": int(v.zfw_src.str.startswith("loadsheet").sum()),
            }
            for ph, v in g.groupby("phase")
        }
        for s, g in groups.items()
    }
    rec = {
        "method": "direct ACARS interval burn",
        "weights_sha256": state_hash(m),
        "tier": m.tier,
        "mach_curvature_margin": mach_margin,
        "seed": 17,
        "steps": STEPS,
        "selected_step": best_step,
        "validation_loss": best,
        "coverage": m.coverage,
        "local_data_coverage": box,
        "accuracy": m.accuracy,
        "regularized_descent": regularized,
        "descent_soft_floor_kgh": float(floor.exp()) if regularized else None,
        "counts": counts,
        "heldout": report,
    }
    if TRACKS is not None:
        rec["method"] = "direct ACARS interval burn with matched trajectories"
        rec["tracked_counts"] = {
            group: {
                ph: int(((track_rows[group] >= 0) & g.phase.eq(ph)).sum())
                for ph in PHASES
            }
            for group, g in groups.items()
        }
    save(m, out / (stem + ".pt"))
    write_json(out / (stem + ".run.json"), rec)
    print(
        stem,
        "fit",
        {p: round(v["interval_mape_pct"], 1) for p, v in report.items()},
        flush=True,
    )
    return stem


def eligible_types(data):
    # Snapshot-only defaults have no interval training cohort.
    support = data.groupby(["type", "phase"], observed=True).airframe_id.nunique()
    eligible = support.unstack(fill_value=0).reindex(columns=PHASES, fill_value=0)
    return set(eligible.index[eligible.min(axis=1) >= 3])


def main():
    global DATA, TRACKS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intervals", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--tracks", type=Path, help="Local equal-time tracked states and interval index"
    )
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument(
        "--control",
        action="store_true",
        help="Pooled A320 without the descent floor",
    )
    parser.add_argument(
        "--mach-curvature-margin",
        type=float,
        help="override the finite-difference margin",
    )
    parser.add_argument("--names", nargs="+", help="train only these model stems")
    args = parser.parse_args()
    torch.set_num_threads(1)
    TRACKS = TrackedIntervals(args.tracks) if args.tracks else None
    DATA = read_intervals(args.intervals, with_interval_id=TRACKS is not None)
    inventory = list_models(PACKAGE / "models")
    eligible = eligible_types(DATA)
    tasks = [
        (
            i["type"],
            i["engine"],
            i["size"],
            args.out,
            not args.control,
            args.mach_curvature_margin,
        )
        for i in inventory
        if i["tier"] == "osint"
        and i["type"].upper() in eligible
        and (
            not args.control
            or (i["type"], i["engine"], i["size"]) == ("a320", "", "standard")
        )
    ]
    if args.names:
        tasks = [t for t in tasks if model_name(*t[:3], "osint") in args.names]
        if len(tasks) != len(set(args.names)):
            parser.error("unknown model name")
    if not tasks:
        parser.error("no eligible aircraft with interval coverage")
    tasks.sort(key=lambda t: t[:3] != ("a320", "", "standard"))
    with ProcessPoolExecutor(
        max_workers=args.jobs, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        list(pool.map(train_one, tasks))


if __name__ == "__main__":
    main()
