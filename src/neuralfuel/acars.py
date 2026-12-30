"""ACARS interval preparation, aircraft splits and fuel burn integration."""

import numpy as np
import pandas as pd
import torch

from . import atmos
from .prep import FEATURES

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


def eligible_types(data):
    # Snapshot-only defaults have no interval training cohort.
    support = data.groupby(["type", "phase"], observed=True).airframe_id.nunique()
    eligible = support.unstack(fill_value=0).reindex(columns=PHASES, fill_value=0)
    return set(eligible.index[eligible.min(axis=1) >= 3])
