"""Check interval integration and aircraft-disjoint phase coverage on synthetic data."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

spec = importlib.util.spec_from_file_location(
    "train_acars", Path(__file__).parents[1] / "tools/train_acars.py"
)
trainer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trainer)


def test_interval_burn_and_vertical_rate():
    df = pd.DataFrame(
        dict(
            alt1_ft=[20000, 26000, 30000],
            alt2_ft=[26000, 20000, 30050],
            mach1=[0.7] * 3,
            mach2=[0.7] * 3,
            mass1_kg=[65000] * 3,
            mass2_kg=[64500] * 3,
            sat1_c=[np.nan] * 3,
            sat2_c=[np.nan] * 3,
            dt_min=[10] * 3,
            burn_kg=[500] * 3,
            use=[False, False, True],
        )
    )
    x, y = trainer.tensors(df)
    assert torch.isfinite(x).all()
    torch.testing.assert_close(y.exp(), torch.full((3,), 3000.0))
    assert (x[0, :, 3] > 0).all() and (x[1, :, 3] < 0).all()
    assert x[2, :, 3:5].count_nonzero() == 0

    def rate(v):
        return v[:, :, 2]  # log mass, hence the interval mean is the midpoint mass

    torch.testing.assert_close(
        trainer.interval_rate(rate, x).exp(), torch.full((3,), 64750.0)
    )


def test_aircraft_split_with_sparse_descent():
    rows = [
        (i, p) for i in range(20) for p in trainer.PHASES if p != "descent" or i < 3
    ]
    frame = pd.DataFrame(rows, columns=["airframe_id", "phase"])
    splits = trainer.split_aircraft(frame)
    seen = set()
    for group in splits.values():
        assert set(group.phase) == set(trainer.PHASES)
        ids = set(group.airframe_id)
        assert seen.isdisjoint(ids)
        seen.update(ids)
    assert len(seen) == 20


def test_tracked_quadrature_and_missing_intervals(tmp_path):
    states = np.zeros((2, 8, 6), dtype=np.float32)
    states[:, :, 0] = np.log([np.arange(1, 9), np.arange(2, 10)])
    frame = pd.DataFrame(
        {
            "interval_id": [43, 17],
            "airframe_id": [1, 2],
            "type": ["A320", "A320"],
            "dt_min": [5.0, 5.0],
        }
    )
    frame.to_parquet(tmp_path / "frame.parquet")
    np.save(tmp_path / "x.npy", states)
    tracks = trainer.TrackedIntervals(tmp_path)
    query = pd.concat(
        [frame.iloc[[1]], frame.iloc[[0]].assign(interval_id=89), frame.iloc[[0]]],
        ignore_index=True,
    )
    rows = tracks.align(query)
    with pytest.raises(ValueError, match="disagree"):
        tracks.align(query.assign(dt_min=10.0))
    endpoint = torch.full((3, 3, 6), np.log(2.0), dtype=torch.float32)
    scale = torch.tensor(1.0, requires_grad=True)

    def model(x):
        return scale * x[..., 0]

    for training in (False, True):
        result = tracks.rate(model, endpoint, rows, sample=training)
        torch.testing.assert_close(result.exp(), torch.tensor([5.5, 2.0, 4.5]))
    result.sum().backward()
    assert scale.grad.isfinite()
    frame.assign(interval_id=[43, 43]).to_parquet(tmp_path / "frame.parquet")

    with pytest.raises(ValueError, match="unique"):
        trainer.TrackedIntervals(tmp_path)


def test_interval_trainer_skips_types_missing_moving_phases():
    data = pd.DataFrame(
        [
            (t, p, a)
            for t in ("A", "B")
            for a in range(3)
            for p in trainer.PHASES
            if t == "A" or p == "cruise"
        ],
        columns=["type", "phase", "airframe_id"],
    )
    assert trainer.eligible_types(data) == {"A"}
