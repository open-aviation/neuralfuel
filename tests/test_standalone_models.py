"""Checks of standalone neural models and compatibility with archived weights."""

import copy
import math
from pathlib import Path

import pytest
import torch
from conftest import run_cli, write_prep

from neuralfuel.aircraft import aircraft
from neuralfuel.inference import export_onnx, onnx_metadata
from neuralfuel.losses import (
    LossConfig,
    model_loss_config,
    sample_collocation,
    shape_penalties,
)
from neuralfuel.model import FuelFlowNet, load, save, state_hash
from neuralfuel.quality import (
    NEEDS_BASE,
    _box_level,
    _fuel_level,
    _mach_rows,
    check_new,
)
from neuralfuel.support import _in_data, model_region
from neuralfuel.train import TrainConfig, train

SHARED_RECORDER = Path(__file__).parent.parent / "models/a320/nf-a320-cfm56_5b.pt"
B789 = Path(__file__).parent.parent / "models/b789/nf-b789-osint.pt"


def test_margins_zero_keep_the_penalties():
    """Explicit zero margins reproduce the default constraint penalties."""
    lc = LossConfig()
    from neuralfuel.losses import envelope

    gen = torch.Generator().manual_seed(0)
    p = sample_collocation(512, gen, "cpu", envelope(aircraft("a320"), lc))
    net = load(SHARED_RECORDER)
    a = shape_penalties(net, p, lc)
    b = shape_penalties(net, p, lc, 0.0, 0.0)
    assert all(torch.equal(a[k], b[k]) for k in a)
    c = shape_penalties(net, p, lc, 0.5, 100.0)  # f_eps is of order 10
    assert c["mass_monotone"] > a["mass_monotone"]
    assert c["energy_monotone"] > a["energy_monotone"]


def test_middle_of_a_narrow_isa_range():
    """The ISA deviation of the cruise grid is the middle of the range rounded to
    1 K, unrounded when the rounded value leaves a narrow range."""
    from neuralfuel.quality import _middle

    assert _middle([0.7, 11.8]) == 6.0
    assert _middle([0.2, 0.6]) == pytest.approx(0.4)
    assert _middle([-15.0, 25.0]) == 5.0


def test_check_new_without_teacher(capsys):
    """The shared A320 recorder passes standalone checks and skips base comparisons."""
    res = check_new(load(SHARED_RECORDER))
    rows = {r["check"]: r for r in res["checks"]}
    assert res["ok"] and rows["drag_table"]["status"] == "pass"
    assert rows["constraints"]["status"] == "warn"
    assert rows["constraints"]["value"] == pytest.approx(12.68, abs=0.01)
    skipped = {r["check"]: r["reason"] for r in res["skipped"]}
    assert set(skipped) == {"declared_region", *NEEDS_BASE}
    assert skipped["fuel_level"] == "needs a base model"
    code, out = run_cli(capsys, "check-model", str(SHARED_RECORDER))
    assert code == 0 and out["skipped"]


class Bowl(torch.nn.Module):
    """ln F = ln M + 50 (M - M*)^2: the Mach of maximum specific air range is M*,
    `low` below the mass `split` and `high` above it."""

    def __init__(self, low, high, split=195000.0):
        super().__init__()
        self.low, self.high, self.split = low, high, math.log(split)

    def forward(self, x):
        best = torch.where(x[:, 2] < self.split, self.low, self.high)
        return torch.log(x[:, 0]) + 50 * (x[:, 0] - best) ** 2


def b789_box():
    """Synthetic B789 cruise box with the optimum near the upper Mach limit."""
    return {
        "phase_rule": {"level_fpm": 300, "cruise_alt_ft": 25000},
        "phases": {
            "level": {
                "blocks": 100,
                "mach": [0.821, 0.869],
                "alt_ft": [32080, 39920],
                "mass_kg": [159350, 247180],
                "wd_t": [622.8, 1271.7],
                "dT_isa_k": [-2.2, 11.5],
                "sin_gamma": [0, 0],
                "acc_in": [0, 0],
            }
        },
        "cruise": {"max_wd_t": 1332.4, "max_cl": 0.754},
        "wing_area_m2": 360,
    }


def best_mach_row(model, ref, env=None):
    m = load(B789, tier="osint")
    env = env or b789_box()
    names = {"model": "model", "ref": "base", "env": "the data coverage"}

    def of_ref(_, fn):
        return fn()

    def inside(x):
        return _in_data(env, x)

    level = _box_level(env)
    _, cruise, _ = _fuel_level(
        model, ref, m.aircraft, inside, level, None, of_ref, names
    )
    rows = _mach_rows(model, ref, m.aircraft, inside, cruise, of_ref, names)
    return rows[-1]


def test_best_mach_against_a_base_uses_all_points():
    """Against a base model (check_model) best_mach keeps the gate on which its
    limits were measured: every point whose state at MMO - 0.06 is inside the
    box, also where the optimum of the base is outside it. Optima at 0.809 and
    0.843 fail there."""
    row = best_mach_row(Bowl(0.843, 0.843), Bowl(0.809, 0.809))
    assert row["value"] == pytest.approx(0.034, abs=1e-9) and row["status"] == "fail"
    assert row["points"] > 0 and "excluded" not in row


def test_check_new_refuses_a_continued_model(capsys, syn_prepared, tmp_path):
    """A model continued from a base is checked against the base: check-model
    without --base stops with exit code 2."""
    blocks, windows, _ = syn_prepared
    prep = write_prep(tmp_path / "prep", blocks, windows)
    code, _ = run_cli(
        capsys,
        *(
            "train",
            str(prep),
            "--init",
            str(SHARED_RECORDER),
            "--out",
            str(tmp_path / "c"),
        ),
        *("--steps", "2", "--device", "cpu", "--threads", "2"),
        *("--set", "loss.n_colloc=256"),
    )
    assert code == 0
    code, out = run_cli(capsys, "check-model", str(tmp_path / "c" / "model.pt"))
    assert code == 2 and "--base" in out["error"]


def test_osint_tier_model_is_not_continued(capsys, syn_prepared, tmp_path):
    """train --init refuses every OSINT-tier base, with or without a data coverage:
    a first model from flight data for such a type is trained from scratch (exit
    code 2 in the command line)."""
    path = B789
    base = load(path)
    blocks, windows, _ = syn_prepared
    cfg = TrainConfig(max_steps=2, eval_every=1, device="cpu", threads=2)
    cfg.loss.n_colloc = 256
    for data in (base.coverage["data"], None):
        b = copy.deepcopy(base)
        b.coverage = {**b.coverage, "data": data}
        with pytest.raises(ValueError, match="OSINT-tier model.*from scratch"):
            train(blocks, windows, cfg, init=b, log=lambda *a: None)
    prep = write_prep(tmp_path / "prep", blocks, windows)
    code, res = run_cli(
        capsys,
        *("train", str(prep), "--init", str(path), "--out", str(tmp_path / "c")),
        *("--steps", "2", "--device", "cpu", "--threads", "2"),
    )
    assert code == 2 and "from scratch" in res["error"]
    assert not (tmp_path / "c" / "model.pt").exists()


class NanNet(FuelFlowNet):
    """A network with finite parameters whose output is NaN above Mach 0.79."""

    def forward(self, x):
        f = super().forward(x)
        return torch.where(x[..., 0] > 0.79, torch.nan, 0.0).to(f.dtype) + f


def test_check_new_fails_non_finite_outputs():
    m = load(SHARED_RECORDER)
    z = copy.deepcopy(m)
    with torch.no_grad():
        z.x_std[1] = 0.0
    res = check_new(z)
    rows = {r["check"]: r for r in res["checks"]}
    assert not res["ok"] and rows["finite"]["status"] == "fail"
    assert "input scales" in rows["finite"]["note"]
    n = copy.deepcopy(m)
    n.__class__ = NanNet
    res = check_new(n)
    rows = {r["check"]: r for r in res["checks"]}
    assert not res["ok"] and not res["finite_outputs"]
    assert (
        rows["finite"]["status"] == "fail" and "derivatives" in rows["finite"]["note"]
    )
    assert rows["constraints"]["value"] > 0  # NaN counts as a violation


def test_check_new_needs_the_declared_region_and_no_base(capsys, tmp_path):
    """A model file whose meta entry names a base model is refused (exit code 2,
    use --base), also without a run record; a run record without the declared
    region fails declared_region."""
    m = load(SHARED_RECORDER)
    h = state_hash(m)
    meta = {"weights_sha256": h, "init_weights_sha256": "ab" * 32}
    with pytest.raises(ValueError, match="--base"):
        check_new(m, None, meta=meta)
    save(m, tmp_path / "c.pt", meta=meta)
    code, out = run_cli(capsys, "check-model", str(tmp_path / "c.pt"))
    assert code == 2 and "--base" in out["error"]
    res = check_new(m, {"weights_sha256": h})
    row = next(r for r in res["checks"] if r["check"] == "declared_region")
    assert row["status"] == "fail" and "local_data_coverage" in row["note"]


def test_archived_distilled_weights(tmp_path):
    # The archived MLP format carries these public constants alongside its weights.
    teacher = dict(
        format="neuralfuel-greybox-1",
        type="a320",
        aerox_version="0.7.1",
        n_engines=2,
        tsfc_cruise=0.0000154,
        cruise_thrust_n=22241.0,
        cruise_mach=0.78,
        cruise_alt_ft=35000.0,
        idle_ff_kgs=0.107,
        level=0.2,
        mach_exp=0.47,
        thrust_exp=0.0,
        drag_scale=1.0,
    )
    net = load(SHARED_RECORDER)
    net.tier = "osint"
    net.accuracy = dict(
        cruise_fuel_error_pct=None,
        systematic_uncertainty_pct=None,
        valid_phases=["climb", "cruise"],
    )
    net.teacher = teacher

    net.coverage["model"] = model_region(net.aircraft, model_loss_config(net), net.tier)
    path = tmp_path / "archived.pt"
    save(net, path)
    restored = load(path)
    assert restored.teacher == teacher
    x = torch.tensor([[0.78, -1.2, 11.0, 0.0, 0.0, -0.22]])
    torch.testing.assert_close(restored(x), net(x))
    out = tmp_path / "archived.onnx"
    export_onnx(restored, out, n_check=16)
    assert onnx_metadata(out)["teacher"] == teacher
    check = check_new(restored)
    assert not check["complete"] and not check["ok"]
    assert any(r["check"] == "archived_teacher" for r in check["checks"])
    restored.teacher["n_engines"] = False
    with pytest.raises(ValueError, match="n_engines"):
        save(restored, path)
