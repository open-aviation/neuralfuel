"""The grey box (neuralfuel.greybox), the distillation mode (neuralfuel.train.distil),
the command release-open and the checks of a model of a new type
(neuralfuel.quality.check_new). The step budgets are tiny: the tests check the
workflow, not the accuracy of the distilled models."""

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import run_cli, write_prep

from neuralfuel import greybox as G
from neuralfuel.aircraft import aircraft
from neuralfuel.inference import onnx_metadata
from neuralfuel.losses import LossConfig, sample_collocation, shape_penalties
from neuralfuel.model import FuelFlowNet, load, save, state_hash
from neuralfuel.privacy import allowed, dumps
from neuralfuel.quality import (
    LIMITS,
    MIN_BEST_MACH_POINTS,
    NEEDS_BASE,
    NEEDS_TEACHER,
    _fuel_level,
    _mach_rows,
    check_new,
)
from neuralfuel.support import data_envelope
from neuralfuel.train import (
    RUN_RECORD,
    DistilConfig,
    TrainConfig,
    distil,
    distil_config,
    distil_pool,
    teacher_targets,
    train,
)
from neuralfuel.validate import ValidationConfig, validate

SHARED_XS = Path(__file__).parent.parent / "models/a320/nf-a320-cfm56_5b-xs.pt"
B789_XS = Path(__file__).parent.parent / "models/b789/nf-b789-open-xs.pt"
ACC = {
    "cruise_fuel_error_pct": 3.0,
    "systematic_uncertainty_pct": 2.0,
    "valid_phases": ["climb", "cruise"],
}
SETTINGS = """
[aircraft]
type = "a320"
engine = "cfm56_5b"

[teacher]
engine = "CFM56-5B4"
level = 0.2

[operation]
mass_kg = [50000, 72000]
dT_isa_k = [-5, 20]
climb = { alt_ft = [10000, 37000] }
descent = { alt_ft = [10000, 37000], cas_kt = 290 }
cruise = { alt_ft = [31000, 39000], mach = [0.74, 0.80], cl = [0.35, 0.70] }

[accuracy]
cruise_fuel_error_pct = 3.0
systematic_uncertainty_pct = 2.0
"""
FAST = ("--steps", "4", "--device", "cpu", "--threads", "2")
FAST_SET = (
    *("--set", "distil.pool=4096", "--set", "distil.n_val=512"),
    *("--set", "distil.teacher_batch=512", "--set", "distil.floor_batch=128"),
    *("--set", "loss.n_colloc=256", "--set", "eval_every=2"),
)


@pytest.fixture(scope="module")
def ac():
    return aircraft("a320", "cfm56_5b")


@pytest.fixture(scope="module")
def teacher(ac):
    return G.GreyBox(G.settings("a320", 0.2, "CFM56-5B4"), ac)


@pytest.fixture(scope="module")
def released(tmp_path_factory):
    """release-open of the xs size with a tiny budget: (output folder, JSON output)."""
    d = tmp_path_factory.mktemp("open")
    (d / "a320.toml").write_text(SETTINGS)
    from neuralfuel.cli import main

    out = d / "models"
    code = main(
        ["release-open", str(d / "a320.toml"), "--out", str(out), "--sizes", "xs"]
        + [*FAST, *FAST_SET, "--json"]
    )
    return out, code


def test_settings_from_aerox(ac):
    s = G.settings("a320", 0.2, "CFM56-5B4")
    assert s["n_engines"] == 2 and s["cruise_thrust_n"] == 22241
    assert math.isclose(s["tsfc_cruise"], 15.4e-6) and s["idle_ff_kgs"] == 0.107
    assert s["mach_exp"] == 0.47 and s["drag_scale"] == 1.0
    assert G.teacher_problems(s) == []
    assert allowed(s, G.TEACHER) == (s, [])
    # aerox has no cruise point for this engine: the caller gives it
    with pytest.raises(ValueError, match="give tsfc_cruise"):
        G.settings("a359", 0.0, "Trent XWB-84")
    with pytest.raises(ValueError, match="no engine"):
        G.settings("a320", 0.0, "X-1")
    with pytest.raises(ValueError, match="unknown"):
        G.settings("a320", 0.0, "CFM56-5B4", idle=1.0)
    for k, v in (("n_engines", True), ("tsfc_cruise", "1.5e-5"), ("level", None)):
        with pytest.raises(ValueError, match=f"teacher {k} must be a finite number"):
            if k == "level":
                G.settings("a320", v, "CFM56-5B4")
            else:
                G.settings("a320", 0.0, "CFM56-5B4", **{k: v})
    assert G.teacher_problems({**s, "level": float("nan")})
    assert G.teacher_problems({**s, "n_engines": 1.5})
    assert G.teacher_problems({**s, "extra": 1})


def test_greybox_physics(teacher, ac):
    """Corrected engine law on aerox drag: level flow plausible for the type, more
    flow for more mass and energy rate, the idle floor in a steep descent and the
    level factor exp(level) on the powered flow."""
    alt = 35000.0
    lnd = math.log(float(G.atmos.isa_delta(alt)))
    lnth = math.log(float(G.atmos.isa_temperature(alt)) / G.atmos.T0)
    x = torch.tensor(
        [
            [0.78, lnd, math.log(62000), 0.0, 0.0, lnth],
            [0.78, lnd, math.log(70000), 0.0, 0.0, lnth],
            [0.78, lnd, math.log(62000), 0.02, 0.0, lnth],
            [0.78, lnd, math.log(62000), -0.08, 0.0, lnth],
        ],
        dtype=torch.float64,
    )
    f, pw, idle = teacher.double().parts(x)
    ff = torch.exp(f).numpy()
    assert 1800 < ff[0] < 3200
    assert ff[1] > ff[0] and ff[2] > ff[0]
    assert pw[0] > idle[0] and pw[3] < idle[3]  # powered in level flight, idle below
    assert math.isclose(math.exp(idle[3] - lnd - 0.5 * lnth), 2 * 0.107 * 3600)
    other = G.GreyBox({**teacher.teacher, "level": 0.3}, ac).double()
    assert torch.allclose(other.parts(x)[1] - pw, torch.full((4,), 0.1).double())
    # the inputs of the network: sin_gamma and acc_in enter as their sum
    x2 = x.clone()
    x2[:, 3], x2[:, 4] = x[:, 3] / 2, x[:, 3] / 2
    assert torch.allclose(teacher(x2), f)
    p = x[:, [0, 1, 2, 3, 5]].clone().requires_grad_(True)
    g = torch.autograd.grad(teacher.ln_ff_state(p).sum(), p)[0]
    assert g[0, 0] > 0  # fuel flow rises with Mach in cruise


def test_validate_runs_on_the_greybox(syn_prepared, teacher):
    blocks, windows, _ = syn_prepared
    cfg = ValidationConfig(grid_n=(6, 5, 4, 5, 3))
    rep = validate(teacher, blocks, windows, cfg=cfg)
    assert rep["model"]["tier"] == "open" and rep["model"]["name"] is None
    t = rep["teacher"]
    assert t["envelope_powered"]["mean_pct"] == 0.0  # the teacher against itself
    assert t["evaluated_climb_level"]["states"] > 0
    assert rep["constraints"]["range_boundary"]["violation_pct"] == 0.0


def test_read_settings(tmp_path):
    p = tmp_path / "s.toml"
    p.write_text(SETTINGS)
    s = G.read_settings(p)
    assert s["aircraft"].type == "a320" and s["aircraft"].mmo == 0.82
    assert s["teacher"]["level"] == 0.2
    assert s["accuracy"] == {**ACC, "cruise_fuel_error_pct": 3.0}
    assert s["operation"]["climb"]["cas_kt"] == 300.0  # default
    assert s["operation"]["descent"]["sin_gamma"] == [-0.07, -0.01]
    for old, new, match in (
        ("level = 0.2", "", "needs the level"),
        ("level = 0.2", "level = 0.2\nidle = 1", "unknown keys in \\[teacher\\]"),
        ('valid_phases = ["climb", "cruise"]', "", None),
        (
            "cruise_fuel_error_pct = 3.0",
            "cruise_fuel_error_pct = -1",
            "cruise_fuel_error_pct",
        ),
        ("mass_kg = [50000, 72000]", "mass_kg = [72000, 50000]", "low <= high"),
        ('engine = "cfm56_5b"', 'engine = "cfm56_5b"\nmmo = "x"', "aircraft.mmo"),
        ("[accuracy]", "[accuracy]\nvalid_phases = ['taxi']", "valid_phases"),
        # a bool or a string is not a number; engine names are strings; the phases
        # of the operation are tables
        ("level = 0.2", "level = 0.2\nn_engines = true", "teacher n_engines must"),
        ("level = 0.2", 'level = 0.2\ntsfc_cruise = "1.5e-5"', "teacher tsfc_cruise"),
        ("level = 0.2", "level = true", "needs the level"),
        ('engine = "cfm56_5b"', "engine = 5", "aircraft.engine must be a string"),
        ('engine = "CFM56-5B4"', "engine = 4", "teacher.engine must be a string"),
        ("climb = { alt_ft = [10000, 37000] }", "climb = 3", "operation.climb must"),
        (
            next(v for v in SETTINGS.splitlines() if v.startswith("cruise =")),
            "cruise = 3",
            "operation.cruise must",
        ),
    ):
        p.write_text(SETTINGS.replace(old, new))
        if match is None:
            G.read_settings(p)  # the default phases
            continue
        with pytest.raises(ValueError, match=match):
            G.read_settings(p)
    p.write_text(SETTINGS + "\n[extra]\n")
    with pytest.raises(ValueError, match="unknown keys"):
        G.read_settings(p)


def test_operation_blocks(teacher, ac, tmp_path):
    p = tmp_path / "s.toml"
    p.write_text(SETTINGS)
    op = G.read_settings(p)["operation"]
    b, w = G.operation_blocks(op, teacher, ac, n=4000)
    assert len(b) == 4000 and len(w) == 2000
    assert set(b.phase) == {"climb", "descent", "level"}
    assert b.mach.max() <= ac.mmo and np.isfinite(b.ln_ff).all()
    cl = G.atmos  # the cruise lift coefficient inside its range
    c = 2 * w.mass_kg * cl.G0 / (cl.GAMMA * cl.P0 * w.delta * w.mach**2 * 122.0)
    assert c.between(0.35, 0.70).all()


def test_margins_zero_keep_the_penalties(teacher):
    """The margins of the distillation are training settings: with margin 0 the
    penalties are those of `train`."""
    lc = LossConfig()
    from neuralfuel.losses import envelope

    gen = torch.Generator().manual_seed(0)
    p = sample_collocation(512, gen, "cpu", envelope(aircraft("a320"), lc))
    net = load(SHARED_XS)
    a = shape_penalties(net, p, lc)
    b = shape_penalties(net, p, lc, 0.0, 0.0)
    assert all(torch.equal(a[k], b[k]) for k in a)
    c = shape_penalties(net, p, lc, 0.5, 100.0)  # f_eps is of order 10
    assert c["mass_monotone"] > a["mass_monotone"]
    assert c["energy_monotone"] > a["energy_monotone"]


def test_distil(teacher, ac, tmp_path):
    p = tmp_path / "s.toml"
    p.write_text(SETTINGS)
    st = G.read_settings(p)
    b, w = G.operation_blocks(st["operation"], teacher, ac, n=4000)
    d = DistilConfig(pool=4096, n_val=512, teacher_batch=512, floor_batch=128)
    env = data_envelope(b, w, ac.wing_area_m2)
    x = distil_pool(d.pool, ac, LossConfig(), env, d, 1)
    assert x.shape == (4096, 6)
    assert x[:, 1].min() < np.log(G.atmos.isa_delta(9000.0))  # low altitudes
    assert (x[:, 3] + x[:, 4] < -0.03).any()  # descent states
    cfg = distil_config(max_steps=4, eval_every=2, aircraft=ac, device="cpu")
    cfg.loss.n_colloc = 256
    assert cfg.weight_decay == 1e-4
    with pytest.raises(ValueError, match="accuracy statement"):
        distil(teacher, b, w, None, cfg, d)
    with pytest.raises(ValueError, match="distil.margin_mass"):
        distil(teacher, b, w, ACC, cfg, DistilConfig(margin_mass=-1.0))
    m, rec = distil(teacher, b, w, ACC, cfg, d, log=lambda *a: None)
    assert (m.tier, m.accuracy, m.teacher) == ("open", ACC, teacher.teacher)
    assert rec["init"] == "distilled from a teacher" and rec["steps_run"] == 4
    assert rec["pool"]["states"] == 4096 and rec["pool"]["floor_states"] > 0
    assert m.constraints["drag_rise"] and m.envelope == rec["local_envelope"]
    kept, dropped = allowed(json.loads(dumps(rec)), RUN_RECORD)
    assert dropped == [], dropped
    save(m, tmp_path / "m.pt")
    assert load(tmp_path / "m.pt").teacher == teacher.teacher
    # another type than the teacher
    other = copy.deepcopy(cfg)
    other.aircraft = aircraft("a321")
    with pytest.raises(ValueError, match="teacher is of the type"):
        distil(teacher, b, w, ACC, other, d)


def test_release_open(released, capsys):
    out, code = released
    stem = "nf-a320-cfm56_5b-open-xs"
    assert {p.name for p in out.iterdir()} == {
        f"{stem}.pt",
        f"{stem}.onnx",
        f"{stem}.run.json",
        f"{stem}.check.json",
    }
    assert code == 1  # four steps: the checks of the new model fail
    m = load(out / f"{stem}.pt")
    assert m.tier == "open" and m.size == "xs"
    assert m.accuracy == ACC and m.teacher["level"] == 0.2
    rec = json.loads((out / f"{stem}.run.json").read_text())
    assert allowed(rec, RUN_RECORD)[1] == []
    assert rec["teacher"] == m.teacher and rec["distillation"]["pool"] == 4096
    assert rec["config"]["weight_decay"] == 1e-4
    meta = onnx_metadata(out / f"{stem}.onnx")
    assert meta["tier"] == "open" and meta["teacher"] == m.teacher
    chk = json.loads((out / f"{stem}.check.json").read_text())
    assert {r["check"] for r in chk["skipped"]} == set(NEEDS_BASE)
    names = [r["check"] for r in chk["checks"]]
    assert {"constraints", "teacher_mean", "teacher_p99", "drag_table"} <= set(names)
    # check-model without --base runs the same checks (run record next to the file)
    code, res = run_cli(capsys, "check-model", str(out / f"{stem}.pt"))
    assert code == 1 and [r["check"] for r in res["checks"]] == names
    assert res["checks"][0]["check"] == "declared_region"
    assert res["checks"][0]["status"] == "pass"


def test_release_open_input_errors(capsys, tmp_path):
    p = tmp_path / "s.toml"
    p.write_text(SETTINGS.replace("level = 0.2", ""))
    out = tmp_path / "out"
    code, res = run_cli(capsys, "release-open", str(p), "--out", str(out), *FAST)
    assert code == 2 and "needs the level" in res["error"] and not out.exists()
    p.write_text(SETTINGS.replace('engine = "cfm56_5b"', "engine = 5"))
    code, res = run_cli(capsys, "release-open", str(p), "--out", str(out), *FAST)
    assert code == 2 and "aircraft.engine" in res["error"] and not out.exists()
    p.write_text(SETTINGS)
    for sets, match in (
        (("--set", "hidden=8"), "not allowed"),
        (("--set", "aircraft.mmo=0.8"), "not allowed"),
        (("--set", "distil.pool=0"), "distil.pool"),
        (("--set", "distil.nothing=1"), "unknown setting"),
    ):
        code, res = run_cli(
            capsys, "release-open", str(p), "--out", str(out), *FAST, *sets
        )
        assert code == 2 and match in res["error"], res
    assert not out.exists()


def test_check_new_without_teacher(capsys):
    """The shared A320 xs model through the path without a base: no teacher
    settings, so the teacher checks are skipped."""
    res = check_new(load(SHARED_XS))
    rows = {r["check"]: r for r in res["checks"]}
    assert res["ok"] and rows["drag_table"]["status"] == "pass"
    assert rows["constraints"]["value"] < 5
    skipped = {r["check"]: r["reason"] for r in res["skipped"]}
    assert set(skipped) == {"declared_region", *NEEDS_TEACHER, *NEEDS_BASE}
    assert skipped["teacher_mean"] == "needs the teacher settings in the model file"
    code, out = run_cli(capsys, "check-model", str(SHARED_XS))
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


def best_mach_row(model, ref, env=None, support=True):
    m = load(B789_XS, tier="open")
    env = env or m.envelope
    names = {"model": "model", "ref": "teacher", "env": "the envelope of the model"}

    def of_ref(_, fn):
        return fn()

    _, cruise, _ = _fuel_level(model, ref, m.aircraft, env, None, of_ref, names)
    rows = _mach_rows(model, ref, m.aircraft, env, cruise, of_ref, names, support)
    return rows[-1]


def test_best_mach_only_where_the_reference_optimum_is_inside(monkeypatch):
    """best_mach of a new type evaluates the cruise grid points with a level-flight
    state inside the envelope and uses those where the best-range Mach of the
    reference is inside the Mach range of level flight of the envelope (0.821 to
    0.869 for the B789) and not on a search bound; it counts the points left out. A
    difference at the points used still fails."""
    # differences of 0.02 only where the reference optimum (0.80) is outside: pass
    row = best_mach_row(Bowl(0.78, 0.84), Bowl(0.80, 0.84))
    n = row["points"] + sum(row["excluded"].values())
    ev = row["evaluated"]
    low = row["excluded"]["reference_outside_envelope"]
    assert n == 66 and ev == n - row["excluded"]["no_state_inside_envelope"]
    assert row["check"] == "best_mach" and low > 0 and row["points"] > ev / 2
    assert row["excluded"]["reference_at_search_bound"] == 0
    assert row["value"] == pytest.approx(0.0, abs=1e-9) and row["status"] == "pass"
    assert (
        f"{row['points']} of {ev} points evaluated; left out: {low} with"
        in (row["note"])
    )
    # a difference of 0.02 at the points used fails
    row = best_mach_row(Bowl(0.78, 0.86), Bowl(0.80, 0.84))
    assert row["value"] == pytest.approx(0.02, abs=1e-9)
    assert row["value"] > LIMITS["best_mach"][1]
    assert row["status"] == "fail" and row["excluded"] == {
        "no_state_inside_envelope": n - ev,
        "reference_outside_envelope": low,
        "reference_at_search_bound": 0,
    }
    # fewer than half of the points evaluated used: a small value warns
    row = best_mach_row(Bowl(0.80, 0.84), Bowl(0.80, 0.84, split=220000.0))
    assert MIN_BEST_MACH_POINTS <= row["points"] < ev / 2
    assert row["value"] == pytest.approx(0, abs=1e-9)
    assert row["status"] == "warn" and "the value says little" in row["note"]
    # fewer than MIN_BEST_MACH_POINTS used (8 points, the minimum raised to 9 here;
    # the grid has 6 masses), or none: not measured
    row = best_mach_row(Bowl(0.80, 0.84), Bowl(0.80, 0.84, split=225000.0))
    assert row["points"] == 8 and row["value"] is not None
    monkeypatch.setattr("neuralfuel.quality.MIN_BEST_MACH_POINTS", 9)
    row = best_mach_row(Bowl(0.80, 0.84), Bowl(0.80, 0.84, split=225000.0))
    assert row["points"] == 8 and row["value"] is None and row["status"] == "warn"
    assert (
        row["note"].startswith("not measured")
        and "fewer than 9 points" in (row["note"])
    )
    monkeypatch.undo()
    row = best_mach_row(Bowl(0.80, 0.84), Bowl(0.80, 0.80))
    assert row["points"] == 0 and row["value"] is None and row["status"] == "warn"
    assert row["excluded"]["reference_outside_envelope"] == ev
    assert row["note"].startswith("not measured")
    # an optimum of the reference on the search bound (the MMO) is left out too
    env = copy.deepcopy(load(B789_XS, tier="open").envelope)
    env["phases"]["level"]["mach"] = [0.80, 0.90]
    row = best_mach_row(Bowl(0.84, 0.84), Bowl(0.84, 0.95), env)
    assert row["excluded"]["reference_at_search_bound"] > 0
    assert row["points"] + sum(row["excluded"].values()) == n


def test_best_mach_against_a_base_uses_all_points():
    """Against a base model (check_model) best_mach keeps the gate on which its
    limits were measured: every point whose state at MMO - 0.06 is inside the
    envelope, also where the optimum of the base is outside it. Optima at 0.809 and
    0.843 fail there; the check of a new type does not measure them."""
    row = best_mach_row(Bowl(0.843, 0.843), Bowl(0.809, 0.809), support=False)
    assert row["value"] == pytest.approx(0.034, abs=1e-9) and row["status"] == "fail"
    assert row["points"] > 0 and "excluded" not in row
    row = best_mach_row(Bowl(0.843, 0.843), Bowl(0.809, 0.809))
    assert row["value"] is None and row["points"] == 0


def test_check_new_refuses_a_continued_model(capsys, syn_prepared, tmp_path):
    """A model continued from a base is checked against the base: check-model
    without --base stops with exit code 2."""
    blocks, windows, _ = syn_prepared
    prep = write_prep(tmp_path / "prep", blocks, windows)
    code, _ = run_cli(
        capsys,
        *("train", str(prep), "--init", str(SHARED_XS), "--out", str(tmp_path / "c")),
        *("--steps", "2", "--device", "cpu", "--threads", "2"),
        *("--set", "loss.n_colloc=256"),
    )
    assert code == 0
    code, out = run_cli(capsys, "check-model", str(tmp_path / "c" / "model.pt"))
    assert code == 2 and "--base" in out["error"]


def test_continued_open_model_keeps_tier_and_teacher(released, syn_prepared):
    """A model continued from an open-tier base keeps the tier, the accuracy
    statement and the teacher settings of the base."""
    out, _ = released
    base = load(out / "nf-a320-cfm56_5b-open-xs.pt")
    blocks, windows, _ = syn_prepared
    cfg = TrainConfig(max_steps=2, eval_every=1, device="cpu", threads=2)
    cfg.loss.n_colloc = 256
    m, rec = train(blocks, windows, cfg, init=base, log=lambda *a: None)
    assert (m.tier, m.accuracy, m.teacher) == ("open", ACC, base.teacher)
    assert (rec["tier"], rec["accuracy"]) == ("open", ACC)


def test_greybox_finite_far_below_idle_thrust(teacher):
    """In the low-thrust tail the idle floor dominates: output and gradient stay
    finite in float32 and float64 (Mach 0.78, 39,000 ft, 77 t, eps -0.20 gave NaN
    with thrust_exp 0). At powered states the output is that of the closed form."""
    alt = 39000.0
    lnd = math.log(float(G.atmos.isa_delta(alt)))
    lnth = math.log(float(G.atmos.isa_temperature(alt)) / G.atmos.T0)
    eps = torch.linspace(-0.6, 0.06, 200, dtype=torch.float64)
    x = torch.zeros(len(eps), 6, dtype=torch.float64)
    x[:, 0], x[:, 1], x[:, 2], x[:, 3], x[:, 5] = 0.78, lnd, math.log(77000), eps, lnth
    for dt in (torch.float32, torch.float64):
        t = copy.deepcopy(teacher).to(dt)
        assert t.teacher["thrust_exp"] == 0.0
        xi = x.to(dt).requires_grad_(True)
        f, pw, idle = t.parts(xi)
        (g,) = torch.autograd.grad(f.sum(), xi)
        assert torch.isfinite(f).all() and torch.isfinite(g).all(), dt
        assert torch.isfinite(pw).all() and (pw[0] < idle[0])
        assert float(f[0].detach()) == pytest.approx(float(idle[0].detach()), abs=1e-4)
    # the closed form of the powered branch (docstring of neuralfuel.greybox)
    t = copy.deepcopy(teacher).double()
    level, b, q, k_d = t.params.unbind()
    m, lnd_, lnm, sg, acc, _ = x.unbind(-1)
    thrust = k_d * t.drag_n(m, lnd_, lnm) + torch.exp(lnm) * G.atmos.G0 * (sg + acc)
    s = G.SOFT_THRUST * t.t_ref
    tp = s * torch.nn.functional.softplus(thrust / torch.exp(lnd_) / s)
    lnp = (
        t.ln_c0
        + level
        + torch.log(tp)
        + b * torch.log(m / t.m_ref)
        + q * torch.log(tp / t.t_ref)
    )
    _, pw, _ = t.parts(x)
    powered = thrust / torch.exp(lnd_) / s >= G.SOFT_THRUST_TAIL
    assert powered.sum() > 20 and (~powered).sum() > 20
    assert torch.equal(pw[powered], (lnd_ + 0.5 * x[:, 5] + lnp)[powered])


class NanTeacher(torch.nn.Module):
    """ln F NaN above Mach 0.75, else finite."""

    def forward(self, x):
        return torch.where(x[:, 0] > 0.75, torch.nan, torch.log(x[:, 0]) + 7.0)


class NanParts(G.GreyBox):
    """A grey box whose output is NaN above Mach 0.75."""

    def parts(self, x):
        f, p, q = super().parts(x)
        nan = torch.where(x[:, 0] > 0.75, torch.nan, 0.0).to(x.dtype)
        return f + nan, p + nan, q


def test_teacher_targets_refuse_invalid_teacher_outputs(teacher, ac, tmp_path):
    """A teacher output that is NaN or infinite stops the distillation with the
    number of states; a teacher without `parts` is powered everywhere."""
    x = np.array([[0.8, -1.2, 11.0, 0.0, 0.0, -0.2], [0.5, -1.2, 11.0, 0.0, 0.0, -0.2]])
    lc, d = LossConfig(), DistilConfig()
    with pytest.raises(ValueError, match="not finite and positive.* at 1 of 2 states"):
        teacher_targets(NanTeacher(), x, lc, d)
    bad = NanParts(teacher.teacher, ac)
    with pytest.raises(ValueError, match="at 1 of 2 states"):
        teacher_targets(bad, x, lc, d)
    f, pw, _ = teacher_targets(NanTeacher(), x[1:], lc, d)
    assert pw.all() and torch.isfinite(f).all()
    p = tmp_path / "s.toml"
    p.write_text(SETTINGS)
    st = G.read_settings(p)
    b, w = G.operation_blocks(st["operation"], teacher, ac, n=4000)
    cfg = distil_config(max_steps=2, eval_every=1, aircraft=ac, device="cpu")
    cfg.loss.n_colloc = 256
    d = DistilConfig(pool=4096, n_val=512, teacher_batch=512, floor_batch=128)
    with pytest.raises(ValueError, match="states of the pool"):
        distil(bad, b, w, ACC, cfg, d, log=lambda *a: None)


class NanNet(FuelFlowNet):
    """A network with finite parameters whose output is NaN above Mach 0.79."""

    def forward(self, x):
        f = super().forward(x)
        return torch.where(x[..., 0] > 0.79, torch.nan, 0.0).to(f.dtype) + f


@pytest.mark.parametrize("path", [SHARED_XS, B789_XS])
def test_check_new_fails_non_finite_outputs(path):
    """check_new fails 'finite' for an input scale of 0 (NaN outputs) and for NaN
    outputs of a model with finite parameters, without a teacher (the A320
    recorder model) and with one (B789); comparisons with NaN are not passed as
    'no violation'."""
    m = load(path, tier="recorder" if path == SHARED_XS else "open")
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
    m = load(SHARED_XS)
    h = state_hash(m)
    meta = {"weights_sha256": h, "init_weights_sha256": "ab" * 32}
    with pytest.raises(ValueError, match="--base"):
        check_new(m, None, meta=meta)
    save(m, tmp_path / "c.pt", meta=meta)
    code, out = run_cli(capsys, "check-model", str(tmp_path / "c.pt"))
    assert code == 2 and "--base" in out["error"]
    res = check_new(m, {"weights_sha256": h})
    row = next(r for r in res["checks"] if r["check"] == "declared_region")
    assert row["status"] == "fail" and "local_envelope" in row["note"]
