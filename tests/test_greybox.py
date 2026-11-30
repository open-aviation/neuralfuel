"""The grey box (neuralfuel.greybox), the distillation mode (neuralfuel.train.distil),
the command release-osint and the checks of a model of a new type
(neuralfuel.quality.check_new). The step budgets are tiny: the tests check the
workflow, not the accuracy of the distilled models."""

import copy
import json
import math
import sys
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
    INFO_CHECKS,
    LIMITS,
    MIN_BEST_MACH_POINTS,
    NEEDS_BASE,
    NEEDS_TEACHER,
    _box_level,
    _box_test,
    _fuel_level,
    _mach_rows,
    check_new,
)
from neuralfuel.support import _in_data, coverage_problems, data_coverage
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
B789_XS = Path(__file__).parent.parent / "models/b789/nf-b789-osint-xs.pt"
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

[data_coverage]
quantiles = [0.01, 0.99]
runs = 1200
share_with_temperature = 0.1
cruise = { max_wd_t = 340, max_cl = 0.65 }

[data_coverage.level]
mach = [0.75, 0.80]
alt_ft = [31000, 39000]
mass_kg = [56000, 72000]
wd_t = [220, 340]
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
    pytest.importorskip("aerox.models.fuel")
    return G.GreyBox(G.settings("a320", 0.2, "CFM56-5B4"), ac)


@pytest.fixture(scope="module")
def released(tmp_path_factory):
    """release-osint of the xs size with a tiny budget: (output folder, JSON output)."""
    pytest.importorskip("aerox.models.fuel")
    d = tmp_path_factory.mktemp("osint")
    (d / "a320.toml").write_text(SETTINGS)
    from neuralfuel.cli import main

    out = d / "models"
    code = main(
        ["release-osint", str(d / "a320.toml"), "--out", str(out), "--sizes", "xs"]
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
    assert rep["model"]["tier"] == "osint" and rep["model"]["name"] is None
    t = rep["teacher"]
    assert t["type_envelope_powered"]["mean_pct"] == 0.0  # the teacher, itself
    assert t["model_coverage"]["mean_pct"] == 0.0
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


def test_read_settings_data_coverage(tmp_path):
    """The table [data_coverage] gives the data coverage of the evidence: the level
    range in 'level' and 'all', no climb and no descent, no ISA limit without
    dT_isa_k. Types and ranges are checked."""
    p = tmp_path / "s.toml"
    p.write_text(SETTINGS)
    box = G.read_settings(p)["data_coverage"]
    lv = box["phases"]["level"]
    assert box["runs"] == lv["blocks"] == box["phases"]["all"]["blocks"] == 1200
    assert lv["mach"] == [0.75, 0.8] and lv["dT_isa_k"] is None
    assert lv["sin_gamma"] is None and lv["acc_in"] is None
    assert box["phases"]["climb"] == {"blocks": 0, **dict.fromkeys(lv) | {"blocks": 0}}
    assert box["cruise"] == {"windows": 1200, "max_wd_t": 340.0, "max_cl": 0.65}
    assert box["share_with_temperature"] == 0.1
    assert box["wing_area_m2"] == aircraft("a320").wing_area_m2
    with_t = SETTINGS.replace(
        "wd_t = [220, 340]", "wd_t = [220, 340]\ndT_isa_k = [-5, 15]"
    )
    p.write_text(with_t)
    assert G.read_settings(p)["data_coverage"]["phases"]["level"]["dT_isa_k"] == [
        -5.0,
        15.0,
    ]
    table = SETTINGS[SETTINGS.index("[data_coverage]") :]
    for old, new, match in (
        ("runs = 1200", "", "needs runs"),
        ("runs = 1200", "runs = 0", "runs must be an integer"),
        ("runs = 1200", "runs = 12.5", "runs must be an integer"),
        ("runs = 1200", "runs = true", "runs must be an integer"),
        ("quantiles = [0.01, 0.99]", "quantiles = [0.99, 0.01]", "low <= high"),
        ("quantiles = [0.01, 0.99]", "quantiles = [0.0, 1.5]", "from 0 to 1"),
        ("share_with_temperature = 0.1", "share_with_temperature = 2", "0 to 1"),
        ("share_with_temperature = 0.1", 'share_with_temperature = "x"', "number"),
        ("mach = [0.75, 0.80]", "mach = [0.75, 1.80]", "level.mach must be"),
        ("mach = [0.75, 0.80]\n", "", "needs mach"),
        ("wd_t = [220, 340]", "wd_t = [220, 340]\ntas = [1, 2]", "unknown keys"),
        ("max_cl = 0.65", "max_cl = -1", "max_cl must be"),
        (", max_cl = 0.65", "", "needs max_wd_t and max_cl"),
        ("runs = 1200", "runs = 1200\ncomment = 1", "unknown keys"),
    ):
        assert old in table, old
        p.write_text(SETTINGS.replace(table, table.replace(old, new)))
        with pytest.raises(ValueError, match=match):
            G.read_settings(p)
    p.write_text(SETTINGS[: SETTINGS.index("[data_coverage]")])
    with pytest.raises(ValueError, match="table \\[data_coverage\\]"):
        G.read_settings(p)
    # release-osint stops with exit code 2 for an invalid table
    from neuralfuel.cli import main

    p.write_text(SETTINGS.replace("runs = 1200", "runs = 0"))
    assert main(["release-osint", str(p), "--out", str(tmp_path / "o"), "--json"]) == 2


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
    env = data_coverage(b, w, ac.wing_area_m2)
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
    assert (m.tier, m.accuracy, m.teacher) == ("osint", ACC, teacher.teacher)
    # without a data coverage: the coverage has the model coverage only; the box of
    # the assumed operation is a training input, kept as distil_operation
    assert m.coverage["data"] is None and m.coverage["data_source"] == "fuel totals"
    assert rec["distil_operation"] == env and rec["local_data_coverage"] is None
    assert m.coverage["model"]["eps"][0] == cfg.loss.eps_powered
    m2, rec2 = distil(
        teacher, b, w, ACC, cfg, d, log=lambda *a: None, data=st["data_coverage"]
    )
    assert m2.coverage["data"] == st["data_coverage"] == rec2["local_data_coverage"]
    assert state_hash(m2) == state_hash(m)  # the data coverage is not a training input
    with pytest.raises(ValueError, match="phases"):
        distil(teacher, b, w, ACC, cfg, d, data={"phases": []})
    assert rec["init"] == "distilled from a teacher" and rec["steps_run"] == 4
    assert rec["pool"]["states"] == 4096 and rec["pool"]["floor_states"] > 0
    assert (
        m.constraints["drag_rise"] and m.coverage["data"] == rec["local_data_coverage"]
    )
    kept, dropped = allowed(json.loads(dumps(rec)), RUN_RECORD)
    assert dropped == [], dropped
    save(m, tmp_path / "m.pt")
    assert load(tmp_path / "m.pt").teacher == teacher.teacher
    # another type than the teacher
    other = copy.deepcopy(cfg)
    other.aircraft = aircraft("a321")
    with pytest.raises(ValueError, match="teacher is of the type"):
        distil(teacher, b, w, ACC, other, d)


def test_release_osint(released, capsys):
    out, code = released
    stem = "nf-a320-cfm56_5b-osint-xs"
    assert {p.name for p in out.iterdir()} == {
        f"{stem}.pt",
        f"{stem}.onnx",
        f"{stem}.run.json",
        f"{stem}.check.json",
    }
    assert code == 1  # four steps: the checks of the new model fail
    m = load(out / f"{stem}.pt")
    assert m.tier == "osint" and m.size == "xs"
    assert m.accuracy == ACC and m.teacher["level"] == 0.2
    rec = json.loads((out / f"{stem}.run.json").read_text())
    assert allowed(rec, RUN_RECORD)[1] == []
    assert rec["teacher"] == m.teacher and rec["distillation"]["pool"] == 4096
    assert rec["config"]["weight_decay"] == 1e-4
    meta = onnx_metadata(out / f"{stem}.onnx")
    assert meta["tier"] == "osint" and meta["teacher"] == m.teacher
    chk = json.loads((out / f"{stem}.check.json").read_text())
    assert {r["check"] for r in chk["skipped"]} == set(NEEDS_BASE)
    names = [r["check"] for r in chk["checks"]]
    assert {"constraints", "teacher_mean", "teacher_p99", "drag_table"} <= set(names)
    assert {"coverage", "region_type", "fuel_level", "best_mach"} <= set(names)
    assert m.coverage["data"]["runs"] == 1200 and not coverage_problems(m.coverage)
    assert rec["distil_operation"]["phases"]["climb"]["blocks"] > 0
    # check-model without --base runs the same checks (run record next to the file)
    code, res = run_cli(capsys, "check-model", str(out / f"{stem}.pt"))
    assert code == 1 and [r["check"] for r in res["checks"]] == names
    assert res["checks"][0]["check"] == "declared_region"
    assert res["checks"][0]["status"] == "pass"


def test_release_osint_input_errors(capsys, tmp_path):
    p = tmp_path / "s.toml"
    p.write_text(SETTINGS.replace("level = 0.2", ""))
    out = tmp_path / "out"
    code, res = run_cli(capsys, "release-osint", str(p), "--out", str(out), *FAST)
    assert code == 2 and "needs the level" in res["error"] and not out.exists()
    p.write_text(SETTINGS.replace('engine = "cfm56_5b"', "engine = 5"))
    code, res = run_cli(capsys, "release-osint", str(p), "--out", str(out), *FAST)
    assert code == 2 and "aircraft.engine" in res["error"] and not out.exists()
    p.write_text(SETTINGS)
    for sets, match in (
        (("--set", "hidden=8"), "not allowed"),
        (("--set", "aircraft.mmo=0.8"), "not allowed"),
        (("--set", "distil.pool=0"), "distil.pool"),
        (("--set", "distil.nothing=1"), "unknown setting"),
    ):
        code, res = run_cli(
            capsys, "release-osint", str(p), "--out", str(out), *FAST, *sets
        )
        assert code == 2 and match in res["error"], res
    assert not out.exists()


def test_check_model_of_a_distilled_model_without_the_operation_box(
    capsys, released, tmp_path
):
    """check-model of a distilled model whose run record has no distil_operation:
    the partial diagnostics with 'complete' False and exit code 1 (a failed check),
    also when every other check would pass."""
    out, _ = released
    stem = "nf-a320-cfm56_5b-osint-xs"
    d = tmp_path / "m"
    d.mkdir()
    for suffix in (".pt", ".onnx"):
        (d / f"{stem}{suffix}").write_bytes((out / f"{stem}{suffix}").read_bytes())
    rec = json.loads((out / f"{stem}.run.json").read_text())
    del rec["distil_operation"]
    (d / f"{stem}.run.json").write_text(dumps(rec))
    code, res = run_cli(capsys, "check-model", str(d / f"{stem}.pt"))
    assert code == 1 and res["complete"] is False and res["ok"] is False
    assert any(r["check"] == "operation_box" for r in res["checks"])
    from neuralfuel.cli import main

    main(["check-model", str(d / f"{stem}.pt")])
    assert "QUALITY CHECK FAILED (incomplete)" in capsys.readouterr().err


def test_middle_of_a_narrow_isa_range():
    """The ISA deviation of the cruise grid is the middle of the range rounded to
    1 K, unrounded when the rounded value leaves a narrow range."""
    from neuralfuel.quality import _middle

    assert _middle([0.7, 11.8]) == 6.0
    assert _middle([0.2, 0.6]) == pytest.approx(0.4)
    assert _middle([-15.0, 25.0]) == 5.0


def test_release_osint_data_coverage_rules(capsys, tmp_path):
    """release-osint refuses a [data_coverage] value that is not rounded to the
    publication increments, and a table whose ranges do not fit together, with
    exit code 2 before the training (no model file is written)."""
    p = tmp_path / "s.toml"
    table = SETTINGS[SETTINGS.index("[data_coverage]") :]
    for old, new, match in (
        ("runs = 1200", "runs = 1234", "two significant digits"),
        ("mach = [0.75, 0.80]", "mach = [0.752, 0.80]", "multiple of 0.005"),
        ("alt_ft = [31000, 39000]", "alt_ft = [31200, 39000]", "multiple of 500"),
        ("mass_kg = [56000, 72000]", "mass_kg = [56100, 72000]", "multiple of 1000"),
        ("wd_t = [220, 340]", "wd_t = [220.5, 340]", "multiple of 1"),
        ("max_cl = 0.65", "max_cl = 0.655", "multiple of 0.01"),
        ("max_wd_t = 340", "max_wd_t = 340.2", "multiple of 1"),
        ("share_with_temperature = 0.1", "share_with_temperature = 0.123", "0.01"),
        ("wd_t = [220, 340]", "wd_t = [220, 340]\ndT_isa_k = [-5.5, 15]", "of 1"),
    ):
        assert old in table, old
        p.write_text(SETTINGS.replace(table, table.replace(old, new)))
        with pytest.raises(ValueError, match=match):
            G.read_settings(p)
    # ranges that do not fit together: no state of the box can be drawn
    bad = table.replace("mass_kg = [56000, 72000]", "mass_kg = [0, 1000]")
    bad = bad.replace("wd_t = [220, 340]", "wd_t = [60, 100]")
    p.write_text(SETTINGS.replace(table, bad))
    G.read_settings(p)  # each value is valid alone
    pytest.importorskip("aerox.models.fuel")
    out = tmp_path / "out"
    code, res = run_cli(
        capsys, "release-osint", str(p), "--out", str(out), "--sizes", "xs", *FAST
    )
    assert code == 2 and "cannot be sampled" in res["error"], res
    assert not list(out.glob("*.pt")) and not list(out.glob("*.onnx"))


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


def best_mach_row(model, ref, env=None, support=True):
    m = load(B789_XS, tier="osint")
    env = env or b789_box()
    names = {"model": "model", "ref": "teacher", "env": "the operation box"}

    def of_ref(_, fn):
        return fn()

    inside, level = _box_test(env), _box_level(env)
    _, cruise, _ = _fuel_level(
        model, ref, m.aircraft, inside, level, None, of_ref, names
    )
    rows = _mach_rows(model, ref, m.aircraft, inside, cruise, of_ref, names, support)
    return rows[-1]


def test_best_mach_only_where_the_reference_optimum_is_inside(monkeypatch):
    """best_mach of a new type evaluates the cruise grid points with a level-flight
    state inside the box and uses those where the best-range Mach of the
    reference is inside the Mach range of level flight of the box (0.821 to
    0.869 for the B789) and not on a search bound; it counts the points left out. A
    difference at the points used still fails."""
    # differences of 0.02 only where the reference optimum (0.80) is outside: pass
    row = best_mach_row(Bowl(0.78, 0.84), Bowl(0.80, 0.84))
    n = row["points"] + sum(row["excluded"].values())
    ev = row["evaluated"]
    low = row["excluded"]["reference_outside"]
    assert n == 66 and ev == n - row["excluded"]["no_state_inside"]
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
        "no_state_inside": n - ev,
        "reference_outside": low,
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
    assert row["excluded"]["reference_outside"] == ev
    assert row["note"].startswith("not measured")
    # an optimum of the reference on the search bound (the MMO) is left out too
    env = copy.deepcopy(b789_box())
    env["phases"]["level"]["mach"] = [0.80, 0.90]
    row = best_mach_row(Bowl(0.84, 0.84), Bowl(0.84, 0.95), env)
    assert row["excluded"]["reference_at_search_bound"] > 0
    assert row["points"] + sum(row["excluded"].values()) == n


def test_best_mach_against_a_base_uses_all_points():
    """Against a base model (check_model) best_mach keeps the gate on which its
    limits were measured: every point whose state at MMO - 0.06 is inside the
    box, also where the optimum of the base is outside it. Optima at 0.809 and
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


def test_osint_tier_model_is_not_continued(capsys, released, syn_prepared, tmp_path):
    """train --init refuses every OSINT-tier base, with or without a data coverage:
    a first model from flight data for such a type is trained from scratch (exit
    code 2 in the command line)."""
    out, _ = released
    path = out / "nf-a320-cfm56_5b-osint-xs.pt"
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


def test_greybox_finite_far_below_idle_thrust(teacher):
    """In the low-thrust tail the idle floor dominates: output and gradient stay
    finite in float32 and float64 (Mach 0.78, 39,000 ft, 77 t, eps -0.20 gave NaN
    with thrust_exp 0). The powered branch stays finite across the transition."""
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


@pytest.mark.parametrize("with_teacher", [False, True])
def test_check_new_fails_non_finite_outputs(with_teacher, released):
    """check_new fails 'finite' for an input scale of 0 (NaN outputs) and for NaN
    outputs of a model with finite parameters, without a teacher (the A320
    recorder model) and with one (a synthetic distillation)."""
    m = load(
        released[0] / "nf-a320-cfm56_5b-osint-xs.pt" if with_teacher else SHARED_XS
    )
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
    assert row["status"] == "fail" and "local_data_coverage" in row["note"]


def test_check_new_report_only_rows(released):
    """check_new of a distilled model: the gates use the box of the assumed operation
    (distil_operation); the deviation from the teacher and the cruise-grid rows over
    the data coverage and over the model coverage are report-only rows (status
    'info', no limits) that never fail."""
    out, _ = released
    stem = "nf-a320-cfm56_5b-osint-xs"
    m = load(out / f"{stem}.pt")
    rec = json.loads((out / f"{stem}.run.json").read_text())
    res = check_new(m, rec)
    rows = {r["check"]: r for r in res["checks"]}
    info = {k: r for k, r in rows.items() if r["status"] == "info"}
    assert set(info) == {f"{k}_{s}" for k in INFO_CHECKS for s in ("data", "model")}
    assert all(r["warn"] is None and r["fail"] is None for r in info.values())
    for s in ("data", "model"):
        assert info[f"teacher_mean_{s}"]["value"] >= 0
        assert info[f"teacher_p99_{s}"]["value"] >= info[f"teacher_mean_{s}"]["value"]
    assert "the data coverage" in info["teacher_mean_data"]["note"]
    assert "the model coverage" in info["fuel_level_model"]["note"]
    # the gates: as before on the operation box; the info rows do not change ok
    assert rows["fuel_level"]["status"] in ("pass", "warn", "fail")
    assert "operation box" in rows["fuel_level"]["note"]
    gates = [r for r in res["checks"] if r["status"] != "info"]
    assert res["ok"] == (not any(r["status"] == "fail" for r in gates))
    assert res["complete"] and "operation_box" not in rows
    for k in ("fuel_level", "mach_mean", "mach_max", "best_mach"):
        assert rows[k]["dT_isa_k"] == _box_level(rec["distil_operation"])[0]
        assert info[f"{k}_model"]["dT_isa_k"] == 5.0  # the middle of -15 to +25 K
    assert "ISA" in rows["fuel_level"]["note"]
    # without the run record, or with a record without distil_operation, the gates
    # of the operation box are skipped and the result is incomplete: not ok
    stripped = {k: v for k, v in rec.items() if k != "distil_operation"}
    for r in (None, stripped):
        res = check_new(m, r)
        skipped = {r["check"]: r["reason"] for r in res["skipped"]}
        assert skipped["fuel_level"] == "needs the run record (distil_operation)"
        assert "region_type" in skipped and "teacher_mean" not in skipped
        assert any(r["check"] == "teacher_mean_data" for r in res["checks"])
        row = next(r for r in res["checks"] if r["check"] == "operation_box")
        assert row["status"] == "fail" and "incomplete" in row["note"]
        assert res["complete"] is False and res["ok"] is False
    # the data coverage of the model and its codes
    box = m.coverage["data"]
    x = G.deviation_states(m.aircraft, n=2000)
    assert not _in_data(box, x[x[:, 3] > 0.01]).any()  # no climb in the data


def test_archived_teacher_units_and_gradient(teacher):
    """Reference log kg/h and energy-rate derivatives from the pre-migration teacher."""
    x = torch.tensor(
        [[0.78, -1.2, 11.0, e, 0.003, -0.22] for e in (-0.2, -0.03, 0, 0.04)],
        dtype=torch.float64,
        requires_grad=True,
    )
    total, powered, idle = teacher.parts(x)
    assert total.tolist() == pytest.approx(
        [5.3369098605, 7.3428343733, 7.9217884932, 8.3830448308], abs=1e-8, rel=0
    )
    assert powered.tolist() == pytest.approx(
        [-63.5717428583, 7.3427524583, 7.9217804106, 8.3830435536], abs=1e-8, rel=0
    )
    assert idle.tolist() == pytest.approx([5.3369098605] * 4, abs=1e-8, rel=0)
    gradient = torch.autograd.grad(total.sum(), x)[0][:, 3]
    assert gradient.tolist() == pytest.approx([0, 26.13487383, 14.65143034, 9.23778412])


def test_only_teacher_evaluation_requires_aerox_fuel(monkeypatch, ac):
    monkeypatch.setitem(sys.modules, "aerox.models.fuel", None)
    model = load(B789_XS)
    x = torch.tensor([[0.78, -1.2, 12.0, 0.0, 0.0, -0.22]])
    assert torch.isfinite(model(x)).all()
    with pytest.raises(ValueError, match="requires aerox.models.fuel"):
        G.GreyBox(G.settings("a320", 0.2, "CFM56-5B4"), ac)


def test_distilled_checkpoint_predicts_without_teacher_backend(released, monkeypatch):
    path = released[0] / "nf-a320-cfm56_5b-osint-xs.pt"
    x = torch.tensor([[0.78, -1.2, 11.0, 0.0, 0.0, -0.22]])
    expected = load(path)(x)
    monkeypatch.setitem(sys.modules, "aerox.models.fuel", None)
    archived = load(path)
    assert archived.teacher is not None
    torch.testing.assert_close(archived(x), expected)
