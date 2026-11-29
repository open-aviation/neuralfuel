"""Coverage: data coverage of the training data, model coverage, codes, storage."""

import copy
import json

import numpy as np
import pytest
import torch

from neuralfuel import atmos
from neuralfuel.aircraft import aircraft, from_dict
from neuralfuel.inference import export_onnx, onnx_metadata, predict
from neuralfuel.model import FuelFlowNet, load, save
from neuralfuel.prep import FEATURES
from neuralfuel.support import (
    COVERAGE_FORMAT,
    DATA_VARS,
    _in_data,
    _in_model,
    coverage_of,
    coverage_problems,
    data_coverage,
    input_states,
    lift_coefficient,
    make_coverage,
    model_region,
    random_inputs,
    random_model_inputs,
    union_data,
)
from neuralfuel.train import TrainConfig, train


@pytest.fixture(scope="module")
def trained(syn_prepared):
    blocks, windows, _ = syn_prepared
    cfg = TrainConfig(max_steps=4, eval_every=2, device="cpu", threads=2)
    cfg.loss.n_colloc = 256
    return train(blocks, windows, cfg, log=lambda s: None)


def test_alt_from_delta():
    alt = np.array([0.0, 5000.0, 20000.0, 36089.0, 39000.0, 45000.0])
    np.testing.assert_allclose(
        atmos.alt_from_delta(atmos.isa_delta(alt)), alt, atol=1e-6
    )


def test_lift_coefficient():
    # 62 t at M 0.78, FL370 (delta 0.2138), 122.6 m2: about 0.5
    cl = lift_coefficient(62000.0, 0.78, atmos.isa_delta(37000.0), 122.6)
    assert cl == pytest.approx(
        2 * 62000 * 9.80665 / (1.4 * 101325 * 0.2138 * 0.78**2 * 122.6), rel=2e-3
    )


def test_data_coverage(syn_prepared):
    blocks, windows, _ = syn_prepared
    tr, wtr = blocks[blocks.split == "train"], windows[windows.split == "train"]
    env = data_coverage(tr, wtr, 122.6)
    lv = tr[tr.phase == "level"]
    assert env["phases"]["level"]["blocks"] == len(lv)
    assert env["phases"]["level"]["mach"] == pytest.approx(
        np.quantile(lv.mach, [0.01, 0.99]).tolist()
    )
    assert env["cruise"]["max_wd_t"] == pytest.approx(wtr.wd_t.max())
    cl = lift_coefficient(wtr.mass_kg, wtr.mach, wtr.delta, 122.6)
    assert env["cruise"]["max_cl"] == pytest.approx(cl.max())
    json.dumps(env, allow_nan=False)
    # the variables of the blocks come back from the model inputs
    s = input_states(tr[FEATURES])
    np.testing.assert_allclose(s["mach"], tr.mach)
    np.testing.assert_allclose(s["mass_kg"], tr.mass_kg, rtol=1e-12)
    np.testing.assert_allclose(s["alt_ft"], tr.alt_ft, atol=30.0)
    # most training blocks are inside, a state far outside is not
    inside = _in_data(env, tr[FEATURES])
    assert inside.mean() > 0.8
    x = tr[FEATURES].to_numpy()[:5].copy()
    x[:, 0] = 0.95
    assert not _in_data(env, x).any()
    x = random_inputs(env, 300, seed=1)
    assert x.shape == (300, 6) and _in_data(env, x).all()
    # without the wing area there is no lift coefficient limit
    assert data_coverage(tr, wtr)["cruise"]["max_cl"] is None
    assert set(DATA_VARS) <= set(env["phases"]["all"])


def test_coverage_stored_everywhere(trained, syn_prepared, tmp_path):
    blocks, windows, _ = syn_prepared
    model, rec = trained
    cov = model.coverage
    assert cov["format"] == COVERAGE_FORMAT and not coverage_problems(cov)
    assert rec["coverage"] == cov and rec["local_data_coverage"] == cov["data"]
    assert cov["data_source"] == "training data"
    tr = blocks[blocks.split == "train"]
    assert cov["data"]["phases"]["all"]["blocks"] == len(tr)
    save(model, tmp_path / "m.pt")
    m2 = load(tmp_path / "m.pt")
    assert m2.coverage == cov
    export_onnx(m2, tmp_path / "m.onnx")
    meta = onnx_metadata(tmp_path / "m.onnx")
    assert meta["coverage"] == cov and "envelope" not in meta
    assert meta["aircraft"]["wing_area_m2"] == model.aircraft.wing_area_m2 > 0
    import onnx

    keys = {p.key for p in onnx.load(str(tmp_path / "m.onnx")).metadata_props}
    assert "neuralfuel_coverage" in keys and "neuralfuel_envelope" not in keys
    x = blocks[FEATURES].iloc[:200]
    ff, code = predict(m2, x, coverage=True)
    np.testing.assert_array_equal(ff, predict(m2, x))
    np.testing.assert_array_equal(code, coverage_of(cov, x))
    assert set(code) <= {"data", "model", "outside"} and (code == "data").any()
    from neuralfuel.validate import validate

    rep = validate(m2, blocks, windows)
    sec = rep["coverage_share"]
    assert sec["source"] == "model file"
    assert sec["description"] == json.loads(json.dumps(cov))
    shares = sec["evaluated_pct"]["all"]
    assert sum(shares.values()) == pytest.approx(100.0)
    assert sec["evaluated_outside_pct"]["all"] == pytest.approx(100.0 - shares["data"])


def test_model_without_coverage(syn_prepared, tmp_path):
    """A network made in code (not trained) is saved and loaded without coverage."""
    blocks, windows, _ = syn_prepared
    torch.manual_seed(0)
    ac = aircraft("a320")
    model = FuelFlowNet.from_data(blocks[blocks.split == "train"], aircraft=ac)
    save(model, tmp_path / "m.pt")
    m2 = load(tmp_path / "m.pt")
    assert m2.coverage is None and m2.constraints is None
    assert m2.aircraft == ac
    with pytest.raises(ValueError):
        predict(m2, blocks[FEATURES].iloc[:5], coverage=True)
    from neuralfuel.validate import validate

    rep = validate(m2, blocks, windows)
    sec = rep["coverage_share"]
    assert sec["source"] == "training split of the validated data"
    assert sec["description"]["model"] == model_region(ac)


def test_unknown_type_without_wing_area():
    d = {
        "type": "x1",
        "engine": "",
        "mmo": 0.7,
        "vmo_kt": 300.0,
        "mass_kg": [2e4, 4e4],
        "alt_ft": [5e3, 3e4],
        "wing_area_m2": None,
    }
    a = from_dict(d).check()
    assert np.isnan(a.wing_area_m2) and a.as_dict()["wing_area_m2"] is None
    assert np.isnan(from_dict(a.as_dict()).wing_area_m2)


def test_union_data_cruise_limits(syn_prepared):
    blocks, windows, _ = syn_prepared
    tr, wtr = blocks[blocks.split == "train"], windows[windows.split == "train"]
    a = data_coverage(tr[tr.cruise], wtr, 122.6)
    # level blocks above the cruise altitude without windows: no cruise limit
    b = data_coverage(tr[tr.phase == "level"], wtr.iloc[:0], 122.6)
    assert b["cruise"]["max_wd_t"] is None
    u = union_data(a, b)
    assert u["cruise"]["max_wd_t"] is None and u["cruise"]["max_cl"] is None
    for e in (a, b):
        assert _in_data(u, random_inputs(e, 2000, seed=1)).all()
    # climb and descent blocks only: their missing limit says nothing about cruise
    c = data_coverage(tr[tr.phase != "level"], wtr.iloc[:0], 122.6)
    u = union_data(a, c)
    assert u["cruise"]["max_wd_t"] == a["cruise"]["max_wd_t"]
    assert u["cruise"]["max_cl"] == a["cruise"]["max_cl"]
    # no wing area: no lift-coefficient limit, and the wing areas must agree
    with pytest.raises(ValueError, match="wing area"):
        union_data(a, data_coverage(tr, wtr))
    with pytest.raises(ValueError, match="quantiles"):
        union_data(a, data_coverage(tr, wtr, 122.6, quantiles=(0.05, 0.95)))
    with pytest.raises(ValueError, match="phase rule"):
        union_data(a, data_coverage(tr, wtr, 122.6, level_fpm=200.0))


def test_constant_inputs(syn_prepared):
    """A constant input keeps the standardization finite and the data coverage
    usable."""
    blocks, windows, _ = syn_prepared
    tr = blocks[blocks.split == "train"].copy()
    wt = windows[windows.split == "train"].copy()
    tr["mach"] = 0.78
    net = FuelFlowNet.from_data(tr)
    assert net.x_std[0].item() == 1.0
    for t in (tr, wt):
        t["mass_kg"] = 62000.0
        t["ln_m"] = np.log(62000.0)
    assert FuelFlowNet.from_data(tr).x_std[2].item() == 1.0
    env = data_coverage(tr, wt, 122.6)
    x = random_inputs(env, 50, seed=0)
    assert np.allclose(np.exp(x[:, 2]), 62000.0) and _in_data(env, x).all()


def test_onnx_metadata_without_external_data(trained, tmp_path):
    import onnx

    model, _ = trained
    path = tmp_path / "m.onnx"
    export_onnx(model, path, n_check=10)
    m = onnx.load(str(path))
    onnx.save(
        m, str(path), save_as_external_data=True, size_threshold=0, location="w.bin"
    )
    (tmp_path / "w.bin").unlink()  # the tensor data is not read
    assert onnx_metadata(path)["coverage"] == model.coverage


def level_x(mach, alt, mass, dT=0.0, sg=0.0, acc=0.0):
    sat = atmos.isa_temperature(alt) + dT
    return np.array(
        [
            [
                mach,
                np.log(atmos.isa_delta(alt)),
                np.log(mass),
                sg,
                acc,
                np.log(sat / 288.15),
            ]
        ]
    )


def test_codes_and_data_precedence(trained, syn_prepared):
    """coverage_of: 'data' inside the data coverage, 'model' inside the model
    coverage only, 'outside' else. A training block below 10,000 ft (outside the
    model coverage) is 'data': the data coverage takes precedence."""
    blocks, _, _ = syn_prepared
    model, _ = trained
    cov = model.coverage
    tr = blocks[blocks.split == "train"]
    low = tr[(tr.alt_ft < 10000) & (tr.phase == "climb")][FEATURES].to_numpy()
    low = low[_in_data(cov["data"], low)]
    assert len(low) and not _in_model(cov["model"], low).any()
    assert (coverage_of(cov, low) == "data").all()
    # a model state outside the data coverage, and a state outside both
    reg = cov["model"]
    x = random_model_inputs(reg, 2000, seed=3)
    codes = coverage_of(cov, x)
    assert set(codes) <= {"data", "model"} and (codes == "model").any()
    np.testing.assert_array_equal(codes == "data", _in_data(cov["data"], x))
    far = level_x(reg["mach"][1] + 0.05, 37000.0, 60000.0)
    assert coverage_of(cov, far)[0] == "outside"
    # without a data coverage: only 'model' and 'outside'
    nodata = make_coverage(None, "fuel totals", reg)
    assert set(coverage_of(nodata, low)) == {"outside"}
    assert (coverage_of(nodata, x) == "model").all()
    with pytest.raises(ValueError, match="data_source"):
        make_coverage(None, "guess", reg)


def test_null_variable_sets_no_limit(syn_prepared):
    """A variable None of a phase with blocks sets no limit: the ISA deviation of
    fuel totals without temperature. random_inputs takes its range from the model
    coverage; the union keeps it None."""
    blocks, windows, _ = syn_prepared
    tr, wtr = blocks[blocks.split == "train"], windows[windows.split == "train"]
    box = data_coverage(tr, wtr, 122.6)
    lv = box["phases"]["level"]
    mach, alt, mass = (sum(lv[k]) / 2 for k in ("mach", "alt_ft", "mass_kg"))
    hot = level_x(mach, alt, mass, dT=lv["dT_isa_k"][1] + 10.0)
    assert not _in_data(box, hot)[0]
    for p in ("all", "level"):
        box["phases"][p]["dT_isa_k"] = None
    assert _in_data(box, hot)[0]
    reg = model_region(aircraft("a320"))
    with pytest.raises(ValueError, match="dT_isa_k"):
        random_inputs(box, 10, phase="level")
    x = random_inputs(box, 500, seed=2, phase="level", fill=reg)
    dT = input_states(x)["dT_isa_k"]
    assert dT.min() < -10 and dT.max() > 20  # the ISA range of the model coverage
    full = data_coverage(tr, wtr, 122.6)
    assert union_data(full, box)["phases"]["level"]["dT_isa_k"] is None
    assert union_data(full, full)["phases"]["level"]["dT_isa_k"] is not None
    # a box of fuel totals is not joined
    box["runs"] = 100
    with pytest.raises(ValueError, match="fuel totals"):
        union_data(full, box)


def test_model_region_is_the_collocation_region():
    """model_region gives the region of the collocation states
    (neuralfuel.losses.envelope), with sin_gamma and acc_in each in the eps range;
    for the OSINT tier eps from eps_powered and no descent (min_vs_fpm)."""
    from neuralfuel.losses import LossConfig, envelope
    from neuralfuel.prep import PrepConfig

    ac = aircraft("a320")
    lc = LossConfig(mach_min=0.5, min_cas_kt=190.0, dT_isa=(-10.0, 20.0))
    e = envelope(ac, lc)
    r = model_region(ac, lc)
    assert r == {
        "mach": list(e.mach),
        "cas_kt": list(e.cas_kt),
        "alt_ft": list(e.alt_ft),
        "mass_kg": list(e.mass_kg),
        "dT_isa_k": list(e.dT_isa),
        "eps": list(e.eps),
        "sin_gamma": list(e.eps),  # the eps range holds 0
        "acc_in": list(e.eps),
        "min_vs_fpm": None,
    }
    assert r["mach"] == [0.5, ac.mmo] and r["alt_ft"] == [10000.0, ac.alt_ft[1]]
    ro = model_region(ac, lc, "osint")
    assert ro["eps"] == [lc.eps_powered, e.eps[1]]
    assert ro["min_vs_fpm"] == -PrepConfig().level_fpm
    assert {k: v for k, v in ro.items() if k not in ("eps", "min_vs_fpm")} == {
        k: v for k, v in r.items() if k not in ("eps", "min_vs_fpm")
    }
    # the collocation states are inside the model coverage
    from neuralfuel.losses import sample_collocation, still_air_inputs

    p = sample_collocation(2000, torch.Generator().manual_seed(0), "cpu", e)
    assert _in_model(r, still_air_inputs(p.numpy().astype(float))).all()


def test_coverage_problems(trained):
    model, _ = trained
    cov = model.coverage
    assert coverage_problems(cov) == []
    bad = {**cov, "format": "neuralfuel-envelope-1"}
    assert any("format" in p for p in coverage_problems(bad))
    bad = {**cov, "model": {**cov["model"], "eps": [0.1, -0.1]}}
    assert any("model coverage" in p for p in coverage_problems(bad))
    assert coverage_problems({**cov, "data": None}) == []


def test_casadi_guard_samples_opposing_split(tmp_path):
    """The network takes sin_gamma and acc_in as separate inputs. The model coverage
    bounds each of them, and the overflow guard of export --casadi samples states
    with sin_gamma and acc_in of opposite sign: a network whose pre-activation grows
    with acc_in - sin_gamma passes at still-air states but is refused."""
    from neuralfuel.inference import (
        MAX_PREACTIVATION,
        guard_inputs,
        max_preactivation,
    )

    reg = model_region(aircraft("a320"))
    sd = np.array([1.0, 1.0, 1.0, 0.01, 0.01])
    net = FuelFlowNet(np.zeros(5), sd, 7.0, 0.01, hidden=1, layers=1)
    with torch.no_grad():
        net.net[0].weight.copy_(torch.tensor([[0.0, 0.0, 0.0, -7.0, 7.0]]))
        net.net[0].bias.zero_()
        net.net[2].weight.fill_(1.0)
        net.net[2].bias.zero_()
    net.coverage = make_coverage(None, "training data", reg)
    still = random_model_inputs(reg, 4096, 0)
    assert max_preactivation(net, still) < MAX_PREACTIVATION  # the old guard passed
    x = guard_inputs(reg, 4096, 0)
    assert (x[:, 3] * x[:, 4] < -1e-3).any()  # opposing nonzero values
    assert max_preactivation(net, x) > 88.8  # exp overflows in float32
    with pytest.raises(ValueError, match="overflow in float32"):
        export_onnx(net, tmp_path / "m.onnx", casadi=True, n_check=16)
    assert not (tmp_path / "m.onnx").exists()
    # the opposing split is inside the model coverage; beyond the range of one part
    # the state is outside, also at eps = 0
    s = level_x(0.78, 30000.0, 60000.0, sg=reg["sin_gamma"][0], acc=reg["acc_in"][1])
    assert coverage_of(net.coverage, s)[0] == "model"
    s = level_x(0.78, 30000.0, 60000.0, sg=-0.1, acc=0.1)
    assert coverage_of(net.coverage, s)[0] == "outside"


def test_osint_tier_model_coverage_has_no_descent():
    """The model coverage of an OSINT-tier model has no state with a vertical speed
    below -level_fpm (no descent), also at eps = 0 (an accelerating descent); the
    recorder tier has no such limit. The samplers keep the limit."""
    ac = aircraft("a320")
    rec, osint = model_region(ac), model_region(ac, tier="osint")
    tas_fpm = 0.78 * atmos.sound_speed(atmos.isa_temperature(30000.0)) / 0.3048 * 60
    sg = -1366.0 / tas_fpm
    x = level_x(0.78, 30000.0, 60000.0, sg=sg, acc=-sg)
    assert input_states(x)["eps"][0] == pytest.approx(0.0, abs=1e-12)
    assert coverage_of(make_coverage(None, "training data", rec), x)[0] == "model"
    assert coverage_of(make_coverage(None, "fuel totals", osint), x)[0] == "outside"
    level = level_x(0.78, 30000.0, 60000.0, sg=-280.0 / tas_fpm, acc=0.002)
    assert coverage_of(make_coverage(None, "fuel totals", osint), level)[0] == "model"
    for still_air in (True, False):
        s = input_states(random_model_inputs(osint, 2000, 1, still_air=still_air))
        assert s["vs_fpm"].min() >= -300.0
    bad = {**osint, "min_vs_fpm": "x"}
    assert any(
        "min_vs_fpm" in p
        for p in coverage_problems(make_coverage(None, "fuel totals", bad))
    )


def test_osint_tier_eps_is_inside_the_constraint_range():
    """The OSINT-tier eps range is the part of the constraint eps range from
    eps_powered up; an eps range without a powered state is refused."""
    from neuralfuel.losses import LossConfig

    ac = aircraft("a320")
    r = model_region(ac, LossConfig(eps=(0.01, 0.04)), "osint")
    assert r["eps"] == [0.01, 0.04]
    assert r["sin_gamma"] == r["acc_in"] == [0.0, 0.04]  # extended to 0
    x = random_model_inputs(r, 500, 0)
    assert x[:, 3].min() >= 0.01 and x[:, 3].max() <= 0.04
    with pytest.raises(ValueError, match="no powered state"):
        model_region(ac, LossConfig(eps=(-0.08, -0.01)), "osint")


def test_data_problems_types_and_nonfinite_states(trained):
    """data_problems refuses boolean counts, invalid quantiles and a NaN cruise cap;
    a state with a non-finite input is 'outside', also where a range is None."""
    model, _ = trained
    cov = model.coverage
    box = cov["data"]
    assert coverage_problems(cov) == []
    for path, value, match in (
        (("phases", "level", "blocks"), True, "blocks must be an integer"),
        (("cruise", "windows"), False, "windows must be an integer"),
        (("quantiles",), [0.99, 0.01], "quantiles"),
        (("quantiles",), [0.0, 1.5], "quantiles"),
        (("cruise", "max_wd_t"), float("nan"), "max_wd_t"),
        (("cruise", "max_cl"), -1.0, "max_cl"),
        (("phase_rule", "level_fpm"), float("nan"), "phase_rule"),
        (("runs",), True, "runs"),
        (("share_with_temperature",), 2.0, "share_with_temperature"),
    ):
        b = json.loads(json.dumps(box))
        d = b
        for k in path[:-1]:
            d = d[k]
        d[path[-1]] = value
        problems = coverage_problems({**cov, "data": b})
        assert any(match in p for p in problems), (path, problems)
    # NaN temperature with no ISA limit: outside, not 'data'
    b = json.loads(json.dumps(box))
    for p in ("all", "level"):
        b["phases"][p]["dT_isa_k"] = None
    lv = b["phases"]["level"]
    mach, alt, mass = (sum(lv[k]) / 2 for k in ("mach", "alt_ft", "mass_kg"))
    x = np.concatenate([level_x(mach, alt, mass), level_x(mach, alt, mass)])
    x[1, 5] = np.nan
    c = {**cov, "data": b}
    assert list(coverage_of(c, x)) == ["data", "outside"]
    x[1, 5] = np.inf
    assert coverage_of(c, x)[1] == "outside"


def test_random_inputs_phases_and_union_without_level_altitude(syn_prepared):
    """random_inputs refuses a phase without blocks and draws only states of an
    explicit phase; a level range without an altitude range can hold cruise, so a
    union with it keeps no cruise cap."""
    blocks, windows, _ = syn_prepared
    tr, wtr = blocks[blocks.split == "train"], windows[windows.split == "train"]
    lv = data_coverage(tr[tr.phase == "level"], wtr, 122.6)
    with pytest.raises(ValueError, match="no blocks of the phase 'climb'"):
        random_inputs(lv, 10, phase="climb", fill=model_region(aircraft("a320")))
    full = data_coverage(tr, wtr, 122.6)
    x = random_inputs(full, 300, seed=1, phase="climb")
    s = input_states(x)
    assert (s["vs_fpm"] > full["phase_rule"]["level_fpm"]).all()
    # a box with level blocks without an altitude range and no cruise caps
    free = json.loads(json.dumps(full))
    for p in ("all", "level"):
        free["phases"][p]["alt_ft"] = None
    free["cruise"] = {**free["cruise"], "max_wd_t": None, "max_cl": None}
    u = union_data(data_coverage(tr[tr.cruise], wtr, 122.6), free)
    assert u["cruise"]["max_wd_t"] is None and u["cruise"]["max_cl"] is None
    heavy = level_x(0.78, 39000.0, 78000.0)  # beyond the cruise caps of the data
    assert _in_data(free, heavy)[0] == _in_data(u, heavy)[0]


def test_in_model_coverage_ignores_the_data_coverage(trained, syn_prepared):
    """in_model_coverage: a state with the code 'data' below 10,000 ft is outside
    the model coverage (the bounds of a search)."""
    from neuralfuel.support import in_model_coverage

    blocks, _, _ = syn_prepared
    model, _ = trained
    cov = model.coverage
    tr = blocks[blocks.split == "train"]
    low = tr[(tr.alt_ft < 10000) & (tr.phase == "climb")][FEATURES].to_numpy()
    low = low[coverage_of(cov, low) == "data"]
    assert len(low) and not in_model_coverage(cov, low).any()
    x = random_model_inputs(cov["model"], 200, 0)
    assert in_model_coverage(cov, x).all()


def _fuel_totals_box():
    """A data coverage of fuel totals as in the shipped OSINT-tier models: level
    flight only, no range of sin_gamma and acc_in, and a Mach range above the MMO of
    the A320 (0.82)."""
    none = dict.fromkeys(DATA_VARS)
    level = {
        "blocks": 3000,
        **none,
        "mach": [0.75, 0.84],
        "alt_ft": [31000.0, 39000.0],
        "mass_kg": [60000.0, 73000.0],
        "wd_t": [200.0, 400.0],
        "dT_isa_k": [-3.0, 14.0],
    }
    return {
        "quantiles": [0.01, 0.99],
        "phase_rule": {"level_fpm": 300.0, "cruise_alt_ft": 25000.0},
        "phases": {
            "all": dict(level),
            "climb": {"blocks": 0, **none},
            "level": dict(level),
            "descent": {"blocks": 0, **none},
        },
        "cruise": {"windows": 3000, "max_wd_t": 400.0, "max_cl": None},
        "wing_area_m2": 122.6,
        "runs": 3000,
        "share_with_temperature": 0.9,
    }


def test_fuel_totals_data_needs_the_model_coverage(trained):
    """For the data source 'fuel totals' a state is 'data' only if it is also inside
    the model coverage: a level state with a large acc_in, with opposing sin_gamma
    and acc_in beyond the eps range, or with a Mach above the MMO is 'outside'. A
    normal cruise state is 'data'. For 'training data' the same box keeps its
    precedence."""
    ac = aircraft("a320")
    box = _fuel_totals_box()
    osint = make_coverage(box, "fuel totals", model_region(ac, tier="osint"))
    assert coverage_problems(osint) == []
    reg = osint["model"]
    tas_fpm = 0.78 * atmos.sound_speed(atmos.isa_temperature(35000.0)) / 0.3048 * 60
    sg = 250.0 / tas_fpm  # level flight: below level_fpm
    states = {
        "large acc_in": level_x(0.78, 35000.0, 65000.0, 5.0, 0.0, 0.1),
        "opposing": level_x(0.78, 35000.0, 65000.0, 5.0, sg, -sg - 0.01),
        "above MMO": level_x(0.83, 35000.0, 65000.0, 5.0),
    }
    assert reg["acc_in"][1] < 0.1 and -0.01 < reg["eps"][0]
    assert reg["mach"][1] < 0.83
    x = np.concatenate(list(states.values()))
    assert _in_data(box, x).all()  # all inside the box of the level phase
    assert not _in_model(reg, x).any()
    assert list(coverage_of(osint, x)) == ["outside"] * 3
    cruise = level_x(0.78, 35000.0, 65000.0, 5.0, sg, 0.002)
    assert coverage_of(osint, cruise)[0] == "data"
    # a state inside the model coverage only stays 'model'
    climb = level_x(0.6, 20000.0, 65000.0, 0.0, 0.03)
    assert coverage_of(osint, climb)[0] == "model"
    # the recorder rule is unchanged: the data coverage takes precedence
    rec_box = {
        k: v for k, v in box.items() if k not in ("runs", "share_with_temperature")
    }
    rec = make_coverage(rec_box, "training data", model_region(ac))
    assert list(coverage_of(rec, x)) == ["data"] * 3
    assert coverage_of(rec, cruise)[0] == "data"
    # predict gives the same codes
    net = copy.deepcopy(trained[0])
    net.coverage = osint
    assert list(predict(net, x, coverage=True)[1]) == ["outside"] * 3
