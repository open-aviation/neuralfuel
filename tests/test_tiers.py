"""Model tiers (recorder, osint), the accuracy statement and the lookup of a model by
its type designator in the models folder. The OSINT-tier models here are synthetic
copies of the shared A320 recorder model with other metadata."""

import copy
import json
import warnings
from argparse import Namespace
from pathlib import Path

import pytest
import torch
from conftest import run_cli, write_prep

import neuralfuel.model
from neuralfuel import OsintTierWarning
from neuralfuel.cli import InputError, release_tier
from neuralfuel.inference import export_onnx, onnx_metadata
from neuralfuel.model import (
    MODELS_ENV,
    list_models,
    load,
    models_dir,
    osint_tier_warning,
    read_info,
    save,
    state_hash,
)

ROOT = Path(__file__).parent.parent
SHARED = ROOT / "models" / "a320"
OSINT = {
    "cruise_fuel_error_pct": 3.0,
    "systematic_uncertainty_pct": 1.5,
    "valid_phases": ["climb", "cruise"],
}


@pytest.fixture(scope="module")
def base():
    return load(SHARED / "nf-a320-cfm56_5b.pt")


@pytest.fixture(scope="module")
def custom(base):
    return neuralfuel.model.FuelFlowNet(
        [0] * 5, [1] * 5, 0, 1, hidden=16, aircraft=base.aircraft
    )


def write(base, folder, name, engine="cfm56_5b", tier="recorder", accuracy=None):
    """A copy of base with the given engine family and tier as folder/name.pt."""
    m = copy.deepcopy(base)
    m.aircraft.engine = engine
    m.tier, m.accuracy = tier, accuracy
    folder.mkdir(parents=True, exist_ok=True)
    save(m, folder / f"{name}.pt")
    return folder / f"{name}.pt"


def test_shared_files_are_recorder():
    paths = sorted(p for p in SHARED.glob("*.pt") if read_info(p)["tier"] == "recorder")
    assert [p.name for p in paths] == ["nf-a320-cfm56_5b.pt"]
    for p in paths:
        assert torch.load(p, weights_only=True)["tier"] == "recorder"
        m = load(p)
        assert m.tier == "recorder" and m.accuracy is None
        assert read_info(p)["tier"] == "recorder"


def test_load_by_path_checks_arguments():
    p = SHARED / "nf-a320-cfm56_5b.pt"
    m = load(p, tier="recorder", engine="CFM56_5B", size="standard")
    assert m.size == "standard"
    assert load(str(p)).size == "standard"
    for kw in ({"tier": "osint"}, {"engine": "v2500"}, {"size": "custom"}):
        with pytest.raises(ValueError, match=next(iter(kw))):
            load(p, **kw)
    with pytest.raises(FileNotFoundError, match="not found"):
        load(SHARED / "missing.pt")


def test_load_by_type(monkeypatch, tmp_path):
    m = load("A320", models=ROOT / "models")
    assert m.size == "standard" and m.aircraft.type == "a320"
    assert state_hash(m) == state_hash(load(SHARED / "nf-a320-cfm56_5b.pt"))
    monkeypatch.delenv(MODELS_ENV, raising=False)
    monkeypatch.chdir(tmp_path)  # the default folder does not depend on the cwd
    assert load("a320").size == "standard"
    monkeypatch.setenv(MODELS_ENV, str(tmp_path / "nothing"))  # the variable first
    with pytest.raises(FileNotFoundError, match=MODELS_ENV):
        load("a320")


def test_models_dir_order(monkeypatch, tmp_path):
    monkeypatch.delenv(MODELS_ENV, raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "models").mkdir()  # a folder in the cwd is not used
    # the shared models of the package, else of the repository of the source
    packaged = Path(neuralfuel.model.__file__).parent / "models"
    default = packaged if packaged.is_dir() else ROOT / "models"
    assert models_dir() == default and default.resolve() != tmp_path / "models"
    assert {i["type"] for i in list_models()} >= {"a320", "b738"}
    monkeypatch.setenv(MODELS_ENV, str(tmp_path / "env"))  # the variable
    assert models_dir() == tmp_path / "env"
    assert models_dir(tmp_path / "arg") == tmp_path / "arg"  # the argument first
    assert models_dir(str(tmp_path / "arg")) == tmp_path / "arg"


def test_missing_models_folder(monkeypatch, tmp_path):
    monkeypatch.setenv(MODELS_ENV, str(tmp_path / "models"))
    with pytest.raises(FileNotFoundError, match=MODELS_ENV):
        load("a320")
    with pytest.raises(FileNotFoundError, match="no models folder"):
        list_models()
    (tmp_path / "models" / "a320").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="no model of type A321"):
        load("a321")


def test_default_tier_prefers_recorder(base, tmp_path):
    d = tmp_path / "models" / "a320"
    rec = write(base, d, "nf-a320-cfm56_5b")
    write(base, d, "nf-a320-cfm56_5b-osint", tier="osint", accuracy=OSINT)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = load("a320", size="standard", models=tmp_path / "models")
    assert m.tier == "recorder" and read_info(rec)["tier"] == "recorder"
    m = load("a320", tier="osint", size="standard", models=tmp_path / "models")
    assert m.tier == "osint" and m.accuracy == OSINT


def test_acropole_student_requires_explicit_selection(tmp_path):
    model = neuralfuel.model.FuelFlowNet(
        [0] * 5, [1] * 5, 0.0, 1.0, hidden=96, layers=1
    )
    model.aircraft = load(SHARED / "nf-a320-cfm56_5b.pt").aircraft
    model.tier = "acropole"
    folder = tmp_path / "a320"
    folder.mkdir()
    path = folder / "nf-a320-acropole.pt"
    save(model, path)
    assert load(path).tier == "acropole"
    assert load("A320", tier="acropole", models=tmp_path).size == "custom"
    with pytest.raises(ValueError, match="give tier='acropole'"):
        load("A320", models=tmp_path)


def test_only_osint_tier_warns_once(base, tmp_path):
    d = tmp_path / "models" / "a320"
    write(base, d, "nf-a320-cfm56_5b-osint", tier="osint", accuracy=OSINT)
    models = tmp_path / "models"
    with pytest.warns(OsintTierWarning) as w:
        m = load("a320", size="standard", models=models)
    assert m.tier == "osint" and len(w) == 1
    text = str(w[0].message)
    assert "using the OSINT-tier model" in text
    assert "cruise fuel error 3 %" in text
    assert "systematic uncertainty 1.5 %" in text
    assert "valid phases: climb, cruise; not valid: descent" in text
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # once per model
        load("a320", size="standard", models=models)
    # an explicit OSINT tier, in a new folder, gives no warning
    d2 = tmp_path / "other" / "a320"
    write(base, d2, "nf-a320-cfm56_5b-osint", tier="osint", accuracy=OSINT)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load("a320", tier="osint", size="standard", models=tmp_path / "other")
    with pytest.raises(ValueError, match="no A320 model of tier 'recorder'"):
        load("a320", tier="recorder", size="standard", models=models)


def test_warning_as_error_raises_at_each_load(base, tmp_path, monkeypatch):
    """With the OsintTierWarning turned into an error, each implicit load raises: the
    file is marked as warned only after the warning returns."""
    import neuralfuel.model as nfm

    monkeypatch.setattr(nfm, "_WARNED", set())
    d = tmp_path / "models" / "a320"
    write(base, d, "nf-a320-cfm56_5b-osint", tier="osint", accuracy=OSINT)
    models = tmp_path / "models"
    with warnings.catch_warnings():
        warnings.simplefilter("error", OsintTierWarning)
        for _ in range(2):
            with pytest.raises(OsintTierWarning):
                load("a320", size="standard", models=models)
    with pytest.warns(OsintTierWarning):  # not yet warned
        load("a320", size="standard", models=models)


def test_engine_families_counted_per_size(custom, tmp_path):
    """The engine family is counted among the models of the chosen size: a standard
    CFM56-5B and a custom V2500 recorder model are not ambiguous."""
    d = tmp_path / "models" / "a320"
    write(custom, d, "custom", engine="v2500")
    save(load(SHARED / "nf-a320-cfm56_5b.pt"), d / "std.pt")
    models = tmp_path / "models"
    m = load("a320", size="custom", models=models)
    assert (m.aircraft.engine, m.size) == ("v2500", "custom")
    m = load("a320", models=models)
    assert (m.aircraft.engine, m.size) == ("cfm56_5b", "standard")
    with pytest.raises(ValueError, match="size 'custom'.*engine 'cfm56_5b'"):
        load("a320", engine="cfm56_5b", size="custom", models=models)


def test_warning_without_systematic_uncertainty():
    info = {
        "type": "a320",
        "engine": "",
        "path": "nf-a320-osint.pt",
        "accuracy": {
            **OSINT,
            "systematic_uncertainty_pct": None,
            "valid_phases": ["cruise"],
        },
    }
    text = osint_tier_warning(info)
    assert (
        "systematic uncertainty not given" in text
        and "not valid: climb, descent" in text
    )


def test_missing_and_ambiguous_choices(base, tmp_path):
    d = tmp_path / "models" / "a320"
    write(base, d, "nf-a320-cfm56_5b")
    write(base, d, "nf-a320-v2500", engine="v2500")
    models = tmp_path / "models"
    with pytest.raises(ValueError, match="several engine families") as e:
        load("a320", size="standard", models=models)
    assert "cfm56_5b recorder standard" in str(e.value) and "v2500" in str(e.value)
    assert load(
        "a320", engine="v2500", size="standard", models=models
    ).aircraft.engine == ("v2500")
    with pytest.raises(ValueError, match="tier 'osint' with engine 'v2500'.*cfm56_5b"):
        load("a320", tier="osint", engine="v2500", models=models)
    with pytest.raises(ValueError, match="engine 'pw1100g'"):
        load("a320", engine="pw1100g", models=models)
    with pytest.raises(ValueError, match="size 'custom'.*engine 'v2500'"):
        load("a320", engine="v2500", size="custom", models=models)
    with pytest.raises(ValueError, match="tier must be one of"):
        load("a320", tier="best", models=models)
    write(base, d, "copy", engine="v2500")  # the metadata counts, not the name
    with pytest.raises(ValueError, match="several model files"):
        load("a320", engine="v2500", size="standard", models=models)


def test_all_engines_model_is_main_model(base, tmp_path, monkeypatch):
    """With several engine families in the chosen tier, load without engine takes
    the model for all engines; the recorder tier keeps its precedence."""
    import neuralfuel.model as nfm

    monkeypatch.setattr(nfm, "_WARNED", set())
    d = tmp_path / "models" / "a320"
    models = tmp_path / "models"
    kw = dict(tier="osint", accuracy=OSINT)
    write(base, d, "nf-a320-cfm56_5b-osint", **kw)
    write(base, d, "nf-a320-v2500-osint", engine="v2500", **kw)
    with pytest.raises(ValueError, match="several engine families"):
        load("a320", size="standard", models=models)
    write(base, d, "nf-a320-osint", engine="", **kw)
    with pytest.warns(OsintTierWarning, match=r"A320 \(nf-a320-osint.pt\)"):
        m = load("a320", size="standard", models=models)
    assert (m.tier, m.aircraft.engine or "") == ("osint", "")
    assert nfm.find("a320", size="standard", models=models)["engine"] == ""
    m = load("a320", tier="osint", engine="v2500", size="standard", models=models)
    assert m.aircraft.engine == "v2500"
    m = load("a320", tier="osint", engine="", size="standard", models=models)
    assert (m.aircraft.engine or "") == ""
    write(base, d, "nf-a320-cfm56_5b")  # a recorder model of one family
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = load("a320", size="standard", models=models)
    assert (m.tier, m.aircraft.engine) == ("recorder", "cfm56_5b")
    m = load("a320", tier="osint", size="standard", models=models)
    assert (m.tier, m.aircraft.engine or "") == ("osint", "")


def test_list_models_and_cli(base, tmp_path, capsys):
    d = tmp_path / "models" / "a320"
    write(base, d, "nf-a320-cfm56_5b")
    write(base, d, "nf-a320-cfm56_5b-osint", tier="osint", accuracy=OSINT)
    infos = list_models(tmp_path / "models")
    assert [(i["type"], i["engine"], i["tier"], i["size"]) for i in infos] == [
        ("a320", "cfm56_5b", "recorder", "standard"),
        ("a320", "cfm56_5b", "osint", "standard"),
    ]
    assert infos[1]["accuracy"] == OSINT
    assert list_models(tmp_path / "models", "A321") == []
    code, out = run_cli(capsys, "models", "a320", "--dir", str(tmp_path / "models"))
    assert code == 0 and [i["tier"] for i in out["models"]] == ["recorder", "osint"]
    code, out = run_cli(capsys, "models", "--dir", str(tmp_path / "none"))
    assert code == 2 and "no models folder" in out["error"]


def test_cli_model_by_type(base, custom, tmp_path, capsys, monkeypatch):
    d = tmp_path / "models" / "a320"
    write(custom, d, "custom", tier="osint", accuracy=OSINT)
    monkeypatch.setenv(MODELS_ENV, str(tmp_path / "models"))
    code, out = run_cli(
        capsys, "export", "--model", "a320", "--out", str(tmp_path / "m.onnx")
    )
    assert code == 2 and "size 'standard'" in out["error"]
    write(base, d, "nf-a320-cfm56_5b-osint", tier="osint", accuracy=OSINT)
    with pytest.warns(OsintTierWarning):
        code, out = run_cli(
            capsys, "export", "--model", "a320", "--out", str(tmp_path / "m.onnx")
        )
    assert code == 0 and onnx_metadata(tmp_path / "m.onnx")["tier"] == "osint"


def test_metadata_round_trip(base, tmp_path):
    p = write(base, tmp_path, "m", tier="osint", accuracy=OSINT)
    m = load(p)
    assert (m.tier, m.accuracy) == ("osint", OSINT)
    export_onnx(m, tmp_path / "m.onnx", n_check=10)
    meta = onnx_metadata(tmp_path / "m.onnx")
    assert meta["tier"] == "osint" and meta["accuracy"] == OSINT
    assert meta["aircraft"]["engine"] == "cfm56_5b" and meta["coverage"] is not None
    # a recorder model without an accuracy statement
    export_onnx(base, tmp_path / "r.onnx", n_check=10)
    meta = onnx_metadata(tmp_path / "r.onnx")
    assert meta["tier"] == "recorder" and meta["accuracy"] is None


@pytest.mark.parametrize(
    ("tier", "accuracy", "match"),
    [
        ("osint", None, "needs an accuracy statement"),
        ("best", None, "tier must be one of"),
        ("recorder", {**OSINT, "cruise_fuel_error_pct": True}, "cruise_fuel_error_pct"),
        (
            "recorder",
            {**OSINT, "cruise_fuel_error_pct": float("nan")},
            "cruise_fuel_error_pct",
        ),
        (
            "osint",
            {**OSINT, "systematic_uncertainty_pct": "2"},
            "systematic_uncertainty_pct",
        ),
        ("osint", {**OSINT, "valid_phases": ["climb", "level"]}, "valid_phases"),
        ("osint", {**OSINT, "valid_phases": []}, "valid_phases"),
        ("osint", {**OSINT, "valid_phases": ["climb", "climb"]}, "valid_phases"),
        ("osint", {**OSINT, "note": "x"}, "keys"),
        ("osint", [3.0], "keys"),
    ],
)
def test_strict_accuracy_types(base, tmp_path, tier, accuracy, match):
    m = copy.deepcopy(base)
    m.tier, m.accuracy = tier, accuracy
    with pytest.raises(ValueError, match=match):
        save(m, tmp_path / "m.pt")
    ck = torch.load(SHARED / "nf-a320-cfm56_5b.pt", weights_only=True)
    torch.save({**ck, "tier": tier, "accuracy": accuracy}, tmp_path / "bad.pt")
    with pytest.raises(ValueError, match=match):
        load(tmp_path / "bad.pt")


def test_release_tier_options():
    def ns(**kw):
        d = {
            "tier": "recorder",
            "cruise_fuel_error_pct": None,
            "systematic_uncertainty_pct": None,
            "valid_phases": None,
        }
        return Namespace(**{**d, **kw})

    assert release_tier(ns()) == (
        "recorder",
        None,
        None,
        ["climb", "cruise", "descent"],
    )
    assert release_tier(
        ns(tier="osint", cruise_fuel_error_pct=3.0, systematic_uncertainty_pct=2.0)
    ) == ("osint", 3.0, 2.0, ["climb", "cruise"])
    assert release_tier(ns(valid_phases="cruise,climb"))[3] == ["climb", "cruise"]
    for kw in (
        {"tier": "osint", "cruise_fuel_error_pct": 3.0},
        {"cruise_fuel_error_pct": -1.0},
        {"systematic_uncertainty_pct": float("inf")},
        {"valid_phases": "climb,level"},
        {"valid_phases": "climb,climb"},
    ):
        with pytest.raises(InputError):
            release_tier(ns(**kw))


def test_run_record_keeps_tier():
    from neuralfuel.privacy import allowed
    from neuralfuel.train import RUN_RECORD

    rec = {"tier": "osint", "accuracy": OSINT}
    assert allowed(rec, RUN_RECORD) == (rec, [])
    bad = {"tier": "best", "accuracy": {**OSINT, "valid_phases": ["taxi"]}}
    out, dropped = allowed(bad, RUN_RECORD)
    assert "$.tier" in dropped and out["accuracy"]["valid_phases"] == [None]
    assert json.loads(json.dumps(out))  # standard JSON


def test_release_osint_tier(capsys, syn_prepared, tmp_path):
    blocks, windows, _ = syn_prepared
    prep = write_prep(tmp_path / "prep", blocks, windows)
    out_dir = tmp_path / "a320"
    args = ("release", str(prep), "--out", str(out_dir))
    fast = ("--steps", "2", "--set", "loss.n_colloc=256", "--device", "cpu")
    code, out = run_cli(capsys, *args, "--tier", "osint", *fast)
    assert code == 2 and "--cruise-fuel-error-pct" in out["error"]
    assert not out_dir.exists()  # refused before the training
    code, out = run_cli(
        capsys,
        *args,
        *(
            "--tier",
            "osint",
            "--cruise-fuel-error-pct",
            "3",
            "--systematic-uncertainty-pct",
            "2",
        ),
        *fast,
    )
    assert code == 0, out
    stem = "nf-a320-osint"
    assert out["models"]["standard"]["name"] == stem
    acc = {
        "cruise_fuel_error_pct": 3.0,
        "systematic_uncertainty_pct": 2.0,
        "valid_phases": ["climb", "cruise"],
    }
    m = load(out_dir / f"{stem}.pt")
    assert (m.tier, m.accuracy) == ("osint", acc)
    rec = json.loads((out_dir / f"{stem}.run.json").read_text())
    rep = json.loads((out_dir / f"{stem}.validation.json").read_text())
    assert (rec["tier"], rec["accuracy"]) == ("osint", acc)
    assert rep["model"]["tier"] == "osint" and rep["model"]["name"] == stem
    assert onnx_metadata(out_dir / f"{stem}.onnx")["accuracy"] == acc
    with pytest.warns(OsintTierWarning, match="error 3 %"):
        assert load("a320", size="standard", models=tmp_path).tier == "osint"


SHIPPED_OSINT = {
    ("a20n", ""),
    ("a20n", "leap_1a"),
    ("a20n", "pw1100g"),
    ("a21n", "pw1100g"),
    ("a319", "cfm56_5b"),
    ("a320", ""),
    ("a320", "cfm56_5b"),
    ("a320", "v2500"),
    ("a321", ""),
    ("a332", ""),
    ("a333", ""),
    ("a359", "trent_xwb"),
    ("b737", "cfm56_7b"),
    ("b738", "cfm56_7b"),
    ("b739", "cfm56_7b"),
    ("b744", ""),
    ("b772", ""),
    ("b77w", "ge90_115b"),
    ("b789", ""),
    ("b78x", ""),
}


def test_shipped_models():
    """The models folder holds the A320 recorder model and the OSINT-tier
    models of SHIPPED_OSINT, each with its accuracy statement and a plausible cruise
    fuel flow (between 20 and 50 kg/h per tonne of mass in the middle of the level
    range of the data coverage)."""
    from neuralfuel import atmos
    from neuralfuel.inference import fuel_flow

    infos = list_models(ROOT / "models")
    rec = [
        (i["type"], i["engine"], i["size"]) for i in infos if i["tier"] == "recorder"
    ]
    assert rec == [("a320", "cfm56_5b", "standard")]
    got = {}
    for i in infos:
        if i["tier"] == "osint":
            got.setdefault((i["type"], i["engine"]), []).append(i)
    assert set(got) == set(SHIPPED_OSINT)
    for key, files in got.items():
        assert [i["size"] for i in files] == ["standard"], key
        for i in files:
            assert i["accuracy"] == {
                "cruise_fuel_error_pct": None,
                "systematic_uncertainty_pct": None,
                "valid_phases": ["climb", "cruise"],
            }, key
            m = load(i["path"])
            lv = m.coverage["data"]["phases"]["level"]
            mach, alt, mass = (sum(lv[k]) / 2 for k in ("mach", "alt_ft", "mass_kg"))
            ff = fuel_flow(m, mach, alt, mass, float(atmos.isa_temperature(alt)))
            assert 20 < float(ff) / mass * 1000 < 50, (i["path"], float(ff))


def test_shipped_lookup(monkeypatch):
    import neuralfuel.model as nfm

    monkeypatch.setattr(nfm, "_WARNED", set())  # warnings of earlier tests
    models = ROOT / "models"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert load("a320", models=models).tier == "recorder"
        m = load("a320", tier="osint", engine="v2500", models=models)
        assert (m.tier, m.aircraft.engine) == ("osint", "v2500")
        m = load("a320", tier="osint", models=models)  # the model for all engines
        assert (m.tier, m.aircraft.engine or "") == ("osint", "")
        m = load("a320", tier="osint", engine="cfm56_5b", models=models)
        assert (m.tier, m.aircraft.engine) == ("osint", "cfm56_5b")
    assert load("b789", tier="osint", models=models).size == "standard"
    # an engine family without a recorder model: its OSINT-tier model, with the warning
    with pytest.warns(OsintTierWarning, match="A320 v2500"):
        m = load("a320", engine="v2500", models=models)
    assert (m.tier, m.aircraft.engine) == ("osint", "v2500")
    with pytest.warns(OsintTierWarning, match=r"A20N \(nf-a20n-osint.pt\)"):
        m = load("a20n", models=models)  # the main model: for all engines
    assert (m.tier, m.aircraft.engine or "") == ("osint", "")
    with pytest.warns(OsintTierWarning):
        m = load("a20n", engine="leap_1a", models=models)
    assert (m.tier, m.aircraft.engine) == ("osint", "leap_1a")
    with pytest.warns(
        OsintTierWarning,
        match=(
            "B744.*cruise fuel error unmeasured.*"
            "systematic uncertainty not given.*not valid: descent"
        ),
    ):
        assert load("b744", models=models).tier == "osint"
