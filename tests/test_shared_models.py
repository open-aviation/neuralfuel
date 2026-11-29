"""The shared models in models/<type code>/: each .pt loads, has the hash of its
record (.run.json for a model trained directly, .merge.json for a merged model), lies
in the folder of its aircraft type, has a valid coverage and agrees with its .onnx
file."""

import copy
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

from neuralfuel.aggregate import average, merge_record_path, save_merged
from neuralfuel.greybox import DEVIATION_SEED
from neuralfuel.inference import export_onnx, onnx_metadata
from neuralfuel.losses import model_loss_config
from neuralfuel.model import load, state_hash
from neuralfuel.privacy import find_identifiers
from neuralfuel.quality import INFO_STATES
from neuralfuel.support import (
    _in_data_coverage,
    coverage_problems,
    model_region,
    random_inputs,
    random_model_inputs,
)

MODELS = sorted((Path(__file__).parent.parent / "models").glob("*/*.pt"))


def record(path):
    """The record of a shared model: <name>.run.json or <name>.merge.json."""
    for f in (path.with_suffix(".run.json"), merge_record_path(path)):
        if f.exists():
            return json.loads(f.read_text())
    raise AssertionError(f"{path.name}: no .run.json and no .merge.json")


def check_shared(path):
    model = load(path)
    assert path.parent.name == model.aircraft.type.lower()
    assert path.stem.startswith(f"nf-{path.parent.name}")
    assert record(path)["weights_sha256"] == state_hash(model)
    cov = model.coverage
    x = np.concatenate(
        [
            random_inputs(cov["data"], 250, seed=0, fill=cov["model"]),
            random_model_inputs(cov["model"], 250, seed=0),
        ]
    ).astype(np.float32)
    with torch.no_grad():
        y = model(torch.from_numpy(x)).numpy()
    sess = ort.InferenceSession(str(path.with_suffix(".onnx")))
    (y_onnx,) = sess.run(None, {sess.get_inputs()[0].name: x})
    assert np.abs(y_onnx.reshape(-1) - y).max() < 1e-4  # ln fuel flow
    assert onnx_metadata(path.with_suffix(".onnx"))["coverage"] == cov


def test_shared_models_exist():
    assert MODELS


@pytest.mark.parametrize("path", MODELS, ids=lambda p: p.stem)
def test_shared_model(path):
    check_shared(path)


@pytest.mark.parametrize("path", MODELS, ids=lambda p: p.stem)
def test_shared_model_coverage(path):
    """Each shipped model file has a valid coverage: a recorder model the data
    coverage of its training data, an OSINT-tier model that of the fuel totals of its
    level (cruise only: no climb and no descent), and the model coverage of its
    aircraft and constraint settings. The run record holds the same coverage, the
    declared region and, for the OSINT tier, the box of the assumed operation."""
    model = load(path)
    cov = model.coverage
    assert coverage_problems(cov) == []
    assert cov["model"] == model_region(
        model.aircraft, model_loss_config(model), model.tier
    )
    rec = record(path)
    assert rec["coverage"] == cov and "envelope" not in rec
    assert rec["local_data_coverage"] == cov["data"]
    assert not find_identifiers(cov)
    if model.tier == "recorder":
        assert cov["data_source"] == "training data"
        assert cov["data"]["phases"]["climb"]["blocks"] > 0
        assert "distil_operation" not in rec
        return
    assert cov["data_source"] == "fuel totals"
    data = cov["data"]
    assert data["runs"] >= 1 and 0 <= data["share_with_temperature"] <= 1
    for p in ("climb", "descent"):
        assert data["phases"][p]["blocks"] == 0
        assert data["phases"][p]["mach"] is None
    lv = data["phases"]["level"]
    assert lv["blocks"] == data["runs"] and lv["sin_gamma"] is None
    assert (lv["dT_isa_k"] is not None) == (data["share_with_temperature"] >= 0.2)
    # the published bounds are rounded outward
    for k, step in (("mach", 0.005), ("alt_ft", 500.0), ("mass_kg", 1000.0)):
        for v in lv[k]:
            assert abs(v / step - round(v / step)) < 1e-6, (k, v)
    assert rec["distil_operation"]["phases"]["climb"]["blocks"] > 0


CHECKS = sorted(
    p.with_suffix("").with_suffix(".pt")
    for p in MODELS[0].parents[1].glob("*/*.check.json")
)


@pytest.mark.parametrize("path", CHECKS, ids=lambda p: p.stem)
def test_shared_check_record_states(path):
    """The stored check record of a model of a new type belongs to the model, and the
    number of states of its report-only rows over the data coverage is that of the
    current rule of the code 'data' (neuralfuel.support.coverage_of)."""
    model = load(path)
    chk = json.loads(path.with_suffix(".check.json").read_text())
    assert chk["weights_sha256"] == state_hash(model)
    cov = model.coverage
    x = random_inputs(cov["data"], INFO_STATES, DEVIATION_SEED, "all", cov["model"])
    n = int(_in_data_coverage(cov, x).sum())
    rows = {r["check"]: r for r in chk["checks"]}
    for k in ("teacher_mean_data", "teacher_p99_data"):
        assert rows[k]["note"] == f"{n} states inside the data coverage", k


def test_merged_release_layout(tmp_path):
    """A merged model is published with its .merge.json and without .run.json."""
    base = load(MODELS[0].parents[1] / "a320" / "nf-a320-cfm56_5b.pt")
    kid = copy.deepcopy(base)
    with torch.no_grad():
        kid.net[-1].bias.add_(1e-4)
    merged, rec = average(base, [kid], [base.coverage["data"]])
    assert merged.coverage["model"] == base.coverage["model"]
    folder = tmp_path / base.aircraft.type
    folder.mkdir()
    path = folder / "nf-a320-merged.pt"
    save_merged(merged, rec, path)
    export_onnx(merged, path.with_suffix(".onnx"), n_check=10)
    check_shared(path)
    merge_record_path(path).unlink()
    with pytest.raises(AssertionError, match="no .run.json"):
        check_shared(path)
