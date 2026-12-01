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
from neuralfuel.inference import export_onnx, onnx_metadata
from neuralfuel.losses import model_loss_config
from neuralfuel.model import load, read_meta, state_hash
from neuralfuel.privacy import find_identifiers
from neuralfuel.quality import NEEDS_BASE
from neuralfuel.support import (
    coverage_of,
    coverage_problems,
    input_states,
    model_region,
    phase_of,
    random_inputs,
    random_model_inputs,
)

CATALOGUE = Path(__file__).parent.parent / "models"
MODELS = sorted(p for p in CATALOGUE.glob("*/*.pt") if not p.stem.endswith("-acropole"))
ACROPOLE_TYPES = ("a320", "a332", "at76", "b738", "crj7", "crjx", "e170", "e190")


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
    check_onnx(path, model, x)


def check_onnx(path, model, x):
    with torch.no_grad():
        y = model(torch.from_numpy(x)).numpy()
    sess = ort.InferenceSession(str(path.with_suffix(".onnx")))
    (y_onnx,) = sess.run(None, {sess.get_inputs()[0].name: x})
    assert np.abs(y_onnx.reshape(-1) - y).max() < 1e-4  # ln fuel flow
    metadata = onnx_metadata(path.with_suffix(".onnx"))
    assert metadata["coverage"] == model.coverage
    assert metadata["tier"] == model.tier


@pytest.mark.parametrize("type_", ACROPOLE_TYPES)
def test_shared_acropole_model(type_):
    path = CATALOGUE / type_ / f"nf-{type_}-acropole.pt"
    model = load(type_, tier="acropole")
    assert model.aircraft.type == type_ and model.tier == "acropole"
    report = json.loads(path.with_suffix(".json").read_text())
    assert report["sampling_envelope"] == model.aircraft.as_dict()
    assert report["teacher_trained_on_type"]
    meta = read_meta(path)
    for field in ("source", "revision", "reference_engine", "onnx_sha256"):
        assert report[field] == meta[field]
    # Compare both exports at the training mean and across the energy inputs.
    x = np.tile([*model.x_mean.tolist(), -0.22], (11, 1)).astype(np.float32)
    x[:, 3] = np.linspace(-0.06, 0.06, len(x))
    check_onnx(path, model, x)


def test_shared_models_exist():
    assert MODELS


@pytest.mark.parametrize("path", MODELS, ids=lambda p: p.stem)
def test_shared_model(path):
    check_shared(path)


@pytest.mark.parametrize("path", MODELS, ids=lambda p: p.stem)
def test_shared_model_coverage(path):
    """Check the provenance, coverage and recorded split counts of every fit."""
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
    assert cov["data_source"] == "ACARS intervals"
    assert model.teacher is None and rec["method"] == "direct ACARS interval burn"
    assert rec["accuracy"] == model.accuracy
    assert rec["regularized_descent"]
    for p, group in (("climb", "climb"), ("level", "cruise"), ("descent", "descent")):
        assert (
            cov["data"]["phases"][p]["blocks"]
            == rec["counts"]["train"][group]["intervals"]
        )
        assert all(
            rec["counts"][fold][group]["aircraft"] > 0
            for fold in ("train", "val", "test")
        )
        assert np.isfinite(rec["heldout"][group]["interval_mape_pct"])
    x = random_inputs(cov["data"], 100, phase="descent", fill=cov["model"])
    assert set(coverage_of(cov, x)) == {"outside"}
    x = random_inputs(cov["data"], 500, fill=cov["model"])
    phases = phase_of(input_states(x)["vs_fpm"])
    assert "level" in phases


CHECKS = [p for p in MODELS if p.stem.endswith("-osint")]


@pytest.mark.parametrize("path", CHECKS, ids=lambda p: p.stem)
def test_shared_check_record_states(path):
    """The exported direct fit passes its physics and numerical checks."""
    chk = json.loads(path.with_suffix(".check.json").read_text())
    assert chk["weights_sha256"] == state_hash(load(path))
    assert chk["ok"] and chk["onnx_max_rel_diff"] < 1e-4
    assert chk["complete"]
    assert {row["check"]: row["reason"] for row in chk["skipped"]} == {
        check: "needs a base model" for check in NEEDS_BASE
    }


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
