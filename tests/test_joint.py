"""Retained structured OSINT weights in the shared catalogue."""

from pathlib import Path

import numpy as np
import pytest
import torch

from neuralfuel.inference import casadi_function, export_onnx
from neuralfuel.joint import JointFuelFlowNet
from neuralfuel.model import load, save


def test_joint_catalogue_has_one_size_per_configuration():
    models = Path(__file__).parents[1] / "models"
    paths = sorted(models.glob("*/*-osint.pt"))
    assert len(paths) == 20 and len({p.parent for p in paths}) == 16
    assert not list(models.glob("*/*-osint-xs.*"))
    for path in paths:
        m = load(path)
        assert isinstance(m, JointFuelFlowNet)
        assert m.size == "standard"
        with pytest.raises(ValueError, match="size 'xs'"):
            load(
                m.aircraft.type,
                tier="osint",
                engine=m.aircraft.engine,
                size="xs",
                models=models,
            )


def test_joint_energy_and_roundtrip(tmp_path):
    m = load("a320", tier="osint", engine="cfm56_5b")
    x = torch.tensor(
        [[0.78, -1.2, 11.05, e, 0.0, -0.25] for e in (-0.1, -0.03, 0.0, 0.03)]
    )
    with torch.no_grad():
        log_flow = m(x)
        assert torch.all(log_flow.diff() > 0)
        assert torch.equal(log_flow, m(x[:, [0, 1, 2, 4, 3, 5]]))
        path = tmp_path / "joint.pt"
        save(m, path)
        assert torch.equal(load(path)(x), log_flow)


def test_joint_symbolic_export_in_steep_descent(tmp_path):
    pytest.importorskip("casadi")
    m = load("b738", tier="osint").double()
    x = np.array(
        [[0.74, -1.1, 11.1, e, 0.0, -0.2] for e in (-0.16, -0.055, 0.0, 0.045)]
    )
    path = tmp_path / "joint.onnx"
    out = export_onnx(m, path, casadi=True, n_check=8)
    assert out["max_rel_diff_ff"] < 1e-4
    f = casadi_function(path)
    symbolic = [float(f(row[None, :])) for row in x]
    with torch.no_grad():
        expected = m.double()(torch.tensor(x)).numpy()
    np.testing.assert_allclose(symbolic, expected, rtol=0.0, atol=2e-6)
