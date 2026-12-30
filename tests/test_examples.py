"""Every script in examples/ runs from the repository root and exits with code 0.

An example that needs an optional dependency group is skipped when the group is not
installed. The training examples run with short step counts here.
"""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
EXAMPLES = sorted((ROOT / "examples").glob("[0-9][0-9]_*.py"))

# example: (module of its optional dependency group, extra arguments)
SETTINGS = {
    "05_casadi_optimize": ("casadi", ["--states", "20"]),
    "06_train_synthetic": (None, ["--steps", "60", "--flights", "12"]),
    "07_federated_round": (None, ["--base-steps", "60", "--steps", "30"]),
}


def run(args, **kw):
    return subprocess.run(
        [sys.executable, *args],
        check=False,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=600,
        **kw,
    )


def test_examples_exist():
    assert len(EXAMPLES) == 10
    assert set(SETTINGS) <= {p.stem for p in EXAMPLES}


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_example_runs(path):
    module, extra = SETTINGS.get(path.stem, (None, []))
    if module and importlib.util.find_spec(module) is None:
        pytest.skip(f"{module} is not installed")
    r = run([str(path.relative_to(ROOT)), *extra])
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.strip()


def test_cruise_search_boundaries():
    script = "examples/02_cruise_performance.py"
    pooled = run([script])
    recorder = run([script, "--tier", "recorder"])
    assert pooled.returncode == recorder.returncode == 0
    assert "search boundary" in pooled.stdout
    assert "CFM56-5B recorder" in recorder.stdout
    assert "search boundary" not in recorder.stdout


def test_cruise_example_plots(tmp_path):
    if importlib.util.find_spec("matplotlib") is None:
        pytest.skip("matplotlib is not installed")
    r = run(["examples/02_cruise_performance.py", "--plot", "--out-dir", str(tmp_path)])
    assert r.returncode == 0, r.stderr[-2000:]
    assert {p.name for p in tmp_path.glob("*.png")} == {
        "sar_mach.png",
        "best_altitude.png",
    }


def test_osint_tier_example_plots(tmp_path):
    if importlib.util.find_spec("matplotlib") is None:
        pytest.skip("matplotlib is not installed")
    r = run(
        ["-W", "error::UserWarning", "examples/10_osint_tier.py", "--plot"]
        + ["--out-dir", str(tmp_path)]
    )
    assert r.returncode == 0, r.stderr[-2000:]
    assert "OsintTierWarning" not in r.stderr
    assert {p.name for p in tmp_path.glob("*.png")} == {"osint_tier.png"}


@pytest.mark.parametrize("name", ["model", "federated_round", "fleet_accuracy"])
def test_diagram_scripts(tmp_path, name):
    if importlib.util.find_spec("matplotlib") is None:
        pytest.skip("matplotlib is not installed")
    r = run([f"docs/figures/{name}.py", "--out-dir", str(tmp_path)])
    assert r.returncode == 0, r.stderr[-2000:]
    assert {p.name for p in tmp_path.glob("*.png")} == {f"{name}.png"}


def test_onnx_example_without_torch():
    code = (
        "import runpy, sys; "
        "runpy.run_path('examples/04_onnx_without_torch.py', run_name='__main__'); "
        "print('torch' in sys.modules, 'neuralfuel' in sys.modules)"
    )
    r = run(["-c", code])
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.strip().splitlines()[-1] == "False False"


def test_onnx_example_coverage_agrees_with_the_package():
    """The numpy coverage test of examples/04 gives the codes of
    neuralfuel.support.coverage_of, for a recorder and an OSINT-tier model, also for
    states with acc_in not 0 and descents."""
    import numpy as np

    from neuralfuel import atmos
    from neuralfuel.inference import onnx_metadata
    from neuralfuel.support import (
        coverage_of,
        input_states,
        random_inputs,
        random_model_inputs,
    )

    spec = importlib.util.spec_from_file_location(
        "example04", ROOT / "examples/04_onnx_without_torch.py"
    )
    ex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex)
    for name in (
        "a320/nf-a320-cfm56_5b.onnx",
        "a320/nf-a320-osint.onnx",
        "b789/nf-b789-osint.onnx",
    ):
        cov = onnx_metadata(ROOT / "models" / name)["coverage"]
        reg = dict(cov["model"])
        wide = {
            k: [v[0] - 0.1 * (v[1] - v[0]), v[1] + 0.1 * (v[1] - v[0])]
            for k, v in reg.items()
            if k != "min_vs_fpm"
        }
        wide["mass_kg"][0] = max(wide["mass_kg"][0], 1000.0)
        wide["min_vs_fpm"] = None  # also descents of an OSINT-tier model
        x = np.concatenate(
            [
                # Continuous draws alone cannot reach the exact steady-cruise inputs.
                random_inputs(cov["data"], 300, seed=3, phase="level", fill=reg),
                random_model_inputs(wide, 3000, seed=4),
                random_model_inputs(wide, 3000, seed=5, still_air=False),
            ]
        )
        s = input_states(x)
        sat = atmos.isa_temperature(s["alt_ft"]) + s["dT_isa_k"]
        got = ex.coverage_of(
            cov, s["mach"], s["alt_ft"], s["mass_kg"], sat, s["vs_fpm"], s["acc_in"]
        )
        want = coverage_of(cov, x)
        assert np.mean(got == want) > 0.999, name
        assert {"data", "model", "outside"} <= set(want), name
