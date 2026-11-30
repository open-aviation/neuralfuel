"""Finalize direct ACARS fits after aircraft-held-out and recorder evaluation.

Descent is experimental: the A320 recorder comparison found material overprediction.
Verify phase metadata and run the package quality check before exporting ONNX.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from neuralfuel.inference import export_onnx, onnx_agrees
from neuralfuel.losses import model_loss_config
from neuralfuel.model import load, state_hash
from neuralfuel.quality import check_new
from neuralfuel.support import model_region


def check(path):
    torch.set_num_threads(1)
    model = load(path)
    record_path = path.with_suffix(".run.json")
    rec = json.loads(record_path.read_text())
    if (
        rec["method"]
        not in {
            "direct ACARS interval burn",
            "direct ACARS interval burn with matched trajectories",
        }
        or model.teacher is not None
    ):
        raise ValueError(f"{path.name}: expected direct training")
    if rec["weights_sha256"] != state_hash(model):
        raise ValueError(f"{path.name}: mismatched run record")
    region = model_region(model.aircraft, model_loss_config(model), model.tier)
    if (
        model.accuracy["valid_phases"] != ["climb", "cruise"]
        or model.coverage["model"] != region
        or rec["accuracy"] != model.accuracy
        or rec["coverage"] != model.coverage
    ):
        raise ValueError(f"{path.name}: inconsistent phase metadata or coverage")
    result = check_new(model, rec)
    onnx = export_onnx(model, path.with_suffix(".onnx"))
    if not onnx_agrees(onnx["max_rel_diff_ff"]):
        raise ValueError(f"{path.name}: ONNX disagrees with PyTorch")
    result["onnx_max_rel_diff"] = onnx["max_rel_diff_ff"]
    path.with_suffix(".check.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(
        path.stem,
        result["ok"],
        [(r["check"], r["value"]) for r in result["checks"] if r["status"] == "fail"],
        flush=True,
    )
    return result["ok"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--names", nargs="+", help="check only these model stems")
    args = p.parse_args()
    files = sorted(args.directory.glob("*/*-osint*.pt"))
    if args.names:
        files = [path for path in files if path.stem in args.names]
        if {path.stem for path in files} != set(args.names):
            p.error("unknown model name")
    if not files:
        raise SystemExit("no interval models")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        ok = list(pool.map(check, files))
    if not all(ok):
        raise SystemExit("One or more model checks failed. Inspect the check records.")


if __name__ == "__main__":
    main()
