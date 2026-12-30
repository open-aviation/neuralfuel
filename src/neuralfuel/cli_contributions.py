"""Contributions for the NeuralFuel CLI."""

import shutil
import tempfile
from pathlib import Path

from . import __version__
from .cli_commands import train_config, train_log
from .cli_inputs import (
    EXIT_FAIL,
    EXIT_OK,
    InputError,
    check_outputs,
    load_weights,
    positive,
    read_json,
    read_run_record,
    sha256,
)


def cmd_contribute(args):
    from .aggregate import run_record_problems
    from .inference import export_onnx, onnx_agrees
    from .losses import CONSTRAINTS
    from .model import load, read_meta, save, state_hash
    from .privacy import CODE, CODE_OR_EMPTY, allowed, dumps, find_identifiers
    from .support import COVERAGE
    from .train import RUN_RECORD
    from .validation_report import REPORT

    run = Path(args.run)
    src = {
        "model.pt": run / "model.pt",
        "run.json": run / "run.json",
        "validation.json": Path(args.report),
    }
    for name, p in src.items():
        if not p.exists():
            raise InputError(f"{name}: file not found: {p}")
    out = Path(args.out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise InputError(
            f"{out}: the destination exists and is not empty; give a new or empty "
            "folder"
        )
    rec = read_run_record(src["run.json"], "run.json")
    rep = read_json(src["validation.json"], "validation.json")
    hits = find_identifiers(rec, path="run.json") + find_identifiers(
        rep, path="validation.json"
    )
    # the shared records hold only the keys of their formats, with values of the
    # declared shapes; the paths of the dropped entries stay in the local output
    rec, dropped = allowed(rec, RUN_RECORD, "run.json")
    rep, d = allowed(rep, REPORT, "validation.json")
    dropped += d
    if hits:
        return (
            EXIT_FAIL,
            {"ok": False, "identifying_fields": hits},
            ("privacy test failed; fields: " + ", ".join(hits)),
        )
    if rep.get("evaluated_splits") != ["test"]:
        raise InputError(
            "validation.json must be a report of the test split only (validate "
            f"--splits test); it evaluated {rep.get('evaluated_splits')}"
        )
    model = load_weights(src["model.pt"])
    ac = model.aircraft
    if ac is not None and not (CODE.ok(ac.type) and CODE_OR_EMPTY.ok(ac.engine)):
        raise InputError(
            "model.pt: the aircraft type and the engine family must be codes of lower "
            "case letters, digits and '_' (at most 16 characters)"
        )
    h = state_hash(model)
    if (rep.get("model") or {}).get("weights_sha256") != h:
        raise InputError(
            "validation.json was computed with other weights than model.pt"
        )
    # the shared model file holds only the typed fields of the model
    if model.coverage is not None:
        model.coverage, d = allowed(model.coverage, COVERAGE, "model.pt.coverage")
        dropped += d
    if model.constraints is not None:
        model.constraints, d = allowed(
            model.constraints, CONSTRAINTS, "model.pt.constraints"
        )
        dropped += d
    meta = read_meta(src["model.pt"])
    dropped += [f"model.pt.meta.{k}" for k in meta if k not in HASH_KEYS]
    problems = run_record_problems(
        model,
        rec,
        meta={k: v for k, v in meta.items() if k in HASH_KEYS},
        need_base=False,
    )
    if problems:
        raise InputError("run.json: " + "; ".join(problems))
    try:
        summary = {
            "test_MAPE_all_pct": rep["accuracy"]["all"]["MAPE_pct"],
            "test_MAPE_cruise_pct": rep["accuracy"]["cruise"]["MAPE_pct"],
            "trip_fuel_median_abs_error_pct": rep["trip_fuel"]["median_abs_error_pct"],
            "mean_dlnF_dM_supported": rep["mach_sensitivity"]["mean_s_supported"],
            "train_blocks": rec["n_train_blocks"],
        }
    except (KeyError, TypeError) as e:
        raise InputError(f"incomplete run.json or validation.json: {e}") from e
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{out.name}.", dir=out.parent))
    try:
        init = rec.get("init_weights_sha256")
        meta = {"weights_sha256": h, "init_weights_sha256": init}
        save(model, stage / "model.pt", meta=meta)
        if state_hash(load(stage / "model.pt")) != h:
            raise RuntimeError("the written model.pt has other weights")
        info = export_onnx(model, stage / "model.onnx")  # from the verified model
        (stage / "run.json").write_text(dumps(rec))
        (stage / "validation.json").write_text(dumps(rep))
        names = ("model.pt", "model.onnx", "run.json", "validation.json")
        manifest = {
            "neuralfuel_version": __version__,
            "weights_sha256": h,
            "files": {name: sha256(stage / name) for name in names},
            "evaluated_splits": rep["evaluated_splits"],
            "summary": summary,
            "onnx_max_rel_diff_ff": info["max_rel_diff_ff"],
            "dropped_field_count": len(dropped),  # the paths only in the local output
        }
        (stage / "MANIFEST.json").write_text(dumps(manifest))
        if not onnx_agrees(info["max_rel_diff_ff"]):
            return (
                EXIT_FAIL,
                {"ok": False, **manifest, "dropped_fields": dropped},
                f"the ONNX file differs from PyTorch ({info['max_rel_diff_ff']:.1e})",
            )
        if out.exists():
            out.rmdir()  # empty, checked above
        stage.rename(out)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    text = (
        f"wrote {out} ({', '.join(sorted(names))}, MANIFEST.json); attach this folder "
        "to a pull request"
    )
    if dropped:
        text += (
            f"\n{len(dropped)} dropped fields (not in the record formats, or a value "
            "of another shape; this list is not in the folder): " + ", ".join(dropped)
        )
    res = {"ok": True, "out": str(out), **manifest, "dropped_fields": dropped}
    return EXIT_OK, res, text


HASH_KEYS = ("weights_sha256", "init_weights_sha256")  # the meta of a shared model


def contribution_record_path(p):
    """The run record of the weights file p: run.json next to a file named
    model.pt, else <stem>.run.json."""
    p = Path(p)
    return (
        p.with_name("run.json") if p.name == "model.pt" else p.with_suffix(".run.json")
    )


def contribution_files(path):
    """(weights file, run record dict or None) of a contribution: a folder with
    model.pt and run.json, or a weights file (its run record: run.json next to a
    file named model.pt, else <stem>.run.json)."""
    p = Path(path)
    if p.is_dir():
        w, r = p / "model.pt", p / "run.json"
    else:
        w, r = p, contribution_record_path(p)
    rec = read_run_record(r) if r.exists() else None
    return w, rec


def cmd_merge(args):
    from .aggregate import (
        average,
        combine,
        differences,
        duplicates,
        finite_state,
        merge_record_path,
        run_record_problems,
        save_merged,
        source_problems,
    )
    from .model import read_meta, state_hash
    from .quality import check_model
    from .support import union_data

    positive("--threads", args.threads)
    out = Path(args.out)
    inputs = [args.base]
    for c in args.contributions:
        p = Path(c)
        w = p / "model.pt" if p.is_dir() else p
        inputs += [w, p / "run.json" if p.is_dir() else contribution_record_path(p)]
    check_outputs([out, merge_record_path(out)], inputs)
    base = load_weights(args.base)
    h_base = state_hash(base)
    models, recs = [], []

    def refused(c, reasons):
        return (
            EXIT_FAIL,
            {"ok": False, "contribution": str(c), "differences": reasons},
            f"refused: {c}: " + "; ".join(reasons),
        )

    for c in args.contributions:
        w, rec = contribution_files(c)
        m = load_weights(w)
        if rec is None:
            raise InputError(
                f"{c}: no run record (run.json); merge needs the run record of every "
                "contribution"
            )
        d = differences(base, m)
        if d:
            return refused(c, d)
        if state_hash(m) == h_base:
            return refused(c, ["the contribution has the same weights as the base"])
        d = run_record_problems(m, rec, base, read_meta(w))
        if d:
            return refused(c, d)
        if not finite_state(m):
            return refused(c, ["parameters with NaN or infinite values"])
        models.append(m)
        recs.append(rec)
    d = duplicates(base, models)
    if d:
        return refused(", ".join(args.contributions), d)
    d = source_problems(base, models)
    if d:
        return refused(", ".join(args.contributions), d)
    # checked by run_record_problems
    regions = [r["local_data_coverage"] for r in recs]
    if args.method == "average":
        weights = None
        if args.weights == "blocks":
            weights = [r["n_train_blocks"] for r in recs]
        elif args.weights not in (None, "equal"):
            try:
                weights = [float(v) for v in args.weights.split(",")]
            except ValueError as e:
                raise InputError(f"--weights: {e}") from e
        try:
            model, rec = average(base, models, regions, weights)
        except ValueError as e:
            raise InputError(str(e)) from e
    else:
        cfg = train_config(args)
        try:
            model, rec = combine(base, models, regions, cfg, log=train_log(args))
        except ValueError as e:  # for example data coverages that cannot be joined
            raise InputError(str(e)) from e
    try:
        quality = check_model(model, base, declared=union_data(*regions))
    except ValueError as e:  # for example a base without a data coverage
        quality = {"ok": None, "error": str(e), "checks": [], "warnings": 0}
    out.parent.mkdir(parents=True, exist_ok=True)
    _, mr = save_merged(model, rec, out, quality)
    text = (
        f"wrote {out} and {mr}: {rec['method']} of {len(models)} contributions, "
        "weights " + ", ".join(f"{c['weight']:.3f}" for c in rec["contributions"])
    )
    text += "\nquality check of the merged model against the base: " + (
        f"NOT RUN: {quality['error']}; the merged model is unchecked"
        if quality["ok"] is None
        else "passed"
        + (f" with {quality['warnings']} warnings" if quality.get("warnings") else "")
        if quality["ok"]
        else "FAILED (see quality_check in the merge record)"
    )
    checked = quality["ok"] is not None
    res = {"ok": checked, "out": str(out), "merge_record": str(mr), **rec}
    res["quality_check"] = quality
    return (EXIT_OK if checked else EXIT_FAIL), res, text
