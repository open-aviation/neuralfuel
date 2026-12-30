"""Commands for the NeuralFuel CLI."""

import sys
from pathlib import Path

from .cli_inputs import (
    EXIT_FAIL,
    EXIT_OK,
    InputError,
    check_outputs,
    fmt_number,
    load_prepared,
    load_samples,
    load_weights,
    positive,
    prep_files,
    set_fields,
)


def cmd_profile(args):
    from .adapters import get_adapter, measurements
    from .checks import profile
    from .config import resolve

    df, used = load_samples(args, raw=args.raw)
    known = ()
    if args.raw:  # the raw measurement columns that the adapter lists
        name = resolve(args.data, args.adapter)[1]
        if name != "canonical":
            try:
                known = measurements(get_adapter(name))
            except (KeyError, ImportError, AttributeError) as e:
                raise InputError(f"adapter '{name}': {e}") from e
    out = {"adapter": used, **profile(df, known)}
    text = [f"rows {out['rows']} (adapter: {used})"]
    for c in out["columns"]:
        rng = (
            f"[{fmt_number(c['min'])} .. {fmt_number(c['max'])}] p50 "
            f"{fmt_number(c['p50'])}"
            if "min" in c
            else c.get("ranges", f"true {c.get('true_fraction', 0):.3f}")
        )
        text.append(
            f"  {c['name']:24s} {c['dtype']:16s} missing "
            f"{c['missing_fraction']:.4f}  {rng}"
        )
    text.append(f"sampling: {out['sampling']}")
    return EXIT_OK, out, "\n".join(text)


def cmd_check(args):
    from .checks import check

    df, used = load_samples(args)
    out = {"adapter": used, **check(df)}
    text = [f"adapter: {used}"]
    for p in out["schema"]:
        text.append(f"  schema {p['level']}: {p['column']}: {p['message']}")
    for t in out["tests"]:
        v = "-" if t["value"] is None else f"{t['value']:.4g}"
        line = (
            f"  {t['status']:4s} {t['test']} [{t['column']}] value {v}, expected "
            f"{t['expected']}"
        )
        if t["message"]:
            line += f"\n       -> {t['message']}"
        text.append(line)
    fl = out.get("flags")
    if fl:
        text.append(
            f"configuration flags, share of {fl['definition']} ({fl['samples']}):"
        )
        rows = [("all", fl["all"])] + list(fl["bands"].items())
        for name, r in rows:
            vals = "  ".join(
                f"{k} {'-' if r[k] is None else f'{r[k]:.4f}'}"
                for k in ("clean", "speedbrake", "gear_down", "anti_ice")
            )
            text.append(f"  {name:18s} {vals}")
    text.append("all tests passed" if out["ok"] else "CHECK FAILED")
    return (EXIT_OK if out["ok"] else EXIT_FAIL), out, "\n".join(text)


def cmd_prep(args):
    from .config import resolve
    from .prep import PrepConfig, check_config, prepare
    from .privacy import dumps
    from .schema import SchemaError

    cfg = PrepConfig()
    set_fields(cfg, args.set)
    try:
        check_config(cfg)
    except ValueError as e:
        raise InputError(str(e)) from e
    data = resolve(args.data, args.adapter)[0]
    check_outputs(prep_files(args.out), [data] if data else [])
    df, used = load_samples(args)
    try:
        blocks, windows, summary = prepare(df, cfg)
    except SchemaError as e:
        raise InputError(str(e), e.problems[0].column) from e
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    blocks.to_parquet(out_dir / "blocks.parquet")
    windows.to_parquet(out_dir / "windows.parquet")
    summary = {"adapter": used, **summary}
    (out_dir / "prep.json").write_text(dumps(summary))
    text = [
        f"wrote {out_dir}/blocks.parquet ({len(blocks)} blocks) and windows.parquet "
        f"({len(windows)} windows)"
    ]
    for sp, c in summary["blocks"].items():
        text.append(
            f"  {sp}: {c['blocks']} blocks, {c['flights']} flights, "
            f"{summary['windows'][sp]} windows"
        )
    return EXIT_OK, {"out": str(out_dir), **summary}, "\n".join(text)


def train_config(args, seed=None):
    """TrainConfig from the common training arguments."""
    from .aircraft import aircraft
    from .train import TrainConfig, check_config

    for name in ("steps", "patience_steps", "threads"):
        positive("--" + name.replace("_", "-"), getattr(args, name))
    cfg = TrainConfig(
        seed=args.seed if seed is None else seed,
        device=args.device,
        threads=args.threads,
    )
    cfg.aircraft = aircraft(args.aircraft or "a320", args.engine or "")
    if args.steps is not None:
        cfg.max_steps = args.steps
    if args.patience_steps is not None:
        cfg.patience_steps = args.patience_steps
    set_fields(cfg, args.set)
    try:
        cfg.aircraft.check()
        check_config(cfg)
    except ValueError as e:
        raise InputError(str(e)) from e
    return cfg


def train_log(args):
    stream = sys.stderr if args.json else sys.stdout

    def log(s):
        print(s, file=stream, flush=True)

    return log


def cmd_train(args):
    from .train import train, write_run

    blocks, windows, prep_cfg = load_prepared(args.prep)
    notes = []
    if args.init and any(s.startswith("aircraft.") for s in args.set or []):
        raise InputError(
            "--set aircraft.* is not possible with --init: the aircraft settings "
            "come from the given model"
        )
    if args.init and (args.aircraft or args.engine):
        notes.append(
            "--aircraft and --engine are ignored with --init: the aircraft settings "
            "come from the given model"
        )
        args.aircraft = args.engine = None
    cfg = train_config(args)
    out_files = [Path(args.out) / "model.pt", Path(args.out) / "run.json"]
    check_outputs(out_files, [args.init, *prep_files(args.prep)])
    if args.no_protect:
        cfg.loss.teacher = 0.0
    log = train_log(args)
    init = load_weights(args.init) if args.init else None
    try:
        model, rec = train(
            blocks, windows, cfg, init=init, log=log, prep_config=prep_cfg
        )
    except ValueError as e:  # for example a non-finite loss or an empty region
        raise InputError(str(e)) from e
    mp, rp = write_run(model, rec, args.out)
    if rec.get("drag_rise_note"):
        notes.append(f"drag-rise term P7 off: {rec['drag_rise_note']}")
    out = {k: v for k, v in rec.items() if k != "history"}
    out.update(weights=str(mp), run_record=str(rp), notes=notes)
    text = (
        f"wrote {mp} and {rp}: val loss {rec['val_loss']:.6f} at step "
        f"{rec['best_step']} of {rec['steps_run']}, {rec['run_time_s']:.0f} s, size "
        f"{rec['size']}, temperature rule {rec['temperature']}"
    )
    for n in notes:
        text += f"\nnote: {n}"
    if rec["protection"].get("warning"):
        text += f"\nwarning: {rec['protection']['warning']}"
    return EXIT_OK, out, text


def _release_run(blocks, windows, cfg, prep_cfg):
    """One training of 'release' in a worker process (no log lines)."""
    from .train import train

    return train(blocks, windows, cfg, log=lambda *a: None, prep_config=prep_cfg)


def release_tier(args):
    """(tier, cruise fuel error in % or None, systematic uncertainty in % or None, valid
    phases) of the options of 'release'; InputError for a value out of range, and for
    the tier 'osint' without its two numbers."""
    import math

    from .model import PHASES

    default = "climb,cruise" if args.tier == "osint" else ",".join(PHASES)
    phases = (args.valid_phases or default).split(",")
    if len(set(phases)) != len(phases) or not set(phases) <= set(PHASES):
        raise InputError(
            f"--valid-phases: distinct comma-separated names of {', '.join(PHASES)}, "
            f"got '{args.valid_phases}'"
        )
    phases = [p for p in PHASES if p in phases]
    pcts = (args.cruise_fuel_error_pct, args.systematic_uncertainty_pct)
    for name, v in zip(
        ("--cruise-fuel-error-pct", "--systematic-uncertainty-pct"), pcts, strict=True
    ):
        if v is not None and not (math.isfinite(v) and v >= 0):
            raise InputError(f"{name} must be a finite number of 0 or more")
    if args.tier == "osint" and None in pcts:
        raise InputError(
            "--tier osint needs --cruise-fuel-error-pct and "
            "--systematic-uncertainty-pct"
        )
    return args.tier, *pcts, phases


def cmd_release(args):
    """Train the standard model (best seed by validation loss), validate and export."""
    import math

    from .aircraft import model_name
    from .inference import export_onnx, onnx_agrees
    from .model import save
    from .privacy import dumps
    from .train import train
    from .validate import validate

    blocks, windows, prep_cfg = load_prepared(args.prep)
    try:
        seeds = [int(x) for x in args.seeds.split(",")]
    except ValueError as e:
        raise InputError(
            f"--seeds: comma-separated integers, got '{args.seeds}'"
        ) from e
    positive("--jobs", args.jobs)
    for kv in args.set or []:
        if kv.split("=", 1)[0] in ("hidden", "layers"):
            raise InputError(
                "release uses the standard architecture. Use train for custom networks."
            )
    tier, cruise_pct, systematic_pct, phases = release_tier(args)
    cfgs = [train_config(args, seed=seed) for seed in seeds]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = train_log(args)
    try:
        if args.jobs == 1:
            done = []
            for cfg in cfgs:
                log(f"seed {cfg.seed}")
                done.append(train(blocks, windows, cfg, log=log, prep_config=prep_cfg))
        else:  # independent trainings: one process for each, args.jobs at a time
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor

            log(f"{len(seeds)} trainings in {min(args.jobs, len(seeds))} processes")
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(args.jobs, mp_context=ctx) as ex:
                futs = [
                    ex.submit(_release_run, blocks, windows, c, prep_cfg) for c in cfgs
                ]
                done = [f.result() for f in futs]
    except ValueError as e:
        raise InputError(str(e)) from e
    notes = []
    text = []
    model, rec = min(done, key=lambda r: r[1]["val_loss"])
    rec["seed_val_losses"] = {
        str(r[1]["config"]["seed"]): r[1]["val_loss"] for r in done
    }
    model.tier = tier
    rep = validate(model, blocks, windows, splits=["test"], prep_config=prep_cfg)
    cruise = cruise_pct
    if cruise is None:  # the recorder tier: the cruise MAPE of the test split
        cruise = rep["accuracy"]["cruise"]["MAPE_pct"]
    model.accuracy = None
    if cruise is not None and math.isfinite(cruise):
        model.accuracy = {
            "cruise_fuel_error_pct": float(cruise),
            "systematic_uncertainty_pct": systematic_pct,
            "valid_phases": phases,
        }
    rec["tier"], rec["accuracy"] = model.tier, model.accuracy
    ac = model.aircraft
    name = model_name(ac.type, ac.engine, model.size, model.tier)
    files = {
        "weights": out_dir / f"{name}.pt",
        "run_record": out_dir / f"{name}.run.json",
        "report": out_dir / f"{name}.validation.json",
        "onnx": out_dir / f"{name}.onnx",
    }
    save(model, files["weights"], meta={"weights_sha256": rec["weights_sha256"]})
    files["run_record"].write_text(dumps(rec))
    files["report"].write_text(dumps(rep))
    info = export_onnx(model, files["onnx"])
    result = {
        "name": name,
        "seed": rec["config"]["seed"],
        "val_loss": rec["val_loss"],
        "seed_val_losses": rec["seed_val_losses"],
        "n_params": rec["n_params"],
        "test_MAPE_all_pct": rep["accuracy"]["all"]["MAPE_pct"],
        "test_MAPE_cruise_pct": rep["accuracy"]["cruise"]["MAPE_pct"],
        "tier": model.tier,
        "accuracy": model.accuracy,
        "onnx_max_rel_diff_ff": info["max_rel_diff_ff"],
        "files": {k: str(v) for k, v in files.items()},
    }
    if rec.get("drag_rise_note"):
        notes.append(f"{name}: drag-rise term P7 off: {rec['drag_rise_note']}")
    text.append(
        f"{name}: seed {result['seed']}, val loss {rec['val_loss']:.6f}, test "
        f"MAPE {result['test_MAPE_all_pct']:.2f} %, ONNX max rel. diff "
        f"{info['max_rel_diff_ff']:.1e}"
    )
    text += [f"note: {n}" for n in notes]
    ok = onnx_agrees(result["onnx_max_rel_diff_ff"])
    return (
        (EXIT_OK if ok else EXIT_FAIL),
        {"models": {model.size: result}, "notes": notes},
        "\n".join(text),
    )


def cmd_validate(args):
    import torch

    from .aircraft import aircraft
    from .privacy import dumps
    from .validate import validate

    positive("--threads", args.threads)
    torch.set_num_threads(args.threads)
    check_outputs([args.out], [args.model, *prep_files(args.prep)])
    blocks, windows, prep_cfg = load_prepared(args.prep)
    model = load_weights(args.model)
    ac = aircraft(args.aircraft, args.engine or "") if args.aircraft else None
    if model.aircraft is None and ac is None:
        raise InputError(
            "the model file has no aircraft settings; give --aircraft (and --engine)"
        )
    samples = load_samples(args)[0] if args.surveillance else None
    try:
        rep = validate(
            model,
            blocks,
            windows,
            splits=args.splits.split(","),
            aircraft=ac,
            samples=samples,
            prep_config=prep_cfg,
        )
    except ValueError as e:
        raise InputError(str(e)) from e
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(dumps(rep))
    a, ms = rep["accuracy"], rep["mach_sensitivity"]
    text = [f"wrote {out}"]
    for k, v in a.items():
        if v["n"]:
            text.append(
                f"  MAPE {k:8s} {v['MAPE_pct']:.2f} %  bias {v['bias_pct']:+.2f} %  "
                f"(n {v['n']})"
            )
    sh = rep["coverage_share"]["evaluated_pct"]["all"]
    text.append(
        "  evaluated blocks: "
        + ", ".join(
            f"{fmt_number(sh[c])} % {w}"
            for c, w in (
                ("data", "in the data coverage"),
                ("model", "in the model coverage only"),
                ("outside", "outside both"),
            )
        )
    )
    tf = rep["trip_fuel"]
    text.append(
        f"  trip fuel median |error| {tf['median_abs_error_pct']:.2f} % over "
        f"{tf['flights']} flights"
    )
    if ms["mean_s_supported"] is not None:
        text.append(
            f"  mean d lnF/dM over {ms['supported_cells']} supported cells "
            f"{ms['mean_s_supported']:.3f}"
        )
    tt = rep["temperature_test"]
    if tt["rows"]:
        text.append(
            f"  Mach of maximum specific air range at {tt['alt_ft']:.0f} ft, "
            f"{tt['mass_kg']:.0f} kg, ISA {tt['rows'][0]['dT_isa_k']:+g} to "
            f"{tt['rows'][-1]['dT_isa_k']:+g} K: shift {tt['shift_mach_max_sr']:+.3f}"
        )
    sv = rep.get("surveillance")
    if sv:
        text.append(
            f"  surveillance inputs ({sv['blocks']} blocks): MAPE "
            f"{sv['surveillance_inputs']['all']['MAPE_pct']:.2f} % against "
            f"{sv['recorded_inputs']['all']['MAPE_pct']:.2f} % with recorded inputs"
        )
    return EXIT_OK, {"report": str(out), **rep}, "\n".join(text)


def cmd_export(args):
    from .inference import export_onnx, onnx_agrees

    model = load_weights(args.model)
    check_outputs([args.out], [args.model])
    try:
        info = export_onnx(model, args.out, casadi=args.casadi)
    except ValueError as e:  # a model that overflows in the --casadi form
        raise InputError(str(e)) from e
    ok = onnx_agrees(info["max_rel_diff_ff"])
    text = (
        f"wrote {info['path']} (ops {', '.join(info['ops'])}); ONNX against PyTorch on "
        f"{info['n_check']} inputs: max relative fuel-flow difference "
        f"{info['max_rel_diff_ff']:.2e}"
    )
    return (EXIT_OK if ok else EXIT_FAIL), {"ok": ok, **info}, text
