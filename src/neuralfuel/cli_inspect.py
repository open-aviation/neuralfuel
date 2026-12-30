"""Inspect for the NeuralFuel CLI."""

from pathlib import Path

from .cli_contributions import contribution_files
from .cli_inputs import (
    EXIT_FAIL,
    EXIT_OK,
    InputError,
    check_outputs,
    load_prepared,
    load_weights,
    prep_files,
    read_run_record,
)


def cmd_local_fit(args):
    from .local import fit_offsets, write_offsets

    check_outputs([args.out], [args.model, *prep_files(args.prep)])
    blocks, _, prep_cfg = load_prepared(args.prep)
    model = load_weights(args.model)
    try:
        off = fit_offsets(model, blocks, split=args.split, level_fpm=prep_cfg.level_fpm)
    except ValueError as e:
        raise InputError(str(e)) from e
    write_offsets(off, args.out)
    text = [f"wrote {args.out} (private: do not share)"]
    for a, e in off["aircraft"].items():
        v = ", ".join(f"{p} {e['offsets'][p]:+.4f}" for p in e["offsets"])
        text.append(f"  {a}: {v}")
    return EXIT_OK, {"out": str(args.out), **off}, "\n".join(text)


def cmd_check_model(args):
    from .model import read_meta
    from .quality import check_model, check_new

    contrib = load_weights(args.model)
    base = load_weights(args.base) if args.base else None
    if args.run:
        if not Path(args.run).exists():
            raise InputError(f"run record not found: {args.run}")
        rec = read_run_record(args.run)
    else:
        rec = contribution_files(args.model)[1]
        if rec is None and base is not None:
            raise InputError(
                "no run record: give --run run.json (the run record of the "
                "contribution)"
            )
    try:
        if base is None:  # a model of a new type: the checks without a base
            res = check_new(contrib, rec, meta=read_meta(args.model))
        else:
            res = check_model(contrib, base, rec, meta=read_meta(args.model))
    except ValueError as e:
        raise InputError(str(e)) from e
    return (EXIT_OK if res["ok"] else EXIT_FAIL), res, "\n".join(check_text(res))


def check_text(res) -> list:
    """Text lines of a result of check_model or check_new."""

    def num(v):
        if v is None:
            return "-"
        if isinstance(v, bool):
            return "yes" if v else "no"
        if float(v).is_integer():
            return str(int(v))
        return f"{v:.4g}"

    text = [f"{'check':22s} {'value':>10s} {'warn':>8s} {'fail':>8s}  status"]
    for r in res["checks"]:
        line = (
            f"{r['check']:22s} {num(r['value']):>10s} {num(r['warn']):>8s} "
            f"{num(r['fail']):>8s}  {r['status']}"
        )
        if r["note"]:
            line += f"  ({r['note']})"
        text.append(line)
    reasons = {}
    for r in res.get("skipped", []):
        reasons.setdefault(r["reason"], []).append(r["check"])
    text += [f"skipped, {k}: {', '.join(v)}" for k, v in reasons.items()]
    text.append(
        "quality check passed"
        + (f" with {res['warnings']} warnings" if res.get("warnings") else "")
        if res["ok"]
        else "QUALITY CHECK FAILED"
        + (" (incomplete)" if res.get("complete") is False else "")
    )
    return text


def cmd_models(args):
    from .model import list_models, models_dir

    try:
        infos = list_models(args.dir, args.type)
    except (FileNotFoundError, ValueError) as e:
        raise InputError(str(e)) from e

    def pct(v):
        return "-" if v is None else f"{v:.2f}"

    text = [
        f"{'type':6s} {'engine':12s} {'tier':8s} {'size':8s} "
        f"{'cruise fuel error %':>19s} {'systematic uncertainty %':>24s}  "
        f"{'valid phases':22s} {'data coverage from':18s} file"
    ]
    for i in infos:
        a = i["accuracy"] or {}
        text.append(
            f"{i['type']:6s} {i['engine'] or '-':12s} {i['tier']:8s} {i['size']:8s} "
            f"{pct(a.get('cruise_fuel_error_pct')):>19s} "
            f"{pct(a.get('systematic_uncertainty_pct')):>24s}  "
            f"{','.join(a.get('valid_phases') or ['-']):22s} "
            f"{i['data_source'] or '-':18s} {i['path']}"
        )
    if not infos:
        text = ["no models"]
    out = {"models_dir": str(models_dir(args.dir)), "models": infos}
    return EXIT_OK, out, "\n".join(text)


def reference_for(spec, model):
    """(name, callable, ratios only) of a reference given as aerox,
    bada:NAME or the path of a neuralfuel model."""
    from . import reference as R

    kind, _, arg = spec.partition(":")
    try:
        if spec == "aerox":
            ac = model.aircraft
            if ac is None:
                raise InputError("the AeroX comparison needs aircraft settings")
            name = f"aerox:{ac.type.upper()}"
            if ac.engine:
                name += f":{ac.engine}"
            return name, R.aerox_reference(ac.type, ac.engine), False
        if kind == "bada":
            if not arg:
                raise InputError("bada needs a BADA model name, for example bada:NAME")
            return f"bada:{arg}", R.bada_reference(arg), True
    except (ImportError, FileNotFoundError, ValueError) as e:
        raise InputError(str(e)) from e
    from .model import state_hash

    m = load_weights(spec)
    name = f"model:{Path(spec).stem}-{state_hash(m)[:8]}"  # file stem and weights hash
    return name, R.model_reference(m), False


def cmd_compare(args):
    from .reference import compare

    model = load_weights(args.model)
    refs = list(args.reference or ["aerox"]) + list(args.against or [])
    out, text = {"references": {}}, []
    for spec in refs:
        name, fn, ratios_only = reference_for(spec, model)
        if name in out["references"]:
            raise InputError(f"the reference {name} is given twice")
        try:
            res = compare(model, fn, ratios_only=ratios_only)
        except ValueError as e:
            raise InputError(str(e)) from e
        out["references"][name] = res
        text.append(
            f"model / {name}"
            + (" (ratios only)" if ratios_only else "")
            + f", grid at ISA {res['dT_isa_k']:+g} K"
        )
        text.append(f"  {'phase':8s} {'n':>6s} {'median':>8s} {'p05':>8s} {'p95':>8s}")
        for ph, q in res["phases"].items():
            text.append(
                f"  {ph:8s} {q['n']:6d} {q['median']:8.3f} {q['p05']:8.3f} "
                f"{q['p95']:8.3f}"
            )
        ms = res.get("cruise_mach_sensitivity")
        if ms:
            line = (
                f"  cruise Mach sensitivity d lnF/dM ({ms['states']} states): median "
                "of the pointwise ratios model / reference "
                f"{ms['ratio_model_over_reference']['median']:.3f}"
            )
            if "model" in ms:
                line += (
                    f"; median model {ms['model']['median']:.3f}, median reference "
                    f"{ms['reference']['median']:.3f}"
                )
            text.append(line)
        marks = set()
        for r in res.get("best_range_mach", {}).get("rows", []):
            line = (
                f"  best-range Mach at {r['alt_ft']:.0f} ft, {r['mass_kg']:.0f} kg: "
                f"ratio {r['ratio']:.3f}"
            )
            mark = {}
            for k in ("model", "reference"):
                mark[k] = (
                    ("*" if r[f"{k}_at_upper_bound"] else "")
                    + ("_" if r[f"{k}_at_lower_bound"] else "")
                    + ("!" if r[f"{k}_outside_data_coverage"] else "")
                    + ("#" if r[f"{k}_outside_model_coverage"] else "")
                )
                marks |= set(mark[k])
            if "model" in r:
                line += (
                    f" (model {r['model']:.3f}{mark['model']}, reference "
                    f"{r['reference']:.3f}{mark['reference']})"
                )
            elif mark["model"] or mark["reference"]:
                line += (
                    f" (model {mark['model'] or '-'}, reference "
                    f"{mark['reference'] or '-'})"
                )
            text.append(line)
        legend = {
            "*": "at the upper bound of the search (the MMO)",
            "_": "at the lower bound of the search",
            "!": "outside the data coverage of the model (not tested by data)",
            "#": "outside the model coverage of the model (an extrapolation)",
        }
        text += [f"  {k} {v}" for k, v in legend.items() if k in marks]
    return EXIT_OK, out, "\n".join(text)


# ---------------------------------------------------------------- parser
