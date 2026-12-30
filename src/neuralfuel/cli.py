"""Command-line interface.

Exit codes: 0 success, 1 a check or privacy test failed or merge refused a
contribution, 2 bad input (missing file, unknown adapter, schema error, missing or
mismatched run record, an option or setting out of range), 3 unexpected error.
Every command accepts --json and then prints exactly one JSON object on stdout, also
for an error in the command-line arguments.
"""

import argparse
import sys

from . import __version__, cli_commands, cli_contributions, cli_inspect
from .cli_inputs import EXIT_ERROR, EXIT_INPUT, EXIT_OK, InputError, data_error


class ArgumentError(Exception):
    """An error in the command-line arguments (argparse)."""


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ArgumentError(f"{self.prog}: {message}")


def parser():
    p = Parser(prog="neuralfuel", description=__doc__.splitlines()[0])
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help_):
        s = sub.add_parser(name, help=help_, description=help_, allow_abbrev=False)
        s.add_argument("--json", action="store_true", help="print one JSON object")
        s.set_defaults(fn=fn)
        return s

    def data_args(s):
        s.add_argument(
            "data", nargs="?", help="raw file (default: NEURALFUEL_DATA or local.toml)"
        )
        s.add_argument(
            "--adapter",
            help="adapter name or module:function (default: local.toml or canonical)",
        )

    s = add(
        "profile",
        cli_commands.cmd_profile,
        "summarize columns, ranges and sampling (no rows, no identifiers)",
    )
    data_args(s)
    s.add_argument(
        "--raw", action="store_true", help="profile the raw file, without the adapter"
    )
    s = add(
        "check",
        cli_commands.cmd_check,
        "schema and physical plausibility tests after the adapter",
    )
    data_args(s)
    s = add(
        "prep", cli_commands.cmd_prep, "build 10 s blocks, steady windows and the split"
    )
    data_args(s)
    s.add_argument("--out", required=True, help="output folder")
    s.add_argument(
        "--set",
        action="append",
        metavar="KEY=VALUE",
        help="preparation settings, for example exclude_anti_ice=true or block_s=10",
    )

    def train_args(s):
        s.add_argument("prep", help="folder written by 'prep'")
        s.add_argument(
            "--aircraft",
            help="aircraft type (default a320)",
        )
        s.add_argument("--engine", help="engine family, for example cfm56_5b")
        s.add_argument(
            "--steps", type=int, help="budget in update steps (default 19500)"
        )
        s.add_argument(
            "--patience-steps",
            type=int,
            help=(
                "early stopping: steps without a better validation loss (default 3900)"
            ),
        )
        s.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
        s.add_argument("--threads", type=int, default=4, help="CPU threads")
        s.add_argument(
            "--set",
            action="append",
            metavar="KEY=VALUE",
            help="other settings, for example loss.window=0.1, lr=0.001, "
            "temperature=free or aircraft.mmo=0.86",
        )

    s = add("train", cli_commands.cmd_train, "train a model on prepared data")
    train_args(s)
    s.add_argument("--out", required=True, help="run folder for model.pt and run.json")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--init", help="weights to continue from (model.pt)")
    s.add_argument(
        "--no-protect",
        action="store_true",
        help="with --init: no protection against forgetting (loss.teacher=0)",
    )
    s = add(
        "release",
        cli_commands.cmd_release,
        "train the standard model, select the best seed, validate and export ONNX",
    )
    train_args(s)
    s.add_argument("--out", required=True, help="folder for the nf-*.pt/.onnx files")
    s.add_argument("--seeds", default="0", help="comma-separated seeds (default 0)")
    s.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="trainings that run at the same time, one process each (default 1); "
        "the number of CPU cores in use is about jobs x threads",
    )
    s.add_argument(
        "--tier",
        default="recorder",
        choices=["recorder", "osint"],
        help="recorder (flight-recorder data, default) or osint (open data)",
    )
    s.add_argument(
        "--cruise-fuel-error-pct",
        type=float,
        help="estimated cruise fuel error in %% (default: the cruise MAPE of "
        "the test split; required with --tier osint)",
    )
    s.add_argument(
        "--systematic-uncertainty-pct",
        type=float,
        help="systematic uncertainty (uncertainty of the fuel-flow level) in %% "
        "(required with --tier osint)",
    )
    s.add_argument(
        "--valid-phases",
        help="comma-separated phases in which the model is valid (default "
        "climb,cruise,descent; climb,cruise with --tier osint)",
    )
    s = add(
        "validate",
        cli_commands.cmd_validate,
        "validation report (JSON, aggregate numbers only)",
    )
    s.add_argument("prep", help="folder written by 'prep'")
    s.add_argument("--model", required=True, help="model.pt")
    s.add_argument("--out", required=True, help="report file (validation.json)")
    s.add_argument(
        "--aircraft",
        help="aircraft type, only for model files without aircraft settings",
    )
    s.add_argument("--engine", help="engine family, with --aircraft")
    s.add_argument(
        "--splits", default="test", help="comma-separated splits to evaluate"
    )
    s.add_argument("--threads", type=int, default=4, help="CPU threads")
    s.add_argument(
        "--surveillance",
        action="store_true",
        help="also run the surveillance-input test; it reads the 1 Hz samples "
        "through the adapter (--data, --adapter, NEURALFUEL_DATA or local.toml)",
    )
    s.add_argument("--data", help="raw file for --surveillance (default: local.toml)")
    s.add_argument("--adapter", help="adapter for --surveillance")
    s = add(
        "export",
        cli_commands.cmd_export,
        "export the network to ONNX and compare with PyTorch",
    )
    s.add_argument("--model", required=True)
    s.add_argument("--out", required=True, help="model.onnx")
    s.add_argument(
        "--casadi", action="store_true", help="write Softplus as log(1 + exp(x))"
    )
    s = add(
        "contribute",
        cli_contributions.cmd_contribute,
        "assemble weights, ONNX, run record and report in one folder",
    )
    s.add_argument("--run", required=True, help="run folder with model.pt and run.json")
    s.add_argument("--report", required=True, help="validation.json of the test split")
    s.add_argument("--out", required=True, help="new or empty output folder")
    s = add(
        "merge",
        cli_contributions.cmd_merge,
        "aggregate contributions that continued from the same base model",
    )
    s.add_argument(
        "contributions",
        nargs="+",
        help="contribution folders (model.pt, run.json) or weights files",
    )
    s.add_argument("--base", required=True, help="the shared model they continued from")
    s.add_argument("--out", required=True, help="merged weights file")
    s.add_argument(
        "--method",
        default="average",
        choices=["average", "combine"],
        help="average: weight averaging; combine: output combination (a student "
        "trained on the outputs of the contributions in their declared regions)",
    )
    s.add_argument(
        "--weights",
        help="average: 'equal' (default), 'blocks' (training blocks from run.json) or "
        "comma-separated numbers",
    )
    s.add_argument("--aircraft", default="a320", help=argparse.SUPPRESS)
    s.add_argument("--engine", help=argparse.SUPPRESS)
    s.add_argument("--seed", type=int, default=0, help="combine: student seed")
    s.add_argument("--steps", type=int, help="combine: update steps (default 19500)")
    s.add_argument("--patience-steps", type=int, help=argparse.SUPPRESS)
    s.add_argument("--device", default="auto", help="combine: auto, cpu, cuda")
    s.add_argument("--threads", type=int, default=4, help="CPU threads")
    s.add_argument(
        "--set", action="append", metavar="KEY=VALUE", help=argparse.SUPPRESS
    )
    s = add(
        "local-fit",
        cli_inspect.cmd_local_fit,
        "fit the private offsets (climb, level, descent) per aircraft; never shared",
    )
    s.add_argument("prep", help="folder written by 'prep'")
    s.add_argument("--model", required=True, help="model.pt to correct")
    s.add_argument("--out", required=True, help="offsets file (JSON, keep private)")
    s.add_argument("--split", default="train", help="split to fit on (default train)")
    s = add(
        "check-model",
        cli_inspect.cmd_check_model,
        "quality check of a contribution against its base model, or of a model of "
        "a new type without a base (no flight data)",
    )
    s.add_argument("model", help="the contribution (model.pt)")
    s.add_argument(
        "--base",
        help="the shared model it continued from; without it, the checks of a model "
        "of a new type (no base model)",
    )
    s.add_argument(
        "--run",
        help="run record of the contribution (default: run.json next to model.pt, "
        "else <stem>.run.json)",
    )
    s = add("models", cli_inspect.cmd_models, "list the models of the models folder")
    s.add_argument("type", nargs="?", help="ICAO type designator, for example a320")
    s.add_argument(
        "--dir",
        help="models folder (default: NEURALFUEL_MODELS, else the shared models of "
        "the package)",
    )
    s = add(
        "compare",
        cli_inspect.cmd_compare,
        "compare a model with reference fuel models on a grid inside its model "
        "coverage",
    )
    s.add_argument("--model", required=True, help="model.pt")
    s.add_argument(
        "--reference",
        action="append",
        help="aerox (default, matching aircraft and engine family) or bada:NAME "
        "(local licensed tables, ratios only); repeat for several",
    )
    s.add_argument(
        "--against",
        action="append",
        help="another neuralfuel model, for example the previous shared model",
    )
    return p


def reads_data(args):
    """True for a command that reads the samples of the user."""
    return args.cmd in ("profile", "check", "prep") or bool(
        getattr(args, "surveillance", False)
    )


def main(argv=None):
    from .privacy import dumps

    argv = list(sys.argv[1:] if argv is None else argv)
    p = parser()
    try:
        args = p.parse_args(argv)
    except ArgumentError as e:
        if "--json" in argv:
            cmd = next((a for a in argv if not a.startswith("-")), None)
            out = {"command": cmd, "exit_code": EXIT_INPUT, "ok": False}
            print(dumps({**out, "error": str(e), "column": None}, indent=None))
        else:
            p.print_usage(sys.stderr)
            print(f"error: {e}", file=sys.stderr)
        return EXIT_INPUT
    try:
        code, out, text = args.fn(args)
    except InputError as e:
        code, out, text = (
            EXIT_INPUT,
            {"ok": False, "error": str(e), "column": e.column},
            f"error: {e}",
        )
    except Exception as e:  # noqa: BLE001
        msg = f"{type(e).__name__}: {e}"
        if reads_data(args):  # the message can hold a value of the data
            msg = str(data_error(e, f"'{args.cmd}'"))
        code, out, text = EXIT_ERROR, {"ok": False, "error": msg}, f"error: {msg}"
    if args.json:
        out = {"command": args.cmd, "exit_code": code, "ok": code == EXIT_OK, **out}
        print(dumps(out, indent=None))
    else:
        print(text, file=sys.stderr if code else sys.stdout)
    return code


if __name__ == "__main__":
    sys.exit(main())
