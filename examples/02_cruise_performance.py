# Run: uv run examples/02_cruise_performance.py
# Figures: uv run --group examples examples/02_cruise_performance.py --plot
"""Specific air range of the A320 in steady cruise.

Use --tier recorder for the CFM56-5B model. The pooled ACARS model is the
default. Boundary maxima cannot identify an interior best-range speed.

Specific air range (SAR) is the distance flown through the air per fuel mass:
true airspeed / fuel flow, here in NM per 1000 kg. The script computes SAR against
Mach at several masses and altitudes, the Mach of maximum sampled SAR, and
the altitude of maximum SAR against mass. Each state has a coverage code
(neuralfuel.support.coverage_of). The script searches separately within data
coverage and the full model envelope. A 'model' result is an extrapolation.
A grid maximum at a boundary does not establish a best-range speed.

With the fixed temperature rule of both models, fuel flow and true airspeed
both scale with the square root of theta at a fixed Mach, so SAR and the best-range
Mach do not depend on the temperature. The script uses ISA +10 K, inside the
temperature range of the data coverage.

Run from the repository root:

    uv run examples/02_cruise_performance.py
    uv run --group examples examples/02_cruise_performance.py --plot --out-dir DIR

--plot writes sar_mach.png and best_altitude.png (needs matplotlib, dependency group
'examples'). Run time: a few seconds.
"""

import argparse
from pathlib import Path

import numpy as np

from neuralfuel import atmos
from neuralfuel.inference import predict
from neuralfuel.model import load
from neuralfuel.support import in_model_coverage

MODEL = "a320"  # type designator: the model in models/a320/ (neuralfuel.model.load)
DT_ISA = 10.0  # K
MACH = np.round(np.arange(0.60, 0.8201, 0.002), 3)  # up to the MMO of the A320
ALTS = (31000.0, 35000.0, 37000.0)
MASSES = (56000.0, 62000.0, 68000.0)
MMO = 0.82  # of the A320 (aircraft settings of the model)


def cruise(model, mach, alt_ft, mass_kg):
    """Fuel flow (kg/h), SAR (NM per 1000 kg) and the coverage code of level
    flight."""
    mach, alt_ft, mass_kg = (
        np.ravel(v) for v in np.broadcast_arrays(mach, alt_ft, mass_kg)
    )
    sat = atmos.isa_temperature(alt_ft) + DT_ISA
    zero = np.zeros(len(mach))
    x = np.column_stack(
        [
            mach,
            np.log(atmos.isa_delta(alt_ft)),
            np.log(mass_kg),
            zero,  # sin_gamma: level flight
            zero,  # acc_in: constant speed
            np.log(sat / atmos.T0),
        ]
    )
    ff, code = predict(model, x, coverage=True)
    tas_kt = mach * atmos.sound_speed(sat) / atmos.KT
    return ff, 1000.0 * tas_kt / ff, code


def sar_curves(model):
    """SAR against Mach for each altitude and mass."""
    out = {}
    for a in ALTS:
        for w in MASSES:
            out[a, w] = cruise(model, MACH, a, w)
    return out


def best_altitude(model, masses, alts, region="data"):
    """For each mass: (mass, altitude, Mach, SAR, W/delta in t, coverage code) of the
    largest SAR over the states inside the data coverage (region 'data') or inside
    the model coverage (region 'model', the bounds of an optimizer; the code then
    only labels the chosen state)."""
    rows = []
    for w in masses:
        M, A = np.meshgrid(MACH, alts, indexing="ij")
        _, sar, code = cruise(model, M, A, w)
        if region == "data":
            inside = code == "data"
        else:
            sat = atmos.isa_temperature(A.ravel()) + DT_ISA
            z = np.zeros(M.size)
            x = np.column_stack(
                [
                    M.ravel(),
                    np.log(atmos.isa_delta(A.ravel())),
                    np.full(M.size, np.log(w)),
                ]
                + [z, z, np.log(sat / atmos.T0)]
            )
            inside = in_model_coverage(model.coverage, x)
        sar = np.where(inside, sar, -np.inf).reshape(M.shape)
        if not np.isfinite(sar).any():
            rows.append((w, None, None, None, None, None))
            continue
        i, j = np.unravel_index(np.argmax(sar), sar.shape)
        wd = w / float(atmos.isa_delta(alts[j])) / 1000.0
        c = code.reshape(M.shape)[i, j]
        rows.append((w, alts[j], MACH[i], sar[i, j], wd, str(c)))
    return rows


# Plot style of the README figures (the same as in the aerox README).
COLORS = ("#2a78d6", "#eb6834", "#1baf7a")
INK, INK2, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#ebeae6", "#c9c8c2", "#fcfcfb"
STYLE = {
    "font.family": ["IBM Plex Sans", "DejaVu Sans"],
    "font.size": 9.5,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.labelcolor": INK2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "xtick.major.pad": 6,
    "ytick.major.pad": 6,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "legend.labelcolor": INK2,
    "lines.linewidth": 2.0,
    "lines.solid_capstyle": "round",
}


def titles(ax, title, subtitle, above=0.0):
    """A bold title and a subtitle, left-aligned, `above` points over the axes."""
    lift = 12 * subtitle.count("\n")  # a subtitle of several lines
    for text, dy, size, color, weight in (
        (title, 22 + lift, 12, INK, "semibold"),
        (subtitle, 6, 9.5, INK2, "normal"),
    ):
        ax.annotate(
            text,
            (0, 1),
            xycoords="axes fraction",
            xytext=(0, above + dy),
            textcoords="offset points",
            fontsize=size,
            color=color,
            fontweight=weight,
            va="bottom",
        )


def plot(curves, rows, wide, cov, out_dir, label):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save = dict(dpi=150, bbox_inches="tight", pad_inches=0.15)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(ALTS), figsize=(9, 3.4), sharey=True)
        fig.subplots_adjust(left=0.08, right=0.99, bottom=0.14, top=0.84, wspace=0.12)
        for ax, a in zip(axes, ALTS, strict=True):
            for w, c in zip(MASSES, COLORS, strict=True):
                _, sar, code = curves[a, w]
                # dashed over the whole model coverage, solid on top inside the data
                # coverage: the curve has no gap at the border
                data, model = code == "data", code != "outside"
                ax.plot(
                    MACH,
                    np.where(model, sar, np.nan),
                    color=c,
                    lw=1.0,
                    ls=(0, (4, 2.5)),
                )
                ax.plot(
                    MACH,
                    np.where(data, sar, np.nan),
                    color=c,
                    label=f"{w / 1000:.0f} t",
                )
                ok = np.where(code != "outside", sar, -np.inf)
                i = int(np.argmax(ok))
                ax.plot(MACH[i], sar[i], "o", color=c, ms=6, mfc=SURFACE, mew=1.5)
            ax.axvline(MMO, color=AXIS, lw=1.0, zorder=0)
            ax.set_xlabel("Mach")
            ax.set_title(f"{a:,.0f} ft", loc="left", fontsize=9.5, color=INK)
        axes[0].annotate(
            "MMO",
            (MMO, 1),
            xycoords=("data", "axes fraction"),
            xytext=(-3, -2),
            textcoords="offset points",
            ha="right",
            va="top",
            fontsize=8.5,
            color=INK2,
        )
        axes[0].set_ylabel("Specific air range (NM per 1000 kg)")
        axes[-1].legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), handlelength=1.5)
        titles(
            axes[0],
            f"Specific air range by Mach · A320 {label}",
            f"Level flight, ISA {DT_ISA:+.0f} K. Solid lines show data coverage. "
            "Dashed lines show extrapolation. Circles mark grid maxima.",
            above=18,
        )
        p1 = out_dir / "sar_mach.png"
        fig.savefig(p1, **save)
        plt.close(fig)

        ok = [r for r in rows if r[1] is not None]
        okw = [r for r in wide if r[1] is not None]
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        fig.subplots_adjust(left=0.14, right=0.98, bottom=0.14, top=0.84)
        lv, reg = cov["data"]["phases"]["level"], cov["model"]
        w = np.linspace(min(r[0] for r in rows), max(r[0] for r in rows), 50)
        ax.axhline(
            reg["alt_ft"][1],
            color=INK2,
            lw=1.0,
            label=f"Model coverage limit, {reg['alt_ft'][1]:,.0f} ft",
        )
        ax.plot(
            w / 1000,
            atmos.alt_from_delta(w / (1000.0 * lv["wd_t"][1])),
            color=COLORS[1],
            lw=1.5,
            ls=(0, (4, 3)),
            label=f"Data coverage limit, W/\u03b4 = {lv['wd_t'][1]:.0f} t",
        )
        ax.axhline(
            lv["alt_ft"][1],
            color=COLORS[2],
            lw=1.5,
            ls=(0, (1, 2)),
            label=f"Data coverage limit, {lv['alt_ft'][1]:,.0f} ft",
        )
        ax.plot(
            [r[0] / 1000 for r in okw],
            [r[1] for r in okw],
            "o",
            ls=(0, (4, 2.5)),
            lw=1.0,
            color=COLORS[0],
            ms=5,
            mfc=SURFACE,
            mew=1.2,
            label="Best altitude, model coverage",
        )
        ax.plot(
            [r[0] / 1000 for r in ok],
            [r[1] for r in ok],
            "o-",
            color=COLORS[0],
            ms=6,
            mec=SURFACE,
            mew=1.5,
            label="Best altitude, data coverage",
        )
        ax.set_xlabel("Mass (1000 kg)")
        ax.set_ylabel("Pressure altitude (ft)")
        h, labels = ax.get_legend_handles_labels()
        ax.legend(h[::-1], labels[::-1], loc="lower left")
        ax.set_ylim(top=reg["alt_ft"][1] + 500)
        titles(
            ax,
            f"Altitude of maximum specific air range · A320 {label}",
            "Altitude grid spacing is 500 ft. Solid lines show results "
            "within data coverage.\nDashed blue shows the wider envelope.",
        )
        p2 = out_dir / "best_altitude.png"
        fig.savefig(p2, **save)
        plt.close(fig)
    return p1, p2


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plot", action="store_true", help="write two PNG figures")
    ap.add_argument("--out-dir", default="examples/output", help="folder of the PNGs")
    ap.add_argument("--tier", choices=["osint", "recorder"], default="osint")
    args = ap.parse_args()
    label = "ACARS" if args.tier == "osint" else "CFM56-5B recorder"

    model = load(MODEL, tier=args.tier)
    curves = sar_curves(model)
    print(f"grid maximum SAR, level flight, ISA {DT_ISA:+.0f} K ({MODEL} {label})")
    print(f"  {'altitude ft':>11s} {'mass kg':>8s} {'Mach':>6s} {'SAR':>6s}  coverage")
    for (a, w), (_, sar, code) in curves.items():
        i = int(np.argmax(np.where(code != "outside", sar, -np.inf)))
        valid = np.flatnonzero(code != "outside")
        flag = " (search boundary)" if i in (valid[0], valid[-1]) else ""
        print(f"  {a:11.0f} {w:8.0f} {MACH[i]:6.3f} {sar[i]:6.1f}  {code[i]}{flag}")
    print("  SAR in NM per 1000 kg")

    masses = np.arange(52000.0, 68001.0, 2000.0)
    top = model.aircraft.alt_ft[1]  # highest altitude of the aircraft settings
    alts = np.arange(25000.0, top + 1.0, 500.0)
    rows = best_altitude(model, masses, alts)
    wide = best_altitude(model, masses, alts, "model")
    print(
        "\nbest altitude against mass: largest SAR over Mach and altitude, inside "
        "the data coverage and inside the model coverage"
    )
    print(
        f"  {'mass kg':>8s} | {'altitude ft':>11s} {'Mach':>6s} {'SAR':>6s} "
        f"{'W/delta t':>9s} | {'altitude ft':>11s} {'Mach':>6s} {'SAR':>6s}  coverage"
    )
    for r, f in zip(rows, wide, strict=True):
        left = (
            "no state in the data coverage".center(37)
            if r[1] is None
            else f"{r[1]:11.0f} {r[2]:6.3f} {r[3]:6.1f} {r[4]:9.1f}"
        )
        print(f"  {r[0]:8.0f} | {left} | {f[1]:11.0f} {f[2]:6.3f} {f[3]:6.1f}  {f[5]}")
    cov = model.coverage
    lv, reg = cov["data"]["phases"]["level"], cov["model"]
    print(
        f"  data coverage of level flight: Mach up to {lv['mach'][1]:.3f}, altitude "
        f"up to {lv['alt_ft'][1]:.0f} ft, W/delta up to {lv['wd_t'][1]:.1f} t; model "
        f"coverage: Mach up to {reg['mach'][1]:.2f}, altitude up to "
        f"{reg['alt_ft'][1]:.0f} ft. The best state can lie on these limits "
        "(altitude step 500 ft)"
    )

    if args.plot:
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            print("\n--plot needs matplotlib: uv run --group examples ...")
            return
        for p in plot(curves, rows, wide, model.coverage, args.out_dir, label):
            print(f"wrote {p}")


if __name__ == "__main__":
    main()
