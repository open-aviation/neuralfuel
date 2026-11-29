# Run: uv run examples/10_osint_tier.py
# Figure: uv run --group examples examples/10_osint_tier.py --plot
"""OSINT-tier models: cruise fuel flow, accuracy statement and the A320 test.

An OSINT-tier model has the shape of the fuel flow from physics and the level from
fuel totals in public ACARS messages. Its accuracy statement (model.accuracy) gives
the cruise fuel error and the systematic uncertainty: an estimated bias of the same
percentage at every state. The script loads four OSINT-tier models of different size
classes with tier="osint" (no OsintTierWarning) and computes the fuel flow in level
flight at the example state of each model card (altitude, mass and temperature) and
the Mach ranges at that state inside the data coverage of the model (the cruise fuel
totals of its level: the accuracy statement holds there) and inside its model coverage
(physically consistent, not tested by data; neuralfuel.support.coverage_of).

Then it compares the A320 CFM56-5B OSINT-tier model with the A320 CFM56-5B recorder
model, the only OSINT-tier model with a test against flight-recorder data. The
comparison uses only the cruise states inside the data coverage of both models.

Run from the repository root:

    uv run examples/10_osint_tier.py
    uv run --group examples examples/10_osint_tier.py --plot --out-dir DIR

--plot writes osint_tier.png, the A320 comparison (needs matplotlib, dependency group
'examples'). Run time: a few seconds.
"""

import argparse
from pathlib import Path

import numpy as np

from neuralfuel import atmos
from neuralfuel.inference import predict
from neuralfuel.model import load
from neuralfuel.support import coverage_of

# (type, engine family, label of the engine, typical cruise state of the model card:
# Mach, pressure altitude ft, mass kg, ISA deviation K)
MODELS = (
    ("a20n", "leap_1a", "LEAP-1A", (0.772, 37900.0, 65000.0, 5.0)),
    ("b738", "cfm56_7b", "CFM56-7B", (0.79, 38500.0, 61000.0, 5.0)),
    ("a359", "trent_xwb", "Trent XWB", (0.85, 38000.0, 224000.0, 4.0)),
    ("b77w", "ge90_115b", "GE90-115B", (0.83, 32000.0, 297000.0, 5.0)),
)
MACH = np.round(np.arange(0.60, 0.9001, 0.001), 3)

# A320 comparison: the example state of the OSINT-tier model card and a grid of
# cruise states; only the states inside the data coverage of both models count.
A320_STATE = (0.783, 35000.0, 65000.0, 6.0)
A320_MACH = np.round(np.arange(0.70, 0.8201, 0.001), 3)
A320_ALTS = np.arange(33000.0, 38001.0, 500.0)
A320_MASSES = np.arange(59000.0, 69001.0, 2000.0)


def inputs(mach, alt_ft, mass_kg, dT_isa_k):
    """Model inputs of level flight at constant speed."""
    mach = np.atleast_1d(np.asarray(mach, dtype=float))
    zero = np.zeros(len(mach))
    sat = atmos.isa_temperature(alt_ft) + dT_isa_k
    return np.column_stack(
        [
            mach,
            np.full(len(mach), np.log(atmos.isa_delta(alt_ft))),
            np.full(len(mach), np.log(mass_kg)),
            zero,  # sin_gamma: level flight
            zero,  # acc_in: constant speed
            np.full(len(mach), np.log(sat / atmos.T0)),
        ]
    )


def curve(model, state, mach=MACH):
    """Mach values inside the model coverage at the state, their fuel flow (kg/h) and
    their coverage codes ('data' or 'model')."""
    _, alt, mass, dt = state
    code = coverage_of(model.coverage, inputs(mach, alt, mass, dt))
    for inside in (code != "outside", code == "data"):
        if not np.all(np.diff(np.flatnonzero(inside)) == 1):
            raise ValueError("the Mach values of a coverage are not one range")
    ok = code != "outside"
    return mach[ok], predict(model, inputs(mach[ok], alt, mass, dt)), code[ok]


def data_range(mach, code):
    """'low to high' of the Mach values inside the data coverage, or 'none'."""
    m = mach[code == "data"]
    return f"{m[0]:.3f} to {m[-1]:.3f}" if len(m) else "none"


def results():
    out = []
    for type_, engine, label, state in MODELS:
        model = load(type_, engine=engine, tier="osint")
        mach, ff, code = curve(model, state)
        ff0 = float(predict(model, inputs(state[0], *state[1:]))[0])
        out.append((type_, label, state, model, mach, code, ff0))
    return out


def a320_comparison():
    """The A320 CFM56-5B OSINT-tier model against the recorder model.

    Returns the curves of both models at A320_STATE, each inside its own model
    coverage with the coverage codes, the difference 100 (F_osint / F_recorder - 1)
    in % against Mach at each grid state (altitude, mass) inside the data coverage
    of both models, the accuracy statement of the OSINT-tier model and the MMO of the
    aircraft settings."""
    rec = load("a320", engine="cfm56_5b")  # the recorder model
    osint = load("a320", engine="cfm56_5b", tier="osint")
    dt = A320_STATE[3]
    curves = {
        "recorder": curve(rec, A320_STATE, A320_MACH),
        "osint": curve(osint, A320_STATE, A320_MACH),
    }
    diff = {}
    for alt in A320_ALTS:
        for mass in A320_MASSES:
            x = inputs(A320_MACH, alt, mass, dt)
            ok = (coverage_of(rec.coverage, x) == "data") & (
                coverage_of(osint.coverage, x) == "data"
            )
            if ok.any():
                r = predict(osint, x[ok]) / predict(rec, x[ok])
                diff[alt, mass] = (A320_MACH[ok], 100.0 * (r - 1.0))
    if rec.aircraft.mmo != osint.aircraft.mmo:
        raise ValueError("the two models have a different MMO")
    return curves, diff, osint.accuracy, osint.aircraft.mmo


def by_altitude(diff):
    """Mean difference over the masses at each altitude, against Mach: at the Mach
    values where every mass of the altitude has a value."""
    out = {}
    for alt in sorted({k[0] for k in diff}):
        curves = [v for k, v in diff.items() if k[0] == alt]
        grid = np.full((len(curves), len(A320_MACH)), np.nan)
        for i, (m, d) in enumerate(curves):
            grid[i, np.searchsorted(A320_MACH, m)] = d
        full = np.isfinite(grid).all(0)
        if full.any():
            out[alt] = (A320_MACH[full], grid[:, full].mean(0))
    return out


def spread(y, gap):
    """Positions near y, in the same order, at least gap apart."""
    order = np.argsort(y)
    pos = np.asarray(y, dtype=float)[order]
    for _ in range(100):
        moved = False
        for i in range(len(pos) - 1):
            d = pos[i + 1] - pos[i]
            if d < gap - 1e-9:
                shift = (gap - d) / 2
                pos[i] -= shift
                pos[i + 1] += shift
                moved = True
        if not moved:
            break
    out = np.empty_like(pos)
    out[order] = pos
    return out


# Plot style of the README figures (the same as in examples/02_cruise_performance.py).
BLUE, ORANGE = "#2a78d6", "#eb6834"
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


def plot(comparison, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curves, diff, acc, mmo = comparison
    su = acc["systematic_uncertainty_pct"]
    m0, alt0, mass0, dt = A320_STATE
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save = dict(dpi=150, bbox_inches="tight", pad_inches=0.15)
    with plt.rc_context(STYLE):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.6))
        fig.subplots_adjust(left=0.08, right=0.99, bottom=0.14, top=0.80, wspace=0.22)

        # (a) fuel flow of both models at the example state of the model card: solid
        # inside the data coverage, thin dashed inside the model coverage only
        mach, ff, code = curves["osint"]
        do = code == "data"
        ax1.fill_between(
            mach[do],
            ff[do] * (1 - su / 100),
            ff[do] * (1 + su / 100),
            color=ORANGE,
            alpha=0.15,
            lw=0,
        )
        mr, fr, cr = curves["recorder"]
        dr = cr == "data"
        for m, f, d, c in ((mach, ff, do, ORANGE), (mr, fr, dr, BLUE)):
            ax1.plot(m, f, color=c, lw=1.0, ls=(0, (4, 2.5)))
            ax1.plot(m[d], f[d], color=c)
        i = int(np.searchsorted(mr, 0.725))
        ax1.annotate(
            f"recorder model,\ndata to Mach {mr[dr][-1]:.3f}",
            (mr[i], fr[i]),
            xytext=(4, -8),
            textcoords="offset points",
            color=BLUE,
            va="top",
            linespacing=1.3,
        )
        j = int(np.flatnonzero(do)[0])
        ax1.annotate(
            f"OSINT-tier model,\ndata Mach {mach[do][0]:.3f} to {mach[do][-1]:.3f},"
            f"\nband \u00b1{su:g} %",
            (mach[j], ff[j] * (1 + su / 100)),
            xytext=(-8, 4),
            textcoords="offset points",
            color=ORANGE,
            ha="right",
            va="bottom",
            linespacing=1.3,
        )
        # MMO of the aircraft settings: the x axis ends just past it.
        ax1.axvline(mmo, color=INK2, lw=0.8, ls=(0, (4, 3)))
        ax1.annotate(
            f"MMO {mmo:g}",
            (mmo, 0),
            xycoords=("data", "axes fraction"),
            xytext=(-4, 4),
            textcoords="offset points",
            color=INK2,
            ha="right",
            va="bottom",
            fontsize=8.5,
        )
        ax1.set_xlim(A320_MACH[0], mmo + 0.006)
        ax1.set_xticks(np.arange(0.70, mmo + 0.0001, 0.02))
        ax1.set_xlabel("Mach")
        ax1.set_ylabel("Fuel flow (kg/h)")
        ax1.set_ylim(bottom=fr[0] - 70)  # room for the label under the blue curve
        ax1.set_title(
            f"Fuel flow at {alt0:,.0f} ft, {mass0 / 1000:.0f} t",
            loc="left",
            fontsize=9.5,
            color=INK,
        )

        # (b) difference by altitude: the mean over the masses at each altitude
        m_lo = min(v[0][0] for v in diff.values())
        m_hi = max(v[0][-1] for v in diff.values())
        mean = float(np.concatenate([v[1] for v in diff.values()]).mean())
        ax2.axhspan(-su, su, color=ORANGE, alpha=0.10, lw=0)
        ax2.axhline(0, color=AXIS, lw=0.8)
        by_alt = by_altitude(diff)
        colors = plt.get_cmap("Oranges")(np.linspace(0.5, 1.0, len(by_alt)))
        ends = []
        for (alt, (m, d)), c in zip(by_alt.items(), colors, strict=True):
            ax2.plot(m, d, color=c, lw=1.6)
            ends.append((d[-1], alt, c, m[-1]))
        # Labels at the line ends, moved apart so that they do not overlap.
        gap = 0.42  # minimum vertical distance of two labels (%)
        ys = spread([e[0] for e in ends], gap)
        x_lab = m_hi + 0.003
        for (y_end, alt, c, x_end), y in zip(ends, ys, strict=True):
            ax2.plot([x_end, x_lab - 0.0005], [y_end, y], color=c, lw=0.6)
            ax2.text(x_lab, y, f"{alt:,.0f} ft", color=c, va="center", fontsize=8.5)
        ax2.text(
            m_lo,
            -su + 0.25,
            f"mean of all {len(diff)} states {mean:+.1f} %".replace("-", "\u2212"),
            color=INK2,
            va="bottom",
            fontsize=8.5,
        )
        ax2.text(
            m_lo,
            su - 0.25,
            f"estimated systematic uncertainty \u00b1{su:g} %",
            color=ORANGE,
            va="top",
            fontsize=8.5,
        )
        ax2.set_xlim(m_lo - 0.002, m_hi + 0.012)
        ax2.set_xticks(np.arange(np.ceil(m_lo * 100 - 1e-6) / 100, m_hi + 0.0001, 0.01))
        ax2.set_ylim(-3.3, 3.3)
        ax2.set_yticks(range(-3, 4, 1))
        ax2.set_xlabel("Mach")
        ax2.set_ylabel("OSINT-tier against recorder (%)")
        ax2.set_title(
            "Difference where both models have data coverage, mean over the masses",
            loc="left",
            fontsize=9.5,
            color=INK,
        )
        titles(
            ax1,
            "A320 CFM56-5B: the OSINT-tier model against the recorder model",
            f"Level flight, ISA {dt:+.0f} K. Solid: data coverage; thin dashed: model "
            "coverage only (physics, not tested by data). The band is an estimate.",
            above=18,
        )
        p = out_dir / "osint_tier.png"
        fig.savefig(p, **save)
        plt.close(fig)
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plot", action="store_true", help="write one PNG figure")
    ap.add_argument("--out-dir", default="examples/output", help="folder of the PNG")
    args = ap.parse_args()

    rows = results()
    print("cruise fuel flow of OSINT-tier models, level flight at the model card state")
    print(
        f"  {'type':<5s} {'engine':<10s} {'altitude ft':>11s} {'mass kg':>8s} "
        f"{'ISA K':>5s} {'Mach':>5s} {'kg/h':>6s} {'syst. %':>7s} {'error %':>7s}  "
        f"{'Mach, data coverage':>19s}  Mach, model coverage"
    )
    for type_, label, (m0, alt, mass, dt), model, mach, code, ff0 in rows:
        acc = model.accuracy
        print(
            f"  {type_.upper():<5s} {label:<10s} {alt:11.0f} {mass:8.0f} {dt:+5.0f} "
            f"{m0:5.3f} {ff0:6.0f} {acc['systematic_uncertainty_pct']:7.1f} "
            f"{acc['cruise_fuel_error_pct']:7.1f}  {data_range(mach, code):>19s}  "
            f"{mach[0]:.3f} to {mach[-1]:.3f}"
        )
    print(
        "  syst.: systematic uncertainty, the same bias at every state; error: cruise "
        "fuel error at one state. The accuracy statement holds in the data coverage\n"
        "  (cruise only); in the model coverage only the model is physically "
        "consistent, not tested by data"
    )

    comparison = a320_comparison()
    _, diff, acc, _ = comparison
    d = np.concatenate([v[1] for v in diff.values()])
    alts = sorted({k[0] for k in diff})
    masses = sorted({k[1] for k in diff})
    print(
        "\nA320 CFM56-5B, OSINT-tier model against the recorder model, level flight, "
        f"ISA {A320_STATE[3]:+.0f} K"
    )
    print(
        f"  {len(diff)} states inside both data coverages: {alts[0]:,.0f} to "
        f"{alts[-1]:,.0f} ft, {masses[0]:,.0f} to {masses[-1]:,.0f} kg, Mach "
        f"{min(v[0][0] for v in diff.values()):.3f} to "
        f"{max(v[0][-1] for v in diff.values()):.3f}"
    )
    print(
        f"  difference: mean {d.mean():+.2f} %, from {d.min():+.2f} to {d.max():+.2f} "
        f"%; systematic uncertainty of the OSINT-tier model "
        f"{acc['systematic_uncertainty_pct']:g} %"
    )
    print("  mean difference over the masses and Mach, by altitude:")
    for alt, (_, d_alt) in by_altitude(diff).items():
        print(f"    {alt:6,.0f} ft {d_alt.mean():+.2f} %")

    if args.plot:
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            print("\n--plot needs matplotlib: uv run --group examples ...")
            return
        print(f"wrote {plot(comparison, args.out_dir)}")


if __name__ == "__main__":
    main()
