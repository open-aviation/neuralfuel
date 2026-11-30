# Run: uv run examples/10_osint_tier.py
# Figure: uv run --group examples examples/10_osint_tier.py --plot
"""OSINT-tier models: cruise fuel flow and the A320 recorder comparison.

The shared OSINT networks learn from fuel consumed between public ACARS reports.
This example evaluates four models in steady cruise and reports the Mach range
covered by their training observations.

Then it compares the A320 CFM56-5B OSINT-tier model (the direct ACARS fit, trained
jointly on climb and cruise) with the A320 CFM56-5B recorder model (standard size),
the only OSINT-tier model with a test against flight-recorder data. The cruise
comparison uses only the cruise states inside the data coverage of both models.
The energy-rate comparison sweeps the energy rate eps = sin_gamma + acc_in from
descent through cruise to climb at one state and at constant speed. Both
comparisons show how far the two models differ, not how far either one is from the
measured fuel flow: the measured accuracy is in the model card of the A320.

Run from the repository root:

    uv run examples/10_osint_tier.py
    uv run --group examples examples/10_osint_tier.py --plot --out-dir DIR

--plot writes osint_tier.png, the A320 comparison: cruise (panels a and b) and energy
rate (panels c and d) (needs matplotlib, dependency group 'examples'). Run time: a few
seconds.
"""

import argparse
from pathlib import Path

import numpy as np

from neuralfuel import atmos
from neuralfuel.inference import predict
from neuralfuel.model import load
from neuralfuel.support import coverage_of

# (type, engine family, label of the engine, example cruise state:
# Mach, pressure altitude ft, mass kg, ISA deviation K)
MODELS = (
    ("a20n", "leap_1a", "LEAP-1A", (0.772, 37900.0, 65000.0, 5.0)),
    ("b738", "cfm56_7b", "CFM56-7B", (0.79, 38500.0, 61000.0, 5.0)),
    ("a359", "trent_xwb", "Trent XWB", (0.85, 38000.0, 224000.0, 4.0)),
    ("b77w", "ge90_115b", "GE90-115B", (0.83, 32000.0, 297000.0, 5.0)),
)
MACH = np.round(np.arange(0.60, 0.9001, 0.001), 3)

# A320 comparison: the example state and a grid of
# cruise states; only the states inside the data coverage of both models count.
# The recorder data coverage of climb starts at ISA +6.8 K, so that the state has ISA
# +10 K. In cruise the two models scale with the same temperature rule, so the
# difference between them does not depend on the temperature.
A320_STATE = (0.76, 34000.0, 62000.0, 10.0)
A320_MACH = np.round(np.arange(0.70, 0.8201, 0.001), 3)
A320_ALTS = np.arange(33000.0, 38001.0, 500.0)
A320_MASSES = np.arange(59000.0, 69001.0, 2000.0)
# Energy-rate sweep at constant speed (eps = sin_gamma): descent to climb. The three
# altitudes are inside the data coverage of climb and of level flight.
EPS = np.round(np.arange(-0.08, 0.0801, 0.001), 3)
EPS_ALTS = (32000.0, 34000.0, 36000.0)


def inputs(mach, alt_ft, mass_kg, dT_isa_k, eps=0.0):
    """Model inputs at constant speed: level flight, or the energy rate eps =
    sin_gamma (climb above 0, descent below 0)."""
    mach, eps = np.broadcast_arrays(
        np.atleast_1d(np.asarray(mach, dtype=float)),
        np.atleast_1d(np.asarray(eps, dtype=float)),
    )
    sat = atmos.isa_temperature(alt_ft) + dT_isa_k
    return np.column_stack(
        [
            mach,
            np.full(len(mach), np.log(atmos.isa_delta(alt_ft))),
            np.full(len(mach), np.log(mass_kg)),
            eps,  # sin_gamma
            np.zeros(len(mach)),  # acc_in: constant speed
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
        out.append((type_, label, state, mach, code, ff0))
    return out


def a320_comparison():
    """The A320 CFM56-5B OSINT-tier model against the recorder model.

    Returns the curves of both models at A320_STATE, each inside its own model
    coverage with the coverage codes, the difference 100 (F_osint / F_recorder - 1)
    in % against Mach at each grid state (altitude, mass) inside the data coverage
    of both models, and the MMO of the aircraft settings."""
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
    return curves, diff, osint.aircraft.mmo


def energy_response(rec=None, osint=None):
    """Fuel flow of both A320 models against the energy rate eps at constant speed.

    Returns the fuel flow and the coverage codes ('data', 'model' or 'outside') of
    the recorder and the OSINT-tier model at A320_STATE, and the difference
    100 (F_osint / F_recorder - 1) in % at each altitude of EPS_ALTS with the
    combined code: 'data' if both models are inside the data coverage, 'outside' if
    one is outside its model coverage, else 'model'."""
    rec = rec or load("a320", engine="cfm56_5b")
    osint = osint or load("a320", engine="cfm56_5b", tier="osint")
    m, alt, mass, dt = A320_STATE
    out = {}
    for name, model in (("recorder", rec), ("osint", osint)):
        x = inputs(m, alt, mass, dt, EPS)
        out[name] = (predict(model, x), coverage_of(model.coverage, x))
    diff = {}
    for a in EPS_ALTS:
        x = inputs(m, a, mass, dt, EPS)
        codes = np.array([coverage_of(k.coverage, x) for k in (rec, osint)])
        code = np.where((codes == "data").all(0), "data", "model")
        code = np.where((codes == "outside").any(0), "outside", code)
        ratio = predict(osint, x) / predict(rec, x)
        diff[a] = (100.0 * (ratio - 1.0), code)
    return out, diff


def tas_fpm(state=None):
    """True airspeed of a state in ft/min: the vertical speed at the energy rate 1."""
    m, alt, _, dt = state or A320_STATE
    sat = atmos.isa_temperature(alt) + dt
    return m * atmos.sound_speed(sat) / atmos.FT * 60.0


def runs(code, kind):
    """The indices of each sample of `kind` in `code`, plus the sample before and the
    one after, so that the lines of two kinds touch."""
    hit = code == kind
    return hit | np.r_[hit[1:], False] | np.r_[False, hit[:-1]]


# Line style of a coverage code: data, model coverage only, outside (an extrapolation).
LINES = {"data": "-", "model": (0, (4, 2.5)), "outside": (0, (1, 2))}


def draw(ax, x, y, code, color, lw=2.0):
    """The line (x, y): solid inside the data coverage, thin dashed inside the model
    coverage only, thin dotted outside the model coverage."""
    for kind, ls in LINES.items():
        if (code == kind).any():
            ax.plot(x, np.where(runs(code, kind), y, np.nan), color=color,
                    lw=lw if kind == "data" else 1.0, ls=ls)  # fmt: skip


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


def plot(comparison, energy, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    curves, diff, mmo = comparison
    flows, ediff = energy
    m0, alt0, mass0, dt = A320_STATE
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save = dict(dpi=150, bbox_inches="tight", pad_inches=0.15)
    with plt.rc_context(STYLE):
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(9, 7.9))
        fig.subplots_adjust(
            left=0.08, right=0.985, bottom=0.115, top=0.855, wspace=0.24, hspace=0.5
        )

        # (a) fuel flow of both models at the example state: solid inside the data
        # coverage, thin dashed inside the model coverage only
        mach, ff, code = curves["osint"]
        do = code == "data"
        mr, fr, cr = curves["recorder"]
        dr = cr == "data"
        for m, f, d, c in ((mach, ff, do, ORANGE), (mr, fr, dr, BLUE)):
            ax1.plot(m, f, color=c, lw=1.0, ls=(0, (4, 2.5)))
            ax1.plot(m[d], f[d], color=c)
        ax1.annotate(
            f"recorder model,\ndata to Mach {mr[dr][-1]:.3f}",
            (0.745, 2290),
            color=BLUE,
            va="bottom",
            linespacing=1.3,
        )
        j = int(np.flatnonzero(do)[0])
        ax1.annotate(
            f"ACARS model,\ndata Mach {mach[do][0]:.3f} to {mach[do][-1]:.3f}",
            (mach[j], ff[j]),
            xytext=(0.702, 2580),
            textcoords="data",
            color=ORANGE,
            ha="left",
            va="bottom",
            linespacing=1.3,
            arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.6, shrinkA=2, shrinkB=1),
        )
        # The state of the energy-rate panels.
        k = int(np.searchsorted(mach, m0))
        ax1.plot([m0, m0], [ff[k], fr[int(np.searchsorted(mr, m0))]], color=INK2,
                 lw=0.8, marker="o", ms=3.5, mfc=SURFACE, mew=0.9)  # fmt: skip
        ax1.annotate(
            "level state in (c)",
            (m0, fr[int(np.searchsorted(mr, m0))]),
            xytext=(5, -9),
            textcoords="offset points",
            color=INK2,
            va="top",
            fontsize=8.5,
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
        ax1.set_title(
            f"(a) Cruise fuel flow at {alt0:,.0f} ft, {mass0 / 1000:.0f} t",
            loc="left",
            fontsize=9.5,
            color=INK,
        )

        # (b) difference by altitude: the mean over the masses at each altitude
        m_lo = min(v[0][0] for v in diff.values())
        m_hi = max(v[0][-1] for v in diff.values())
        mean = float(np.concatenate([v[1] for v in diff.values()]).mean())
        ax2.axhline(0, color=AXIS, lw=0.8)
        by_alt = by_altitude(diff)
        colors = plt.get_cmap("Oranges")(np.linspace(0.5, 1.0, len(by_alt)))
        ends = []
        for (alt, (m, d)), c in zip(by_alt.items(), colors, strict=True):
            ax2.plot(m, d, color=c, lw=1.6)
            if alt % 1000 == 0:
                ends.append((d[-1], alt, c, m[-1]))
        # Labels at the line ends, moved apart so that they do not overlap.
        gap = 0.42  # minimum vertical distance of two labels (%)
        ys = spread([e[0] for e in ends], gap)
        x_lab = m_hi + 0.003
        for (y_end, alt, c, x_end), y in zip(ends, ys, strict=True):
            ax2.plot([x_end, x_lab - 0.0005], [y_end, y], color=c, lw=0.6)
            ax2.text(x_lab, y, f"{alt:,.0f} ft", color=c, va="center", fontsize=8.5)
        ax2.set_xlim(m_lo - 0.002, m_hi + 0.012)
        ax2.set_xticks(np.arange(np.ceil(m_lo * 100 - 1e-6) / 100, m_hi + 0.0001, 0.01))
        ax2.margins(y=0.15)
        ax2.set_xlabel("Mach")
        ax2.set_ylabel("ACARS against recorder (%)")
        ax2.set_title(
            f"(b) Cruise difference over shared states (mean {mean:+.1f} %)",
            loc="left",
            fontsize=9.5,
            color=INK,
        )

        # (c) fuel flow against the energy rate at the state of (a), (d) the
        # difference at three altitudes. Bands: level flight (vertical speed within
        # the level rule of the phase rule) and the descent that is outside the
        # model coverage of the ACARS model.
        tas = tas_fpm()
        level = 300.0 / tas  # eps of the level rule
        f_o, c_o = flows["osint"]
        f_r, c_r = flows["recorder"]
        out = EPS[c_o == "outside"]
        data_hi = EPS[c_o == "data"][-1]
        vs_ticks = np.arange(-3000, 3001, 1000)
        for ax in (ax3, ax4):
            ax.set_xlim(EPS[0], EPS[-1])
            ax.set_xticks(np.arange(-0.08, 0.0801, 0.02))
            ax.set_xticklabels(
                [
                    f"{e:+.2f}".replace("-", "−") if abs(e) > 1e-9 else "0"
                    for e in ax.get_xticks()
                ]
            )
            ax.set_xlabel("Energy rate ε = sin γ at constant speed", labelpad=2)
        ax3.axvspan(EPS[0], out[-1], color="#f2f1ed", lw=0, zorder=0)
        ax3.axvspan(-level, level, color="#e6e5e0", lw=0, zorder=0)
        sec = ax3.secondary_xaxis(
            -0.17, functions=(lambda e: e * tas, lambda v: v / tas)
        )
        sec.set_xticks(vs_ticks)
        sec.set_xticklabels(
            [f"{v:+,}".replace("-", "−") if v else "0" for v in vs_ticks]
        )
        sec.set_xlabel("Vertical speed at 34,000 ft (ft/min)", labelpad=2)
        sec.spines["bottom"].set_visible(False)
        sec.tick_params(color=INK2, labelcolor=INK2, length=0, pad=4)
        for code, f, c in ((c_o, f_o, ORANGE), (c_r, f_r, BLUE)):
            draw(ax3, EPS, f, code, c)
        ax3.set_ylim(0, 6300)
        ax3.set_ylabel("Fuel flow (kg/h)")
        ax3.set_title(
            f"(c) Fuel flow at Mach {m0:.2f}, {alt0:,.0f} ft, {mass0 / 1000:.0f} t",
            loc="left",
            fontsize=9.5,
            color=INK,
        )
        top = ax3.get_xaxis_transform()
        for x, text in ((-0.04, "descent"), (0.0, "cruise"), (0.04, "climb")):
            ax3.text(x, 0.955, text, transform=top, ha="center", va="center",
                     color=INK2, fontsize=8.5, fontweight="semibold")  # fmt: skip
        ax3.text(-0.04, 0.89, "ACARS model:\nexperimental", transform=top, ha="center",
                 va="top", color=INK2, fontsize=8.5, linespacing=1.25)  # fmt: skip
        ax3.annotate(
            f"ACARS model,\ndata coverage to ε {data_hi:.3f}",
            (0.046, f_o[EPS == 0.046][0]),
            xytext=(-12, 6),
            textcoords="offset points",
            color=ORANGE,
            ha="right",
            va="bottom",
            linespacing=1.3,
        )
        ax3.annotate(
            "recorder model",
            (EPS[-1], f_r[-1]),
            xytext=(-6, -12),
            textcoords="offset points",
            color=BLUE,
            ha="right",
            va="top",
        )

        ax4.axhline(0, color=AXIS, lw=0.8)
        colors = plt.get_cmap("Oranges")(np.linspace(0.5, 1.0, len(ediff)))
        ends = []
        for (alt, (d, code)), c in zip(ediff.items(), colors, strict=True):
            draw(ax4, EPS, d, code, c, lw=1.6)
            ends.append((d[-1], alt, c))
        ys = spread([e[0] for e in ends], 7.0)
        for (y_end, alt, c), y in zip(ends, ys, strict=True):
            ax4.plot([EPS[-1], EPS[-1] + 0.002], [y_end, y], color=c, lw=0.6,
                     clip_on=False)  # fmt: skip
            ax4.text(EPS[-1] + 0.0025, y, f"{alt:,.0f} ft", color=c, va="center",
                     fontsize=8.5)  # fmt: skip
        ax4.margins(y=0.1)
        ax4.text(
            0.32,
            0.93,
            "Descent estimates are experimental",
            transform=ax4.transAxes,
            color=INK2,
            fontsize=8.5,
            va="top",
        )
        ax4.set_ylabel("ACARS against recorder (%)")
        ax4.set_title(
            f"(d) Difference at Mach {m0:.2f}, {mass0 / 1000:.0f} t",
            loc="left",
            fontsize=9.5,
            color=INK,
        )

        titles(
            ax1,
            "A320 CFM56-5B: the direct ACARS model against the recorder model",
            f"Predictions at ISA {dt:+.0f} K. Differences are expressed as a "
            "percentage of recorder-model flow.\n"
            "Solid lines show data coverage, dashed lines show model-only coverage, "
            "and dotted lines show extrapolation.",
            above=18,
        )
        p = out_dir / "osint_tier.png"
        fig.savefig(p, **save)
        plt.close(fig)
    return p


def print_energy(energy):
    """The energy-rate sweep of the A320 models at A320_STATE, in a table."""
    flows, ediff = energy
    m, alt, mass, dt = A320_STATE
    tas = tas_fpm()
    (f_o, c_o), (f_r, c_r) = flows["osint"], flows["recorder"]
    print(
        f"\nA320 CFM56-5B, energy rate at constant speed: Mach {m:g}, {alt:,.0f} ft, "
        f"{mass:,.0f} kg, ISA {dt:+.0f} K"
    )
    print(
        "  descent is outside the model coverage of the OSINT-tier model "
        "(experimental); the difference is a disagreement, not an error"
    )
    print(
        f"  {'eps':>6s} {'ft/min':>7s} {'OSINT kg/h':>10s} {'recorder':>9s} "
        f"{'diff %':>7s}  coverage OSINT, recorder"
    )
    for e in np.arange(-0.08, 0.0801, 0.01):
        i = int(np.argmin(abs(EPS - e)))
        print(
            f"  {EPS[i]:+6.2f} {EPS[i] * tas:+7.0f} {f_o[i]:10.0f} {f_r[i]:9.0f} "
            f"{100 * (f_o[i] / f_r[i] - 1):+7.1f}  {c_o[i]:<7s} {c_r[i]}"
        )
    ok = c_o == "data"
    print(
        f"  OSINT-tier data coverage: eps {EPS[ok][0]:+.3f} to {EPS[ok][-1]:+.3f}; "
        f"outside the model coverage below eps {EPS[c_o != 'outside'][0]:+.3f}"
    )
    both = ediff[alt][1] == "data"
    d = ediff[alt][0][both]
    print(
        f"  difference where both models have data coverage ({alt:,.0f} ft): "
        f"from {d.min():+.1f} to {d.max():+.1f} %"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plot", action="store_true", help="write one PNG figure")
    ap.add_argument("--out-dir", default="examples/output", help="folder of the PNG")
    args = ap.parse_args()

    rows = results()
    print("cruise fuel flow of OSINT-tier models, level flight at the example state")
    print(
        f"  {'type':<5s} {'engine':<10s} {'altitude ft':>11s} {'mass kg':>8s} "
        f"{'ISA K':>5s} {'Mach':>5s} {'kg/h':>6s} "
        f"{'Mach, data coverage':>19s}  Mach, model coverage"
    )
    for type_, label, (m0, alt, mass, dt), mach, code, ff0 in rows:
        print(
            f"  {type_.upper():<5s} {label:<10s} {alt:11.0f} {mass:8.0f} {dt:+5.0f} "
            f"{m0:5.3f} {ff0:6.0f}  {data_range(mach, code):>19s}  "
            f"{mach[0]:.3f} to {mach[-1]:.3f}"
        )
    comparison = a320_comparison()
    energy = energy_response()
    _, diff, _ = comparison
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
        f"  difference: mean {d.mean():+.2f} %, from {d.min():+.2f} to {d.max():+.2f} %"
    )
    print("  mean difference over the masses and Mach, by altitude:")
    for alt, (_, d_alt) in by_altitude(diff).items():
        print(f"    {alt:6,.0f} ft {d_alt.mean():+.2f} %")

    print_energy(energy)

    if args.plot:
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            print("\n--plot needs matplotlib: uv run --group examples ...")
            return
        print(f"wrote {plot(comparison, energy, args.out_dir)}")


if __name__ == "__main__":
    main()
