"""README figure: the model, its temperature rule and its physical constraints.

Run from the repository root:

    uv run --group examples docs/figures/model.py [--out-dir DIR]

Writes model.png into docs/img/ (option --out-dir). A diagram only; it reads no data.
The content follows docs/model.md, src/neuralfuel/model.py and
src/neuralfuel/losses.py.
"""

import argparse

import numpy as np
from federated_round import arrow, box
from matplotlib.patches import Circle
from style import (
    AQUA,
    AXIS,
    BLUE,
    INK,
    INK2,
    MUTED,
    ORANGE,
    SURFACE,
    VIOLET,
    out_dir_arg,
    plt,
    save,
)

# Symbols in IBM Plex Sans (it has the Greek glyphs).
plt.rcParams.update(
    {
        "mathtext.fontset": "custom",
        "mathtext.rm": "IBM Plex Sans",
        "mathtext.it": "IBM Plex Sans:italic",
        "mathtext.bf": "IBM Plex Sans:bold",
    }
)

TEXT = {"color": INK, "fontsize": 10}


def feature(ax, x, y, text, edge=INK2, w=8.0, h=3.2):
    box(ax, x - w / 2, y - h / 2, w, h, edge, fill=SURFACE, lw=1.0)
    ax.text(x, y, text, ha="center", va="center", **TEXT)


def sketch(ax, x0, y0, w, h, xlabel, ylabel):
    """Axes of a curve sketch with the origin at (x0, y0)."""
    ax.plot([x0, x0, x0 + w], [y0 + h, y0, y0], color=AXIS, lw=1.0)
    ax.text(x0 + w, y0 - 0.5, xlabel, ha="right", va="top", color=MUTED, fontsize=8)
    ax.text(x0 - 0.5, y0 + h, ylabel, ha="right", va="top", color=MUTED, fontsize=8,
            rotation=90)  # fmt: skip


def curve(ax, x0, y0, w, h, fx, color=VIOLET, **kw):
    """fx maps [0, 1] to [0, 1]; drawn inside the sketch axes."""
    u = np.linspace(0, 1, 40)
    ax.plot(x0 + 0.08 * w + 0.84 * w * u, y0 + h * (0.1 + 0.8 * fx(u)), color=color,
            lw=1.6, **kw)  # fmt: skip


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    out_dir_arg(ap)
    args = ap.parse_args()

    fig, ax = plt.subplots(figsize=(10, 6.7))
    ax.set_xlim(0, 100)
    ax.set_ylim(-21, 46)
    ax.set_aspect("equal")
    ax.axis("off")

    # Column heads.
    for x, t in ((14, "you give"), (36, "inputs of the model"), (57, "model"),
                 (88, "output")):  # fmt: skip
        ax.text(x, 44.5, t, ha="center", va="center", color=MUTED, fontsize=9)

    # Inputs: what the user gives (neuralfuel.inference.fuel_flow) and the six
    # inputs of the model (FEATURES). The temperature is on top so that its path
    # runs above the network.
    fx, lx = 36, 29.5
    rows = [
        ("static air temperature, K", r"$\ln\,\mathrm{\theta}$", 39.5),
        ("Mach number", r"$M$", 30.0),
        ("pressure altitude, ft", r"$\ln\,\delta$", 25.5),
        ("mass, kg", r"$\ln\,m$", 21.0),
        (r"$\frac{\mathrm{VS}}{\mathrm{TAS}}$", r"$\sin\,\gamma$", 16.5),
        (
            r"$\frac{\mathrm{GS}}{\mathrm{TAS}} \cdot \frac{\mathrm{dGS}/\mathrm{d}t}{g}$",  # noqa: E501
            r"$\mathrm{acc}_\mathrm{in}$",
            12.0,
        ),
    ]
    for name, sym, y in rows:
        ax.text(lx - 0.8, y, name, ha="right", va="center", color=INK2, fontsize=9.5)
        arrow(ax, (lx, y), (fx - 4.0, y))
        feature(ax, fx, y, sym, edge=ORANGE if y == rows[0][2] else INK2)
    ax.text(fx, rows[0][2] - 2.6, r"$\mathrm{\theta}$ = SAT / 288.15 K", ha="center",
            va="top", color=MUTED, fontsize=8.5)  # fmt: skip
    # The two energy-rate inputs.
    ax.text(fx, 8.9, r"energy rate $\varepsilon$ = $\sin\,\gamma$ + acc$_\mathrm{in}$",
            ha="center", va="top", color=MUTED, fontsize=8.5)  # fmt: skip

    # Network.
    nx0, nw, ny0, nh = 49, 15, 13.0, 16.0
    nyc = ny0 + nh / 2
    box(ax, nx0, ny0, nw, nh, BLUE)
    ax.text(nx0 + nw / 2, nyc + 3.0, "MLP", ha="center", va="center", **TEXT,
            fontweight="semibold")  # fmt: skip
    ax.text(nx0 + nw / 2, nyc - 0.2, "3 × 64 softplus", ha="center", va="center",
            color=INK2, fontsize=9.5)  # fmt: skip
    ax.text(nx0 + nw / 2, nyc - 3.4, "xs size: 3 × 32", ha="center", va="center",
            color=MUTED, fontsize=8.5)  # fmt: skip
    targets = np.linspace(ny0 + nh - 2.5, ny0 + 2.5, 5)
    for (_, _, y), yt in zip(rows[1:], targets, strict=True):
        arrow(ax, (fx + 4.0, y), (nx0, yt))

    # The sum node and the temperature path around the network.
    px, r = 69.5, 1.5
    ax.add_patch(Circle((px, nyc), r, facecolor=SURFACE, edgecolor=INK2, lw=1.2))
    ax.text(px, nyc + 0.1, "+", ha="center", va="center", fontsize=12, color=INK)
    arrow(ax, (nx0 + nw, nyc), (px - r, nyc))
    ax.text((nx0 + nw + px - r) / 2, nyc + 0.7, "$g$", ha="center", va="bottom",
            color=INK2, fontsize=9.5)  # fmt: skip
    ty = rows[0][2]
    ax.plot([fx + 4.0, px, px], [ty, ty, nyc + r + 6], color=ORANGE, lw=1.6)
    arrow(ax, (px, nyc + r + 6), (px, nyc + r), color=ORANGE, lw=1.6)
    ax.text(nx0 + nw / 2, ty + 0.9, r"$0.5\,\ln\,\mathrm{\theta}$", ha="center",
            va="bottom", color=ORANGE, fontsize=10.5)  # fmt: skip
    ax.text(nx0 + nw / 2, ty - 0.9, "fixed, not trained", ha="center", va="top",
            color=ORANGE, fontsize=9)  # fmt: skip

    # Output.
    ox = 76.5
    feature(ax, ox, nyc, r"$\ln\,F$", edge=AQUA, w=7.0)
    arrow(ax, (px + r, nyc), (ox - 3.5, nyc))
    fx1, fw = 85.0, 14.5
    box(ax, fx1, nyc - 3.2, fw, 6.4, AQUA)
    ax.text(fx1 + fw / 2, nyc + 1.2, "fuel flow", ha="center", va="center", **TEXT,
            fontweight="semibold")  # fmt: skip
    ax.text(fx1 + fw / 2, nyc - 1.5, "kg/h, all engines", ha="center", va="center",
            color=INK2, fontsize=9)  # fmt: skip
    arrow(ax, (ox + 3.5, nyc), (fx1, nyc))
    ax.text((ox + 3.5 + fx1) / 2, nyc + 0.7, "exp", ha="center", va="bottom",
            color=INK2, fontsize=9)  # fmt: skip
    ax.text(px + 1.5, nyc - 4.5, r"$\ln F = 0.5\,\ln\mathrm{\theta} + g$", ha="left",
            va="center", color=INK2, fontsize=9.5)  # fmt: skip

    # Physical constraints: one card each, joined to the network by a bracket.
    cw, gap, cy0, ch = 18.4, 1.5, -20.5, 17.0
    cards = [
        ("P1", r"$\varepsilon \geq {-}0.005$", "convex in Mach", "Mach", "fuel flow"),
        ("P2", r"$\varepsilon \geq {-}0.005$", "rises with mass", "mass", "fuel flow"),
        ("P3", "all states", "rises with energy rate", r"$\varepsilon$", "fuel flow"),
        ("P6", r"≥ 30,000 ft, $\varepsilon$ = 0", "air range falls at MMO", "Mach",
         "air range"),
        ("P7", "level flight", "at least as steep as drag", "Mach", "log"),
    ]  # fmt: skip
    by = cy0 + ch + 2.2
    xs = [cw / 2 + i * (cw + gap) for i in range(5)]
    ax.plot([xs[0], xs[-1]], [by, by], color=VIOLET, lw=1.2)
    for x in xs:
        ax.plot([x, x], [by, cy0 + ch], color=VIOLET, lw=1.2)
    arrow(ax, (nx0 + nw / 2, by), (nx0 + nw / 2, ny0), color=VIOLET)
    ax.text(nx0 + nw / 2 + 1.5, by + 3.4, "penalties in training, at random",
            ha="left", va="center", color=VIOLET, fontsize=9)  # fmt: skip
    ax.text(nx0 + nw / 2 + 1.5, by + 1.4, "states in the envelope, new each step",
            ha="left", va="center", color=VIOLET, fontsize=9)  # fmt: skip

    for (label, where, line, xl, yl), xc in zip(cards, xs, strict=True):
        x0 = xc - cw / 2
        box(ax, x0, cy0, cw, ch, INK2, fill=SURFACE, lw=0.9)
        ax.text(x0 + 1.2, cy0 + ch - 1.6, label, ha="left", va="center", **TEXT,
                fontweight="semibold")  # fmt: skip
        ax.text(x0 + cw - 1.2, cy0 + ch - 1.6, where, ha="right", va="center",
                color=MUTED, fontsize=8.5)  # fmt: skip
        ax.text(xc, cy0 + 1.5, line, ha="center", va="center", color=INK2,
                fontsize=9)  # fmt: skip
        sx0, sy0, sw, sh = x0 + 3.2, cy0 + 4.6, cw - 6.0, 8.0
        sketch(ax, sx0, sy0, sw, sh, xl, yl)
        if label == "P1":
            curve(ax, sx0, sy0, sw, sh, lambda u: 0.15 + 0.85 * u**2.6)
        elif label == "P2":
            curve(ax, sx0, sy0, sw, sh, lambda u: 0.25 + 0.5 * u)
        elif label == "P3":
            curve(ax, sx0, sy0, sw, sh, lambda u: 0.05 + 0.9 * u)
        elif label == "P6":
            curve(ax, sx0, sy0, sw, sh, lambda u: 0.95 - 3.2 * (u - 0.55) ** 2)
            mx = sx0 + 0.08 * sw + 0.84 * sw * 0.85
            ax.plot([mx, mx], [sy0, sy0 + sh], color=MUTED, lw=0.9, ls=(0, (3, 2)))
            ax.text(mx, sy0 + sh + 0.2, "MMO", ha="center", va="bottom",
                    color=MUTED, fontsize=8)  # fmt: skip
        else:
            curve(ax, sx0, sy0, sw, sh, lambda u: 0.05 + 0.25 * u + 0.4 * u**3,
                  color=MUTED, ls=(0, (3, 2)))  # fmt: skip
            curve(ax, sx0, sy0, sw, sh, lambda u: 0.25 + 0.25 * u + 0.5 * u**3)
            ax.text(sx0 + sw * 0.5, sy0 + sh * 0.62, "fuel flow", ha="right",
                    va="bottom", color=VIOLET, fontsize=8)  # fmt: skip
            ax.text(sx0 + sw * 0.62, sy0 + sh * 0.2, "drag", ha="left", va="top",
                    color=MUTED, fontsize=8)  # fmt: skip

    save(fig, "model.png", args.out_dir)


if __name__ == "__main__":
    main()
