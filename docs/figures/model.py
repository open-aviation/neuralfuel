"""README figure: shared ACARS and recorder architecture.

Run from the repository root:

    uv run --group examples docs/figures/model.py [--out-dir DIR]

Writes model.png into docs/img/ (option --out-dir). A diagram only; it reads no data.
See docs/model.md for the training sources and phase coverage.
"""

import argparse

import numpy as np
from federated_round import arrow, box
from matplotlib.colors import to_rgba
from matplotlib.patches import Circle
from style import (
    AQUA,
    AXIS,
    INK,
    INK2,
    MUTED,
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
SMALL = {"color": INK2, "fontsize": 9}
EPS = r"$\varepsilon$"
BLOCK_FILL = "#eeede9"
PLUS_RADIUS = 1.6


def block(ax, x, y, w, h, color=None):
    """Group labels on a lightly tinted background."""
    fill = to_rgba(color, 0.15) if color else BLOCK_FILL
    box(ax, x, y, w, h, "none", fill=fill, lw=0)


def operator_circle(ax, x, y, symbol, radius):
    ax.add_patch(Circle((x, y), radius, facecolor=BLOCK_FILL, edgecolor=INK2, lw=0.8))
    ax.text(x, y, symbol, ha="center", va="center", **TEXT)


def feature(ax, x0, y, w, sym, name, h=3.8):
    """Input box with its symbol on the left and its source on the right."""
    block(ax, x0, y - h / 2, w, h)
    ax.text(x0 + 1.0, y, sym, ha="left", va="center", **TEXT)
    ax.text(x0 + w - 0.9, y, name, ha="right", va="center", color=INK2, fontsize=8.5)


def panel(ax, y0, y1, title, subtitle, color):
    box(ax, 0, y0, 100, y1 - y0, AXIS, fill=SURFACE, lw=0.9)
    ax.text(1.5, y1 - 2.4, title, ha="left", va="center", color=color, fontsize=12,
            fontweight="semibold")  # fmt: skip
    ax.text(1.5, y1 - 5.3, subtitle, ha="left", va="center", **SMALL)


def sketch(ax, x0, y0, w, h, xlabel, ylabel):
    """Axes of a curve sketch with the origin at (x0, y0)."""
    ax.plot([x0, x0, x0 + w], [y0 + h, y0, y0], color=AXIS, lw=1.0)
    ax.text(x0 + w, y0 - 0.5, xlabel, ha="right", va="top", color=INK2, fontsize=8)
    ax.text(x0 - 0.5, y0 + h, ylabel, ha="right", va="top", color=INK2, fontsize=8,
            rotation=90)  # fmt: skip


def curve(ax, x0, y0, w, h, fx, color=VIOLET, **kw):
    """fx maps [0, 1] to [0, 1]; drawn inside the sketch axes."""
    u = np.linspace(0, 1, 40)
    ax.plot(x0 + 0.08 * w + 0.84 * w * u, y0 + h * (0.1 + 0.8 * fx(u)), color=color,
            lw=1.6, **kw)  # fmt: skip


def shape_penalties(ax):
    """Physical constraints for the two tiers."""
    cw, gap, cy0, ch = 18.4, 1.3, 82.5, 17.0
    cards = [
        (
            "Mach convexity",
            r"$\varepsilon \geq {-}0.005$",
            "convex in Mach",
            "Mach",
            "fuel flow",
        ),
        (
            "Mass",
            r"$\varepsilon \geq {-}0.005$",
            "rises with mass",
            "mass",
            "fuel flow",
        ),
        (
            "Energy rate",
            "all states",
            "rises with energy rate",
            r"$\varepsilon$",
            "fuel flow",
        ),
        (
            "Specific air range",
            r"≥ 30,000 ft, $\varepsilon$ = 0",
            "decreases at MMO",
            "Mach",
            "air range",
        ),
        ("Drag rise", "level flight", "slope ≥ drag slope", "Mach", "log"),
    ]
    xs = [1.4 + cw / 2 + i * (cw + gap) for i in range(len(cards))]
    for (label, where, line, xl, yl), xc in zip(cards, xs, strict=True):
        x0 = xc - cw / 2
        block(ax, x0, cy0, cw, ch)
        ax.text(xc, cy0 + ch - 1.3, label, ha="center", va="center", fontsize=9,
                fontweight="semibold")  # fmt: skip
        ax.text(xc, cy0 + ch - 3.1, where, ha="center", va="center",
                color=INK2, fontsize=8.5)  # fmt: skip
        ax.text(xc, cy0 + 1.5, line, ha="center", va="center", color=INK2,
                fontsize=9)  # fmt: skip
        sx0, sy0, sw, sh = x0 + 3.2, cy0 + 4.6, cw - 6.0, 6.7
        sketch(ax, sx0, sy0, sw, sh, xl, yl)
        if label == "Mach convexity":
            curve(ax, sx0, sy0, sw, sh, lambda u: 0.15 + 0.85 * u**2.6)
        elif label == "Mass":
            curve(ax, sx0, sy0, sw, sh, lambda u: 0.25 + 0.5 * u)
        elif label == "Energy rate":
            curve(ax, sx0, sy0, sw, sh, lambda u: 0.05 + 0.9 * u)
        elif label == "Specific air range":
            curve(ax, sx0, sy0, sw, sh, lambda u: 0.9 - 0.75 * u**3)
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


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    out_dir_arg(ap)
    args = ap.parse_args()

    fig, ax = plt.subplots(figsize=(10, 6.6))
    ax.set_xlim(-0.5, 100.5)
    ax.set_ylim(80.5, 146.5)
    ax.set_aspect("equal")
    ax.axis("off")

    # Shared MLP: five inputs enter the network; temperature has its own path.
    panel(ax, 81, 146, "Fuel flow  ·  ACARS and recorder models",
          "One pooled ACARS network per aircraft type   /   "
          "Separate A320 recorder weights",
          VIOLET)  # fmt: skip
    ix, iw, bus = 1.5, 29.0, 35.0
    mid = 126.5
    for y, sym, label in (
        (135.5, r"$M$", "Mach number"),
        (131.0, r"$\ln\,\delta$", "pressure ratio"),
        (126.5, r"$\ln\,m$", "aircraft mass, kg"),
        (122.0, r"$\sin\,\gamma$", "vertical speed / true airspeed"),
        (117.5, r"$\mathrm{acc}_\mathrm{in}$", "inertial acceleration term"),
    ):
        feature(ax, ix, y, iw, sym, label)
        ax.plot([ix + iw, bus], [y, y], color=INK2, lw=1.2)
    ax.plot([bus, bus], [117.5, 135.5], color=INK2, lw=1.2)
    arrow(ax, (bus, mid), (41, mid))

    block(ax, 41, mid - 6, 23, 12, VIOLET)
    ax.text(52.5, mid + 3.3, "Shared MLP", ha="center", va="center", **TEXT,
            fontweight="semibold")  # fmt: skip
    ax.text(52.5, mid, "3 softplus layers", ha="center", va="center", **TEXT)
    ax.text(52.5, mid - 3.1, "64 units each", ha="center", va="center", **SMALL)

    px, r = 71.0, PLUS_RADIUS
    operator_circle(ax, px, mid, "+", r)
    arrow(ax, (64, mid), (px - r, mid))
    ty = 111.6
    feature(ax, ix, ty, iw, r"$\ln\,\mathrm{\theta}$", "temperature ratio")
    ax.plot([ix + iw, px, px], [ty, ty, mid - r - 2], color=INK2, lw=1.2)
    arrow(ax, (px, mid - r - 2), (px, mid - r))
    ax.text(35, ty + 1, r"temperature correction $0.5\,\ln\,\mathrm{\theta}$",
            ha="left", va="bottom", **SMALL)  # fmt: skip
    block(ax, 76, mid - 2, 6, 4)
    ax.text(79, mid, r"$\ln\,F$", ha="center", va="center", **TEXT)
    arrow(ax, (px + r, mid), (76, mid))
    arrow(ax, (82, mid), (88, mid))
    ax.text(85, mid + 1, "exp", ha="center", va="bottom", **SMALL)
    block(ax, 88, mid - 4, 11.5, 8, AQUA)
    ax.text(93.75, mid + 1.2, "fuel flow", ha="center", va="center", **TEXT,
            fontweight="semibold")  # fmt: skip
    ax.text(93.75, mid - 1.6, "kg/h", ha="center", va="center", **SMALL)
    ax.text(1.5, 104.2, "Physical constraints    ·    First four apply to both    "
            "/    Drag rise applies to the recorder only", fontweight="semibold",
            ha="left", va="center", **TEXT)  # fmt: skip
    shape_penalties(ax)

    save(fig, "model.png", args.out_dir)


if __name__ == "__main__":
    main()
