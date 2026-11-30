"""README figure: the two shared fuel-flow models.

Run from the repository root:

    uv run --group examples docs/figures/model.py [--out-dir DIR]

Writes model.png into docs/img/ (option --out-dir). A diagram only; it reads no data.
The content follows docs/model.md, src/neuralfuel/joint.py (the ACARS joint-energy
network), src/neuralfuel/model.py (the recorder MLP) and src/neuralfuel/losses.py.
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
SMALL = {"color": MUTED, "fontsize": 9}
EPS = r"$\varepsilon$"


def feature(ax, x0, y, w, sym, name, h=3.8):
    """Input box with its symbol on the left and its source on the right."""
    box(ax, x0, y - h / 2, w, h, INK2, fill=SURFACE, lw=1.0)
    ax.text(x0 + 1.0, y, sym, ha="left", va="center", **TEXT)
    ax.text(x0 + w - 0.9, y, name, ha="right", va="center", color=MUTED, fontsize=8.5)


def badge(ax, x, y, n, color):
    """Number of the training stage on the corner of a block."""
    ax.add_patch(Circle((x, y), 1.5, facecolor=color, edgecolor=SURFACE, lw=1.2))
    ax.text(x, y - 0.1, str(n), ha="center", va="center", color=SURFACE,
            fontsize=9, fontweight="bold")  # fmt: skip


def panel(ax, y0, y1, title, subtitle, color):
    box(ax, 0, y0, 100, y1 - y0, AXIS, fill=SURFACE, lw=0.9)
    ax.text(1.5, y1 - 2.4, title, ha="left", va="center", color=color, fontsize=12,
            fontweight="semibold")  # fmt: skip
    ax.text(1.5, y1 - 5.3, subtitle, ha="left", va="center", **SMALL)


def response(ax, x0, y0, w, h):
    """Fuel flow against energy rate: the two branches meet at the anchor."""
    ax.plot([x0, x0 + w], [y0, y0], color=AXIS, lw=1.0)
    ax.plot([x0, x0], [y0, y0 + h], color=AXIS, lw=1.0)
    ax.text(x0 + w, y0 - 0.6, "energy rate " + EPS, ha="right", va="top", **SMALL)
    ax.text(x0 - 0.7, y0 + h, "fuel flow", ha="right", va="top", rotation=90, **SMALL)
    u0, f0, floor = 0.5, 0.62, 0.2

    def px(u):
        return x0 + 0.04 * w + 0.92 * w * u

    def py(f):
        return y0 + h * f

    ud = np.linspace(0, u0, 30)
    d = (u0 - ud) / u0
    fd = f0 - (f0 - floor) * (1 - np.exp(-3 * d)) / (1 - np.exp(-3))
    up = np.linspace(u0, 1, 20)
    fp = f0 + 0.75 * (up - u0) / (1 - u0) * 0.42
    ax.plot([px(0), px(1)], [py(floor)] * 2, color=MUTED, lw=0.9, ls=(0, (3, 2)))
    ax.text(px(0.02), py(floor) - 0.5, "idle floor", ha="left", va="top", **SMALL)
    ax.plot(px(ud), py(fd), color=ORANGE, lw=1.8)
    ax.plot(px(up), py(fp), color=BLUE, lw=1.8)
    ax.plot([px(u0)] * 2, [y0, py(f0)], color=MUTED, lw=0.9, ls=(0, (3, 2)))
    ax.add_patch(Circle((px(u0), py(f0)), 0.6, facecolor=INK, edgecolor=INK, lw=0))
    ax.text(px(u0) - 0.8, py(f0) + 1.0, "anchor", ha="right", va="bottom", color=INK2,
            fontsize=9)  # fmt: skip
    ax.text(px(0.0), y0 + h * 0.92, "descent", ha="left", va="bottom", color=ORANGE,
            fontsize=9)  # fmt: skip
    ax.text(px(1.0), y0 + h * 0.92, "powered", ha="right", va="bottom", color=BLUE,
            fontsize=9)  # fmt: skip


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    out_dir_arg(ap)
    args = ap.parse_args()

    fig, ax = plt.subplots(figsize=(10, 11))
    ax.set_xlim(-0.5, 100.5)
    ax.set_ylim(-52.5, 58)
    ax.set_aspect("equal")
    ax.axis("off")

    # ---- A. ACARS joint-energy network -------------------------------------
    panel(ax, -14.5, 57.5, "A  ACARS joint-energy model",
          "one network per aircraft and engine configuration · shared steady anchor · "
          "tier osint, fitted to ACARS interval burn", BLUE)  # fmt: skip

    iw, ix = 17.0, 1.5
    state = [
        (r"$M$", "Mach", 43.0),
        (r"$\ln\,\delta$", "pressure ratio", 38.0),
        (r"$\ln\,m$", "mass, kg", 33.0),
        (r"$\ln\,\mathrm{\theta}$", "SAT, K", 28.0),
    ]
    for sym, name, y in state:
        feature(ax, ix, y, iw, sym, name)
    feature(ax, ix, 12.0, iw, r"$\sin\,\gamma$", "VS / TAS")
    feature(ax, ix, 6.5, iw, r"$\mathrm{acc}_\mathrm{in}$", "inertial")

    # Shared steady anchor.
    ax0, aw, ay0, ah = 22.5, 21.0, 27.0, 19.5
    box(ax, ax0, ay0, aw, ah, BLUE)
    badge(ax, ax0 + 0.5, ay0 + ah - 0.5, 1, BLUE)
    cx, cy = ax0 + aw / 2, ay0 + ah / 2
    ax.text(cx, cy + 6.6, "Steady anchor", ha="center", va="center", **TEXT,
            fontweight="semibold")  # fmt: skip
    lines = (
        (3.0, "profile + induced drag"),
        (0.2, "+ bounded correction"),
        (-2.6, "(2 → 12 → 1 tanh net)"),
        (-5.4, r"fuel flow $\propto\ \sqrt{\mathrm{\theta}}$"),
    )
    for dy, t in lines:
        ax.text(cx, cy + dy, t, ha="center", va="center", color=INK2, fontsize=9.5)
    for (_, _, y), yt in zip(state, np.linspace(ay0 + ah - 3, ay0 + 3, 4), strict=True):
        arrow(ax, (ix + iw, y), (ax0, yt))
    ax.text(
        cx, ay0 - 1.6, "the four state inputs also", ha="center", va="center", **SMALL
    )
    ax.text(cx, ay0 - 4.2, "feed both branches", ha="center", va="center", **SMALL)

    # The two branches.
    bx0, bw, bh = 51.0, 25.0, 12.5
    py_c, dy_c = 41.5, 25.0
    bxc = bx0 + bw / 2
    box(ax, bx0, py_c - bh / 2, bw, bh, BLUE)
    badge(ax, bx0 + 0.5, py_c + bh / 2 - 0.5, 1, BLUE)
    box(ax, bx0, dy_c - bh / 2, bw, bh, ORANGE, dashed=True)
    badge(ax, bx0 + 0.5, dy_c + bh / 2 - 0.5, 2, ORANGE)
    branches = (
        (py_c, r"$\varepsilon \geq 0$ · powered", "anchor + thrust cost",
         r"thrust $\propto\ m\cdot g\cdot\varepsilon$", INK2),
        (dy_c, r"$\varepsilon < 0$ · descent", "anchor decays to an",
         "idle floor as " + EPS + " falls", INK2),
    )  # fmt: skip
    for yc, title, l1, l2, col in branches:
        ax.text(bxc, yc + 4.2, title, ha="center", va="center", **TEXT,
                fontweight="semibold")  # fmt: skip
        ax.text(bxc, yc + 1.2, l1, ha="center", va="center", color=col, fontsize=9.5)
        ax.text(bxc, yc - 1.7, l2, ha="center", va="center", color=col, fontsize=9.5)
    ax.text(bxc, dy_c - 4.5, "experimental", ha="center", va="center", color=ORANGE,
            fontsize=9)  # fmt: skip

    # The anchor feeds both branches.
    sx = 47.0
    ax.plot([ax0 + aw, sx, sx], [cy, cy, py_c], color=INK2, lw=1.2)
    ax.plot([sx, sx], [cy, dy_c], color=INK2, lw=1.2)
    arrow(ax, (sx, py_c), (bx0, py_c))
    arrow(ax, (sx, dy_c), (bx0, dy_c))

    # Selector and output.
    selx, sely, r = 82.0, 33.5, 2.3
    ax.add_patch(Circle((selx, sely), r, facecolor=SURFACE, edgecolor=INK2, lw=1.2))
    ax.text(selx, sely + 0.1, EPS, ha="center", va="center", fontsize=11, color=INK)
    arrow(ax, (bx0 + bw, py_c), (selx - 1.6, sely + 1.7))
    arrow(ax, (bx0 + bw, dy_c), (selx - 1.6, sely - 1.7))
    ox0, ow = 89.5, 10.0
    box(ax, ox0, sely - 4.0, ow, 8.0, AQUA)
    ax.text(ox0 + ow / 2, sely + 1.2, "fuel flow", ha="center", va="center", **TEXT,
            fontweight="semibold")  # fmt: skip
    ax.text(ox0 + ow / 2, sely - 1.6, "kg/h", ha="center", va="center", color=INK2,
            fontsize=9.5)  # fmt: skip
    arrow(ax, (selx + r, sely), (ox0, sely))
    ax.text((selx + r + ox0) / 2, sely + 0.7, "exp", ha="center", va="bottom",
            color=INK2, fontsize=9)  # fmt: skip

    # Energy rate: it selects the branch.
    ey = 9.25
    nx = 23.0
    ax.add_patch(Circle((nx, ey), 1.5, facecolor=SURFACE, edgecolor=INK2, lw=1.2))
    ax.text(nx, ey + 0.1, "+", ha="center", va="center", fontsize=12, color=INK)
    arrow(ax, (ix + iw, 12.0), (nx - 1.1, ey + 1.0))
    arrow(ax, (ix + iw, 6.5), (nx - 1.1, ey - 1.0))
    box(ax, 28.0, ey - 2.0, 6.0, 4.0, INK2, fill=SURFACE, lw=1.0)
    ax.text(31.0, ey, EPS, ha="center", va="center", **TEXT)
    arrow(ax, (nx + 1.5, ey), (28.0, ey))
    ax.plot([34.0, selx, selx], [ey, ey, sely - r - 0.0], color=INK2, lw=1.2)
    arrow(ax, (selx, sely - r - 2.5), (selx, sely - r))
    select = r"$\varepsilon = \sin\gamma + \mathrm{acc}_\mathrm{in}$ selects the branch"
    ax.text(38.0, ey + 5.6, select, ha="left", va="center", color=INK2, fontsize=9.5)
    ax.text(
        38.0,
        ey + 3.0,
        "and sets the size of the energy adjustment",
        ha="left",
        va="center",
        color=INK2,
        fontsize=9.5,
    )

    # Training stages and the response sketch.
    ax.text(1.5, -1.0, "Training, in two stages", ha="left", va="center", color=INK2,
            fontsize=9.5, fontweight="semibold")  # fmt: skip
    stages = (
        (
            -4.6,
            BLUE,
            1,
            "Fit the anchor and thrust cost",
            "jointly on climb and cruise",
        ),
        (
            -9.8,
            ORANGE,
            2,
            "Freeze the powered fit and learn",
            "the negative-energy response from descent",
        ),
    )
    for y, col, n, l1, l2 in stages:
        badge(ax, 3.0, y, n, col)
        ax.text(5.6, y + 1.2, l1, ha="left", va="center", color=INK2, fontsize=9.5)
        ax.text(5.6, y - 1.6, l2, ha="left", va="center", color=INK2, fontsize=9.5)
    response(ax, 55.0, -9.0, 29.0, 11.5)

    # ---- B. Recorder MLP ---------------------------------------------------
    panel(ax, -51.5, -17.0, "B  Recorder MLP",
          "A320 with CFM56-5B engines · tier recorder · trained on measured "
          "on-board fuel flow", VIOLET)  # fmt: skip
    my = -31.0
    box(ax, ix, my - 4.2, 21.0, 8.4, INK2, fill=SURFACE, lw=1.0)
    ax.text(ix + 10.5, my + 1.5, r"$M$ · $\ln\,\delta$ · $\ln\,m$", ha="center",
            va="center", **TEXT)  # fmt: skip
    ax.text(ix + 10.5, my - 1.7, r"$\sin\,\gamma$ · $\mathrm{acc}_\mathrm{in}$",
            ha="center", va="center", **TEXT)  # fmt: skip
    mx0, mw, mh = 31.0, 25.0, 11.0
    box(ax, mx0, my - mh / 2, mw, mh, VIOLET)
    ax.text(mx0 + mw / 2, my + 3.0, "MLP", ha="center", va="center", **TEXT,
            fontweight="semibold")  # fmt: skip
    ax.text(mx0 + mw / 2, my - 0.2, "3 × 64 softplus", ha="center", va="center",
            color=INK2, fontsize=9.5)  # fmt: skip
    ax.text(mx0 + mw / 2, my - 3.2, "XS 3 × 32", ha="center", va="center",
            color=MUTED, fontsize=9)  # fmt: skip
    arrow(ax, (ix + 21.0, my), (mx0, my))
    px, r2 = 63.0, 1.6
    ax.add_patch(Circle((px, my), r2, facecolor=SURFACE, edgecolor=INK2, lw=1.2))
    ax.text(px, my + 0.1, "+", ha="center", va="center", fontsize=12, color=INK)
    arrow(ax, (mx0 + mw, my), (px - r2, my))
    ax.text((mx0 + mw + px - r2) / 2, my + 0.8, "$g$", ha="center", va="bottom",
            color=INK2, fontsize=9.5)  # fmt: skip
    ty = -42.0
    feature(ax, ix, ty, iw, r"$\ln\,\mathrm{\theta}$", "SAT, K")
    ax.plot([ix + iw, px, px], [ty, ty, my - r2 - 3.0], color=INK2, lw=1.2)
    arrow(ax, (px, my - r2 - 3.0), (px, my - r2))
    ax.text(31.0, ty + 1.0, r"$0.5\,\ln\,\mathrm{\theta}$ · fixed exponent",
            ha="left", va="bottom", color=INK2, fontsize=9.5)  # fmt: skip
    lx0, lw = 72.0, 6.5
    box(ax, lx0, my - 2.0, lw, 4.0, VIOLET, fill=SURFACE, lw=1.0)
    ax.text(lx0 + lw / 2, my, r"$\ln\,F$", ha="center", va="center", **TEXT)
    arrow(ax, (px + r2, my), (lx0, my))
    ox0 = 87.0
    box(ax, ox0, my - 4.0, 12.5, 8.0, AQUA)
    ax.text(ox0 + 6.25, my + 1.2, "fuel flow", ha="center", va="center", **TEXT,
            fontweight="semibold")  # fmt: skip
    ax.text(ox0 + 6.25, my - 1.6, "kg/h", ha="center", va="center", color=INK2,
            fontsize=9.5)  # fmt: skip
    arrow(ax, (lx0 + lw, my), (ox0, my))
    ax.text((lx0 + lw + ox0) / 2, my + 0.7, "exp", ha="center", va="bottom",
            color=INK2, fontsize=9)  # fmt: skip
    pen1 = "Shape penalties on random states: P1 convex in Mach · P2 rises with mass"
    pen2 = (
        "P3 rises with "
        + EPS
        + " · P6 air range falls at MMO · P7 at least as steep as drag"
    )
    ax.text(1.5, -47.6, pen1, ha="left", va="center", color=INK2, fontsize=9.5)
    ax.text(1.5, -50.0, pen2, ha="left", va="center", color=INK2, fontsize=9.5)

    save(fig, "model.png", args.out_dir)


if __name__ == "__main__":
    main()
