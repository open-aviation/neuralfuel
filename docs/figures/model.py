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
    """Fuel flow against energy rate: the two branches meet at steady flight."""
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
    ax.text(px(u0) - 0.8, py(f0) + 1.0, "steady flight", ha="right", va="bottom",
            color=INK2, fontsize=9)  # fmt: skip
    ax.text(px(0.0), y0 + h * 0.92, "descent", ha="left", va="bottom", color=ORANGE,
            fontsize=9)  # fmt: skip
    ax.text(px(1.0), y0 + h * 0.92, "climb", ha="right", va="bottom", color=BLUE,
            fontsize=9)  # fmt: skip


def mlp_glyph(ax, cx, cy):
    """The correction network: 2 inputs, 12 hidden units, 1 output."""
    xi, xo = cx - 7.5, cx + 7.5
    hy = cy + (np.arange(12) - 5.5) * 0.72
    iy = (cy + 2.2, cy - 2.2)
    for y in iy:
        for h in hy:
            ax.plot([xi, cx], [y, h], color=VIOLET, lw=0.35, alpha=0.5)
    for h in hy:
        ax.plot([cx, xo], [h, cy], color=VIOLET, lw=0.35, alpha=0.5)
    for x, y, r in [(xi, y, 0.55) for y in iy] + [(xo, cy, 0.55)]:
        ax.add_patch(Circle((x, y), r, facecolor=VIOLET, edgecolor=VIOLET, lw=0))
    for h in hy:
        ax.add_patch(Circle((cx, h), 0.3, facecolor=SURFACE, edgecolor=VIOLET, lw=0.8))
    ax.text(xi - 1.2, iy[0], r"$M$", ha="right", va="center", **TEXT)
    ax.text(xi - 1.2, iy[1], r"$\ln\,(m/\delta)$", ha="right", va="center", **TEXT)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    out_dir_arg(ap)
    args = ap.parse_args()

    fig, ax = plt.subplots(figsize=(10, 13))
    ax.set_xlim(-0.5, 100.5)
    ax.set_ylim(-50.0, 79)
    ax.set_aspect("equal")
    ax.axis("off")

    # ---- A. ACARS joint-energy model ---------------------------------------
    panel(ax, -12.0, 78.5, "A  ACARS joint-energy model",
          "one model per aircraft and engine configuration · "
          "tier osint, fitted to ACARS interval burn", BLUE)  # fmt: skip
    # State inputs; M, ln δ and ln m go to the drag estimate and the correction MLP.
    iw, ix = 17.0, 1.5
    for sym, name, y in (
        (r"$M$", "Mach", 69.0),
        (r"$\ln\,\delta$", "pressure ratio", 64.0),
        (r"$\ln\,m$", "mass, kg", 59.0),
        (r"$\ln\,\mathrm{\theta}$", "SAT, K", 42.3),
    ):
        feature(ax, ix, y, iw, sym, name)
    bus = 21.0
    for y in (69.0, 64.0, 59.0):
        ax.plot([ix + iw, bus], [y, y], color=INK2, lw=1.2)
    ax.plot([bus, bus], [53.0, 69.0], color=INK2, lw=1.2)

    # Drag estimate: a fitted equation.
    dx0, dw = 25.0, 30.0
    box(ax, dx0, 63.5, dw, 7.0, INK2, fill=SURFACE, lw=1.2)
    ax.text(
        dx0 + dw / 2,
        68.6,
        "Log fuel flow from drag",
        ha="center",
        va="center",
        **TEXT,
        fontweight="semibold",
    )
    ax.text(dx0 + dw / 2, 65.4, "profile + induced drag", ha="center", va="center",
            color=INK2, fontsize=9.5)  # fmt: skip
    arrow(ax, (bus, 67.0), (dx0, 67.0))

    # Correction MLP: the neural network.
    box(ax, dx0, 45.0, dw, 16.0, VIOLET, lw=1.6)
    ax.text(dx0 + dw / 2, 59.0, "Neural network", ha="center", va="center", **TEXT,
            fontweight="semibold")  # fmt: skip
    mlp_glyph(ax, dx0 + dw / 2 + 1.5, 53.0)
    ax.text(dx0 + dw / 2, 46.9, "12 tanh hidden units", ha="center", va="center",
            color=INK2, fontsize=9.5)  # fmt: skip
    arrow(ax, (bus, 53.0), (dx0, 53.0))

    # Steady-flight fuel flow: drag estimate + correction + temperature term.
    sx, sr = 66.5, 1.6
    ax.add_patch(Circle((sx, 53.0), sr, facecolor=SURFACE, edgecolor=INK2, lw=1.2))
    ax.text(sx, 53.1, "+", ha="center", va="center", fontsize=12, color=INK)
    ax.plot([dx0 + dw, sx, sx], [67.0, 67.0, 53.0 + sr + 1.7], color=INK2, lw=1.2)
    arrow(ax, (sx, 53.0 + sr + 1.7), (sx, 53.0 + sr))
    arrow(ax, (dx0 + dw, 53.0), (sx - sr, 53.0))
    ax.text((dx0 + dw + sx - sr) / 2, 53.7, "correction", ha="center", va="bottom",
            color=INK2, fontsize=9)  # fmt: skip
    ax.plot([ix + iw, sx, sx], [42.3, 42.3, 53.0 - sr - 1.7], color=INK2, lw=1.2)
    arrow(ax, (sx, 53.0 - sr - 1.7), (sx, 53.0 - sr))
    ax.text(26.0, 40.6, r"$0.5\,\ln\,\mathrm{\theta}$", ha="left", va="center",
            color=INK2, fontsize=9.5)  # fmt: skip

    fx0, fw, fy0, fh = 72.0, 23.0, 47.5, 11.0
    box(ax, fx0, fy0, fw, fh, BLUE)
    badge(ax, fx0 + 0.5, fy0 + fh - 0.5, 1, BLUE)
    ax.text(fx0 + fw / 2, 54.8, "Steady-flight fuel flow", ha="center", va="center",
            **TEXT, fontweight="semibold")  # fmt: skip
    ax.text(fx0 + fw / 2, 51.2, r"$\varepsilon = 0$", ha="center", va="center",
            color=INK2, fontsize=9.5)  # fmt: skip
    ax.text((sx + sr + fx0) / 2, 54.0, "exp", ha="center", va="bottom", **SMALL)
    arrow(ax, (sx + sr, 53.0), (fx0, 53.0))

    # Climb and descent both start from the steady-flight fuel flow.
    bw, bh, by0 = 24.0, 13.5, 22.5
    cb_x, db_x = 41.0, 68.0
    yc = by0 + bh / 2
    box(ax, cb_x, by0, bw, bh, BLUE)
    badge(ax, cb_x + 0.5, by0 + bh - 0.5, 1, BLUE)
    box(ax, db_x, by0, bw, bh, ORANGE, dashed=True)
    badge(ax, db_x + 0.5, by0 + bh - 0.5, 2, ORANGE)
    branches = (
        (cb_x, r"$\varepsilon \geq 0$ · climb, cruise", "steady-flight fuel flow",
         "+ thrust cost", r"thrust $\propto\ m\cdot g\cdot\varepsilon$", INK2),
        (db_x, r"$\varepsilon < 0$ · descent", "steady-flight fuel flow",
         "decays to an idle floor", "experimental", ORANGE),
    )  # fmt: skip
    for x0, title, l1, l2, l3, col3 in branches:
        xc = x0 + bw / 2
        ax.text(xc, yc + 4.5, title, ha="center", va="center", **TEXT,
                fontweight="semibold")  # fmt: skip
        ax.text(xc, yc + 1.4, l1, ha="center", va="center", color=INK2, fontsize=9.5)
        ax.text(xc, yc - 1.5, l2, ha="center", va="center", color=INK2, fontsize=9.5)
        ax.text(xc, yc - 4.4, l3, ha="center", va="center", color=col3, fontsize=9.5)
    fcx = fx0 + fw / 2 + 1.0
    ax.plot([fcx, fcx], [fy0, by0 + bh + 2.8], color=INK2, lw=1.2)
    ax.plot([cb_x + bw / 2, fcx], [by0 + bh + 2.8] * 2, color=INK2, lw=1.2)
    arrow(ax, (fcx, by0 + bh + 2.8), (fcx, by0 + bh))
    arrow(ax, (cb_x + bw / 2, by0 + bh + 2.8), (cb_x + bw / 2, by0 + bh))
    ax.text(cb_x - 1.5, 12.0, "both branches also use the state inputs",
            ha="left", va="center", **SMALL)  # fmt: skip

    # Energy rate: it selects the branch.
    ey = 30.75
    feature(ax, ix, 33.5, iw, r"$\sin\,\gamma$", "VS / TAS")
    feature(ax, ix, 28.0, iw, r"$\mathrm{acc}_\mathrm{in}$", "inertial")
    nx = 23.0
    ax.add_patch(Circle((nx, ey), 1.5, facecolor=SURFACE, edgecolor=INK2, lw=1.2))
    ax.text(nx, ey + 0.1, "+", ha="center", va="center", fontsize=12, color=INK)
    arrow(ax, (ix + iw, 33.5), (nx - 1.1, ey + 1.0))
    arrow(ax, (ix + iw, 28.0), (nx - 1.1, ey - 1.0))
    box(ax, 28.0, ey - 2.0, 6.0, 4.0, INK2, fill=SURFACE, lw=1.0)
    ax.text(31.0, ey, EPS, ha="center", va="center", **TEXT)
    arrow(ax, (nx + 1.5, ey), (28.0, ey))
    select = r"$\varepsilon = \sin\gamma + \mathrm{acc}_\mathrm{in}$ selects the branch"
    ax.text(1.5, 23.6, select, ha="left", va="center", color=INK2, fontsize=9.5)
    ax.text(1.5, 20.9, "and sets the size of the energy adjustment", ha="left",
            va="center", color=INK2, fontsize=9.5)  # fmt: skip

    # Selector and output.
    selx, sely, r = 80.0, 14.5, 2.3
    ax.add_patch(Circle((selx, sely), r, facecolor=SURFACE, edgecolor=INK2, lw=1.2))
    ax.text(selx, sely + 0.1, EPS, ha="center", va="center", fontsize=11, color=INK)
    cx = cb_x + bw / 2
    ax.plot([cx, cx], [by0, sely], color=INK2, lw=1.2)
    arrow(ax, (cx, sely), (selx - r, sely))
    arrow(ax, (selx, by0), (selx, sely + r))
    ax.plot([34.0, 36.5, 36.5, selx], [ey, ey, 9.5, 9.5], color=INK2, lw=1.2)
    arrow(ax, (selx, 9.5), (selx, sely - r))
    ox0, ow = 89.5, 10.0
    box(ax, ox0, sely - 4.0, ow, 8.0, AQUA)
    ax.text(ox0 + ow / 2, sely + 1.2, "fuel flow", ha="center", va="center", **TEXT,
            fontweight="semibold")  # fmt: skip
    ax.text(ox0 + ow / 2, sely - 1.6, "kg/h", ha="center", va="center", color=INK2,
            fontsize=9.5)  # fmt: skip
    arrow(ax, (selx + r, sely), (ox0, sely))

    # Training stages and the response sketch.
    ax.text(1.5, 1.5, "Training, in two stages", ha="left", va="center", color=INK2,
            fontsize=9.5, fontweight="semibold")  # fmt: skip
    stages = (
        (-2.1, BLUE, 1, "Fit steady-flight fuel flow and thrust cost",
         "jointly on climb and cruise"),
        (-7.3, ORANGE, 2, "Freeze the climb and cruise fit and learn",
         "the negative-energy response from descent"),
    )  # fmt: skip
    for y, col, n, l1, l2 in stages:
        badge(ax, 3.0, y, n, col)
        ax.text(5.6, y + 1.2, l1, ha="left", va="center", color=INK2, fontsize=9.5)
        ax.text(5.6, y - 1.6, l2, ha="left", va="center", color=INK2, fontsize=9.5)
    response(ax, 55.0, -6.5, 29.0, 11.5)

    # ---- B. Recorder MLP ---------------------------------------------------
    panel(ax, -49.0, -14.5, "B  Recorder MLP",
          "A320 with CFM56-5B engines · tier recorder · trained on measured "
          "on-board fuel flow", VIOLET)  # fmt: skip
    my = -28.5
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
    ty = -39.5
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
    ax.text(1.5, -45.1, pen1, ha="left", va="center", color=INK2, fontsize=9.5)
    ax.text(1.5, -47.5, pen2, ha="left", va="center", color=INK2, fontsize=9.5)

    save(fig, "model.png", args.out_dir)


if __name__ == "__main__":
    main()
