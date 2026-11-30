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
from matplotlib.colors import to_rgba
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
EDGE = "#999892"
BLOCK_LW = 0.85


def block(ax, x, y, w, h, color=None, *, dashed=False):
    """Draw an inner block with a fine outline and its original fill color."""
    edge = to_rgba(color, 0.62) if color else EDGE
    fill = to_rgba(color, 0.08) if color else SURFACE
    box(ax, x, y, w, h, edge, fill=fill, dashed=dashed, lw=BLOCK_LW)


def feature(ax, x0, y, w, sym, name, h=3.8):
    """Input box with its symbol on the left and its source on the right."""
    block(ax, x0, y - h / 2, w, h)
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


def recorder_penalties(ax):
    """Five shape penalties used when fitting the recorder MLP."""
    cw, gap, cy0, ch = 18.4, 1.3, 82.5, 17.0
    cards = [
        ("P1", r"$\varepsilon \geq {-}0.005$", "convex in Mach", "Mach", "fuel flow"),
        ("P2", r"$\varepsilon \geq {-}0.005$", "rises with mass", "mass", "fuel flow"),
        ("P3", "all states", "rises with energy rate", r"$\varepsilon$", "fuel flow"),
        ("P6", r"≥ 30,000 ft, $\varepsilon$ = 0", "air range falls at MMO", "Mach",
         "air range"),
        ("P7", "level flight", "at least as steep as drag", "Mach", "log"),
    ]  # fmt: skip
    xs = [1.4 + cw / 2 + i * (cw + gap) for i in range(len(cards))]
    for (label, where, line, xl, yl), xc in zip(cards, xs, strict=True):
        x0 = xc - cw / 2
        block(ax, x0, cy0, cw, ch)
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


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    out_dir_arg(ap)
    args = ap.parse_args()

    fig, ax = plt.subplots(figsize=(10, 15.9))
    ax.set_xlim(-0.5, 100.5)
    ax.set_ylim(-12.5, 146.5)
    ax.set_aspect("equal")
    ax.axis("off")

    # Recorder MLP: five inputs enter the network; temperature has its own path.
    panel(ax, 81, 146, "A  Recorder MLP",
          "A320 with CFM56-5B engines · trained on fuel flow measured on board",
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
    ax.text(52.5, mid + 3.3, "Recorder MLP", ha="center", va="center", **TEXT,
            fontweight="semibold")  # fmt: skip
    ax.text(52.5, mid, "3 softplus layers", ha="center", va="center", **TEXT)
    ax.text(
        52.5, mid - 3.1, "64 units each (XS: 32)", ha="center", va="center", **SMALL
    )

    px, r = 71.0, 1.6
    ax.add_patch(Circle((px, mid), r, facecolor=SURFACE, edgecolor=EDGE, lw=BLOCK_LW))
    ax.text(px, mid, "+", ha="center", va="center", **TEXT)
    arrow(ax, (64, mid), (px - r, mid))
    ty = 111.6
    feature(ax, ix, ty, iw, r"$\ln\,\mathrm{\theta}$", "static air temperature, K")
    ax.plot([ix + iw, px, px], [ty, ty, mid - r - 2], color=INK2, lw=1.2)
    arrow(ax, (px, mid - r - 2), (px, mid - r))
    ax.text(35, ty + 1, r"fixed temperature correction: $0.5\,\ln\,\mathrm{\theta}$",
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
    ax.text(1.5, 104.2, "Shape penalties during training", fontweight="semibold",
            ha="left", va="center", **TEXT)  # fmt: skip
    recorder_penalties(ax)

    # ---- B. ACARS joint-energy model ---------------------------------------
    panel(ax, -12.0, 78.5, "B  ACARS joint-energy model",
          "one model per aircraft and engine configuration · "
          "tier osint, fitted to ACARS interval burn", BLUE)  # fmt: skip
    # Flow: state inputs -> drag estimate, correction network and temperature term
    # -> summing bar -> exp -> steady-flight fuel flow -> climb and descent branches
    # -> selector (set by the energy rate) -> fuel flow. Each arrow is straight; the
    # only bends are the plain input buses.
    iw, ix = 17.0, 1.5
    for sym, name, y in (
        (r"$M$", "Mach", 69.0),
        (r"$\ln\,\delta$", "pressure ratio", 64.0),
        (r"$\ln\,m$", "mass, kg", 59.0),
        (r"$\ln\,\mathrm{\theta}$", "SAT, K", 39.5),
    ):
        feature(ax, ix, y, iw, sym, name)
    bus = 20.2
    for y in (69.0, 64.0, 59.0):
        ax.plot([ix + iw, bus], [y, y], color=INK2, lw=1.2)
    ax.plot([bus, bus], [53.0, 69.0], color=INK2, lw=1.2)

    # Drag estimate: a fitted equation.
    dx0, dw = 22.7, 26.5
    block(ax, dx0, 63.5, dw, 7.0)
    ax.text(dx0 + dw / 2, 68.6, "Log fuel flow from drag", ha="center", va="center",
            **TEXT, fontweight="semibold")  # fmt: skip
    ax.text(dx0 + dw / 2, 65.4, "profile + induced drag", ha="center", va="center",
            color=INK2, fontsize=9.5)  # fmt: skip
    arrow(ax, (bus, 67.0), (dx0, 67.0))

    # Correction MLP: the neural network.
    block(ax, dx0, 45.0, dw, 16.0, VIOLET)
    ax.text(dx0 + dw / 2, 59.0, "Neural network", ha="center", va="center", **TEXT,
            fontweight="semibold")  # fmt: skip
    mlp_glyph(ax, dx0 + 16.8, 53.0)
    ax.text(dx0 + dw / 2, 46.9, "12 tanh hidden units", ha="center", va="center",
            color=INK2, fontsize=9.5)  # fmt: skip
    arrow(ax, (bus, 53.0), (dx0, 53.0))

    # Summing bar: drag estimate + correction + temperature term, in log fuel flow.
    bx, bw_ = 58.3, 3.6
    block(ax, bx, 37.5, bw_, 31.0)
    ax.text(bx + bw_ / 2, 53.1, "+", ha="center", va="center", fontsize=12, color=INK)
    arrow(ax, (dx0 + dw, 67.0), (bx, 67.0))
    arrow(ax, (dx0 + dw, 53.0), (bx, 53.0))
    ax.text((dx0 + dw + bx) / 2, 53.8, "correction", ha="center", va="bottom",
            color=INK2, fontsize=9)  # fmt: skip
    arrow(ax, (ix + iw, 39.5), (bx, 39.5))
    ax.text(26.0, 40.3, r"fixed temperature correction: $0.5\,\ln\,\mathrm{\theta}$",
            ha="left", va="bottom", **SMALL)  # fmt: skip

    # Steady-flight fuel flow: the exponential of the sum.
    fx0, fw, fy0, fh = 66.0, 32.5, 47.5, 11.0
    block(ax, fx0, fy0, fw, fh, BLUE)
    badge(ax, fx0 + 0.5, fy0 + fh - 0.5, 1, BLUE)
    ax.text(fx0 + fw / 2, 54.8, "Steady-flight fuel flow", ha="center", va="center",
            **TEXT, fontweight="semibold")  # fmt: skip
    ax.text(fx0 + fw / 2, 51.2, r"$\varepsilon = 0$", ha="center", va="center",
            color=INK2, fontsize=9.5)  # fmt: skip
    ax.text((bx + bw_ + fx0) / 2, 53.8, "exp", ha="center", va="bottom", **SMALL)
    arrow(ax, (bx + bw_, 53.0), (fx0, 53.0))

    # Climb and descent both start from the steady-flight fuel flow: one straight
    # arrow down into each branch.
    bw, bh, by0 = 19.0, 13.5, 21.5
    cb_x, db_x = 58.2, 79.7
    yc = by0 + bh / 2
    block(ax, cb_x, by0, bw, bh, BLUE)
    badge(ax, cb_x, by0 + bh, 1, BLUE)
    block(ax, db_x, by0, bw, bh, ORANGE, dashed=True)
    badge(ax, db_x, by0 + bh, 2, ORANGE)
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
        arrow(ax, (xc, fy0), (xc, by0 + bh))
    ax.text(56.0, yc + 1.2, "both branches also use\nthe state inputs", ha="right",
            va="center", linespacing=1.5, **SMALL)  # fmt: skip

    # Energy rate: it selects the branch.
    ey = 14.75
    feature(ax, ix, ey + 2.75, iw, r"$\sin\,\gamma$", "VS / TAS")
    feature(ax, ix, ey - 2.75, iw, r"$\mathrm{acc}_\mathrm{in}$", "inertial")
    nx = 23.5
    ax.add_patch(Circle((nx, ey), 1.5, facecolor=SURFACE, edgecolor=EDGE, lw=BLOCK_LW))
    ax.text(nx, ey + 0.1, "+", ha="center", va="center", fontsize=12, color=INK)
    arrow(ax, (ix + iw, ey + 2.75), (nx - 1.1, ey + 1.0))
    arrow(ax, (ix + iw, ey - 2.75), (nx - 1.1, ey - 1.0))
    block(ax, 28.0, ey - 2.0, 6.0, 4.0)
    ax.text(31.0, ey, EPS, ha="center", va="center", **TEXT)
    arrow(ax, (nx + 1.5, ey), (28.0, ey))
    select = r"$\varepsilon = \sin\gamma + \mathrm{acc}_\mathrm{in}$ selects the branch"
    ax.text(1.5, 25.4, select, ha="left", va="center", color=INK2, fontsize=9.5)
    ax.text(1.5, 22.7, "and sets the size of the energy adjustment", ha="left",
            va="center", color=INK2, fontsize=9.5)  # fmt: skip

    # Selector: both branches arrive from above, the energy rate from the left.
    ccx, dcx = cb_x + bw / 2, db_x + bw / 2
    selx, sely, r = (ccx + dcx) / 2, ey, 2.3
    ax.add_patch(
        Circle((selx, sely), r, facecolor=SURFACE, edgecolor=EDGE, lw=BLOCK_LW)
    )
    ax.text(selx, sely + 0.1, EPS, ha="center", va="center", fontsize=11, color=INK)
    for cx in (ccx, dcx):
        d = np.hypot(cx - selx, by0 - sely)
        arrow(ax, (cx, by0), (selx + r * (cx - selx) / d, sely + r * (by0 - sely) / d))
    arrow(ax, (34.0, ey), (selx - r, sely))
    ox0, ow = 89.5, 10.0
    block(ax, ox0, sely - 4.0, ow, 8.0, AQUA)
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

    save(fig, "model.png", args.out_dir)


if __name__ == "__main__":
    main()
