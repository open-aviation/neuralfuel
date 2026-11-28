"""README figure: one federated round.

Run from the repository root:

    uv run --group examples docs/figures/federated_round.py [--out-dir DIR]

Writes federated_round.png into docs/img/ (option --out-dir). A diagram only; it reads
no data.
"""

import argparse

from matplotlib.patches import Arc, Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle
from style import (
    AQUA,
    AXIS,
    BLUE,
    INK,
    INK2,
    MONO,
    ORANGE,
    SURFACE,
    out_dir_arg,
    plt,
    save,
)

TEXT = dict(color=INK, fontsize=10)


def box(ax, x0, y0, w, h, edge, fill_alpha=0.08, dashed=False, lw=1.3, fill=None):
    ax.add_patch(
        FancyBboxPatch(
            (x0, y0),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=1.2",
            facecolor=fill or (*plt.matplotlib.colors.to_rgb(edge), fill_alpha),
            edgecolor=edge,
            linewidth=lw,
            linestyle=(0, (4, 2.5)) if dashed else "-",
        )
    )


def arrow(ax, a, b, color=INK2, rad=0.0, lw=1.2):
    ax.add_patch(
        FancyArrowPatch(
            a,
            b,
            arrowstyle="-|>,head_length=5,head_width=3",
            connectionstyle=f"arc3,rad={rad}",
            color=color,
            linewidth=lw,
            shrinkA=0,
            shrinkB=0,
        )
    )


def lock(ax, x, y, s=1.0, color=INK2):
    """A padlock with its body centred at (x, y)."""
    ax.add_patch(
        Rectangle(
            (x - 0.75 * s, y - 0.6 * s), 1.5 * s, 1.2 * s, color=color, linewidth=0
        )
    )
    ax.add_patch(
        Arc(
            (x, y + 0.6 * s),
            1.0 * s,
            1.5 * s,
            theta1=0,
            theta2=180,
            color=color,
            linewidth=1.3,
        )
    )


def cylinder(ax, x, y, w, h, color):
    """A data store: a cylinder centred at (x, y)."""
    e = 0.28 * w
    ax.add_patch(Ellipse((x, y - h / 2), w, e, facecolor=SURFACE, edgecolor=color))
    ax.add_patch(
        Rectangle((x - w / 2, y - h / 2), w, h, facecolor=SURFACE, edgecolor="none")
    )
    ax.plot([x - w / 2, x - w / 2], [y - h / 2, y + h / 2], color=color, lw=1.3)
    ax.plot([x + w / 2, x + w / 2], [y - h / 2, y + h / 2], color=color, lw=1.3)
    ax.add_patch(
        Ellipse((x, y + h / 2), w, e, facecolor=SURFACE, edgecolor=color, lw=1.3)
    )
    ax.add_patch(Arc((x, y - h / 2), w, e, theta1=180, theta2=360, color=color, lw=1.3))


def command(ax, x, y, w, h, text, edge):
    box(ax, x - w / 2, y - h / 2, w, h, edge, fill=SURFACE, lw=1.1)
    ax.text(x, y, text, ha="center", va="center", family=MONO, color=INK, fontsize=9.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    out_dir_arg(ap)
    args = ap.parse_args()

    fig, ax = plt.subplots(figsize=(10, 5.7))
    ax.set_xlim(0, 100)
    ax.set_ylim(-8, 49)
    ax.set_aspect("equal")
    ax.axis("off")

    # Shared model, public.
    sx0, sw, sy = 1, 15, 22.5
    box(ax, sx0, sy - 6, sw, 12, BLUE)
    ax.text(sx0 + sw / 2, sy + 1.4, "Shared model", ha="center", **TEXT,
            fontweight="semibold")  # fmt: skip
    ax.text(sx0 + sw / 2, sy - 2.4, "public", ha="center", color=INK2, fontsize=9.5)

    # Users, each with private data inside a dashed boundary.
    ux0, uw, uh = 22, 32, 12.5
    centres = {"User A": 40.5, "User B": 22.5, "User C": 4.5}
    for name, yc in centres.items():
        box(ax, ux0, yc - uh / 2, uw, uh, ORANGE, fill_alpha=0.05, dashed=True)
        ax.text(ux0 + 1.6, yc + uh / 2 - 1.4, name, va="top", **TEXT,
                fontweight="semibold")  # fmt: skip
        # Data store with a lock, and the training on it.
        cx, cy = ux0 + 6.0, yc - 0.6
        cylinder(ax, cx, cy, 4.6, 4.0, ORANGE)
        lock(ax, cx, cy - 0.5, s=0.85, color=ORANGE)
        ax.text(cx, cy - 3.2, "flight data", ha="center", va="top", color=INK2,
                fontsize=9)  # fmt: skip
        command(ax, ux0 + 23.6, cy, 14.0, 4.2, "train --init", ORANGE)
        arrow(ax, (cx + 3.4, cy), (ux0 + 16.1, cy))
        # The boundary of the private data.
        ax.text(ux0 + uw - 1.6, yc + uh / 2 - 1.4, "stays with the user", ha="right",
                va="top", color=ORANGE, fontsize=9)  # fmt: skip
        # Shared model to the user.
        arrow(ax, (sx0 + sw, sy), (ux0, yc), rad=0.0)

    # What a contribution holds.
    kx0, kw, ky = 58.5, 16, sy
    box(ax, kx0, ky - 8.0, kw, 15.5, INK2, fill=SURFACE, lw=0.9)
    ax.text(kx0 + kw / 2, ky + 5.4, "contribute", ha="center", va="center",
            family=MONO, **TEXT)  # fmt: skip
    ax.plot([kx0 + 1.2, kx0 + kw - 1.2], [ky + 3.6] * 2, color=AXIS, lw=0.8)
    for i, item in enumerate(("model weights", "run record", "validation report")):
        ax.text(kx0 + kw / 2, ky + 1.4 - 2.9 * i, item, ha="center", va="center",
                color=INK2, fontsize=9.5)  # fmt: skip
    ax.text(kx0 + kw / 2, ky - 6.5, "aggregates only", ha="center", va="center",
            color=INK2, fontsize=8.5, style="italic")  # fmt: skip

    # Maintainers.
    mx0, mw, my0, mh = 79.5, 19.5, 9, 27
    box(ax, mx0, my0, mw, mh, AQUA)
    ax.text(mx0 + mw / 2, my0 + mh - 1.6, "Maintainers", ha="center", va="top",
            **TEXT, fontweight="semibold")  # fmt: skip
    ax.text(mx0 + mw / 2, my0 + mh - 5.2, "no flight data", ha="center", va="top",
            color=INK2, fontsize=9)  # fmt: skip
    mxc = mx0 + mw / 2
    command(ax, mxc, 22.5, 15.0, 4.4, "check-model", AQUA)
    command(ax, mxc, 13.5, 14.5, 4.4, "merge", AQUA)
    arrow(ax, (mxc, 20.3), (mxc, 15.7))

    # Every user runs contribute; only its three files leave the user.
    ux1 = ux0 + uw
    kxc = kx0 + kw / 2
    for name, y_edge in (("User A", ky + 7.5), ("User C", ky - 8.0)):
        yc = centres[name] - 0.6  # the height of the train box
        ax.plot([ux1, kxc], [yc, yc], color=INK2, lw=1.2)
        arrow(ax, (kxc, yc), (kxc, y_edge))
    arrow(ax, (ux1, centres["User B"] - 0.6), (kx0, ky - 0.6))
    arrow(ax, (kx0 + kw, sy), (mx0, sy))

    # The next shared model starts the next round.
    yb = -4.5
    ax.plot([mxc, mxc], [11.3, my0], color=BLUE, lw=1.4)
    ax.plot([mxc, mxc, sx0 + sw / 2], [my0, yb, yb], color=BLUE, lw=1.4)
    arrow(ax, (sx0 + sw / 2, yb), (sx0 + sw / 2, sy - 6), color=BLUE, lw=1.4)
    ax.text(
        mx0 - 2,
        yb - 0.8,
        "next shared model, next round",
        ha="right",
        va="top",
        color=BLUE,
        fontsize=9.5,
    )
    save(fig, "federated_round.png", args.out_dir)


if __name__ == "__main__":
    main()
