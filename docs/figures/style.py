"""Plot style of the figure scripts in docs/figures/, the same as in the examples and
in the README figures of aerox: IBM Plex Sans, 9.5 pt, 150 dpi, a near-white opaque
surface, light y grid, no ticks, no top, right and left spines."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Categorical slots of aerox, in fixed order.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#008300",
    "#6250d6",
    "#e34948",
)
INK, INK2, MUTED, GRID, AXIS, SURFACE = (
    "#0b0b0b",
    "#52514e",
    "#8a8984",
    "#ebeae6",
    "#c9c8c2",
    "#fcfcfb",
)
MONO = ["IBM Plex Mono", "DejaVu Sans Mono"]

plt.rcParams.update(
    {
        "font.family": ["IBM Plex Sans", "DejaVu Sans"],
        "font.size": 9.5,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK2,
        "axes.labelsize": 9.5,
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
        "lines.solid_joinstyle": "round",
    }
)


def out_dir_arg(parser):
    """Add the option --out-dir (default docs/img) to an argument parser."""
    parser.add_argument("--out-dir", default="docs/img", help="folder of the PNG")


def save(fig, name, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / name, dpi=150, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(out / name)
