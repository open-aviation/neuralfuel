"""Render held-out ACARS errors from packaged aggregate run records."""

import argparse
import json
from pathlib import Path

from style import BLUE, INK, INK2, out_dir_arg, plt, save


def measurements():
    models = Path(__file__).resolve().parents[2] / "models"
    for path in sorted(models.glob("*/*-osint.run.json")):
        yield json.loads(path.read_text())["heldout"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    out_dir_arg(parser)
    args = parser.parse_args()
    records = list(measurements())
    fig, ax = plt.subplots(figsize=(9, 2.85))
    fig.subplots_adjust(left=0.11, right=0.71, bottom=0.16, top=0.75)
    fig.text(
        0.02, 0.90, "ACARS fuel-flow accuracy", color=INK, fontsize=14, weight="bold"
    )
    fig.text(
        0.02,
        0.79,
        "Mean absolute percentage error on held-out measurements",
        color=INK2,
    )
    fig.text(0.86, 0.79, "Observations", ha="right", color=INK2)
    fig.text(0.98, 0.79, "Types", ha="right", color=INK2)
    ax.grid(False)
    ax.grid(axis="x")
    ax.set_xlim(0, 12.5)
    ax.set_xticks(range(0, 13, 2), [f"{i}%" for i in range(0, 13, 2)])
    ax.set_yticks([2, 1, 0], ["Cruise", "Climb", "Descent"])
    ax.set_ylim(-0.5, 2.5)
    for i, phase in enumerate(("descent", "climb", "cruise")):
        key = f"snapshot_{phase}"
        values = [r[key] for r in records if key in r]
        n = sum(v["n"] for v in values)
        error = sum(v["mape"] * v["n"] for v in values) / n
        ax.barh(i, error, color=BLUE, height=0.48)
        ax.text(error + 0.18, i, f"{error:.2f}%", color=INK, va="center", weight="bold")
        for x, label in [(0.86, f"{n:,}"), (0.98, str(len(values)))]:
            fig.text(
                x,
                0.16 + 0.59 * (i + 0.5) / 3,
                label,
                ha="right",
                va="center",
                color=INK,
            )

    save(fig, "fleet_accuracy.png", args.out_dir)


if __name__ == "__main__":
    main()
