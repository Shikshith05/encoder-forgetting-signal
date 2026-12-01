"""Reproduce the release performance and budget violation figure."""
from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

METHODS = ("shared", "vision-damped", "text-damped", "signed", "counterfactual", "all-families")
LABELS = ("Shared damping", "Vision damped", "Text damped", "Signed Shapley", "Counterfactual", "Score all families")
COLORS = ("#6b778a", "#6b778a", "#344d67", "#157c78", "#157c78", "#97651e")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = json.loads(args.analysis.read_text())
    data = result["cohorts"]["pooled"]
    positions = np.arange(len(METHODS))
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "svg.hashsalt": "clip-decisions"})
    figure, axes = plt.subplots(1, 2, sharey=True, figsize=(8, 3.25), layout="constrained")
    for ax, key, title, convert, limit in (
        (axes[0], "utility", "Held-out release utility (pp)", lambda v: v, 32),
        (axes[1], "violations", "Held-out budget violations", lambda v: round(v * result["n"]), 21),
    ):
        values = [convert(data[method][key]) for method in METHODS]
        ax.barh(positions, values, color=COLORS, height=.56)
        for y, value in zip(positions, values, strict=True):
            label = f"{value:.2f}" if key == "utility" else f"{value}/{result['n']}"
            ax.text(value + .22, y, label, va="center", fontsize=9)
        ax.set(xlim=(0, limit), xlabel=title)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dde1e5")
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(positions, LABELS)
    axes[0].invert_yaxis()
    if args.output.suffix.lower() == ".svg":
        figure.savefig(args.output, bbox_inches="tight", metadata={"Date": None})
        content = args.output.read_text()
        args.output.write_text("\n".join(line.rstrip() for line in content.splitlines()) + "\n")
    else:
        figure.savefig(args.output, bbox_inches="tight")


if __name__ == "__main__":
    main()
