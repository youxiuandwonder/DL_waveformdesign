"""Plot held-out SER–K curves and same-condition references for NTN P1."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SCENE_NAMES = {
    "zero_doppler_short_delay": "0 kHz Doppler · 0.1 µs delay spread",
    "stress_doppler_short_delay": "12 kHz Doppler · 0.1 µs delay spread",
    "zero_doppler_long_delay": "0 kHz Doppler · 10 µs delay spread",
    "stress_doppler_long_delay": "12 kHz Doppler · 10 µs delay spread",
}
METHODS = {
    "physical": ("Physical", "#0072B2", "o"),
    "pca": ("PCA", "#D55E00", "s"),
    "structured": ("Structured learning", "#009E73", "^"),
    "free": ("Free learning", "#CC79A7", "D"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/ntn-operator-study.json"))
    parser.add_argument("--output", type=Path, default=Path("results/ntn-ser-k.png"))
    args = parser.parse_args()
    study = json.loads(args.input.read_text(encoding="utf-8"))
    dimensions = study["k_values"]
    figure, axes = plt.subplots(2, 2, figsize=(10.4, 7.2), sharex=True, sharey=True, layout="constrained")
    figure.suptitle("OpenNTN OFDM · held-out SER by operator dictionary dimension", fontweight="bold")
    for (family, title), axis in zip(SCENE_NAMES.items(), axes.flat, strict=True):
        cases = [case for case in study["test"] if case["family"] == family]
        if not cases:
            raise ValueError(f"No held-out cases for {family}")
        axis.set_title(title, loc="left", fontsize=11)
        for method, (label, color, marker) in METHODS.items():
            values = np.array([[point["ser"] for point in case["dictionaries"][method]["curve"]]
                               for case in cases]) * 100
            axis.plot(dimensions, values.mean(axis=0), marker=marker, markersize=4, color=color, label=label)
            for row in values:
                axis.scatter(dimensions, row, marker=marker, s=9, color=color, alpha=.25, zorder=2)
        for field, label, style in (("baseline_cp_full_rx", "CP + full RX", ":"), ("e4", "E4", "--")):
            average = 100 * np.mean([case[field]["ser"] for case in cases])
            axis.axhline(average, color="#333333", linewidth=1, linestyle=style, label=label)
        axis.set_xticks(dimensions)
        axis.grid(axis="y", alpha=.25)
    maximum = max(point["ser"] for case in study["test"] for method in case["dictionaries"].values()
                  for point in method["curve"])
    axes[0, 0].set_ylim(0, 100 * maximum * 1.06)
    for axis in axes[-1]:
        axis.set_xlabel("Dictionary dimension K")
    figure.supylabel("Symbol error rate (%)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=165)
    plt.close(figure)


if __name__ == "__main__":
    main()
