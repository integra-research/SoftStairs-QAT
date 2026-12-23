"""Plot measured activation strata and convolution changes from a run directory."""
import json
from pathlib import Path
import sys
import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")


def plot(path):
    def read(name):
        return json.loads((path / (name + ".json")).read_text())

    groups = read("strata")
    summary = read("output_changes")
    layers = read("run")["layers"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained", sharey=True)
    for col, layer in enumerate(layers):
        axes[0, col].set_title(layer)
        for row, dim in enumerate(["channels", "orders"]):
            ax = axes[row, col]
            for fmt, marker, color in [("FP16", "o", "#006e73"), ("BF16", "x", "#d65b10")]:
                data = [v for v in groups[layer + "/FP32-" + fmt][dim] if v["n"]]
                ax.scatter([v["n"] for v in data], [v["tv"] for v in data],
                           label=fmt, s=16, alpha=.72, marker=marker, color=color)
            ax.set(xscale="log", yscale="log", xlabel="Число ненулевых значений")
            ax.grid(alpha=.2)
    axes[0, 0].set_ylabel("TV по каналам")
    axes[1, 0].set_ylabel("TV по двоичным порядкам")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    fig.savefig(path / "strata.svg")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained", sharey=True)
    for ax, pair in zip(axes, ["FP32-FP16", "FP32-BF16", "FP16-BF16"]):
        for label, field, marker in [("Все позиции", "all", "o"), ("Только середины", "mid", "x"),
                                     ("Остальные позиции", "other", "^")]:
            ax.scatter([1, 2, 4], [summary[layer + "/" + pair][field + "_rms"] for layer in layers],
                       label=label, marker=marker, s=60)
        ax.set(title=pair.replace("-", " → "), xticks=[1, 2, 4], xlabel="Номер блока layer", yscale="log")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("RMS изменения выхода до BatchNorm")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    fig.savefig(path / "output_changes.svg")
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
