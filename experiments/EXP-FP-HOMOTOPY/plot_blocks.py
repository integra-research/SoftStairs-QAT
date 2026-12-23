"""Plot equal-size TV and residual block RMS from the specified run directory."""
import json
from pathlib import Path
import sys

import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")


def plot(path):
    def read(name):
        return json.loads((path / (name + ".json")).read_text())

    eq, rms, config = map(read, ["equal_channels", "block_rms", "run"])
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    labels = [k.split(".")[0] + " · " + k.split("-")[-1] for k in eq]
    for shift, key, label, color in [(-.12, "observed", "Активации", "#006e73"),
                                     (.12, "uniform", "Равномерный контроль", "#bd5100")]:
        for i, g in enumerate(eq.values()):
            v = g[key]
            ax.errorbar(i + shift, v["mean"], yerr=[[v["mean"] - v["p05"]], [v["p95"] - v["mean"]]],
                        color=color, fmt="o", capsize=4, label=label if not i else None)
    ax.set(xticks=range(len(labels)), xticklabels=labels, ylabel="Медиана TV по каналам",
           title="126 значений на канал · среднее и квантили 5 и 95 % по 100 повторам")
    ax.grid(axis="y", alpha=.25)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.11), ncol=2)
    fig.savefig(path / "channel_tv.svg")
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained", sharey=True)
    for ax, pair in zip(axes, config["layer_paths"]):
        for layer, color in zip(config["layers"], ["#006e73", "#bd5100", "#5745a7"]):
            data = rms[layer + "/" + pair]
            ax.plot([data[s]["all"] * 1e6 for s in config["stages"]], ".-", color=color,
                    label=layer)
        ax.set(title=pair.replace("-", " → "), xticks=range(4),
               xticklabels=["Conv", "BN", "Сумма", "ReLU"], yscale="log")
        ax.grid(alpha=.25)
    axes[0].set_ylabel("RMS изменения выхода × 10⁶")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    fig.savefig(path / "block_rms.svg")
    plt.close(fig)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
