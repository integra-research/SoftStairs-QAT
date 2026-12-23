"""Validate and summarize a completed Food-101 experiment. Usage: summarize_paths.py RUN_ID."""
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")


def quantiles(values):
    return np.quantile(values, [.25, .5, .75]).tolist()


def summarize(out):
    def load(name):
        return json.loads((out / (name + ".json")).read_text())

    run, splits, ev, grad = map(load, ["run", "splits", "evaluation", "gradients"])
    assert run["status"] == "completed" and run["equal_logits"] and len(grad) == 10
    assert len(set(splits["fit"] + splits["grad"] + splits["test"])) == 10100 + 320 + 25250
    pred = np.load(out / "predictions.npz")
    y = pred["target"]
    assert np.array_equal(y, [splits["classes"].index(i.split("/")[0]) for i in splits["test"]])
    assert (pred["FP32"] == y).sum() == ev["FP32"]["correct"]
    stats = {}
    for path in run["paths"]:
        for site, indices in run["sites"].items():
            key = path + "/" + site
            assert pred[key].shape == (4, 25250)
            assert list(ev[key]["rms"]) == run["stages"][indices[0]:]
            stats[key] = {}
            for j, mode in enumerate(run["modes"]):
                a, b = pred[key][0], pred[key][j]
                s = ev[key]["scores"][mode]
                assert s["correct"] == int((b == y).sum())
                assert s["flips"] == int((b != a).sum())
                assert s["gains"] == int(((a != y) & (b == y)).sum())
                assert s["losses"] == int(((a == y) & (b != y)).sum())
                rows = [batch["paths"][key][mode] for batch in grad]
                assert all(r["stairs"]["loss"] == r["ste"]["loss"] for r in rows)
                summary = {}
                for measurement in ("ratio", "cosine"):
                    summary[measurement] = quantiles([r["stairs_vs_ste"][measurement] for r in rows])
                    for rule in ("stairs", "ste"):
                        summary[rule + "_" + measurement + "_vs_soft"] = quantiles(
                            [r[rule]["vs_soft"][measurement] for r in rows])
                for i in indices:
                    energy = {}
                    for rule in ("stairs", "ste"):
                        acts = [r[rule]["activations"][str(i)] for r in rows]
                        for moment in ("after_gate", "before_gate"):
                            energy[rule + "_" + moment] = quantiles([v[moment] for v in acts])
                    summary[str(i)] = energy
                stats[key][mode] = summary
    (out / "gradient_summary.json").write_text(json.dumps(stats, indent=2, allow_nan=False))
    fig, axes = plt.subplots(2, 4, figsize=(15, 6), layout="constrained", sharey=True)
    for row, path in enumerate(run["paths"]):
        for col, site in enumerate(run["sites"]):
            ax = axes[row, col]
            stages = ev[path + "/" + site]["rms"]
            for mode, label, color, marker in [
                    ("hard", "Все позиции", "#323454", "o"), ("mid", "Только середины", "#c34c18", "x"), ("other", "Вне середин", "#007878", "+")]:
                ax.plot([k.replace("layer", "") for k in stages],
                        [v[mode] for v in stages.values()], marker=marker,
                        color=color, label=label, lw=1.4)
            ax.set_yscale("log")
            ax.tick_params(axis="x", labelrotation=50)
            ax.grid(alpha=.2)
            ax.set_title(site if site != "joint" else "Три точки")
            if col == 0:
                ax.set_ylabel(path.replace("-", " → ") + " · RMS")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    fig.savefig(out / "downstream.svg")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for path, color in zip(run["paths"], ["#c34c18", "#007878"]):
        for ax, metric in zip(axes, ["ratio", "cosine"]):
            vals = np.array([stats[path + "/" + site]["hard"][metric] for site in run["sites"]]).T
            ax.errorbar(np.arange(4) + (.055 if path.startswith("FP16") else -.055), vals[1],
                        yerr=[vals[1] - vals[0], vals[2] - vals[1]], fmt="o", capsize=4,
                        color=color, label=path.replace("-", " → "))
            ax.set_xticks(range(4), ["layer1", "layer2", "layer4", "Три точки"])
            ax.grid(alpha=.2)
    axes[0].set(yscale="log", title="Отношение норм SoftStairs / STE")
    axes[1].set(title="Косинус между градиентами")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    fig.savefig(out / "train_gradients.svg")
    plt.close(fig)
    (out / "checks.txt").write_text("Passed: disjoint splits, test labels and paired counts, "
                                    "downstream coverage, 10 batches x 32 conditions with equal logits/loss for both "
                                    "backward rules. Quantile arrays: P25, P50, P75.\n")


if __name__ == "__main__":
    summarize(Path(__file__).resolve().parent / "artifacts" / sys.argv[1])
