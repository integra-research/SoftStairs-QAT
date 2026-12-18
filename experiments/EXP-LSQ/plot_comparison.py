"""Save the four-panel Inception comparison for paired runs.

Pass --pair EXPERIMENT_RUN BASELINE_RUN once for each bit width.
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


PANELS = (
    ("Loss", ("train_loss", "validation_loss_ss", "validation_loss_fake_quant")),
    ("Top-1 accuracy (%)", ("train_accuracy", "accuracy_ss", "accuracy_fake_quant")),
    ("Temperature", ("effective_temperature", "scheduled_temperature")),
    ("Quantization errors (out of range as fraction)",
     ("rounding", "clamping", "total", "out_of_range")),
)


def load_run(directory, variant):
    config = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    if config["status"] != "completed" or config["variant"] != variant:
        raise ValueError(f"{directory}: expected a completed {variant} run")
    rows = [json.loads(line) for line in
            (directory / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    columns = {key for _, keys in PANELS for key in keys}
    if not rows or any(not columns.issubset(row) for row in rows):
        raise ValueError(f"{directory}: incomplete plot metrics; rerun with the current runner")
    return config, rows


def histogram_quantile(histogram, proportion):
    """Estimate a quantile by interpolating uniformly within the selected bin."""
    low, high = histogram["range"]
    counts = histogram["counts"]
    target = proportion * sum(counts)
    cumulative = 0
    bin_width = (high - low) / len(counts)
    for index, count in enumerate(counts):
        if count and cumulative + count >= target:
            return low + bin_width * (index + (target - cumulative) / count)
        cumulative += count
    raise ValueError("Histogram contains no observations")


def plot_temperature_band(ax, directory, config, exp_rows, base_rows):
    epochs = [row["epoch"] for row in exp_rows]
    history = [json.loads(line) for line in
               (directory / "theta_metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    if [row["epoch"] for row in history] != epochs:
        raise ValueError("Theta histograms must cover the same epochs as the metrics")
    percentiles = []
    for row, theta in zip(exp_rows, history):
        base_t = min(config["quantizer"]["t_start"], row["scheduled_temperature"])
        percentiles.append([
            2 * base_t / (1 + math.exp(-histogram_quantile(theta["histograms"]["theta"], p)))
            for p in (0.10, 0.50, 0.90)
        ])
    p10, median, p90 = zip(*percentiles)
    ax.fill_between(epochs, p10, p90, color="C0", alpha=0.2, label="Learned / P10-P90 (approx.)")
    ax.plot(epochs, median, color="C0", marker=".", label="Learned / median (approx.)")
    ax.plot(epochs, [row["effective_temperature"] for row in base_rows],
            color="C1", linestyle="--", label="EXP baseline")
    if len(epochs) > 5:
        zoom = ax.inset_axes([0.49, 0.35, 0.48, 0.4])
        late = slice(len(epochs) // 2, None)
        zoom.fill_between(epochs[late], p10[late], p90[late], color="C0", alpha=0.25)
        zoom.plot(epochs[late], median[late], color="C0")
        zoom.plot(epochs[late], [row["effective_temperature"] for row in base_rows[late]],
                  color="C1", linestyle="--")
        zoom.ticklabel_format(axis="y", style="plain", useOffset=False)
        zoom.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        zoom.tick_params(labelsize=8)
        zoom.set_title("Late epochs (zoom)", fontsize=8)



def plot_pair(experiment_dir, baseline_dir, output_dir):
    experiment, exp_rows = load_run(experiment_dir, "learned-temperature")
    baseline, base_rows = load_run(baseline_dir, "exp-baseline")
    equal_fields = ("bits", "seed", "split_seed", "data", "epochs", "batch_size",
                    "lr", "quantizer", "pretrained")
    if any(experiment[key] != baseline[key] for key in equal_fields):
        raise ValueError("Runs must match in bit width, seed, data and training configuration")
    if [row["epoch"] for row in exp_rows] != [row["epoch"] for row in base_rows]:
        raise ValueError("Runs must have matching epochs")

    bits, seed = experiment["bits"], experiment["seed"]
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), constrained_layout=True)
    fig.suptitle(f"Inception V3 / {experiment['data']} / {bits} bits / seed {seed}")
    for ax, (title, keys) in zip(axes.flat, PANELS):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if title == "Temperature":
            ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        if title == "Temperature" and experiment.get("temperature_granularity") == "per_weight":
            plot_temperature_band(ax, experiment_dir, experiment, exp_rows, base_rows)
            ax.set(title=title, xlabel="Epoch", ylabel="Effective temperature", ylim=(0, None))
            ax.legend(fontsize="small")
            ax.grid(alpha=0.25)
            continue
        for label, rows, style in (
            ("Learned temperature", exp_rows, "-"),
            ("EXP baseline", base_rows, "--"),
        ):
            epochs = [row["epoch"] for row in rows]
            for index, key in enumerate(keys):
                if key == "scheduled_temperature" and label == "EXP baseline":
                    continue
                ax.plot(epochs, [row[key] for row in rows], color=f"C{index}",
                        linestyle=style, marker=".", label=f"{label} / {key}")
        ax.set(title=title, xlabel="Epoch")
        ax.legend(fontsize="small")
        ax.grid(alpha=0.25)

    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_temperature_quantiles" if experiment.get("temperature_granularity") == "per_weight" else ""
    output = output_dir / f"comparison_b{bits}_seed{seed}{suffix}.png"
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


def plot_theta(directory, output_dir):
    config = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in
            (directory / "theta_metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    epochs = [row["epoch"] for row in rows]
    for ax, metric, ylabel in zip(axes, ("theta", "delta_theta"), ("Theta", "Theta change per epoch")):
        low, high = rows[0]["histograms"][metric]["range"]
        series = [[100 * count / row["count"] for count in row["histograms"][metric]["counts"]]
                  for row in rows]
        image = ax.imshow(list(zip(*series)), origin="lower", aspect="auto",
                          extent=(epochs[0] - 0.5, epochs[-1] + 0.5, low, high))
        ax.set(xlabel="Epoch", ylabel=ylabel)
        fig.colorbar(image, ax=ax, label="Share of weights per bin (%)")
    output = output_dir / f"theta_b{config['bits']}_seed{config['seed']}.png"
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=2, action="append", required=True, type=Path,
                        metavar=("EXPERIMENT_RUN", "BASELINE_RUN"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parent / "artifacts")
    args = parser.parse_args()
    for experiment_dir, baseline_dir in args.pair:
        print(plot_pair(experiment_dir, baseline_dir, args.output_dir))
        if (experiment_dir / "theta_metrics.jsonl").is_file():
            print(plot_theta(experiment_dir, args.output_dir))


if __name__ == "__main__":
    main()
