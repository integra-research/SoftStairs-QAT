"""Animate linear and quadratic position profiles for 3-bit BoundaryStairs.

Both use linear global cooling and show the normalized backward surrogate.

Run with `PYTHONPATH=. python examples/boundary_stairs_gif.py` from the repository root.
Matplotlib and Pillow render docs/boundary_stairs.gif and
docs/boundary_stairs_quadratic.gif.
"""

from pathlib import Path

import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

from softstairs_qat import BoundaryStairs


@torch.no_grad()
def render_profile(distance_power: int, profile_label: str, path: Path):
    nbits = 3
    q_min = -(2 ** (nbits - 1))
    q_max = -q_min - 1
    resolution = 2048
    x = torch.arange(q_min * resolution, q_max * resolution + 1, dtype=torch.float64) / resolution
    thresholds = torch.arange(q_min, q_max, dtype=torch.float64) + 0.5

    fig = Figure(figsize=(9.2, 5.6), dpi=110)
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2, sharex=True, sharey="row")
    fig.subplots_adjust(left=0.095, right=0.975, bottom=0.11, top=0.77, wspace=0.11, hspace=0.14)
    fig.suptitle("BoundaryStairs", x=0.095, y=0.965, ha="left", fontsize=20, fontweight="bold")
    fig.text(0.095, 0.873, "Signed 3-bit codes  [−4, 3]", color="#475569")
    temperature_label = fig.text(0.975, 0.925, "", ha="right", fontsize=12, fontweight="bold")
    fig.text(0.975, 0.873, profile_label, ha="right", color="#475569")
    axes[0, 0].set_ylabel("BoundaryStairs(x)")
    axes[1, 0].set_ylabel("Normalized backward\nderivative")
    fig.supxlabel("Weight in code coordinates", y=0.025)
    axes[0, 0].set_ylim(q_min - 0.2, q_max + 0.2)
    axes[0, 0].set_yticks(range(q_min, q_max + 1))
    axes[1, 0].set_ylim(-0.035, 1.07)
    axes[1, 0].set_yticks([0, 0.5, 1])

    curves = []
    for column, (alpha, fraction, color) in enumerate([(0.25, "¼", "#1749a8"), (0.5, "½", "#a32248")]):
        upper, lower = axes[:, column]
        upper.set_title(f"α = {fraction}", color=color, fontsize=14, fontweight="bold")
        for axis in (upper, lower):
            axis.spines[["top", "right"]].set_visible(False)
            axis.set_xlim(q_min, q_max)
            axis.set_xticks(range(q_min, q_max + 1))
            axis.grid(axis="x", color="#e2e8f0", linewidth=0.7)
            axis.set_axisbelow(True)
        forward, = upper.plot(x, torch.zeros_like(x), color=color, linewidth=1.65)
        backward, = lower.plot(x, torch.zeros_like(x), color=color, linewidth=1.65)
        spikes = lower.vlines(thresholds, 0, 1, color=color, linewidth=1.1, visible=False)
        curves.append((alpha, forward, backward, spikes))

    frames = []
    last_step = 50
    for step in range(last_step + 1):
        progress = step / last_step
        temperature = 1 - progress
        is_limit = step == last_step
        limit_label = "  (limit)" if is_limit else ""
        temperature_label.set_text(f"p = {progress:.0%}    T = {temperature:.4f}{limit_label}")
        for alpha, forward, backward, spikes in curves:
            stairs = BoundaryStairs(temperature, q_min, q_max, alpha, distance_power=distance_power)
            forward.set_ydata(stairs.forward(x))
            derivative = stairs.derivative(x)
            backward.set_ydata(torch.zeros_like(derivative) if is_limit else derivative)
            spikes.set_visible(is_limit)
        fig.canvas.draw()
        frame = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba())
        frames.append(frame.convert("P", palette=Image.Palette.ADAPTIVE))

    durations = [650] + [70] * (last_step - 1) + [1200]
    frames[0].save(path, save_all=True, append_images=frames[1:], loop=0, duration=durations)


def main():
    docs = Path(__file__).resolve().parents[1] / "docs"
    render_profile(1, "Linear position profile", docs / "boundary_stairs.gif")
    render_profile(2, "Quadratic position profile", docs / "boundary_stairs_quadratic.gif")


if __name__ == "__main__":
    main()
