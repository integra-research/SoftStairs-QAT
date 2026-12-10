"""Animate signed 3-bit BoundaryStairs and its normalized backward surrogate.

Run with `PYTHONPATH=. python examples/boundary_stairs_gif.py` from the repository root.
Matplotlib and Pillow render the GIF to docs/boundary_stairs.gif.
"""

from pathlib import Path

import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

from softstairs_qat import BoundaryStairs


@torch.no_grad()
def main():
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
    temperature_label = fig.text(0.975, 0.925, "", ha="right", fontsize=13, fontweight="bold")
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
    for step in range(51):
        temperature = (50 - step) / 50
        is_limit = temperature == 0
        temperature_label.set_text(f"T = {temperature:.2f}" + ("  (limit)" if is_limit else ""))
        for alpha, forward, backward, spikes in curves:
            stairs = BoundaryStairs(temperature, q_min, q_max, alpha)
            forward.set_ydata(stairs.forward(x))
            derivative = stairs.derivative(x)
            backward.set_ydata(torch.zeros_like(derivative) if is_limit else derivative)
            spikes.set_visible(is_limit)
        fig.canvas.draw()
        frame = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba())
        frames.append(frame.convert("P", palette=Image.Palette.ADAPTIVE))

    path = Path(__file__).resolve().parents[1] / "docs" / "boundary_stairs.gif"
    frames[0].save(path, save_all=True, append_images=frames[1:], loop=0, duration=[650] + [75] * 49 + [1200])


if __name__ == "__main__":
    main()
