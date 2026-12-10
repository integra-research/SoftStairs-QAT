"""Run the standard exponential temperature schedule on CIFAR-100 Inception V3.

This is the reference for EXP-LSQ. It shares dataset, architecture, split,
training settings and top-1 evaluation after fake_quantize() with EXP-LSQ.
Run with .venv/bin/python experiments/BL-LSQ-EXP/run.py --seed 0.
Configuration, split, and step/epoch metrics are written under artifacts/.
Pass --smoke --device cpu for an offline synthetic integration check.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "EXP-LSQ"))

from protocol import run
from softstairs_qat import SoftStairsQuantizer


if __name__ == "__main__":
    run(SoftStairsQuantizer, Path(__file__), "exp-baseline")
