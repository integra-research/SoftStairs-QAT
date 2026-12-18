"""Run the reusable CIFAR-100 baselines."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.BL.protocol import run
from softstairs_qat import SoftStairsQuantizer


if __name__ == "__main__":
    run(SoftStairsQuantizer, Path(__file__), "exp-baseline", baseline=True)
