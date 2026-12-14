# BL: shared QAT baselines

Run from the repository root with PyTorch and torchvision installed:

    .venv/bin/python experiments/BL/run.py --mode softstairs --bits 2 --seed 0
    .venv/bin/python experiments/BL/run.py --mode torch-qat --bits 2 --seed 0

Both modes use the same CIFAR-100 split, Inception V3, optimizer and metrics.
Use the same arguments when comparing them. Both support 2 and 4 bits.
Omit the mode to run SoftStairs, or omit bits to run both bit widths.

- SoftStairs: the standard exponential temperature schedule; no learned
  temperature, LSQ hypothesis, or DSQ modifications in this runner.
- Torch QAT: PyTorch per-output-channel signed fake quantization of Conv2d
  and Linear weights; no activation quantization or integer-model conversion.
  Observer updates are disabled during evaluation.

Local outputs go under artifacts/ and are not tracked. This folder does
not import EXP-LSQ or EXP-DSQ. When copying it to another branch, keep the
host branch's base SoftStairsQuantizer API and check the recorded source
hash before comparing runs: identical baseline scripts do not guarantee
identical results if the framework implementation changes.
