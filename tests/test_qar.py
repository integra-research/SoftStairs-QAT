"""Regression tests for QAR sampling and the paper-specific pilot."""
import unittest
from argparse import Namespace
from pathlib import Path

import torch
from torch import nn

from experiments.BL.qar.method import Endpoint
from experiments.BL.runner import plans


class QARTests(unittest.TestCase):
    @staticmethod
    def qar_layer(bits, width=1024, rows=1):
        layer = nn.Linear(width, rows, bias=False)
        endpoint = Endpoint(layer, bits, {2: 16, 4: 2}[bits], (0.95, 0.9))
        endpoint.code.zero_()
        endpoint.scale.fill_(1)
        return endpoint

    @staticmethod
    def qar_step(endpoint, lr, step=1):
        endpoint(torch.ones(1, endpoint.code.size(1))).sum().backward()
        endpoint.step(step, lr)

    def test_qar_zero_lr_is_identity(self):
        for bits in (2, 4):
            q = self.qar_layer(bits)
            self.qar_step(q, 0.)
            self.assertEqual(q.code.count_nonzero().item(), 0)

    def test_qar_saturated_and_forbidden_transitions(self):
        for bits in (2, 4):
            q = self.qar_layer(bits)
            q.code[:, ::2] = -q.limit
            q.code[:, 1::2] = q.limit
            self.qar_step(q, 10.)
            self.assertTrue((q.code[:, ::2] == -q.limit).all())
            self.assertTrue((q.code[:, 1::2] == q.limit - 1).all())
            for step in range(2, 18):
                self.qar_step(q, 10., step)
                self.assertTrue((q.code.abs() <= q.limit).all())

    def test_qar_draws_from_each_coordinate_probability(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            q = self.qar_layer(4, 65536, rows=2)
            q.scale[1].fill_(3.)
            self.qar_step(q, 0.75)
            observed = (q.code == -1).float().mean(1)
            torch.testing.assert_close(observed, torch.tensor([0.75, 0.25]), atol=0.01, rtol=0.)

    def test_qar_pilot_and_full_lr(self):
        args = Namespace(smoke=False, hypothesis=Path(__file__).resolve().parents[1] / "experiments/BL/qar/hypothesis.md",
                         pilot=True)
        pilot = list(plans(args, "qar"))
        self.assertEqual([(bits, seed, cfg["lr"]) for _, _, _, cfg, bits, seed in pilot],
                         [(2, 0, 5e-5), (4, 0, 2.5e-7)])
        self.assertEqual(pilot[0][0]["steps"], 500)
        self.assertEqual(pilot[0][0]["schedule_steps"], 8000)
        args.pilot = False
        full = list(plans(args, "qar"))
        self.assertEqual(len(full), 6)
        self.assertEqual(full[0][0]["steps"], 8000)
