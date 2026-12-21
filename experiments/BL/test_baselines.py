"""Numerical invariants for BL-S34. Run python -m unittest experiments.BL.test_baselines."""
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn

from .methods import GroupLSQ
from .qar.method import Endpoint, probability
from .resqadam.method import ResQAdam, transport
from .runner import plans, execute
from unittest.mock import patch
import json
from .torchqat.method import TorchWeightQAT
from .trs.method import Controller, FixedPoint


class BaselineTests(unittest.TestCase):
    def test_torch_eval_does_not_observe(self):
        m = nn.Linear(4,2)
        q = TorchWeightQAT(m,2)
        q.observe(False)
        s = q.observers[0].scale.clone()
        with torch.no_grad():
            m.parametrizations.weight.original.mul_(100)
        m(torch.ones(1,4))
        torch.testing.assert_close(q.observers[0].scale,s)
        self.assertEqual((q.qmin,q.qmax),(-2,1))

    def test_qar_boundaries_and_normalization(self):
        code = torch.tensor([[-1,0,1,0]])
        u = torch.tensor([[2.,1.,-2.,2.]])
        s = torch.ones(1,1)
        p = probability(u,code,s,1,.1,2)
        torch.testing.assert_close(p,torch.tensor([[0.,.08,0.,.64]]))
        self.assertEqual(probability(u*0,code,s,1,1,16).sum().item(),0)
        self.assertEqual(probability(u,code,s,1,10,0).max().item(),1)

    @staticmethod
    def qar_layer(bits, width=1024):
        layer = nn.Linear(width, 1, bias=False)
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
            q = self.qar_layer(4, 65536)
            q.scale = torch.tensor([[1.], [3.]])
            q.code = q.code.repeat(2, 1)
            self.qar_step(q, 0.75)
            observed = (q.code == -1).float().mean(1)
            torch.testing.assert_close(observed, torch.tensor([0.75, 0.25]), atol=0.01, rtol=0.)

    def test_qar_pilot_and_full_lr(self):
        args = Namespace(smoke=False, hypothesis=Path(__file__).parent/"qar"/"hypothesis.md",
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

    def test_controller(self):
        layer = nn.Linear(2,1,bias=False)
        layer.weight.data.zero_()
        c = Controller([layer],.1,.5,0.)
        c.update(1)
        layer.weight.data[0,0] = .5
        lr, rate = c.update(1)
        self.assertEqual(rate,.5)
        self.assertAlmostEqual(lr,.075)
        x = torch.tensor([-5.,0.,5.])
        torch.testing.assert_close(FixedPoint(x)(x),torch.tensor([-1.,0.,.5]))

    def test_transport(self):
        m, v = torch.rand(2,2), torch.rand(2,2)
        eye = torch.eye(2)
        a,b = transport(m,v,eye,eye,.8,.9)
        torch.testing.assert_close(a,m)
        torch.testing.assert_close(b,v)
        w = nn.Parameter(torch.ones(8,4))
        opt = ResQAdam([w],.01,(.9,.999),2,2)
        for _ in range(3):
            w.grad = torch.randn_like(w)
            opt.step()
        self.assertTrue(w.isfinite().all())
        self.assertEqual(opt.state[w]["v"].shape,(2,2))
        self.assertEqual(opt.state[w]["M"].dtype,torch.bfloat16)

    def test_group_quantization(self):
        w = torch.tensor([[0.,0.,-1.,2.]],requires_grad=True)
        layer = GroupLSQ(w,2,2)
        out = layer(w)
        torch.testing.assert_close(out,w)
        out.sum().backward()
        self.assertTrue(layer.scale.grad.isfinite().all())

    def test_hypothesis_plan(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)/"EXP-fixture"
            d.mkdir()
            (d/"task.py").write_text("""from experiments.BL.runner import synthetic
def build(spec, seed, device):
    return synthetic("torchqat", device)
""")
            path = d/"hypothesis.md"
            path.write_text('''```baseline-json
{"id":"EXP-fixture","model":"tiny","dataset":"synthetic","split":"v1",
"metric":"accuracy","direction":"max","epochs":1,"bits":[2,4],"seeds":[0,1],
"methods":{"torchqat":{"lr":0.002}}}
```
''')
            args = Namespace(smoke=False,hypothesis=path)
            matrix = list(plans(args,None))
            self.assertEqual(len(matrix),4)
            self.assertEqual(matrix[0][3]["lr"],.002)
            (Path(tmp)/"torchqat").mkdir()
            (Path(tmp)/"torchqat"/"config.json").write_text(json.dumps(matrix[0][3]))
            with patch("experiments.BL.runner.BASE",Path(tmp)), patch(
                "experiments.BL.runner.subprocess.check_output", return_value="fixture"
            ):
                execute(matrix[0],torch.device("cpu"))
                self.assertFalse((Path(tmp)/"torchqat"/"artifacts").exists())
                out = next((d/"artifacts").iterdir())
                self.assertEqual(json.loads((out/"run.json").read_text())["status"],"completed")
                self.assertTrue((out/"test.json").exists())
            with self.assertRaises(ValueError):
                list(plans(args,"qar"))
