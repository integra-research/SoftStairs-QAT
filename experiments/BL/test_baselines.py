"""Numerical invariants for BL-S34. Run python -m unittest experiments.BL.test_baselines."""
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn

from experiments.BL.methods import GroupLSQ
from experiments.BL.qar.method import probability
from experiments.BL.resqadam.method import ResQAdam, transport
from experiments.BL.runner import plans, execute
from unittest.mock import patch
import json
from experiments.BL.torchqat.method import TorchWeightQAT
from experiments.BL.trs.method import Controller, FixedPoint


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
