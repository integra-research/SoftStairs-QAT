import copy
import json

import pytest
import torch

from experiments.BL import runner
from experiments.BoundaryStairs.method import Stairs
from experiments.BoundaryStairs.run import PROFILES, matrix, select, verify_bl


def test_matrix(tmp_path):
    assert len(list(matrix())) == 8
    assert len(list(matrix(PROFILES[0]))) == 12
    scores = {p: {2: 10-i, 4: 5} for i, p in enumerate(PROFILES)}
    assert select(scores) == PROFILES[-1]
    with pytest.raises(ValueError):
        verify_bl(tmp_path)


@pytest.mark.parametrize("alpha", [None, 0.5, 1.])
def test_restore(alpha):
    _, _, _, cfg, bits, _ = next(matrix())
    cfg.update(alpha=alpha)
    model = torch.nn.Sequential(torch.nn.Linear(8, 4))
    method = Stairs(model, ["0"], "softstairs" if alpha is None else "boundary", bits, cfg)
    layer = method.layers[0][0]
    x = torch.randn(3, 8)
    model(x).sum().backward()
    model(x).sum().backward()
    assert layer.step == 0
    method.update(1, cfg["lr"], 1)
    assert layer.step == 1
    model.eval()
    method.observe(False)
    state = copy.deepcopy(model.state_dict())
    soft = model(x)
    method.hard(True)
    hard = model(x)
    assert not torch.equal(hard, soft)
    method.hard(False)
    torch.testing.assert_close(model(x), soft)
    torch.testing.assert_close(model.state_dict(), state)
    model.train()
    method.observe(True)
    model.zero_grad()
    model(x * 5).sum().backward()
    method.update(2, cfg["lr"], 1)
    model.load_state_dict(state)
    model.eval()
    assert layer.step == 1
    torch.testing.assert_close(model(x), soft)
    with pytest.raises(ValueError):
        method.update(3, cfg["lr"], 1)


@pytest.mark.parametrize("profile", [None, PROFILES[0]])
def test_execute(tmp_path, profile):
    spec, _, name, cfg, bits, seed = next(matrix(profile))
    factory = tmp_path/"task.py"
    factory.write_text("from experiments.BL.runner import synthetic\n"
                       "def build(spec, seed, device): return synthetic('torchqat', device)\n")
    (tmp_path/"hypothesis.md").touch()
    plan = dict(spec, steps=2), factory, name, dict(cfg, steps=2), bits, seed
    folder = runner.execute(plan, torch.device("cpu"), Stairs)
    assert json.loads((folder/"run.json").read_text())["status"] == "completed"
    records = [json.loads(line) for line in (folder/"metrics.jsonl").read_text().splitlines()]
    assert records[0]["temperature"] == 1
    assert records[1]["temperature"] == pytest.approx(0.505)
    assert "soft_score" in records[2] and records[2]["optimizer_bytes"] > 0
    if profile:
        assert "soft_score" in json.loads((folder/"test.json").read_text())
    else:
        assert not (folder/"test.json").exists()


def test_queue_gate(tmp_path, monkeypatch):
    from experiments.BoundaryStairs import run

    monkeypatch.setattr(run, "BASE", tmp_path)
    monkeypatch.setattr(run, "OUT", tmp_path/"stairs")
    (tmp_path/"queue.lock").touch()
    metrics = "".join(json.dumps(dict(step=i, epoch=0, split="train", loss=5., lr=1e-5)) + "\n"
                      for i in range(1, 8001))
    metrics += json.dumps(dict(step=8000, epoch=0, split="validation", count=65408, loss=5., score=5.))
    for spec, _, method, cfg, bits, seed in run.baseline():
        folder = tmp_path/f"{method}-{bits}-{seed}"
        folder.mkdir()
        runner.write(folder/"run.json", dict(commit=run.BL, method=method, config=cfg, bits=bits,
                                             seed=seed, steps=8000, status="completed",
                                             experiment=spec["id"], layers=run.LAYERS,
                                             hypothesis=spec, run_id=folder.name, best_epoch=0,
                                             data_version=dict(token_sha256=run.TOKENS,
                                                               model=spec["revision"], sources=spec["sources"])))
        (folder/"metrics.jsonl").write_text(metrics)
        (folder/"best.pt").write_bytes(b"test")
        runner.write(folder/"test.json", dict(count=65408, score=5.0, loss=5.0))
    with run.ready():
        with pytest.raises(SystemExit):
            with run.ready():
                pytest.fail("Duplicate queue")
    runner.write(folder/"test.json", dict(count=0, score=5.0))
    with pytest.raises(ValueError):
        with run.ready():
            pytest.fail("Incomplete BL")


def test_supervisor(tmp_path, monkeypatch):
    import os
    from experiments.BoundaryStairs import supervise

    monkeypatch.setattr(supervise, "BASE", tmp_path)
    assert supervise.waiting(os.getpid())
    (tmp_path/"failed").mkdir()
    runner.write(tmp_path/"failed"/"run.json", dict(status="failed"))
    with pytest.raises(RuntimeError):
        supervise.waiting(os.getpid())
    for processes in ["102438", ""]:
        replies = iter([supervise.GPU + ", 40500, 0", processes])
        monkeypatch.setattr(supervise.subprocess, "check_output", lambda *a, **kw: next(replies))
        assert supervise.gpu_idle() == (not processes)
