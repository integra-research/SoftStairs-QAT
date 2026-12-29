"""Synthetic journals only. No model, training, or GPU."""
import json
from statistics import stdev

import pytest

from experiments.BoundaryStairs import results as r


def write(path, value):
    path.write_text(json.dumps(value))


def fixture(root, plan, pin, cache):
    spec, _, method, cfg, bits, seed = plan
    n = spec["steps"]
    pilot = spec.get("validation_only", False)
    folder = root / f"{method}-{bits}-{seed}-{cfg.get('alpha')}-{cfg.get('distance_power')}-{n}"
    folder.mkdir()
    version = dict(model=spec["revision"], sources=spec["sources"], token_sha256=r.TOKENS)
    if pin == r.STAIRS:
        version.update(weights_sha256=r.WEIGHTS)
    if pilot:
        version.update(prefix_blocks=n)
    write(folder/"run.json", dict(run_id=folder.name, experiment=spec["id"], hypothesis=spec,
          method=method, bits=bits, seed=seed, steps=n, best_epoch=0, config=cfg, commit=pin,
          layers=r.LAYERS, data_version=version, status="completed", device="cuda:0",
          gpu="test", gpu_uuid="test"))
    (folder/"best.pt").write_bytes(b"fixture")
    if n not in cache:
        cache[n] = "".join(json.dumps(dict(split="train", epoch=0, step=i, loss=5., lr=1e-5,
                            temperature=1 - 0.99*(i-1)/n, **dict.fromkeys(r.DIAGNOSTICS, 0.1)))
                           + "\n" for i in range(1, n+1))
    hard = 5. if not pilot else (4. if (cfg["alpha"], cfg["distance_power"]) == (0.5, 2) else 6.)
    val = dict(split="validation", epoch=0, step=n, count=65408, score=hard, loss=hard,
               soft_score=10-hard, peak_bytes=20, optimizer_bytes=10, train_seconds=n, units_per_s=511)
    (folder/"metrics.jsonl").write_text(cache[n] + json.dumps(val))
    if not pilot:
        write(folder/"test.json", dict(count=65408, score=hard, loss=hard, soft_score=4.8))
    return folder


def test_collection(tmp_path):
    cache = {}
    root, bl = tmp_path/"stairs", tmp_path/"controls"
    root.mkdir()
    bl.mkdir()
    for plan in r.baseline():
        fixture(bl, plan, r.BL, cache)
    for plan in [*r.matrix(), *r.matrix((0.5, 2))]:
        folder = fixture(root, plan, r.STAIRS, cache)
    failed = root/"failed"
    failed.mkdir()
    write(failed/"run.json", dict(status="failed"))
    scores = {str(p): {"2": 6., "4": 6.} for p in r.PROFILES}
    scores["(0.5, 2)"] = {"2": 4., "4": 4.}
    write(root/"selection.json", dict(profile=[0.5, 2], scores=scores))
    pilots, full, _, excluded = r.stairs_runs(root)
    assert (len(pilots), len(full), excluded) == (8, 12, [("failed", "failed")])
    assert all("test" not in row for row in pilots)
    assert full[0]["test_gap"] == pytest.approx(0.2)
    assert len(full[0]["curve"]) == 81
    meta = r.load(folder/"run.json")
    for key, wrong in (("commit", r.BL), ("seed", 7), ("data_version", {}), ("layers", [])):
        write(folder/"run.json", dict(meta, **{key: wrong}))
        with pytest.raises(ValueError):
            r.read(folder, plan, r.STAIRS)
    write(folder/"run.json", meta)
    write(root/"selection.json", dict(profile=[0.25, 1], scores=scores))
    with pytest.raises(ValueError, match="selection"):
        r.stairs_runs(root)
    r.verify_bl(bl)


def test_seed_pairs():
    rows = [dict(method=m, bits=b, seed=s, test=5+s if m == "boundary" else 5.)
            for m in ("boundary", "softstairs", "torchqat", "resqadam", "qar")
            for b in (2, 4) for s in (2, 0, 1)]
    item = r.summary(rows)[1]
    assert item["boundary_minus"] == [0,1,2]
    assert item["delta_mean"] == 1 and item["delta_sd"] == stdev([0,1,2])
    with pytest.raises(ValueError):
        r.summary(rows[:-1])


@pytest.mark.parametrize("bits,alpha", [(2, None), (4, 0.5)])
def test_checkpoint_edges(tmp_path, monkeypatch, bits, alpha):
    import torch
    from experiments.BoundaryStairs.method import Stairs

    model = torch.nn.Sequential(torch.nn.Linear(4, 2), torch.nn.Linear(2, 1))
    monkeypatch.setattr(r, "LAYERS", ["0", "1"])
    cfg = dict(next(r.matrix())[3], alpha=alpha, steps=8000)
    method = Stairs(model, r.LAYERS, "softstairs" if alpha is None else "boundary", bits, cfg)
    lo, hi = -(2**(bits-1)), 2**(bits-1)-1
    with torch.no_grad():
        for chain in method.layers:
            chain[0].step = 8000
        a, b = method.layers
        a[0].observer.scale.copy_(torch.tensor([0.25, 2.]))
        a.original.copy_(torch.tensor([[lo-1, lo, lo+0.5, lo+1], [hi-1, hi-0.5, hi, hi+1]])
                         * a[0].observer.scale[:, None])
        b[0].observer.scale.fill_(0.5)
        b.original.copy_(torch.tensor([[lo-1, hi]]) * 0.5)
    row = dict(run_id=f"EXP-Stairs-w{bits}-s0-0123456789", seed=0, bits=bits, config=cfg,
               steps=8000, commit=r.STAIRS)
    folder = tmp_path/row["run_id"]
    folder.mkdir()
    path = folder/"best.pt"
    torch.save(model.state_dict(), path)
    assert r.checkpoint_edges(tmp_path, row) == dict(weights=10, below_min=0.2, above_max=0.1,
                                                     min_half=0.2, max_half=0.3, min_one=0.3, max_one=0.4)
    a[0].observer.scale.zero_()
    torch.save(model.state_dict(), path)
    with pytest.raises(ValueError):
        r.checkpoint_edges(tmp_path, row)
    path.rename(folder/"other.pt")
    path.symlink_to(folder/"other.pt")
    with pytest.raises(ValueError):
        r.checkpoint_edges(tmp_path, row)
