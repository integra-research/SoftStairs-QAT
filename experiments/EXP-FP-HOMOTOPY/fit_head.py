"""Fit a shared linear Food-101 head for EXP-FP-HOMOTOPY.
Run .venv/bin/python experiments/EXP-FP-HOMOTOPY/fit_head.py from the repository.
Export the head, class map, exact splits and loss history to a new run directory.
No test examples enter fitting. Requires local Food-101 and ImageNet ResNet-18.
"""
import os
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import traceback
from datetime import datetime, timezone

import numpy as np
from PIL import Image
import torch
from torch import nn
import torchvision
from torchvision.models import resnet18, ResNet18_Weights

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FOOD = ROOT / "data/food-101"
WEIGHTS = ResNet18_Weights.IMAGENET1K_V1
CKPT = Path(torch.hub.get_dir()) / "checkpoints" / Path(WEIGHTS.url).name


def now():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def setup():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(2)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


def split():
    def records(key):
        return (FOOD / "meta" / (key + ".txt")).read_text().splitlines()
    classes = records("classes")
    train, test = records("train"), records("test")
    counts = Counter()
    fit, rest = [], []
    for item in train:
        c = item.split("/")[0]
        (fit if counts[c] < 100 else rest).append(item)
        counts[c] += 1
    grad = np.random.default_rng(0).choice(rest, 320, replace=False).tolist()
    assert len(set(fit + grad + test)) == 10100 + 320 + 25250
    for data, n in [(fit, 100), (test, 250)]:
        assert Counter(s.split("/")[0] for s in data) == {c: n for c in classes}
    return dict(classes=classes, fit=fit, grad=grad, test=test)


class Images(torch.utils.data.Dataset):
    def __init__(self, splits, name):
        self.items = splits[name]
        self.ids = {c: i for i, c in enumerate(splits["classes"])}
        self.transform = WEIGHTS.transforms()

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        item = self.items[i]
        with Image.open(FOOD / "images" / (item + ".jpg")) as im:
            return self.transform(im.convert("RGB")), self.ids[item.split("/")[0]]


def batches(splits, name, size):
    return torch.utils.data.DataLoader(Images(splits, name), batch_size=size, shuffle=False,
                                       num_workers=8, pin_memory=False, prefetch_factor=1)


def backbone():
    model = resnet18(weights=None)
    model.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=True))
    model.fc = nn.Identity()
    return model.cuda().eval()


def fit_head(out, meta):
    splits = split()
    save(out / "splits.json", splits)
    net = backbone()
    features, labels = [], []
    with torch.no_grad():
        for i, (x, y) in enumerate(batches(splits, "fit", 128)):
            features.append(net(x.cuda(non_blocking=True)))
            labels.append(y.cuda())
            if i % 10 == 0:
                print(now(), "features", len(features) * 128, flush=True)
    x, y = torch.cat(features), torch.cat(labels)
    assert x.shape == (10100, 512) and x.isfinite().all()
    torch.manual_seed(0)
    head = nn.Linear(512, 101).cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.01)
    history = []
    for epoch in range(40):
        for idx in torch.randperm(len(y), device="cuda").split(256):
            loss = nn.functional.cross_entropy(head(x[idx]), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            pred = head(x)
            history.append(dict(epoch=epoch + 1, loss=nn.functional.cross_entropy(pred, y).item(),
                                top1=(pred.argmax(1) == y).float().mean().item()))
    save(out / "fit.json", history)
    np.savez(out / "head.npz", **{k: v.cpu().numpy() for k, v in head.state_dict().items()})
    meta.update(head_sha256=digest(out / "head.npz"), split_sha256=digest(out / "splits.json"),
                status="head_ready", fit_end=now())
    print(history[-1], flush=True)


def main():
    setup()
    out = HERE / "artifacts" / now()
    out.mkdir()
    print(out, flush=True)
    meta = dict(id=out.name, status="fitting", seed=0, torch=torch.__version__,
                torchvision=torchvision.__version__, python=sys.version, numpy=np.__version__,
                gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda, platform=platform.platform(),
                checkpoint=str(CKPT), sha256=digest(CKPT), transforms=str(WEIGHTS.transforms()),
                epochs=40, fit_batch=256, optimizer="AdamW", lr=.001, weight_decay=.01,
                revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                changes=subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True),
                command=".venv/bin/python experiments/EXP-FP-HOMOTOPY/fit_head.py")
    save(out / "run.json", meta)
    try:
        assert meta["sha256"].startswith("f37072fd")
        for f in ("fit_head.py", "protocol.md"):
            shutil.copyfile(HERE / f, out / (f + ".txt"))
        fit_head(out, meta)
    except BaseException:
        meta.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        save(out / "run.json", meta)


if __name__ == "__main__":
    main()
