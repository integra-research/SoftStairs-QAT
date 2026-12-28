"""Use the original DeiT/Food-101 split and checkpoint from the shared protocol."""
from pathlib import Path
from types import SimpleNamespace
from torch import nn
from experiments.BL.protocol import DEIT_SHA256, make_deit, make_loaders


def build(spec, seed, device):
    args = SimpleNamespace(data_root=Path(spec["root"]), seed=seed, split_seed=0,
                           workers=spec["workers"], batch_size=spec["batch_size"],
                           smoke=False, download=False, sgd=False, deit_food101=True)
    train,val,test,indices,_ = make_loaders(args)
    model = make_deit(args.data_root, True)
    names = [k for k,m in model.named_modules() if isinstance(m,(nn.Linear,nn.Conv2d))]
    def batch(model, data):
        x, y = (v.to(device, non_blocking=True) for v in data)
        logits = model(x)
        return nn.functional.cross_entropy(logits, y), (logits.argmax(1)==y).float().mean(), len(y)
    return model,names,(train,val,test),batch,dict(checkpoint=DEIT_SHA256,validation=indices,
                                                  dataset="torchvision Food101 official splits")
