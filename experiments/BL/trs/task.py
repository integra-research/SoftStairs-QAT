"""CIFAR ResNet-20 with the public cifar100_resnet20-23dac2f1 checkpoint."""
from pathlib import Path
import hashlib

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms as T
import copy
import io
from PIL import Image
import pyarrow.parquet as pq


class CIFAR(torch.utils.data.Dataset):
    def __init__(self, path, transform):
        table = pq.read_table(path, columns=["img", "fine_label"])
        self.images = table["img"].combine_chunks().field("bytes")
        self.targets = table["fine_label"].to_pylist()
        self.transform = transform

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        image = Image.open(io.BytesIO(self.images[i].as_py())).convert("RGB")
        return self.transform(image), self.targets[i]
from torchvision.models.resnet import BasicBlock


class ResNet20(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3,16,3,1,1,bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.layer1 = nn.Sequential(*(BasicBlock(16,16) for _ in range(3)))
        for i, width in enumerate((32,64),2):
            skip = nn.Sequential(nn.Conv2d(width//2,width,1,2,bias=False),nn.BatchNorm2d(width))
            setattr(self, f"layer{i}", nn.Sequential(BasicBlock(width//2,width,2,skip),
                                                    BasicBlock(width,width),BasicBlock(width,width)))
        self.fc = nn.Linear(64,100)

    def forward(self,x):
        x = self.bn1(self.conv1(x)).relu()
        return self.fc(self.layer3(self.layer2(self.layer1(x))).mean((2,3)))


def build(spec, seed, device):
    root = Path(spec["root"])
    path = root/"resnet20.pt"
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if sha != "23dac2f1bc53fd65b9fd0bd30a46f91ab39fa16505430cc7999662237598209d":
        raise ValueError("Invalid ResNet checkpoint")
    model = ResNet20()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    names = [k for k,m in model.named_modules() if isinstance(m,nn.Conv2d) and k!="conv1"]
    norm = [T.ToTensor(), T.Normalize((.5071,.4867,.4408),(.2675,.2565,.2761))]
    train = CIFAR(root/"train.parquet", transform=T.Compose([T.RandomCrop(32,4),T.RandomHorizontalFlip(),*norm]))
    val = copy.copy(train)
    val.transform = T.Compose(norm)
    test = CIFAR(root/"test.parquet", transform=T.Compose(norm))
    gen = torch.Generator().manual_seed(0)
    y = torch.tensor(train.targets)
    idx = torch.stack([(y==i).nonzero().flatten()[torch.randperm(500,generator=gen)] for i in range(100)])
    indices = idx[:,:50].flatten().tolist()
    sets = (Subset(train,idx[:,50:].flatten().tolist()),Subset(val,indices),test)
    loaders = tuple(DataLoader(ds,batch_size=spec["batch_size"],shuffle=i==0,
                               num_workers=spec["workers"],persistent_workers=spec["workers"]>0,
                               generator=torch.Generator().manual_seed(seed)) for i,ds in enumerate(sets))
    def batch(model, data):
        x, y = (v.to(device, non_blocking=True) for v in data)
        logits = model(x)
        return nn.functional.cross_entropy(logits, y), (logits.argmax(1)==y).float().mean(), len(y)
    return model,names,loaders,batch,dict(sha256=sha,validation=indices,revision="uoft-cs/cifar100@aadb3af77e9048adbea6b47c21a81e47dd092ae5")
