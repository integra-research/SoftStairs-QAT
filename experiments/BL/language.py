"""Shared offline, contiguous token blocks. No downloads or executable model code."""
import gzip
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer


def texts(path):
    if path.suffix==".gz":
        with gzip.open(path,"rt") as stream:
            for line in stream:
                text = json.loads(line)
                yield text["text"] if "text" in text else text["raw_content"]
    else:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256,columns=["text"]):
            yield from batch.column(0).to_pylist()


def blocks(paths, tokenizer, count, length):
    tokens = []
    for path in paths:
        for text in texts(path):
            if not text:
                continue
            tokens.extend(tokenizer.encode(text, add_special_tokens=False))
            tokens.append(tokenizer.eos_token_id)
            if len(tokens)>=count*length:
                return torch.tensor(tokens[:count*length]).view(count,length)
    raise ValueError(f"Insufficient corpus for {count} blocks")


def build(spec, seed, device):
    root = Path(spec["root"])
    directory = root/spec["model"]
    tok = AutoTokenizer.from_pretrained(directory,local_files_only=True)
    n = spec["eval_blocks"]
    length = spec["length"]
    eval_data = blocks([root/"c4.gz"],tok,n*2,length)
    train = blocks([root/p for p in spec["train_files"]],tok,spec["steps"],length)
    sets = (train, eval_data[:n],eval_data[n:])
    loaders = tuple(DataLoader(ds,batch_size=1) for ds in sets)
    version = dict(model=spec["revision"],sources=spec["sources"],
                   token_sha256=[hashlib.sha256(ds.numpy().tobytes()).hexdigest() for ds in sets])
    model = AutoModelForCausalLM.from_pretrained(directory,local_files_only=True,
                                                 use_safetensors=True,torch_dtype=torch.float32)
    model.config.use_cache = False
    names = [name for name,m in model.named_modules()
             if isinstance(m,torch.nn.Linear) and name!="lm_head"]
    if spec["only_linear"]:
        model.requires_grad_(False)
        for key in names:
            model.get_submodule(key).weight.requires_grad_(True)

    def batch(model, data):
        x = data.to(device)
        loss = model(input_ids=x, labels=x).loss
        return loss, loss.detach(), x.numel()-x.size(0)

    return model,names,loaders,batch,version
