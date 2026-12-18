"""Memory-constrained Basic QAT on the paper's Qwen3-4B-Base model."""
import torch
from experiments.BL import language


def build(spec, seed, device):
    model,names,loaders,batch,version = language.build(spec,seed,device)
    model.bfloat16()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    version["precision"] = "bf16"
    return model,names,loaders,batch,version
