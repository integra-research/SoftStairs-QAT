"""Check the BL inputs before the first update, including for pilot prefixes."""
import hashlib
from pathlib import Path

from experiments.BL import language

WEIGHTS = "88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342"
TOKENS = [
    "ac27cc5ef38a4734abe95be3f5d2e9e6f209d2334241b8936feaa07ac4a0c8b4",
    "1492d1a7ca264327631ad832af111933cc44b1695283b27ed7a8916d7a110b47",
    "ff3324723d8fc91aae76eacc1b8a0691cb6d0ad2ccc1a064695869a1d494c407",
]
LAYERS = [f"model.layers.{i}.{part}" for i in range(24)
          for part in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                       "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")]


def build(spec, seed, device):
    digest = hashlib.sha256()
    with (Path(spec["root"])/spec["model"]/"model.safetensors").open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            digest.update(chunk)
    if digest.hexdigest() != WEIGHTS:
        raise ValueError("Unexpected model weights")
    model, names, loaders, batch, version = language.build(dict(spec, steps=8000), seed, device)
    if names != LAYERS or version["token_sha256"] != TOKENS:
        raise ValueError("Layer or token mismatch")
    version["weights_sha256"] = WEIGHTS
    if spec.get("validation_only"):
        train, val, test = loaders
        loaders = list(train)[:spec["steps"]], val, test
        version["prefix_blocks"] = spec["steps"]
    return model, names, loaders, batch, version
