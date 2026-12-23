"""Cross-check joint hard gradients on torchvision's original graph; pass RUN_ID."""
import json
import sys
import torch
from fit_head import HERE, setup, batches, save
from path_model import PATHS, load_model
from run import SoftStairs


def verify(out):
    setup()
    model, data = load_model(out)
    model.train()
    model.fc.requires_grad_(False)
    buffers = [(b, b.clone()) for b in model.buffers()]
    ref = json.loads((out / "gradients.json").read_text())
    checked = []
    for i, (x, y) in enumerate(batches(data, "grad", 32)):
        for path in PATHS:
            for rule in ("stairs", "ste"):
                def quant_hook(module, args):
                    a = args[0]
                    z = a.detach().half().float() if path.startswith("FP16") else a.detach()
                    # Recover the lower neighbor and width independently of the lookup table.
                    exponent = torch.frexp(z)[1].int() - 1
                    width = torch.ldexp(torch.ones_like(z), (exponent - 7).clamp(min=-133))
                    u = (z / width).frac()
                    if rule == "stairs":
                        gate = SoftStairs(t=.01).derivative(u.double()).float()
                        a.register_hook(lambda grad: grad * gate)
                    return z.bfloat16().float() + (a - a.detach())

                for b, old in buffers:
                    b.copy_(old)
                hooks = [model.get_submodule(f"layer{j}.0.conv2").register_forward_pre_hook(quant_hook)
                         for j in (1, 2, 4)]
                model.zero_grad(set_to_none=True)
                loss = torch.nn.functional.cross_entropy(model(x.cuda()), y.cuda())
                loss.backward()
                for h in hooks:
                    h.remove()
                g = torch.cat([p.grad.flatten() for p in model.parameters() if p.requires_grad])
                norm = g.double().norm().item()
                expected = ref[i]["paths"][path + "/joint"]["hard"][rule]
                assert loss.item() == expected["loss"]
                rel = abs(norm / expected["vs_fp32"]["norm"] - 1)
                assert rel < 1e-5, rel
                checked.append(dict(batch=i, path=path, rule=rule, norm=norm, relative_error=rel))
    save(out / "gradient_check.json", checked)
    print("Maximum relative norm discrepancy:", max(row["relative_error"] for row in checked))


if __name__ == "__main__":
    verify(HERE / "artifacts" / sys.argv[1])
