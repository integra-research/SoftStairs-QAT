import torch
from path_model import MODES, PATHS, lookup, quantize
from run import locate, smooth, SoftStairs


def test_positions():
    x = torch.arange(131072).int().add(0x3f800000).view(torch.float32)
    x = torch.cat([x, torch.tensor([0., 2**-135, 2**-134, 2**-126, 65504.])])
    table = lookup("cpu")
    for path in PATHS:
        z = x.half().float() if path.startswith("FP16") else x
        u, w, h = locate(z.double(), "BF16")
        s = smooth(z.double(), u, w, .01).float()
        mask = u == .5
        expected = [s, torch.where(mask, h.float(), s), torch.where(mask, s, h.float()), h.float()]
        result = quantize(x.repeat(4), path, table, None)
        assert torch.equal(result, torch.cat(expected))
        assert torch.equal(h.float(), z.bfloat16().float())
        for mode, value in zip(MODES, expected):
            assert torch.equal(quantize(x, path, table, mode), value)


def test_backward_paths():
    x = torch.tensor([0., 1., 1. + 2**-8, 1. + 2**-9], requires_grad=True)
    table = lookup("cpu")
    for rule in ["stairs", "ste"]:
        trace = []
        out = quantize(x, "FP16-BF16", table, "hard", rule, trace)
        out.sum().backward()
        u, _, _ = locate(x.detach().double(), "BF16")
        expected = SoftStairs(t=.01).derivative(u).float() if rule == "stairs" else torch.ones_like(x)
        torch.testing.assert_close(x.grad, expected)
        x.grad = None


def test_full_block_and_bn_reset():
    from torchvision.models import resnet18
    from grad_paths import measure
    from path_model import train_forward
    torch.manual_seed(0)
    net = resnet18(weights=None, num_classes=3)
    x, y = torch.rand(2, 3, 64, 64), torch.tensor([1, 0])
    table = lookup("cpu")
    net.eval()
    with torch.no_grad():
        ref = net(x)
        actual, _ = train_forward(net, x, (), "", table, "soft", None)
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)
    net.train()
    net.fc.requires_grad_(False)
    buffers = [(b, b.clone()) for b in net.buffers()]
    args = net, buffers, x, y, table, (0, 2, 6), "FP16-BF16", "hard"
    g1, y1, _ = measure(*args, "stairs")
    g2, y2, _ = measure(*args, "ste")
    assert torch.equal(y1, y2) and not torch.equal(g1, g2)
    assert int(net.bn1.num_batches_tracked) == 1
