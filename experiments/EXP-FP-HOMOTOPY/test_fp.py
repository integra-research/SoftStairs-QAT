import torch
import run


def test_ties_and_symmetry():
    for dst, step in [("FP16", 2**-10), ("BF16", 2**-7)]:
        x = 1 + torch.tensor([0., .25, .5, 1.5], dtype=torch.float64) * step
        u, width, hard = run.locate(x, dst)
        assert hard.tolist() == [1, 1, 1, 1 + 2 * step]
        v, w, _ = run.locate(-x, dst)
        for t in run.TEMPS[:-1]:
            y = run.smooth(x, u, width, t)
            assert y[0] == 1 and y[2] == x[2]
            assert torch.allclose(y, -run.smooth(-x, v, w, t), atol=1e-14, rtol=0)
            if t == 1:
                assert torch.equal(y, x)
            else:
                assert 1 < y[1] < x[1]


def test_histogram_and_edges():
    x = torch.arange(16).double() / 16 * 2**-10 + 1
    s = run.analyze(torch.cat((x, torch.zeros(1))), "FP32", "FP16")
    assert s["tv"] == 0 and s["zeros"] == 1 and s["ties"] == s["nodes"] == 1
    s = run.analyze(torch.tensor([2**-25, 65504., 65519., 65520.]), "FP32", "FP16")
    assert (s["lost"], s["outside"], s["overflow"]) == (1, 2, 1)
    assert s["temperatures"][-1]["n"] == 3


def test_cross_format():
    for src, dst, n in [("FP16", "BF16", 896), ("BF16", "FP16", 0)]:
        x = run.nodes(src)
        s = run.analyze(x[(x >= 1) & (x < 2)], src, dst, True)
        assert s["orders"][-1]["changed"] == n
        assert len(s["temperatures"]) == 7


def test_fp32_expansion_and_loss():
    for src in run.TYPES:
        x = torch.tensor([-0., 0., 1. + 2**-13, 1.5])
        d = run.analyze(x, src, "FP32")
        assert d["first_mae"] > 0
        for r in d["temperatures"]:
            assert r["mae"] == r["gap"] == 0
            assert r["total_mae"] == d["first_mae"]


def test_derivative_and_gap():
    x = torch.tensor([1., 1. + 2**-8])
    d = run.analyze(x, "FP32", "BF16")
    for r in d["temperatures"]:
        t = r["t"]
        if t:
            node = t / (2 - t)
            assert abs(r["m1"] - (node + 1 / node) / 2) < 1e-10
            assert abs(r["m2"] - (node**2 + 1 / node**2) / 2) < 1e-9
            assert r["gap"] == 2**-9
        else:
            assert r["gap"] == 0 and r["m1"] is r["m2"] is None


def test_output_changes_against_direct_convolution():
    from layer_study import convolve_changes
    module = torch.nn.Conv2d(1, 1, 2, bias=True).double()
    with torch.no_grad():
        module.weight.copy_(torch.tensor([[[[1., -1.], [2., 3.]]]]))
        module.bias.fill_(1.)
    x = torch.tensor([[[[1. + 2**-8, 1. + 2**-9], [0., 1. + 3 * 2**-8]]]], dtype=torch.double)
    u, width, q = run.locate(x, "BF16")
    s = run.smooth(x, u, width, .01)
    mask = u == .5
    changes = convolve_changes(module, q - s, mask)
    for value, expected in zip(changes, (q, torch.where(mask, q, s), torch.where(mask, s, q))):
        torch.testing.assert_close(value, module(expected) - module(s), atol=1e-14, rtol=0)


def test_group_counts():
    from layer_study import histogram, distribution
    rows = histogram(torch.tensor([0, 0, 1]), torch.tensor([0., .5, .51]), 3, 16)
    assert distribution(rows[0])["tie_rate"] == .5
    assert distribution(rows[1])["ties"] == 0
    assert distribution(rows[2])["tv"] is None


def test_equal_channels():
    import numpy as np
    from block_study import equal_samples
    hist = np.array([[1] * 16, [40] + [0] * 15])
    tv = equal_samples(hist, size=16, repeats=5)
    assert np.all(tv[:, 0, 0] == 0) and np.all(tv[:, 0, 1] == 15 / 16)
    np.testing.assert_array_equal(tv, equal_samples(hist, size=16, repeats=5))


def test_bn_skip_relu():
    from block_study import propagate
    bn = torch.nn.BatchNorm2d(1, eps=0.).double().eval()
    with torch.no_grad():
        bn.weight.fill_(-2.)
    base = torch.zeros(1, 1, 1, 2, dtype=torch.double)
    skip = torch.tensor([[[[1., -1.]]]], dtype=torch.double)
    delta = torch.ones_like(base)
    conv, norm, added, out = propagate(bn, base, delta, skip)
    torch.testing.assert_close(norm, -2 * conv)
    torch.testing.assert_close(added, norm)
    torch.testing.assert_close(out, torch.tensor([[[[-1., 0.]]]], dtype=torch.double))
