import torch
import pytest

from softstairs_qat import QuantizationConfig, SoftStairsQuantizer


@pytest.mark.parametrize("per_row", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("recalc", [False, True])
def test_ema_updates_once_per_step(per_row, dtype, recalc):
    model = torch.nn.Sequential(torch.nn.Linear(3, 2, bias=False, dtype=dtype))
    with torch.no_grad():
        model[0].weight.copy_(torch.tensor([[-1., 0., 1.], [-2., 0., 2.]]))
    quantizer = SoftStairsQuantizer(
        model,
        QuantizationConfig(
            n_bits=2, type="standard", symmetric=True, per_row=per_row,
            moving_average=True, averaging_constant=0.01,
            recalc_scale_each_step=recalc,
        ),
    )
    key = "0.weight"
    old_min = quantizer._running_min[key].clone()
    old_max = quantizer._running_max[key].clone()
    old_scale = quantizer._scales[key].clone()
    assert old_max.dtype == torch.float32
    assert old_max.shape == (torch.Size([2, 1]) if per_row else torch.Size([]))

    with torch.no_grad():
        model[0].weight_orig.mul_(1.1)
    x = torch.ones(1, 3, dtype=dtype)
    for training in (True, False):
        model.train(training)
        for _ in range(2):
            assert model(x).dtype == dtype
    torch.testing.assert_close(quantizer._running_max[key], old_max)
    torch.testing.assert_close(quantizer._scales[key], old_scale)

    weight = model[0].weight_orig.detach().float()
    cur_min = weight.amin(dim=1, keepdim=True) if per_row else weight.min()
    cur_max = weight.amax(dim=1, keepdim=True) if per_row else weight.max()
    quantizer.step()
    torch.testing.assert_close(
        quantizer._running_min[key], old_min * 0.99 + cur_min * 0.01,
    )
    torch.testing.assert_close(
        quantizer._running_max[key], old_max * 0.99 + cur_max * 0.01,
    )
    assert torch.all(quantizer._running_max[key] > old_max)
    assert quantizer._scales[key].dtype == dtype
    assert quantizer._q_min[key] == -2
    assert quantizer._q_max[key] == 1
    assert torch.isfinite(model(x)).all()

    quantizer.fake_quantize()
    assert torch.isfinite(model(x)).all()
    quantizer.activate_hooks()
    model(x).sum().backward()
    assert model[0].weight_orig.grad is not None



@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_saved_tensor_offload_matches_checkpointed_backward():
    from contextlib import nullcontext
    from torch.utils.checkpoint import checkpoint

    gradients = []
    outputs = []
    torch.manual_seed(42)
    state = torch.nn.Sequential(torch.nn.Linear(16, 8, bias=False)).state_dict()
    x = torch.randn(2, 16, device="cuda")

    for offload in (False, True):
        model = torch.nn.Sequential(torch.nn.Linear(16, 8, bias=False)).cuda()
        model.load_state_dict(state)
        SoftStairsQuantizer(model, QuantizationConfig(
            n_bits=2, per_row=True, moving_average=True, type="standard",
            t_start=0.005, async_t_factor=100, normalized=True,
        ))
        context = torch.autograd.graph.save_on_cpu() if offload else nullcontext()
        with context:
            output = checkpoint(model, x, use_reentrant=False)
            loss = output.square().mean()
        loss.backward()
        outputs.append(output.detach().cpu())
        gradients.append(model[0].weight_orig.grad.cpu())

    torch.testing.assert_close(outputs[0], outputs[1])
    torch.testing.assert_close(gradients[0], gradients[1])



def test_root_parameter_keeps_one_ema_key():
    model = torch.nn.Linear(3, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[-1., 0., 1.], [-2., 0., 2.]]))
    quantizer = SoftStairsQuantizer(model, QuantizationConfig(
        n_bits=2, per_row=True, moving_average=True, averaging_constant=0.5,
        symmetric=True, type="standard",
    ))
    assert set(quantizer._running_max) == {"weight"}
    initial = quantizer._running_max["weight"].clone()
    with torch.no_grad():
        model.weight_orig.mul_(2)
    quantizer.step()
    torch.testing.assert_close(quantizer._running_max["weight"], initial * 1.5)
    torch.testing.assert_close(
        quantizer._scales["weight"], quantizer.weight_scale / (initial * 1.5),
    )
    assert set(quantizer._scales) == {"weight"}
    assert torch.isfinite(model(torch.ones(1, 3))).all()
    quantizer.fake_quantize()
    assert torch.isfinite(model(torch.ones(1, 3))).all()


def test_ema_skips_excluded_pruned_parameters():
    from torch.nn.utils import prune

    model = torch.nn.Sequential(
        torch.nn.Linear(3, 2, bias=False),
        torch.nn.Linear(2, 2, bias=False),
    )
    prune.identity(model[1], "weight")
    excluded_weight = model[1].weight_orig.detach().clone()
    quantizer = SoftStairsQuantizer(model, QuantizationConfig(
        n_bits=2, per_row=True, moving_average=True, type="standard",
    ), excluded_modules={"1"})
    quantizer.step()
    assert set(quantizer._scales) == {"0.weight"}
    assert set(quantizer._running_min) == {"0.weight"}
    assert set(quantizer._running_max) == {"0.weight"}
    quantizer.estimate_quantization_errors()
    quantizer.fake_quantize()
    torch.testing.assert_close(model[1].weight_orig, excluded_weight)
    assert torch.isfinite(model(torch.ones(1, 3))).all()


@pytest.mark.parametrize("constant", [-0.01, 1.01, float("nan"), float("inf")])
def test_invalid_ema_constant_does_not_modify_model(constant):
    model = torch.nn.Linear(3, 2)
    with pytest.raises(ValueError, match="averaging_constant"):
        SoftStairsQuantizer(model, QuantizationConfig(
            n_bits=2, moving_average=True, averaging_constant=constant,
        ))
    assert set(dict(model.named_parameters())) == {"weight", "bias"}
    assert not getattr(model, "_ssquant_", False)


@pytest.mark.parametrize("constant", [0.0, 0.01, 1.0])
@pytest.mark.parametrize("symmetric", [False, True])
def test_conv_row_statistics_and_scale_match_ema(constant, symmetric):
    model = torch.nn.Sequential(torch.nn.Conv2d(2, 3, 2, bias=False))
    with torch.no_grad():
        model[0].weight.copy_(torch.arange(24).reshape(3, 2, 2, 2) - 12)
    quantizer = SoftStairsQuantizer(model, QuantizationConfig(
        n_bits=2, per_row=True, moving_average=True, averaging_constant=constant,
        symmetric=symmetric, type="standard",
    ))
    key = "0.weight"
    old_min = quantizer._running_min[key].clone()
    old_max = quantizer._running_max[key].clone()
    assert old_min.shape == (3, 1, 1, 1)
    with torch.no_grad():
        model[0].weight_orig.mul_(2).add_(1)
    quantizer.step()
    expected_min = old_min * (1 - constant) + (old_min * 2 + 1) * constant
    expected_max = old_max * (1 - constant) + (old_max * 2 + 1) * constant
    torch.testing.assert_close(quantizer._running_min[key], expected_min)
    torch.testing.assert_close(quantizer._running_max[key], expected_max)
    raw_scale = (
        1 / torch.maximum(expected_min.abs(), expected_max.abs())
        if symmetric else 3 / (expected_max - expected_min)
    )
    expected_zp = torch.zeros_like(raw_scale) if symmetric else -2 - expected_min * raw_scale
    torch.testing.assert_close(quantizer._scales[key], raw_scale * quantizer.weight_scale)
    torch.testing.assert_close(quantizer._zero_points[key], expected_zp)
