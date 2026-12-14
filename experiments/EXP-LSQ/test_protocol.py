"""Small CPU checks for the per-weight temperature and L1 penalty."""

import sys
from pathlib import Path

import torch
from torch import nn

EXPERIMENT = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENT))
sys.path.insert(0, str(EXPERIMENT.parents[1]))

from experiments.BL.protocol import mean_absolute_theta
from run import LearnedTemperatureQuantizer
from softstairs_qat import QuantizationConfig, SoftStairsQuantizer


class ToyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(2, 1, bias=False)

    def forward(self, x):
        return self.fc(x)


def test_per_weight_temperature_is_neutral_at_initialization_and_used_for_evaluation():
    config = QuantizationConfig(n_bits=4, type="naive", symmetric=True, t_start=0.4)
    baseline = ToyClassifier()
    model = ToyClassifier()
    with torch.no_grad():
        baseline.fc.weight.copy_(torch.tensor([[0.3, 0.8]]))
    model.load_state_dict(baseline.state_dict())
    baseline_quantizer = SoftStairsQuantizer(baseline, config)
    quantizer = LearnedTemperatureQuantizer(model, config)
    x = torch.tensor([[2.0, 1.0]])
    theta = next(iter(model.temperature_theta.values()))
    assert theta.shape == model.fc.weight_orig.shape
    torch.testing.assert_close(baseline(x), model(x))
    model(x).sum().backward()
    assert theta.grad is not None
    assert (theta.grad.abs() > 0).any()

    with torch.no_grad():
        theta.copy_(torch.tensor([[1.0, -1.0]]))
        name = "fc.weight_orig"
        codes = quantizer.upscaled_parameter(name)
        t = 0.4 * 2 * theta.sigmoid()
        rounded = quantizer._hook_fn(codes, t, config.normalized, config.async_t_factor, quantizer.f)
        expected = quantizer.downscale_parameter(rounded.clamp(-8, 7).round(), name)
        quantizer.fake_quantize()
        torch.testing.assert_close(model.fc.weight, expected)
        baseline_quantizer.fake_quantize()
        assert torch.isfinite(baseline(x)).all()


def test_mean_absolute_theta_counts_individual_weights():
    first = torch.tensor([-2.0, 0.0], requires_grad=True)
    second = torch.tensor([1.0], requires_grad=True)
    loss = mean_absolute_theta((first, second), 3)
    torch.testing.assert_close(loss, torch.tensor(1.0))
    loss.backward()
    torch.testing.assert_close(first.grad, torch.tensor([-1 / 3, 0.0]))
    torch.testing.assert_close(second.grad, torch.tensor([1 / 3]))
