import pytest
import torch

from softstairs_qat import BoundaryStairs, SoftStairs


@pytest.mark.parametrize("alpha", [0.25, 0.5])
def test_local_temperature(alpha):
    stairs = BoundaryStairs(t=0.8, q_min=-4, q_max=3, alpha=alpha)
    x = torch.tensor([-5.0, -4.0, -0.5, 3.0, 4.0])
    expected = torch.tensor([0.8 * alpha, 0.8 * alpha, 0.8, 0.8 * alpha, 0.8 * alpha])
    torch.testing.assert_close(stairs.local_temperature(x), expected)


def test_alpha_one_recovers_uniform_softstairs():
    x = torch.linspace(-4, 3, 113, dtype=torch.float64)
    stairs = BoundaryStairs(t=0.4, q_min=-4, q_max=3, alpha=1)
    uniform = SoftStairs(t=0.4, normalized=True)
    torch.testing.assert_close(stairs.forward(x), uniform.forward(x))
    torch.testing.assert_close(stairs.derivative(x), uniform.derivative(x))


def test_boundary_peaks_are_narrower():
    stairs = BoundaryStairs(t=0.4, q_min=-4, q_max=3, alpha=0.25)
    x = torch.tensor([-3.5, -0.5, 2.5], dtype=torch.float64)
    torch.testing.assert_close(stairs.derivative(x), torch.ones_like(x))
    shoulders = stairs.derivative(x + 0.05)
    assert shoulders[0] < shoulders[1]
    assert shoulders[2] < shoulders[1]


def test_forward_holds_local_temperature_fixed_in_autograd():
    x = torch.tensor([-3.375, -0.625, 2.625], dtype=torch.float64, requires_grad=True)
    stairs = BoundaryStairs(t=0.4, q_min=-4, q_max=3, alpha=0.25)
    stairs.forward(x).sum().backward()
    t = stairs.local_temperature(x.detach())
    torch.testing.assert_close(x.grad, stairs.derivative(x.detach()) * (2 - t) / t)


def test_zero_temperature_uses_pointwise_limits():
    stairs = BoundaryStairs(t=0, q_min=-4, q_max=3, alpha=0.25)
    x = torch.tensor([-4.0, -3.51, -3.5, -3.49, -0.5, 2.51, 3.0])
    torch.testing.assert_close(stairs.forward(x), torch.tensor([-4, -4, -3.5, -3, -0.5, 3, 3]))
    torch.testing.assert_close(stairs.derivative(x), torch.tensor([0., 0., 1., 0., 1., 0., 0.]))
