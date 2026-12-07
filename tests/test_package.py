import torch

from softstairs_qat import wrap_model_for_quantization


def test_wrapped_model_runs_on_cpu():
    model = torch.nn.Linear(4, 2)
    wrapped_model = wrap_model_for_quantization(model, rank=2)

    output = wrapped_model(torch.ones(3, 4))

    assert output.shape == (3, 2)
    assert torch.isfinite(output).all()
    assert wrapped_model.soft_stairs_counter.count > 0
