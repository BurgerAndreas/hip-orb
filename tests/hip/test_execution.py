import copy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from hip_orb.execution import configure_execution, known_charge_forward
from hip_orb.model import Features, HIPOrb, HessianHead


def model_and_features(radial):
    base = nn.Module()
    base.model = nn.Linear(4, 4)
    base.model.latent_dim = 4
    base.heads = nn.ModuleDict()
    model = HIPOrb(base, None, hidden=8, radial_features=radial,
                    neighbor_pooling=True, pair_residual_layers=1).double()
    f = Features(torch.randn(3, 4, dtype=torch.float64, requires_grad=True),
                 torch.randn(2, 4, dtype=torch.float64, requires_grad=True),
                 torch.tensor([0, 1]), torch.tensor([1, 0]),
                 torch.randn(3, 3, dtype=torch.float64), torch.randn(3, dtype=torch.float64),
                 torch.tensor([3]))
    return model, f


@pytest.mark.parametrize("radial", ["log", "bessel"])
def test_execution_preserves_parameters_checkpoint_outputs_and_gradients(radial):
    torch.set_num_threads(2)
    torch.manual_seed(31)
    model, f = model_and_features(radial)
    reference = copy.deepcopy(model)
    parameter_ids = [id(p) for p in model.parameters()]
    keys = list(model.state_dict())
    config = copy.deepcopy(model.head.config)
    expected = torch.stack(reference.head(f))
    settings = configure_execution(model)
    assert settings["mode"] == "optimized"
    actual = model.head(f, as_tensor=True)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    ga = torch.autograd.grad(actual.square().sum(), tuple(model.head.parameters()))
    gb = torch.autograd.grad(expected.square().sum(), tuple(reference.head.parameters()))
    for a, b in zip(ga, gb, strict=True):
        torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)
    assert list(model.state_dict()) == keys
    assert [id(p) for p in model.parameters()] == parameter_ids
    assert model.head.config == config
    configure_execution(model, "eager")
    assert not hasattr(model.head, "_edge_gather")
    assert not model._tensor_graph
    torch.testing.assert_close(torch.stack(model.head(f)), expected, atol=0, rtol=0)
    configure_execution(model)
    torch.testing.assert_close(model.head(f, as_tensor=True), expected, atol=0, rtol=0)


def test_invalid_execution_mode_and_unsupported_precision_do_not_change_model():
    model, _ = model_and_features("bessel")
    with pytest.raises(ValueError, match="Execution mode"):
        configure_execution(model, "invalid")
    with pytest.raises(ValueError, match="Execution mode"):
        configure_execution(model, "optimized-bf16")
    assert not hasattr(model, "_execution_originals")


def test_bfloat16_context_uses_float32_pooling():
    from hip_orb.model import pool_directed_pairs
    first = torch.randn(3, 4, dtype=torch.bfloat16, requires_grad=True)
    second = torch.randn_like(first, requires_grad=True)
    i, j = torch.tensor([0, 0, 1]), torch.tensor([1, 2, 2])
    weights = torch.rand(3, 1)
    count = weights.new_zeros((3, 1)).index_add(0, i, weights).index_add(0, j, weights)
    expected = pool_directed_pairs(first.float(), second.float(), i, j, weights, count)
    actual = pool_directed_pairs(first, second, i, j, weights, count)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    actual.square().sum().backward()
    assert torch.isfinite(first.grad).all() and torch.isfinite(second.grad).all()


def _features(sizes):
    total = sum(sizes)
    sources, targets = [], []
    offset = 0
    for n in sizes:
        if n > 1:
            sources += [offset, offset + 1]
            targets += [offset + 1, offset]
        offset += n
    return Features(torch.randn(total, 4, dtype=torch.float64, requires_grad=True),
                    torch.randn(len(sources), 4, dtype=torch.float64, requires_grad=True),
                    torch.tensor(sources, dtype=torch.long), torch.tensor(targets, dtype=torch.long),
                    torch.randn(total, 3, dtype=torch.float64, requires_grad=True),
                    torch.randn(total, dtype=torch.float64, requires_grad=True), torch.tensor(sizes))


@pytest.mark.parametrize("projection", [False, True])
def test_tensor_api_preserves_projection_and_gradients(projection):
    f = _features((3, 3))
    head = HessianHead(4, 8, radial_features="bessel", neighbor_pooling=True,
                       translation_projection=projection).double()
    expected = torch.stack(head(f))
    actual = head.forward_tensor(f)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    parameters = tuple(head.parameters())
    ga = torch.autograd.grad(actual.square().sum(), parameters)
    gb = torch.autograd.grad(expected.square().sum(), parameters)
    for a, b in zip(ga, gb, strict=True):
        torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)


def test_tensor_api_rejects_mixed_sizes():
    with pytest.raises(ValueError, match="equal atom counts"):
        HessianHead(4, 8).double().forward_tensor(_features((2, 3)))


@pytest.mark.parametrize("enforce", [False, True])
@pytest.mark.parametrize("total_charge", [False, True])
def test_known_charge_owners_preserve_orb_values_and_gradients(enforce, total_charge):
    from orb_models.forcefield.models.forcefield_heads import LatentChargeHead
    torch.manual_seed(29)
    head = LatentChargeHead(4, num_mlp_layers=2, mlp_hidden_dim=8,
                            enforce_total_charge=enforce).double()
    data = torch.randn(7, 4, dtype=torch.float64, requires_grad=True)
    sizes = torch.tensor([1, 2, 4])
    graph = SimpleNamespace(n_node=sizes,
                            node_batch_index=torch.arange(3).repeat_interleave(sizes),
                            system_features={"total_charge": torch.tensor([1., -1., 2.])}
                            if total_charge else {})
    expected = head(data, graph)
    actual = known_charge_forward(head, data, graph)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    params = (data, *head.parameters())
    ga = torch.autograd.grad(actual.square().sum(), params)
    gb = torch.autograd.grad(expected.square().sum(), params)
    for a, b in zip(ga, gb, strict=True):
        torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-12)


def test_radial_backward_shortcut_requires_frozen_feature_inputs():
    f = _features((3, 5))
    head = HessianHead(4, 8, radial_features="bessel", all_to_all=True).double()
    head._radial_only_backward = True
    head(f)
    assert head.pair_adapter[0]._hip_input_grad_columns is None
    for name in ("nodes", "edges", "positions", "charges"):
        setattr(f, name, getattr(f, name).detach())
    head(f)
    assert head.pair_adapter[0]._hip_input_grad_columns == (15, 32)
    f.positions.requires_grad_(True)
    head(f)
    assert head.pair_adapter[0]._hip_input_grad_columns is None
