from copy import deepcopy

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from experiments.fno_paper_darcy.train_fno2d_darcy_table4 import SpectralConv2d
from fnobridge import FNOBridge, bridge_report


class CustomBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv0 = SpectralConv2d(4, 4, 2, 3)
        self.w0 = nn.Conv2d(4, 4, 1)

    def forward(self, signal):
        spectral = self.conv0(signal)
        skip = self.w0(signal)
        return F.gelu(skip + spectral)


class IndexedBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.convs = nn.ModuleList([SpectralConv2d(4, 4, 2, 3)])
        self.ws = nn.ModuleList([nn.Conv2d(4, 4, 1)])

    def forward(self, x):
        return self.convs[0](x) + self.ws[0](x)


class CustomFNO(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([CustomBlock(), IndexedBlock()])

    def forward(self, x):
        if self.training:
            x = x + 0.25
        for block in self.blocks:
            x = block(x)
        return x + 3


def compare(model, reference, device, *, normwise=False):
    x = torch.randn(2, 4, 10, 12, device=device, requires_grad=True)
    other = x.detach().clone().requires_grad_()
    got, expect = model(x), reference(other)
    tol = dict(atol=3e-6, rtol=5e-4) if device == 'cuda' else dict(atol=0, rtol=0)
    def check(name, actual, expected):
        if normwise:
            relative = (torch.linalg.vector_norm(actual - expected) /
                        torch.linalg.vector_norm(expected).clamp_min(1e-8)).item()
            assert relative < 0.005, (name, relative)
        else:
            torch.testing.assert_close(actual, expected, **tol)

    check('output', got, expect)
    upstream = torch.randn_like(got)
    got.backward(upstream)
    expect.backward(upstream)
    check('input gradient', x.grad, other.grad)
    for name, p in model.named_parameters():
        check(name, p.grad, reference.get_parameter(name).grad)


@pytest.mark.parametrize('device', [
    'cpu', pytest.param('cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA'))
])
def test_nested_custom_fno(device):
    torch.manual_seed(1032)
    model = CustomFNO().to(device)
    reference = deepcopy(model)
    state = tuple(model.state_dict())
    parameters = tuple(model.parameters())
    assert FNOBridge(model) is model
    assert FNOBridge(model) is model
    assert bridge_report(model).converted_layers == ('blocks.0.conv0', 'blocks.1.convs.0')
    assert all(a is b for a, b in zip(parameters, model.parameters()))
    assert tuple(model.state_dict()) == state
    assert type(model) is CustomFNO
    for mode in (True, False):
        model.train(mode)
        reference.train(mode)
        model.zero_grad(set_to_none=True)
        reference.zero_grad(set_to_none=True)
        # Both CUDA paths and their gradients use strict FP32 in this elementwise check.
        saved = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
                compare(model, reference, device)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = saved
        assert bridge_report(model).last_backend == ('fnobridge' if device == 'cuda' else 'pytorch')
    reference.load_state_dict(model.state_dict(), strict=True)


def test_unknown_block_preserves_side_effects_and_custom_activation():
    class WithSideEffect(CustomBlock):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def forward(self, x):
            self.calls += 1
            return self.conv0(x) + self.w0(x)

    class Approximate(CustomBlock):
        def forward(self, x):
            return F.gelu(self.conv0(x) + self.w0(x), approximate='tanh')

    for cls in (WithSideEffect, Approximate):
        model = cls()
        FNOBridge(model)
        assert type(model) is cls
        assert bridge_report(model).converted_layers == ()
        if cls is WithSideEffect:
            assert model.calls == 0
            model(torch.randn(1, 4, 10, 12))
            assert model.calls == 1


class WithActivation(CustomBlock):
    def __init__(self):
        super().__init__()
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.conv0(x) + self.w0(x))


@pytest.mark.parametrize('device', [
    'cpu', pytest.param('cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA'))
])
def test_activation_hook_and_replacement(device):
    model = FNOBridge(WithActivation().to(device))
    assert bridge_report(model).converted_layers == ('conv0',)
    x = torch.randn(2, 4, 10, 12, device=device)
    calls = []
    handle = model.act.register_forward_hook(lambda m, args, output: calls.append(m))
    model(x=x)
    assert calls == [model.act]
    assert bridge_report(model).last_backend == 'pytorch'
    handle.remove()
    model.act = nn.ReLU()
    torch.testing.assert_close(model(x), model.act(model.conv0(x) + model.w0(x)), atol=0, rtol=0)
    assert bridge_report(model).last_backend == 'pytorch'


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_custom_fno_cuda_tf32_permitted():
    # The eager cuDNN backward and the native adjoint may select different FP32/TF32
    # algorithms when permitted. Compare every output and gradient tensor by norm.
    torch.manual_seed(1032)
    model = CustomFNO().cuda()
    reference = deepcopy(model)
    FNOBridge(model)
    with torch.backends.cudnn.flags(enabled=True, allow_tf32=True):
        compare(model, reference, 'cuda', normwise=True)
    assert bridge_report(model).last_backend == 'fnobridge'


def test_replaced_forward_runs_current_implementation(monkeypatch):
    model = FNOBridge(CustomBlock())
    monkeypatch.setattr(CustomBlock, 'forward', lambda self, signal: signal + 7)
    x = torch.randn(1, 4, 8, 8)
    torch.testing.assert_close(model(x), x + 7, atol=0, rtol=0)
    assert 'forward has changed' in bridge_report(model).fallback_reason


def test_user_owned_spectral_class_with_canonical_methods():
    class UserSpectral(nn.Module):
        forward = SpectralConv2d.forward
        compl_mul2d = staticmethod(SpectralConv2d.compl_mul2d)

    model = CustomBlock()
    # Obtain the same ordinary fields and registered parameters as an existing checkpoint.
    model.conv0.__class__ = UserSpectral
    FNOBridge(model)
    assert bridge_report(model).converted_layers == ('conv0',)
