from copy import deepcopy
from types import FunctionType

import pytest
import torch
from torch import nn

from experiments.fno_paper_darcy.train_fno2d_darcy_table4 import FNO2d
from fnobridge import FNOBridge, bridge_report


@pytest.fixture(scope="module", autouse=True)
def fp32_comparisons():
    matmul, cudnn = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = matmul, cudnn


def darcy():
    torch.manual_seed(520)
    return FNO2d(3, 4, width=8, layers=4, padding=2)


def test_one_line_preserves_model_optimizer_checkpoint_and_cpu_gradient():
    model = darcy()
    reference = deepcopy(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    params = dict(model.named_parameters())
    keys = list(model.state_dict())
    assert FNOBridge(model) is model
    assert FNOBridge(model) is model
    assert bridge_report(model).converted_layers == tuple(f"convs.{i}" for i in range(4))
    assert list(model.state_dict()) == keys
    assert [id(p) for p in optimizer.param_groups[0]["params"]] == [id(p) for p in model.parameters()]
    assert all(model.get_parameter(k) is p for k, p in params.items())

    x = torch.randn(2, 12, 14, 1, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()
    actual, expect = model(x), reference(x_ref)
    torch.testing.assert_close(actual, expect, rtol=0, atol=0)
    actual.square().mean().backward()
    expect.square().mean().backward()
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=0, atol=0)
    for p, q in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)
    assert bridge_report(model).last_backend == "pytorch"
    optimizer.step()
    reference.load_state_dict(model.state_dict(), strict=True)
    model.load_state_dict(reference.state_dict(), strict=True)
    assert not model.eval().training


def test_custom_forward_is_preserved():
    class DifferentForward(FNO2d):
        def forward(self, x):
            return super().forward(x) + 7

    model = DifferentForward(3, 4, width=8, layers=4, padding=2)
    x = torch.randn(1, 12, 14, 1)
    expected = model(x)
    cls = type(model)
    assert FNOBridge(model) is model and type(model) is cls
    assert bridge_report(model).converted_layers == ()
    torch.testing.assert_close(model(x), expected, rtol=0, atol=0)

    model = darcy()
    model.ws[2] = nn.Conv2d(8, 8, 3, padding=1)
    assert FNOBridge(model) is model and type(model) is FNO2d
    assert "1x1" in bridge_report(model).fallback_reason


def test_source_copy_and_hook_delegation():
    # A user-side copy loaded with a different source path/line table.
    copied = FunctionType(FNO2d.forward.__code__.replace(co_filename="user_project/model.py", co_firstlineno=1),
                          FNO2d.forward.__globals__)
    class UserFNO(nn.Module):
        forward = copied
        get_grid = staticmethod(FNO2d.get_grid)

    model = darcy()
    model.__class__ = UserFNO
    assert FNOBridge(model) is model
    assert len(bridge_report(model).converted_layers) == 4
    called = []
    model.convs[1].register_forward_hook(lambda *args: called.append(True))
    model(torch.randn(1, 12, 14, 1))
    assert called == [True]
    UserFNO.forward = lambda self, x: x + 2
    x = torch.randn(1, 8, 10, 1)
    torch.testing.assert_close(model(x), x + 2, rtol=0, atol=0)
    assert "forward has changed" in bridge_report(model).fallback_reason


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA GPU")


def assert_close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=5e-4, atol=3e-6)


@cuda
def test_cuda_two_outstanding_forwards_and_optimizer_step():
    model = darcy().cuda()
    reference = deepcopy(model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    ref_optimizer = torch.optim.SGD(reference.parameters(), lr=0.01)
    FNOBridge(model)
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        ref_optimizer.zero_grad(set_to_none=True)
        pairs = []
        for height, width in ((12, 14), (11, 15)):
            x = torch.randn(2, height, width, 1, device="cuda", requires_grad=True)
            x_ref = x.detach().clone().requires_grad_()
            y, y_ref = model(x), reference(x_ref)
            assert bridge_report(model).last_backend == "fnobridge", bridge_report(model)
            assert_close(y, y_ref)
            pairs.append((x, x_ref, y, y_ref, torch.randn_like(y)))
        for x, x_ref, y, y_ref, upstream in reversed(pairs):
            y.backward(upstream)
            y_ref.backward(upstream)
            assert_close(x.grad, x_ref.grad)
        for name, p in model.named_parameters():
            assert_close(p.grad, reference.get_parameter(name).grad)
        optimizer.step()
        ref_optimizer.step()
        for p, q in zip(model.parameters(), reference.parameters()):
            assert_close(p, q)


@cuda
def test_cuda_retained_graph_and_version_checks():
    model = FNOBridge(darcy().cuda())
    reference = darcy().cuda()
    x = torch.randn(2, 11, 14, 1, device="cuda", requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()
    y, y_ref = model(x), reference(x_ref)
    assert bridge_report(model).last_backend == "fnobridge"
    upstream_a, upstream_b = torch.randn_like(y), torch.randn_like(y)
    inputs = (x, model.convs[3].weights1, model.ws[3].weight)
    ref_inputs = (x_ref, reference.convs[3].weights1, reference.ws[3].weight)
    ga = torch.autograd.grad(y, inputs, upstream_a, retain_graph=True)
    ref_a = torch.autograd.grad(y_ref, ref_inputs, upstream_a, retain_graph=True)
    gb = torch.autograd.grad(y, inputs, upstream_b, retain_graph=True)
    ref_b = torch.autograd.grad(y_ref, ref_inputs, upstream_b)
    for a, b in zip((*ga, *gb), (*ref_a, *ref_b)):
        assert_close(a, b)
    with torch.no_grad():
        model.convs[3].weights1.add_(1)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        y.backward(upstream_a)


@cuda
def test_cuda_stream_hooks_and_mixed_precision_fallback():
    model = FNOBridge(darcy().cuda())
    reference = darcy().cuda()
    x = torch.randn(1, 12, 14, 1, device="cuda")
    # Exercise both the native default path and a user-created stream in the same process.
    with torch.no_grad():
        default_result = model(x)
        assert bridge_report(model).last_backend == "fnobridge", bridge_report(model)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            side_result = model(x)
            assert "stream" in bridge_report(model).fallback_reason
        torch.cuda.current_stream().wait_stream(stream)
        assert_close(side_result, reference(x))
        assert_close(default_result, side_result)

        handle = model.ws[2].register_forward_hook(lambda module, inputs, y: y * 2)
        ref_handle = reference.ws[2].register_forward_hook(lambda module, inputs, y: y * 2)
        assert_close(model(x), reference(x))
        assert "hooks" in bridge_report(model).fallback_reason
        handle.remove()
        ref_handle.remove()
        # The original FNO may itself reject half-precision FFT on non-power-of-two
        # sizes. Check autocast dispatch on a 16x16 padded square.
        with torch.autocast("cuda", dtype=torch.float16):
            power_two = torch.randn(1, 14, 14, 1, device="cuda")
            try:
                expected = reference(power_two)
            except RuntimeError as exc:
                with pytest.raises(RuntimeError) as original_error:
                    model(power_two)
                assert str(original_error.value) == str(exc)
            else:
                assert_close(model(power_two), expected)
            assert "Autocast" in bridge_report(model).fallback_reason


@cuda
def test_cuda_frozen_parameters_and_double_backward():
    model, reference = FNOBridge(darcy().cuda()), darcy().cuda()
    for mod in (model, reference):
        mod.requires_grad_(False)
        mod.ws[-1].bias.requires_grad_(True)
    x = torch.randn(1, 12, 14, 1, device="cuda", requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()
    y, y_ref = model(x), reference(x_ref)
    assert bridge_report(model).last_backend == "fnobridge", bridge_report(model)
    first = torch.autograd.grad(y.square().sum(), x, create_graph=True)[0]
    first_ref = torch.autograd.grad(y_ref.square().sum(), x_ref, create_graph=True)[0]
    assert_close(first, first_ref)
    mixed = torch.autograd.grad(first.sum(), model.ws[-1].bias)[0]
    mixed_ref = torch.autograd.grad(first_ref.sum(), reference.ws[-1].bias)[0]
    assert_close(mixed, mixed_ref)


@cuda
def test_cuda_tf32_allowed_against_strict_fp32_gradients():
    # cuDNN may use TF32 for the spatial convolution in either implementation.
    # Compare each tensor to an independent eager FP32 result when that permission is enabled.
    model, reference = FNOBridge(darcy().cuda()), darcy().cuda()
    x = torch.randn(2, 12, 14, 1, device="cuda", requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()
    ref = reference(x_ref)
    upstream = torch.randn_like(ref)
    ref.backward(upstream)
    with torch.backends.cudnn.flags(enabled=True, allow_tf32=True):
        out = model(x)
        assert bridge_report(model).last_backend == "fnobridge", bridge_report(model)
        out.backward(upstream)
    for name, actual, expected in [
        ("output", out, ref), ("input gradient", x.grad, x_ref.grad),
        *((name, p.grad, reference.get_parameter(name).grad) for name, p in model.named_parameters()),
    ]:
        ref_norm = torch.linalg.vector_norm(expected).clamp_min(1e-8)
        relative = (torch.linalg.vector_norm(actual - expected) / ref_norm).item()
        assert relative <= 0.005, (name, relative)
