"""Adapt the original dense, two-band Darcy FNO without replacing parameters."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from types import CodeType

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.modules import module as module_hooks

from experiments.fno_paper_darcy.fnobridge_backward_reference import (
    DenseFNOShape,
    RegularCublasSkipWeightSeparableFFTBackwardBackend,
    canonical_dense_fno_forward,
    pack_top_bottom_weights,
    unpack_top_bottom_weights,
)
from experiments.fno_paper_darcy.train_fno2d_darcy_table4 import FNO2d, SpectralConv2d

_DARCY_FORWARD = FNO2d.forward
_SPECTRAL_FORWARD = SpectralConv2d.forward
_CONTRACTION = SpectralConv2d.compl_mul2d


@dataclass(frozen=True)
class BridgeReport:
    converted_layers: tuple[str, ...]
    last_backend: str
    fallback_reason: str | None = None


def bridge_report(model: nn.Module) -> BridgeReport:
    """Describe recognized blocks and the most recent forward dispatch."""
    if "_fnobridge_blocks" in vars(model):
        from .fx_adapter import fx_report
        report = fx_report(model)
        if report is not None:
            return report
    return getattr(model, "_fnobridge_report", BridgeReport((), "pytorch", "Unrecognized model forward."))


def _code_signature(code):
    # Python copies of the supported model may live in another file or use different line numbers.
    return (code.co_code, code.co_names, code.co_varnames, code.co_freevars, code.co_cellvars,
            tuple(_code_signature(x) if isinstance(x, CodeType) else x for x in code.co_consts))


def _same_method(method, expected):
    method = getattr(method, "__func__", method)
    if method is expected:
        return True
    if not hasattr(method, "__code__") or _code_signature(method.__code__) != _code_signature(expected.__code__):
        return False
    return all(method.__globals__.get(name) is expected.__globals__[name]
               for name in expected.__code__.co_names if name in expected.__globals__)


def _pair_structure_reason(spectral, skip):
    if (type(skip) is not nn.Conv2d or getattr(skip.forward, "__func__", None) is not nn.Conv2d.forward
            or getattr(skip._conv_forward, "__func__", None) is not nn.Conv2d._conv_forward
            or skip.groups != 1 or skip.kernel_size != (1, 1) or skip.stride != (1, 1)
            or skip.padding != (0, 0) or skip.dilation != (1, 1) or skip.bias is None):
        return "Expected a dense stride-one 1x1 spatial projection with channel bias."
    top, bottom = getattr(spectral, "weights1", None), getattr(spectral, "weights2", None)
    if not isinstance(top, torch.Tensor) or not isinstance(bottom, torch.Tensor):
        return "Missing independent top and bottom spectral weights."
    expected = (skip.in_channels, skip.out_channels, getattr(spectral, "modes1", None),
                getattr(spectral, "modes2", None))
    if top.shape != expected or bottom.shape != expected:
        return "Spectral and spatial parameters have incompatible shapes."
    if skip.weight.shape != (skip.out_channels, skip.in_channels, 1, 1) or skip.bias.shape != (skip.out_channels,):
        return "Unexpected spatial projection parameter shapes."
    return None


def _structure_reason(model):
    convs, ws = getattr(model, "convs", None), getattr(model, "ws", None)
    if type(convs) is not nn.ModuleList or type(ws) is not nn.ModuleList:
        return "Expected the canonical spectral and spatial ModuleLists."
    if not len(convs) or len(convs) != len(ws) or len(ws) != getattr(model, "layers", None):
        return "Inconsistent spectral and spatial layer counts."
    for spectral, skip in zip(convs, ws):
        if not (_same_method(getattr(spectral, "forward", None), _SPECTRAL_FORWARD)
                and _same_method(getattr(spectral, "compl_mul2d", None), _CONTRACTION)):
            return "Unrecognized spectral forward or mode contraction."
        if (type(spectral).__call__ is not nn.Module.__call__ or
                getattr(spectral._call_impl, "__func__", None) is not nn.Module._call_impl):
            return "A customized spectral module call requires the original path."
        reason = _pair_structure_reason(spectral, skip)
        if reason:
            return reason
        if getattr(spectral, "out_channels", None) != skip.out_channels:
            return "Unexpected spectral output channel declaration."
    return None


def _has_hooks(module):
    return bool(module._forward_pre_hooks or module._forward_hooks or module._backward_pre_hooks
                or module._backward_hooks or getattr(module, "_compiled_call_impl", None))


@lru_cache(maxsize=None)
def _extension_reason(device):
    # Limit fallback to extension loading; surface an error from a running CUDA kernel.
    try:
        from experiments.fno_paper_darcy.fnobridge_backward_native import load_fnobridge_backward_extension
        from fno_backends.autospectral.native_spectral import load_native_spectral_extension
        with torch.cuda.device(device):
            load_native_spectral_extension()
            load_fnobridge_backward_extension()
    except (ImportError, OSError, RuntimeError) as exc:
        detail = str(exc).partition("\n")[0] or type(exc).__name__
        return f"Native CUDA extension setup failed: {detail}"
    return None


def native_fallback_reason(x):
    if not isinstance(x, torch.Tensor) or not x.is_cuda or x.dtype != torch.float32:
        return "Native execution requires a CUDA float32 input."
    if type(x) is not torch.Tensor or x.ndim != 4 or x.numel() == 0 or x.layout != torch.strided:
        return "Expected a nonempty dense four-dimensional input."
    if torch.is_autocast_enabled("cuda") or not torch.backends.cudnn.enabled:
        return "Autocast or disabled cuDNN requires the original precision policy."
    if (torch._C._are_functorch_transforms_active() or
            torch.autograd.forward_ad.unpack_dual(x).tangent is not None):
        return "Functional transforms and forward-mode AD use the original PyTorch operations."
    if torch.cuda.current_stream(x.device) != torch.cuda.default_stream(x.device):
        # The cuFFT extension caches a single workspace per device and transform shape.
        return "The native cuFFT plan cache supports the default stream."
    if any(getattr(module_hooks, name, {}) for name in (
        "_global_forward_pre_hooks", "_global_forward_hooks", "_global_backward_pre_hooks", "_global_backward_hooks",
    )):
        return "Global module hooks require original module calls."
    return _extension_reason(x.device)


def _layer_reason(spectral, skip, x, height, width):
    if _has_hooks(spectral) or _has_hooks(skip):
        return "Spectral or spatial hooks require original module calls."
    reason = _pair_structure_reason(spectral, skip)
    if reason:
        return reason
    if (min(spectral.modes1, spectral.modes2) <= 0 or 2 * spectral.modes1 > height
            or spectral.modes2 > width // 2 + 1):
        return "The retained bands exceed the supported nonoverlapping mode range."
    if 2 * spectral.modes1 + 1 == height:
        # The separable adjoint needs the reflected height endpoint in its packed bands.
        return "This odd-height spectrum needs an unpaired endpoint outside the native packed adjoint."
    for p, dtype in ((spectral.weights1, torch.complex64), (spectral.weights2, torch.complex64),
                     (skip.weight, torch.float32), (skip.bias, torch.float32)):
        if type(p) is not nn.Parameter or p.device != x.device or p.dtype != dtype:
            return "Parameters must use native float32/complex64 on the input device."
    return None


def _fallback_reason(model, x):
    if not _same_method(super(_BridgeForward, model).forward, _DARCY_FORWARD):
        return "The original model forward has changed."
    reason = native_fallback_reason(x) or _structure_reason(model)
    if reason:
        return reason
    height, width = x.shape[1] + model.padding, x.shape[2] + model.padding
    for spectral, skip in zip(model.convs, model.ws):
        reason = _layer_reason(spectral, skip, x, height, width)
        if reason:
            return reason
    return None


class _Layer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, top, bottom, weight, bias, gelu):
        shape = DenseFNOShape(x.shape[0], *top.shape[:2], *x.shape[-2:], *top.shape[-2:])
        with torch.cuda.device(x.device):
            # One workspace per live forward. Cached backend activations and mutable output/gradient
            # buffers cannot be shared by overlapping forwards or retained autograd graphs.
            runtime = RegularCublasSkipWeightSeparableFFTBackwardBackend(
                shape=shape, packed_weight=pack_top_bottom_weights(top, bottom),
                skip_weight=weight, bias=bias, apply_gelu=gelu,
            )
            output = runtime.forward(x.contiguous())
        ctx.save_for_backward(x, top, bottom, weight, bias)
        ctx.runtime = runtime
        # Keep the autograd result independent of runtime.output's Python tensor identity.
        return output.detach()

    @staticmethod
    def backward(ctx, grad_output):
        x, top, bottom, weight, bias = ctx.saved_tensors
        runtime = ctx.runtime
        if torch.is_grad_enabled():
            # Higher derivatives need a differentiable expression for the first derivative.
            inputs = (x, top, bottom, weight, bias)
            output = canonical_dense_fno_forward(
                x, pack_top_bottom_weights(top, bottom), weight, bias, runtime.shape,
                apply_gelu=runtime.apply_gelu,
            )
            active = tuple(p for p in inputs if p.requires_grad)
            grads = iter(torch.autograd.grad(output, active, grad_output, create_graph=True))
            return (*(next(grads) if p.requires_grad else None for p in inputs), None)
        with torch.cuda.device(x.device):
            grads = runtime.backward(grad_output.contiguous())
            top_grad, bottom_grad = unpack_top_bottom_weights(grads.packed_weight, runtime.shape)
            # A second backward on a retained graph overwrites every runtime gradient buffer.
            values = (grads.input, top_grad, bottom_grad, grads.skip_weight, grads.bias)
            return (*(g.clone() if needed else None for g, needed in zip(values, ctx.needs_input_grad)), None)


class _BridgeForward:
    def forward(self, x):
        if torch.compiler.is_compiling() or torch.jit.is_tracing():
            return super().forward(x)
        reason = _fallback_reason(self, x)
        previous = bridge_report(self)
        if reason:
            self._fnobridge_report = BridgeReport(previous.converted_layers, "pytorch", reason)
            return super().forward(x)
        grid = self.get_grid(x.shape, x.device)
        x = self.fc0(torch.cat((x, grid), dim=-1)).permute(0, 3, 1, 2)
        x = F.pad(x, [0, self.padding, 0, self.padding])
        for i, (spectral, skip) in enumerate(zip(self.convs, self.ws)):
            x = _Layer.apply(x, spectral.weights1, spectral.weights2, skip.weight, skip.bias, i != self.layers - 1)
        x = x[..., : -self.padding, : -self.padding].permute(0, 2, 3, 1)
        result = self.fc2(F.gelu(self.fc1(x))).squeeze(-1)
        self._fnobridge_report = BridgeReport(previous.converted_layers, "fnobridge")
        return result


class _BridgedFNO2d(_BridgeForward, FNO2d):
    pass


@lru_cache(maxsize=None)
def _adapted_class(cls):
    if cls is FNO2d:
        return _BridgedFNO2d
    return type(f"Bridged{cls.__name__}", (_BridgeForward, cls), {"__module__": __name__})


def FNOBridge(model: nn.Module) -> nn.Module:
    """Adapt a supported dense two-band Darcy FNO in place and return it.

    The original Parameter objects, state-dict keys, and optimizer parameter groups
    are preserved. Unrecognized model forwards are returned unchanged. See
    `bridge_report(model)` for supported layers and runtime fallback reasons.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("FNOBridge expects a torch.nn.Module")
    if isinstance(model, _BridgeForward):
        return model
    if not _same_method(model.forward, _DARCY_FORWARD) or "forward" in vars(model):
        from .fx_adapter import adapt_fx_blocks
        converted = adapt_fx_blocks(model)
        return model if converted is None else converted
    reason = _structure_reason(model)
    if reason:
        model._fnobridge_report = BridgeReport((), "pytorch", reason)
        return model
    model.__class__ = _adapted_class(type(model))
    model._fnobridge_report = BridgeReport(tuple(f"convs.{i}" for i in range(len(model.convs))), "pending")
    return model
