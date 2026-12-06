"""Recognize standalone two-branch FNO blocks in user-defined PyTorch models.

Only straight-line assignments and calls in a source-available block are lowered
to an FX graph. Registration never executes the user's forward. Parent models
can have arbitrary control flow, including loops over a ModuleList of blocks.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from functools import lru_cache
import inspect
import operator
import textwrap
from types import CodeType, FunctionType, ModuleType

import torch
from torch import fx, nn

from experiments.fno_paper_darcy.train_fno2d_darcy_table4 import SpectralConv2d
from . import integration


_GELU = torch._C._nn.gelu
_SPECTRAL_FORWARD = SpectralConv2d.forward
_SPECTRAL_PRODUCT = SpectralConv2d.compl_mul2d


@dataclass(frozen=True)
class _Block:
    original_forward: FunctionType
    argument: str
    spectral: str
    spatial: str
    has_gelu: bool
    activation: str | None
    gelu_global: tuple[str, ...] | None


class _Unsupported(Exception):
    pass


def _path(expr):
    if isinstance(expr, ast.Name):
        return (expr.id,)
    if isinstance(expr, ast.Attribute):
        return (*_path(expr.value), expr.attr)
    if isinstance(expr, ast.Subscript) and isinstance(expr.slice, ast.Constant):
        if type(expr.slice.value) is int and expr.slice.value >= 0:
            return (*_path(expr.value), str(expr.slice.value))
    raise _Unsupported


def _plain_module(module):
    # Custom attribute access and __call__ can change semantics independently of forward.
    cls = type(module)
    return (cls.__getattribute__ is object.__getattribute__ and cls.__getattr__ is nn.Module.__getattr__
            and cls.__setattr__ is nn.Module.__setattr__ and cls.__call__ is nn.Module.__call__
            and cls._call_impl is nn.Module._call_impl)


def _module_at(module, path):
    for key in path.split('.') if path else ():
        if not _plain_module(module):
            return None
        if not key.isdigit():
            if key in vars(module) or inspect.getattr_static(type(module), key, None) is not None:
                return None
        elif type(module) not in (nn.ModuleList, nn.Sequential):
            return None
        module = vars(module)['_modules'].get(key)
        if module is None:
            return None
    return module


def _exact_gelu(method, path):
    target = method.__globals__.get(path[0])
    for name in path[1:]:
        if type(target) is not ModuleType:
            return False
        target = vars(target).get(name)
    return target is _GELU


def _canonical_spectral(module):
    if module is None or not _plain_module(module):
        return False
    cls = type(module)
    forward = inspect.getattr_static(cls, 'forward')
    product = inspect.getattr_static(cls, 'compl_mul2d', None)
    if (type(forward) is not FunctionType or type(product) is not staticmethod
            or not integration._same_method(forward, _SPECTRAL_FORWARD)
            or not integration._same_method(product.__func__, _SPECTRAL_PRODUCT)):
        return False
    # Copied user classes must expose the original plain fields and parameters.
    fields = ('in_channels', 'out_channels', 'modes1', 'modes2', 'weights1', 'weights2')
    if any(inspect.getattr_static(cls, key, None) is not None for key in fields):
        return False
    return (all(type(vars(module).get(key)) is int for key in fields[:4])
            and all(key in vars(module)['_parameters'] for key in fields[4:]))


def _layers(module, block):
    spectral = _module_at(module, block.spectral)
    spatial = _module_at(module, block.spatial)
    if type(spatial) is not nn.Conv2d or not _canonical_spectral(spectral):
        return None
    if ('forward' in vars(spectral) or 'compl_mul2d' in vars(spectral)
            or '_call_impl' in vars(spectral) or '_call_impl' in vars(spatial)
            or spectral.in_channels != spatial.in_channels or spectral.out_channels != spatial.out_channels
            or spatial.padding_mode != 'zeros' or integration._pair_structure_reason(spectral, spatial)):
        return None
    activation = _module_at(module, block.activation) if block.activation else None
    if block.activation and (type(activation) is not nn.GELU or activation.approximate != 'none'
                             or 'forward' in vars(activation) or '_call_impl' in vars(activation)):
        return None
    return spectral, spatial, activation


def _recognize(module):
    if not _plain_module(module) or 'forward' in vars(module):
        return None
    method = inspect.getattr_static(type(module), 'forward')
    if type(method) is not FunctionType or method.__closure__:
        return None
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(method)))
        fn, = tree.body
        if not isinstance(fn, ast.FunctionDef) or fn.decorator_list:
            return None
        args = fn.args
        if (len(args.args) != 2 or args.posonlyargs or args.kwonlyargs or args.defaults
                or args.vararg or args.kwarg):
            return None
        # Inspect can return stale on-disk source for an already-loaded function.
        # Compiling without executing it verifies the bytecode we are describing.
        def compiled_signature():
            code = compile(tree, '<forward>', 'exec')
            return integration._code_signature(next(c for c in code.co_consts if isinstance(c, CodeType)))

        signature = integration._code_signature(method.__code__)
        if compiled_signature() != signature:
            # CPython can emit a different call instruction for a global known
            # to have been imported as a module (for example, F.gelu).
            imports = [ast.alias(name=name) for name in method.__code__.co_names
                       if type(method.__globals__.get(name)) is ModuleType]
            if not imports:
                return None
            tree.body.insert(0, ast.fix_missing_locations(ast.Import(names=imports)))
            if compiled_signature() != signature:
                return None
        own, arg = [a.arg for a in args.args]
        graph = fx.Graph()
        x = graph.placeholder(arg)
        env = {arg: x}
        gelu_global = None

        def expression(expr):
            nonlocal gelu_global
            if isinstance(expr, ast.Name) and expr.id in env:
                return env[expr.id]
            if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
                return graph.call_function(operator.add, (expression(expr.left), expression(expr.right)))
            if not isinstance(expr, ast.Call) or len(expr.args) != 1:
                raise _Unsupported
            path = _path(expr.func)
            operand = expression(expr.args[0])
            if path[0] == own and len(path) > 1 and not expr.keywords:
                return graph.call_module('.'.join(path[1:]), (operand,))
            if path[0] in env or path[0] == own or not _exact_gelu(method, path):
                raise _Unsupported
            if expr.keywords and not (len(expr.keywords) == 1 and expr.keywords[0].arg == 'approximate'
                                      and isinstance(expr.keywords[0].value, ast.Constant)
                                      and expr.keywords[0].value.value == 'none'):
                raise _Unsupported
            gelu_global = path
            return graph.call_function(_GELU, (operand,))

        body = fn.body
        if (body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            body = body[1:]
        for stmt in body[:-1]:
            if (not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1
                    or not isinstance(stmt.targets[0], ast.Name) or stmt.targets[0].id == own):
                return None
            env[stmt.targets[0].id] = expression(stmt.value)
        if not body or not isinstance(body[-1], ast.Return):
            return None
        out = expression(body[-1].value)
        graph.output(out)
        # The only permitted nodes are x, two calls, their sum, optional GELU, and output.
        activation = None
        has_gelu = out.op == 'call_module' or (out.op == 'call_function' and out.target is _GELU)
        if has_gelu:
            activation = out.target if out.op == 'call_module' else None
            out = out.args[0]
        if len(list(graph.nodes)) != 5 + has_gelu or out.op != 'call_function' or out.target is not operator.add:
            return None
        left, right = out.args
        if left is right or any(n.op != 'call_module' or n.args != (x,) for n in (left, right)):
            return None
        for spec, skip in ((left, right), (right, left)):
            block = _Block(method, arg, spec.target, skip.target, has_gelu, activation, gelu_global)
            if _layers(module, block) is not None:
                return block
    except (_Unsupported, OSError, TypeError, ValueError, SyntaxError, StopIteration, AttributeError):
        return None
    return None


class _AdaptedBlock:
    def forward(self, *args, **kwargs):
        if torch.compiler.is_compiling() or torch.jit.is_tracing():
            return super().forward(*args, **kwargs)
        plan = self._fnobridge_plan
        if len(args) == 1 and not kwargs:
            x = args[0]
        elif not args and set(kwargs) == {plan.argument}:
            x = kwargs[plan.argument]
        else:
            return super().forward(*args, **kwargs)
        reason = integration.native_fallback_reason(x)
        if getattr(super().forward, '__func__', None) is not plan.original_forward:
            reason = 'The original block forward has changed.'
        if not reason and integration._has_hooks(self):
            reason = 'A hook on the FNO block requires the original forward.'
        layers = None if reason else _layers(self, plan)
        if not reason and layers is None:
            reason = 'The recognized spectral, spatial or activation module has changed.'
        if not reason and plan.gelu_global and not _exact_gelu(super().forward.__func__, plan.gelu_global):
            reason = 'The GELU callable has changed.'
        if not reason:
            spectral, skip, activation = layers
            reason = integration._layer_reason(spectral, skip, x, *x.shape[-2:])
            if x.shape[1] != spectral.in_channels:
                reason = 'Input channels do not match the recognized block.'
            if activation is not None and integration._has_hooks(activation):
                reason = 'An activation hook requires the original module call.'
        if reason:
            self._fnobridge_report = integration.BridgeReport((plan.spectral,), 'pytorch', reason)
            return super().forward(*args, **kwargs)
        output = integration._Layer.apply(x, spectral.weights1, spectral.weights2, skip.weight, skip.bias, plan.has_gelu)
        self._fnobridge_report = integration.BridgeReport((plan.spectral,), 'fnobridge')
        return output


@lru_cache(maxsize=None)
def _adapted_type(cls):
    return type('Bridged' + cls.__name__, (_AdaptedBlock, cls), {'__module__': __name__})


def adapt_fx_blocks(model):
    """Adapt complete standalone blocks and leave all enclosing forwards in place."""
    if '_fnobridge_blocks' in vars(model):
        return model
    found, visited = [], set()

    def visit(mod, name):
        if id(mod) in visited:
            return
        visited.add(id(mod))
        if isinstance(mod, _AdaptedBlock):
            found.append(name)
            return
        # A block must own registered children. Pure numeric and opaque leaf
        # modules are skipped before inspecting their forward source.
        children = object.__getattribute__(mod, '_modules')
        if not children:
            return
        plan = _recognize(mod)
        if plan is not None:
            mod.__class__ = _adapted_type(type(mod))
            mod._fnobridge_plan = plan
            mod._fnobridge_report = integration.BridgeReport((plan.spectral,), 'pending')
            found.append(name)
            return
        for key, child in children.items():
            if child is not None:
                visit(child, name + '.' + key if name else key)

    visit(model, '')
    if not found:
        return None
    vars(model)['_fnobridge_blocks'] = tuple(found)
    return model


def fx_report(model):
    """Summarize the most recent dispatch observed in each recognized block."""
    paths = vars(model).get('_fnobridge_blocks')
    if paths is None:
        return None
    converted, backends, reasons = [], set(), []
    for path in paths:
        # The outer model may have replaced or removed a block since adaptation.
        module = model
        for key in path.split('.') if path else ():
            module = vars(module)['_modules'].get(key)
            if module is None:
                break
        if not isinstance(module, _AdaptedBlock):
            continue
        report = module._fnobridge_report
        converted.append('.'.join(p for p in (path, module._fnobridge_plan.spectral) if p))
        backends.add(report.last_backend)
        if report.fallback_reason and report.fallback_reason not in reasons:
            reasons.append(report.fallback_reason)
    backend = next(iter(backends)) if len(backends) == 1 else 'mixed' if backends else 'pytorch'
    return integration.BridgeReport(tuple(converted), backend, ' '.join(reasons) or None)
