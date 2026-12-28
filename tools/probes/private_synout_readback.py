"""Source-pinned detached experiment: discard terminal SynOut readbacks.

No production runtime change, no global replacement of GenesisSynapse.learn.
Only the private column wrapper is bound in a disposable single-thread probe.
Separate clones change either the four terminal SynOut returns or the single
external-clock quiet predicate; both preserve explicit autocast re-entry.
All validations, mutating operations, other telemetry and public calls remain.
Do not use this dynamic compilation seam as a deployable integration.
"""
from __future__ import annotations

import ast
from contextlib import contextmanager
import hashlib
import inspect
import sys
import textwrap
import threading
import torch

from ziwago.core import synapse as sm
from ziwago.cortex import column as cm

SOURCE_PIN = "66bd740a94804974921c4d4e96e6f6cfeeb805ce"
LEARN_SHA256 = "ece10e8d9660f1976262ff596758871ef822df7fa10bd5c26455f95dfe70379a"
COLUMN_SHA256 = "84bb7cf5ed6282b5bd77ba6985a0784de3baf5d1633fa114c0b3ca8d70a066fa"
_PUBLIC_LEARN = sm.GenesisSynapse.learn
_PUBLIC_SYNOUT = sm.SynOut
_COLUMN_LEARN = cm._column_learn
_PUBLIC_TYPE = sm.GenesisSynapse

# Exact branch locations relative to source pin; the AST source digest also
# prevents a different operation at any of these sites from being removed.
_BRANCHES = {
    1684: ("disabled", "SynOut(float(self.w_slow.abs().mean()), 0.0, torch.zeros_like(x))", 1),
    1765: ("closed", "SynOut(float(self.w_slow.abs().mean()), 0.0, torch.zeros_like(x))", 1),
    1798: ("legacy_quiet", "SynOut(float(self.w_slow.abs().mean()), 0.0, x)", 1),
    2027: ("active", "SynOut(float(self.w_slow.abs().mean()), float(dw.abs().mean()), x)", 2),
}
_REENTRY_LINE = 1581
_REENTRY = ("GenesisSynapse.learn(self, error, s_pre, s_post, f_mod, ltp_field, dt, ach, "
            "da_phasic, lambda_atp, transmission_gate, ltp_field_axis, ca_plateau_fraction, "
            "ltd_shunt, sleep_phase)")


def _source(fn, expected):
    lines, first = inspect.getsourcelines(fn)
    source = "".join(lines)
    if hashlib.sha256(source.encode()).hexdigest() != expected:
        raise RuntimeError("private experiment source pin changed: "+fn.__qualname__)
    return textwrap.dedent(source), first


def compile_readback_clone(mode='discard'):
    if mode not in ('discard', 'quiet'):
        raise ValueError('unknown detached comparison arm')
    src, first = _source(_PUBLIC_LEARN, LEARN_SHA256)
    _source(_COLUMN_LEARN, COLUMN_SHA256)
    tree = ast.parse(src)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise RuntimeError("unexpected learn source shape")
    body = tree.body[0]
    seen = set()
    recursive = 0
    quiet = 0
    for node in ast.walk(body):
        if isinstance(node, ast.If) and first + node.lineno - 1 == 1782:
            if (ast.unparse(node.test) != 'float(quiet_pre.abs().max()) < 1e-06 and float(quiet_error.abs().max()) < 1e-06'
                    or not isinstance(node.body[0], ast.If)
                    or ast.unparse(node.body[0].test) != 'not external'):
                raise RuntimeError('unexpected legacy quiet guard')
            quiet += 1
            if mode == 'quiet':
                node.test = ast.copy_location(ast.BoolOp(op=ast.And(), values=[
                    ast.UnaryOp(op=ast.Not(), operand=ast.Name(id='external', ctx=ast.Load())),
                    node.test]), node.test)

        if not isinstance(node, ast.Return) or not isinstance(node.value, ast.Call):
            continue
        line = first + node.lineno - 1
        expr = ast.unparse(node.value)
        if isinstance(node.value.func, ast.Name) and node.value.func.id == "SynOut":
            if line not in _BRANCHES or expr != _BRANCHES[line][1]:
                raise RuntimeError("unexpected SynOut return")
            seen.add(line)
            if mode == 'discard':
                node.value = ast.copy_location(ast.Constant(value=None), node.value)
        elif expr == _REENTRY:
            if line != _REENTRY_LINE:
                raise RuntimeError("unexpected autocast re-entry line")
            recursive += 1
            node.value.func = ast.copy_location(ast.Name(id="_discard_learn", ctx=ast.Load()),
                                               node.value.func)
    if seen != set(_BRANCHES) or recursive != 1 or quiet != 1:
        raise RuntimeError("not exact four terminal returns, quiet guard and autocast re-entry")
    body.name = "_discard_learn"
    ast.increment_lineno(body, first - 1)
    # Private closure for the recursive call. Original module globals remain
    # the actual globals of the clone (no copied/stale observer bindings).
    factory = ast.FunctionDef(
        name="_factory", args=ast.arguments(posonlyargs=[], args=[], vararg=None,
        kwonlyargs=[], kw_defaults=[], kwarg=None, defaults=[]),
        body=[body, ast.Return(value=ast.Name(id="_discard_learn", ctx=ast.Load()))],
        decorator_list=[], returns=None, type_comment=None,
    )
    module = ast.fix_missing_locations(ast.Module(body=[factory], type_ignores=[]))
    local = {}
    exec(compile(module, inspect.getsourcefile(_PUBLIC_LEARN), "exec"),
         _PUBLIC_LEARN.__globals__, local)
    clone = local["_factory"]()
    if clone.__globals__ is not _PUBLIC_LEARN.__globals__:
        raise RuntimeError("clone lost the actual module globals")
    return clone


def _exact_method(syn):
    # Custom subclass, instance/class learn monkeypatch, or custom SynOut
    # constructor must retain the original dispatch and public observer.
    if type(syn) is not _PUBLIC_TYPE or sm.SynOut is not _PUBLIC_SYNOUT:
        return False
    if sm.GenesisSynapse.learn is not _PUBLIC_LEARN or "learn" in vars(syn):
        return False
    method = syn.learn
    return getattr(method, "__func__", None) is _PUBLIC_LEARN and getattr(method, "__self__", None) is syn


@contextmanager
def private_readback_scope(mode, clone=None):
    if mode not in ('stock','discard','quiet'):
        raise ValueError('explicit research mode required')
    enabled = mode != 'stock'
    if cm._column_learn is not _COLUMN_LEARN:
        raise RuntimeError("do not replace an existing column observer")
    if clone is None:
        clone = compile_readback_clone('quiet' if mode=='quiet' else 'discard')
    owner_thread = threading.get_ident()
    stats = {"eligible_calls": 0, "fallback_calls": 0}

    def dispatch(syn, error, pre, post, *args, **kwargs):
        if (threading.get_ident() != owner_thread or not _exact_method(syn)
                or any(type(v) is not torch.Tensor for v in (syn.w_slow,syn.w_fast,error,pre,post))):
            stats["fallback_calls"] += 1
            return _COLUMN_LEARN(syn, error, pre, post, *args, **kwargs)
        stats["eligible_calls"] += 1
        # The exact existing wrapper's transfer sequence, no changes to
        # chemical admission, clock owner, other telemetry or public learn.
        device = syn.w_fast.device
        if device != error.device:
            error, pre, post = error.to(device), pre.to(device), post.to(device)
        clone(syn, error, pre, post, *args, **kwargs)

    if enabled:
        cm._column_learn = dispatch
    try:
        yield stats, clone, dispatch
    finally:
        if enabled:
            cm._column_learn = _COLUMN_LEARN


@contextmanager
def return_site_trace(clone, dispatch, mode):
    """Count actual executed return sites, not theoretical CUDA operations.

    Public calls outside the column seam are identified separately. Profiling
    is a separate short run; this Python tracing must not time the hot path.
    """
    if sys.gettrace() is not None:
        raise RuntimeError("do not override an existing Python trace")
    public_code, clone_code = _PUBLIC_LEARN.__code__, clone.__code__
    wrapper_codes = {_COLUMN_LEARN.__code__, dispatch.__code__}
    result = {
        "column_wrapper_calls": 0, "column_public_synout_returns": {},
        "column_discard_returns": {}, "column_quiet_returns": {}, "other_public_synout_returns": {},
        "autocast_reentries": 0, "column_w_mean_host_reads": 0,
        "column_dw_mean_host_reads": 0, "other_synout_host_reads": 0,
        "external_quiet_predicate_entries": 0, "legacy_quiet_predicate_entries": 0,
        "external_quiet_first_read_skipped": 0,
    }

    seen_lines = {}

    def trace(frame, event, arg):
        code = frame.f_code
        if event == "call":
            if code in wrapper_codes:
                result["column_wrapper_calls"] += 1
                return None
            if code in (public_code, clone_code):
                seen_lines[id(frame)] = set()
                return trace
            return None
        if event == 'return' and code in (public_code, clone_code):
            seen_lines.pop(id(frame),None)
        if event == "line" and code in (public_code, clone_code):
            line = frame.f_lineno
            seen = seen_lines[id(frame)]
            # CPython may re-emit a multiline return's line while evaluating
            # its arguments. The straight-line branch is one executed site.
            if line in seen:
                return trace
            seen.add(line)
            if line == _REENTRY_LINE:
                result["autocast_reentries"] += 1
            # This immediately preceding assignment reaches the predicate
            # in every arm, even if the new AST short-circuits its condition.
            if line == 1781:
                if bool(frame.f_locals['external']):
                    result['external_quiet_predicate_entries'] += 1
                    if code is clone_code and mode == 'quiet':
                        result['external_quiet_first_read_skipped'] += 1
                else:
                    result['legacy_quiet_predicate_entries'] += 1
            branch = _BRANCHES.get(line)
            if branch is not None:
                caller = frame.f_back
                # Autocast nested re-entry is still owned by the original
                # private column wrapper; no inferred ownership by tick gaps.
                while caller is not None and caller.f_code in (public_code, clone_code):
                    caller = caller.f_back
                owned = caller is not None and caller.f_code in wrapper_codes
                name, _, reads = branch
                key = (("column_discard_returns" if mode == "discard" else "column_quiet_returns") if code is clone_code else
                       "column_public_synout_returns" if owned else "other_public_synout_returns")
                hist = result[key]
                hist[name] = hist.get(name, 0) + 1
                if (code is public_code and owned) or (code is clone_code and mode == 'quiet'):
                    result["column_w_mean_host_reads"] += 1
                    result["column_dw_mean_host_reads"] += reads - 1
                elif code is public_code:
                    result["other_synout_host_reads"] += reads
        return trace

    sys.settrace(trace)
    try:
        yield result
    finally:
        sys.settrace(None)
