"""Separate a shared event from the requested perspective in paired afferents.

The ordering in a teaching pair is trusted supervision. A single observed
64D afferent, never its partner or a target, is sufficient at inference.
"""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F


def validate_focus(params):
    shapes = {"center": (64,), "reader": (64,), "suppress": (64, 64)}
    if not isinstance(params, dict) or set(params) != set(shapes):
        raise ValueError("Missing or unexpected event-focus parameters")
    for key, shape in shapes.items():
        v = params[key]
        if (not isinstance(v, torch.Tensor) or v.shape != shape
                or v.dtype != torch.float64 or not torch.isfinite(v).all()):
            raise ValueError(f"Invalid event-focus tensor {key}")
    if not params["reader"].count_nonzero():
        raise ValueError("Unidentifiable question focus")


@torch.no_grad()
def fit_focus(pairs, ridge):
    """Two local regressions with one covariance and the existing ridge.

    For each view x of an event with observations a,b the targets are the
    signed perspective and x - (a+b)/2. Subtract the predicted displacement
    from x. Unlike an orthogonal projection this allows the direction in
    which the question is detected to differ from its effect on afferents.
    """
    if (not isinstance(pairs, torch.Tensor) or pairs.ndim != 3 or pairs.shape[1:] != (2, 64)
            or len(pairs) < 2 or not pairs.is_floating_point() or not torch.isfinite(pairs).all()
            or not torch.allclose(pairs.norm(dim=-1), torch.ones_like(pairs[..., 0]))
            or not isinstance(ridge, (int, float)) or not math.isfinite(ridge) or ridge <= 0):
        raise ValueError("Expected paired, normalized events and a positive ridge")
    p = pairs.detach().cpu().double()
    center = p.mean((0, 1))
    x = p.flatten(0, 1) - center
    delta = (p[:, 0] - p[:, 1]) / 2
    if not delta.sum(0).count_nonzero():
        raise ValueError("Paired data have no directional contrast")
    gram = x.T @ x
    gram.diagonal().add_(ridge)
    # x.T @ [sign, within-pair delta], accumulated without a dense target tape.
    cross = 2 * torch.cat((delta.sum(0)[:, None], delta.T @ delta), dim=1)
    solution = torch.cholesky_solve(cross, torch.linalg.cholesky(gram))
    params = dict(center=center, reader=solution[:, 0].clone(), suppress=solution[:, 1:].clone())
    validate_focus(params)
    return params


@torch.no_grad()
def focus_product(u, params, *, control="intact"):
    """Read from a fresh event into the existing even/odd population block."""
    validate_focus(params)
    if (not isinstance(u, torch.Tensor) or u.shape != (64,) or not u.is_floating_point()
            or not torch.isfinite(u).all() or control not in ("intact", "reverse", "no-product")):
        raise ValueError("Invalid afferent or event-focus control")
    if not u.count_nonzero():
        return u.new_zeros(128)
    x = u.double() - params["center"].to(u.device)
    shared = x - x @ params["suppress"].to(x)
    focus = x @ params["reader"].to(x)
    if control == "reverse":
        focus = -focus
    code = F.normalize(torch.cat((shared, shared * focus)), dim=0).to(u)
    if control == "no-product":
        code[64:].zero_()
    return code
