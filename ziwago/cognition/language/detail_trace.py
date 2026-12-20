"""Event-bound sensory collaterals for an opt-in coincidence SLL profile.

A crossed input calibration locates two independently varying sensory fields
and a request pattern. No language index, token score or lexical ID is
available to the read gate. No further cortical simulation is performed.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .partner_trace import design
from .query_preparation import _ordered_bind


def check(value, shape):
    if (not isinstance(value, torch.Tensor) or value.dtype != torch.float32 or
            value.shape != shape or not torch.isfinite(value).all()):
        raise ValueError(f"Invalid detail tensor, expected float32 {shape}")


def validate_basis(basis, width):
    if not isinstance(basis, dict) or set(basis) not in ({"sites", "request"}, {"sites", "request","floor"}):
        raise ValueError("Missing sensory detail basis")
    if "floor" in basis:
        check(basis["floor"], ())
        if not 0 <= float(basis["floor"]) < 1:
            raise ValueError("Conflicting request calibration")
    check(basis["sites"], (2, width))
    check(basis["request"], (64,))
    sites = basis["sites"]
    if ((sites < 0).any() or (sites[0] * sites[1]).any() or
            not torch.allclose(sites.sum(1), sites.new_ones(2)) or
            not torch.isclose(basis["request"].norm(), sites.new_ones(()))):
        raise ValueError("Overlapping, incomplete or unnormalized detail basis")


def _cue(x):
    return torch.as_tensor(_ordered_bind(x.detach().cpu().numpy())).to(x)


@torch.no_grad()
def calibrate(rows, phase):
    """Infer synchronized sites from two crossed series of aligned vectors.

    Rows must be [condition A, condition B, phase + extension, 64].
    Fields are ordered by the training intervention, never by site number.
    """
    width = len(phase["rms"])
    if (rows.ndim != 4 or min(rows.shape[:2]) < 2 or rows.shape[2] <= width
            or rows.shape[3] != 64 or not rows.is_floating_point()
            or not torch.isfinite(rows).all() or (rows.norm(dim=-1) == 0).any()):
        raise ValueError("Expected complete crossed sensory observations")
    if (rows[:,:,width:] != rows[0,0,width:]).any():
        raise ValueError("Inconsistent request calibration")
    x = rows[:,:,:width]
    a = (x != x[:1]).any(dim=(0,1,3))
    b = (x != x[:,:1]).any(dim=(0,1,3))
    silent = (phase["rms"] == 0).to(x.device)
    sites = torch.stack((a & ~b & silent, b & ~a & silent)).float()
    basis = dict(sites=F.normalize(sites, p=1, dim=1), request=_cue(rows[0,0,width:]).float())
    validate_basis(basis, width)
    return basis


@torch.no_grad()
def stage(vectors, shift, basis):
    """Bind the aligned suffix by similarity, with exact zero for no extension."""
    width = basis["sites"].shape[1]
    result = vectors.new_zeros(3,64)
    if shift < 0 or len(vectors) <= shift + width:
        return result
    cue = _cue(vectors[shift+width:])
    similarity = cue @ basis["request"].to(cue)
    floor = basis.get("floor")
    if floor is not None:
        floor = floor.to(cue)
        similarity = (similarity-floor)/(1-floor)
    gain = similarity.clamp(0,1)
    fields = basis["sites"].to(vectors) @ F.normalize(vectors[shift:shift+width],dim=1)
    result[0] = cue
    result[1:] = F.normalize(fields,dim=1)
    return gain * result


@torch.no_grad()
def commit(pending, frames, *, pooling="mean"):
    """Coincidence requires actual zonal winner mass on the same tick.

    Pool its addresses modulo afferent width. Each address receives both
    pooled and local post activity, conserving a common sensory component.
    The caller has validated the raster of every winning zone.
    """
    check(pending, (3,64))
    mass = pending.new_zeros(64)
    for frame in frames:
        drive = frame.mesh_activity[0] * (frame.mesh_final_source[0] >= 0)
        mass.add_(drive.reshape(-1,64).sum(0).to(mass))
    if pooling not in ("mean","sum"):
        raise ValueError("Invalid shared event reference")
    shared = mass.sum() if pooling == "sum" else mass.mean()
    return pending.norm(dim=1,keepdim=True) * F.normalize(pending * (mass + shared),dim=1)


@torch.no_grad()
def read(features, trace, gate):
    check(trace, (3,64))
    check(gate, (129,3))
    gains = (design(features).to(features) @ gate.to(features)).clamp(0,1)
    return (trace.to(features) * gains[:,None]).flatten()


def fit_timing(features, labels, ridge):
    """Learn cue, object and time read windows from verified continuations."""
    from .partner_trace import fit_gate
    if labels.shape != (len(features),3) or labels.dtype != torch.bool or (labels.sum(1)>1).any():
        raise ValueError("Ambiguous temporal teaching evidence")
    return torch.stack([fit_gate(features, col, ridge) for col in labels.T],1).float()
