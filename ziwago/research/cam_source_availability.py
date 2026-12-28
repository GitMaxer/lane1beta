"""Experimental, owner-scoped availability cue before the physical mesh.

The only varying bit is whether an actual positive scoped episodic continuation
contributed a nonzero cue. It is not a truth/confidence certificate. No target,
token embedding, answer label, or vocabulary column enters this transform.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F

_SCOPE = ContextVar("cam_source_availability", default=None)


@dataclass(frozen=True)
class AvailabilityPolicy:
    mode: str = "native"
    gain: float = 0.
    def __post_init__(self):
        if (self.mode not in ("native", "signed", "constant", "inverted")
                or type(self.gain) not in (int, float)
                or not math.isfinite(self.gain) or not 0 <= self.gain <= 1
                or (self.mode == "native" and self.gain != 0)):
            raise ValueError("Bounded source availability policy required")


def availability_cue(mesh, supported, policy):
    """Fixed label-independent tangent; exact native identity at zero gain."""
    if (type(policy) is not AvailabilityPolicy or type(supported) is not bool
            or type(mesh) is not torch.Tensor or mesh.ndim != 1
            or not mesh.is_floating_point() or not bool(torch.isfinite(mesh).all())
            or len(mesh) < 2):
        raise ValueError("Exact finite mesh and measured support required")
    if policy.mode == "native" or policy.gain == 0:
        return mesh
    if float(mesh.norm()) <= 1e-8:
        return mesh
    n = F.normalize(mesh, dim=0)
    # Private local generator: no owner/global randomness is advanced.
    gen = torch.Generator(device="cpu").manual_seed(1962026)
    carrier = torch.randn(len(n), generator=gen, dtype=torch.float32).to(n)
    tangent = carrier - torch.dot(carrier, n) * n
    if float(tangent.norm()) <= 1e-8:
        return mesh
    sign = 1 if supported or policy.mode == "constant" else -1
    if policy.mode == "inverted":
        sign = -sign
    return F.normalize(n + sign * policy.gain * F.normalize(tangent, dim=0), dim=0)


@contextmanager
def source_availability_trial(core, policy, *, disposable=False):
    if (type(policy) is not AvailabilityPolicy or disposable is not True
            or _SCOPE.get() is not None or not core._evaluation_depth or core.learning_enabled):
        raise ValueError("Exact disposable read-only availability receiver required")
    from .cam_dht_version import _SCOPE as version_scope
    bound = version_scope.get()
    if bound is None or bound["dht"] is not core.life.hippo.episodic.vsa_dht:
        raise ValueError("Authenticated resident version scope required")
    rows = []
    token = _SCOPE.set((core, policy, bound, rows))
    try:
        yield rows
    finally:
        _SCOPE.reset(token)


def transport_availability(core, mesh, *, position, episodic, provenance,
                           cortical_learning, include_auxiliary_heads):
    scope = _SCOPE.get()
    if scope is None or scope[0] is not core:
        return mesh
    from .cam_dht_version import _SCOPE as version_scope
    from ziwago.organism.trainer_handoff import data_sha256
    _, policy, bound, rows = scope
    if (version_scope.get() is not bound or not core._evaluation_depth or core.learning_enabled
            or cortical_learning is not False or include_auxiliary_heads is not False
            or len(rows) >= 128):
        raise RuntimeError("Availability cue requires exact read-only versioned scope")
    ids = list(provenance["mesh_source_episode_ids"])
    norm = float(episodic.norm())
    if not set(ids) <= bound["allowed"] or not math.isfinite(norm):
        raise RuntimeError("Unverified episodic source")
    supported = bool(ids and norm > 1e-8)
    result = availability_cue(mesh, supported, policy) if position == 0 else mesh
    rows.append(dict(position=position, source_ids=ids, episodic_norm=norm,
                     supported=supported, mode=policy.mode, gain=policy.gain,
                     before=data_sha256(mesh), after=data_sha256(result),
                     displacement=float((result-mesh).norm())))
    return result
