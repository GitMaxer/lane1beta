"""Experimental, owner-scoped availability cue before the physical mesh.

Binary modes vary by an actual positive scoped episodic continuation; optional
factorized modes also use authenticated scope and physical gate receipts.
These are not truth/confidence certificates. No target,
token embedding, answer label, or vocabulary column enters this transform.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F
from .cam_scope_lease import scoped_state,require_live_scope

_SCOPE = ContextVar("cam_source_availability", default=None)


@dataclass(frozen=True)
class AvailabilityPolicy:
    mode: str = "native"
    gain: float = 0.
    def __post_init__(self):
        if (self.mode not in ("native", "signed", "constant", "inverted", "epistemic", "epistemic_permuted", "epistemic_simplex", "epistemic_simplex_permuted", "epistemic_split", "epistemic_split_permuted","epistemic_split_source","epistemic_simplex_source")
                or type(self.gain) not in (int, float)
                or not math.isfinite(self.gain) or not 0 <= self.gain <= 1
                or (self.mode == "native" and self.gain != 0)):
            raise ValueError("Bounded source availability policy required")


def availability_cue(mesh, supported, policy):
    """Fixed label-independent tangent; exact native identity at zero gain."""
    if (type(policy) is not AvailabilityPolicy or type(supported) is not bool
            or type(mesh) is not torch.Tensor or mesh.ndim != 1
            or not mesh.is_floating_point() or not bool(torch.isfinite(mesh).all())
            or len(mesh) < 2 or policy.mode in ("epistemic","epistemic_permuted","epistemic_simplex","epistemic_simplex_permuted", "epistemic_split", "epistemic_split_permuted","epistemic_split_source","epistemic_simplex_source")):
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


def source_residual_cue(mesh,episodic,gain):
    """Bounded actual positive source contrast, before mesh and state carrier.

    Only used after verified consumed source receipt by explicit policy. No
    output logits, target, embedding lookup or new source. Do not normalize
    the residual (small novelty remains small).
    """
    if (type(mesh) is not torch.Tensor or type(episodic) is not torch.Tensor or mesh.ndim!=1
            or mesh.shape!=episodic.shape or mesh.dtype!=episodic.dtype or mesh.device!=episodic.device
            or not mesh.is_floating_point() or not bool(torch.isfinite(mesh).all() and torch.isfinite(episodic).all())
            or type(gain) not in (int,float) or not math.isfinite(gain) or not 0<=gain<=1):
        raise ValueError("Exact bounded actual source residual cue")
    if gain==0 or float(mesh.norm())<=1e-8 or float(episodic.norm())<=1e-8:
        return mesh,dict(source_residual_status="degenerate")
    m=F.normalize(mesh,dim=0);e=F.normalize(episodic,dim=0)
    before=torch.dot(m,e);u=e-before*m;rn=float(u.norm())
    if rn<=1e-8:return mesh,dict(source_residual_status="degenerate")
    strength=.5*gain;out=F.normalize(m+strength*u,dim=0)
    return out,dict(source_residual_status="applied",source_residual_norm=rn,source_residual_gain=strength,
                    source_alignment_before=float(before),source_alignment_after=float(torch.dot(out,e)),
                    source_residual_displacement=float((out-m).norm()))

def source_epistemic_split_cue(mesh,episodic,state,gain):
    """Atomic positive source contrast and fixed state split.

    If the split cannot prove its geometry, roll back source contrast too;
    the combined opt-in arm must not silently become a source-only arm.
    """
    from .cam_epistemic_state import epistemic_split_cue
    prepared,source_receipt=source_residual_cue(mesh,episodic,gain)
    result,split_receipt=epistemic_split_cue(prepared,state,gain)
    if split_receipt["split_status"]!="split" and source_receipt["source_residual_status"]=="applied":
        result=mesh
        source_receipt["source_residual_status"]="reverted_split_fallback"
    return result,dict(**split_receipt,**source_receipt)


def source_epistemic_simplex_cue(mesh,episodic,state,gain):
    """Same actual source contrast as split+source, existing tangent carrier.

    Distinguishes the content intervention from the fixed-subspace geometry.
    If the tangent declines its input, rollback the residual atomically rather
    than silently changing the intervention into a source-only mode.
    """
    from .cam_epistemic_state import epistemic_cue
    prepared,source_receipt=source_residual_cue(mesh,episodic,gain)
    result=epistemic_cue(prepared,state,gain,geometry="simplex")
    tangent_status="tangent" if result is not prepared else "native_fallback"
    if result is prepared and source_receipt["source_residual_status"]=="applied":
        result=mesh
        source_receipt["source_residual_status"]="reverted_tangent_fallback"
    return result,dict(tangent_status=tangent_status,**source_receipt)


@contextmanager
def source_availability_trial(core, policy, *, disposable=False, observe_states=False):
    if (type(policy) is not AvailabilityPolicy or disposable is not True
            or _SCOPE.get() is not None or not core._evaluation_depth or core.learning_enabled
            or type(observe_states) is not bool):
        raise ValueError("Exact disposable read-only availability receiver required")
    from .cam_dht_version import _SCOPE as version_scope
    bound = require_live_scope(version_scope.get())
    if bound is None or bound["dht"] is not core.life.hippo.episodic.vsa_dht:
        raise ValueError("Authenticated resident version scope required")
    rows = []
    baseline = None
    if observe_states or policy.mode in ("epistemic","epistemic_permuted","epistemic_simplex","epistemic_simplex_permuted", "epistemic_split", "epistemic_split_permuted","epistemic_split_source","epistemic_simplex_source"):
        if bound.get("scope_status") not in ("known","known_not_resident","conflict","unknown"):
            raise ValueError("Single-key authenticated resolution required")
        hippo=core.life.hippo
        baseline=(hippo.tick_n,hippo.theta_gate_blocks)
    with scoped_state(_SCOPE,dict(core=core,policy=policy,bound=bound,rows=rows,baseline=baseline)):
        yield rows


def transport_availability(core, mesh, *, position, episodic, provenance,
                           cortical_learning, include_auxiliary_heads):
    scope = require_live_scope(_SCOPE.get())
    if scope is None or scope["core"] is not core:
        return mesh
    from .cam_dht_version import _SCOPE as version_scope
    from ziwago.organism.trainer_handoff import data_sha256
    policy,bound,rows,baseline=(scope[k] for k in ("policy","bound","rows","baseline"))
    if (require_live_scope(version_scope.get()) is not bound or not core._evaluation_depth or core.learning_enabled
            or cortical_learning is not False or include_auxiliary_heads is not False
            or len(rows) >= 128):
        raise RuntimeError("Availability cue requires exact read-only versioned scope")
    ids = list(provenance["mesh_source_episode_ids"])
    norm = float(episodic.norm())
    if not set(ids) <= bound["allowed"] or not math.isfinite(norm):
        raise RuntimeError("Unverified episodic source")
    supported = bool(ids and norm > 1e-8)
    state_receipt = {}
    if baseline is not None:
        from .cam_epistemic_state import classify_state, epistemic_cue
        hippo=core.life.hippo
        elapsed=hippo.tick_n-baseline[0]
        blocks=hippo.theta_gate_blocks-baseline[1]
        attempts=elapsed-blocks
        state=classify_state(bound["scope_status"],bool(bound["allowed"]),supported,elapsed,blocks)
        direct=[r for r in bound["rows"] if "actual_ids" in r]
        state_receipt=dict(state=state,scope_status=bound["scope_status"],elapsed_hippo_ticks=elapsed,
                           blocked_hippo_ticks=blocks,gate_attempts=attempts,
                           actual_direct_calls_at_cue=len(direct),
                           actual_inspected_at_cue=sum(r["actual_inspected_records"] for r in direct))
    split_receipt={}
    if policy.mode in ("epistemic_split","epistemic_split_permuted","epistemic_split_source"):
        from .cam_epistemic_state import epistemic_split_cue
        if position==0 and policy.mode=="epistemic_split_source" and supported and policy.gain>0:
            result,split_receipt=source_epistemic_split_cue(mesh,episodic,state,policy.gain)
        else:
            if position==0:result,split_receipt=epistemic_split_cue(mesh,state,policy.gain,permuted=policy.mode.endswith("_permuted"))
            else:result=mesh;split_receipt=dict(split_status="later_position_native")
            if policy.mode=="epistemic_split_source":
                split_receipt["source_residual_status"]="absent_or_later"
    elif policy.mode=="epistemic_simplex_source":
        if position==0 and supported and policy.gain>0:
            result,split_receipt=source_epistemic_simplex_cue(mesh,episodic,state,policy.gain)
        elif position==0:
            result=epistemic_cue(mesh,state,policy.gain,geometry="simplex")
            split_receipt=dict(tangent_status="tangent" if result is not mesh else "native_fallback",
                               source_residual_status="absent_or_later")
        else:
            result=mesh
            split_receipt=dict(tangent_status="later_position_native",source_residual_status="absent_or_later")
    elif policy.mode in ("epistemic","epistemic_permuted","epistemic_simplex","epistemic_simplex_permuted"):
        result=epistemic_cue(mesh,state,policy.gain,permuted=policy.mode.endswith("_permuted"),
                            geometry="simplex" if "simplex" in policy.mode else "factor") if position==0 else mesh
    else:
        result = availability_cue(mesh, supported, policy) if position == 0 else mesh
    rows.append(dict(**state_receipt,**split_receipt,position=position, source_ids=ids, episodic_norm=norm,
                     supported=supported, mode=policy.mode, gain=policy.gain,
                     before=data_sha256(mesh), after=data_sha256(result),
                     displacement=float((result-mesh).norm())))
    return result
