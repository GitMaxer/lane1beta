"""Bounded, reject-only adaptive consolidation policy for native learning gains.

No dependency on Flat, torch, prompts or targets except actual role receipts.
The ladder is fixed before training. Each trial starts from the same owner;
a smaller positive gain is a new physical lesson, not edited weights or credit.
"""
from __future__ import annotations
from dataclasses import dataclass
import math

from tools.probes.frontier_causal_stability import Observation, Drift, Admission
from tools.probes.frontier_address_admission import Release

FACTORS = (1.0, 0.5, 0.25)
NATIVE_MAX = 2.2


def _finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def _factor(x):
    return _finite(x) and x in FACTORS


def scale_gain(native: float, factor: float) -> float:
    """Never raise the native physiology gate, including its zero boundary."""
    if not _factor(factor) or not _finite(native) or not 0 <= native <= NATIVE_MAX:
        raise ValueError("unqualified native gain or ladder factor")
    return float(native * factor)


@dataclass(frozen=True)
class RoleGain:
    position: int
    target: int
    native: float
    applied: float
    received: float


def verify_gain_trace(factor, targets, roles, batch_gain, reward):
    """Verify native gain -> actual SLL call -> actual dendritic batch input.

    This is transmission evidence, *not* physical credit. Zero/aborted or
    incomplete paths are not eligible, and quantization/nonlinear writer
    behavior is not inferred from a ratio of gain inputs.
    """
    if (not _factor(factor) or not isinstance(targets, tuple) or len(targets)!=2
            or any(type(t) is not int or t<0 for t in targets) or targets[0]==targets[1]
            or not isinstance(roles, tuple) or len(roles)!=2
            or not all(isinstance(r,RoleGain) for r in roles)
            or not _finite(batch_gain) or not _finite(reward) or reward<=0):
        return False
    for pos,r in enumerate(roles):
        if (type(r.position) is not int or r.position!=pos or type(r.target) is not int
                or r.target!=targets[pos] or not all(_finite(x) for x in (r.native,r.applied,r.received))
                or not 0<r.native<=NATIVE_MAX or not 0<r.applied<=r.native
                or not math.isclose(r.applied,scale_gain(r.native,factor),rel_tol=0,abs_tol=1e-12)
                or not math.isclose(r.applied,r.received,rel_tol=0,abs_tol=1e-12)):
            return False
    expected=min(r.applied for r in roles)*reward
    return math.isclose(batch_gain,expected,rel_tol=1e-12,abs_tol=1e-12)


def combine_old(panels: tuple[Observation,...]) -> Observation:
    """Conjoin independent fixed train anchors; never average away a breach."""
    if not isinstance(panels,tuple) or not 1<=len(panels)<=3 or any(not isinstance(p,Observation) for p in panels):
        raise ValueError("invalid fixed anchor panel")
    scope=panels[0].read_scope
    if any(p.read_scope!=scope for p in panels):
        raise ValueError("different read scopes")
    unavailable=[p.reason for p in panels if not p.eventful]
    if unavailable:
        return Observation((),False,scope,";".join(unavailable))
    return Observation(tuple(r for p in panels for r in p.rows),True,scope)


@dataclass(frozen=True)
class TrialDecision:
    factor: float
    qualified: bool
    reasons: tuple[str,...]


def judge(factor, *, gain_trace_verified, release: Release, restored, quarantine: Admission, released: Admission):
    """A release + complete gain receipt; no state commit is authorized here."""
    if not _factor(factor):
        raise ValueError("invalid factor")
    reasons=[]
    if restored is not True:
        reasons.append("origin_not_restored")
    if gain_trace_verified is not True:
        reasons.append("native_gain_path_unverified")
    for tag,a in (("quarantine",quarantine),("release",released)):
        if (not isinstance(a,Admission) or not a.accepted or a.reasons
                or not isinstance(a.old,Drift) or a.old.available is not True
                or not _finite(a.old.ratio) or not 0<=a.old.ratio<=1
                or not _finite(a.new_gain) or a.new_gain<1e-6):
            reasons.append(tag+"_endpoint_rejected")
    if not isinstance(release,Release) or not release.authorized or release.reasons:
        reasons.append("address_release_rejected")
    return TrialDecision(factor,not reasons,tuple(reasons))


def next_factor(history: tuple[TrialDecision,...]) -> float | None:
    """Largest-first bounded backoff; stop on qualification or exhaustion.

    Missing evidence is rejection, not a surrogate measurement. No binary
    search/monotonicity assumption. A failed rollback is a hard stop, and
    later candidates after a passed/failed-origin trial are protocol errors.
    """
    if not isinstance(history,tuple) or len(history)>len(FACTORS):
        raise ValueError("invalid history")
    for i,r in enumerate(history):
        if (not isinstance(r,TrialDecision) or r.factor!=FACTORS[i]
                or type(r.qualified) is not bool or not isinstance(r.reasons,tuple)
                or any(not isinstance(x,str) or not x for x in r.reasons)
                or r.qualified!= (not r.reasons)):
            raise ValueError("invalid or noncontiguous history")
        if (r.qualified or "origin_not_restored" in r.reasons) and i!=len(history)-1:
            raise ValueError("trial after terminal decision")
    if history and (history[-1].qualified or "origin_not_restored" in history[-1].reasons):
        return None
    return FACTORS[len(history)] if len(history)<len(FACTORS) else None
