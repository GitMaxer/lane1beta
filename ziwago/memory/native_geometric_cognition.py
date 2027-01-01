"""NKB-3: reversible transient context chart and replaceable geometry port.

No persistent knowledge store, vocabulary, answer target, second decoder or
adaptive synaptic implementation. Canonical h and activation remain separate.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Protocol, ContextManager
import numpy as np
from .native_knowledge_core import ROLES, PAIRS, frozen, digest, HarmonicCode, number
from .native_knowledge_coordinates import CoordinateView, LocalOrientation, plan_role_read
from .native_role_resonance import role_session


class GeometricKnowledgePort(Protocol):
    """Boundary for HKB Ultimate. Leases and activation must be authority-owned."""
    def validate(self, lease): ...
    def plan(self, lease, activation): ...
    def adapt(self, lease, energy, recurrent, chemistry, role_demand, *, max_budget, coverage=1.): ...
    def evidence(self, lease, observed, activation): ...
    def interaction(self, lease, activation): ...
    def open(self, lease, **options) -> ContextManager: ...


@dataclass(frozen=True,eq=False)
class RelationalEvidence:
    source: str
    observed: str
    role_alignment: tuple
    pair_alignment: tuple
    deferred: tuple
    operator_calls: int


@dataclass(frozen=True,eq=False)
class ActivationChoice:
    activation: object
    role_plan: object
    requested_mass: float
    covered_mass: float
    budget: int
    unresolved: tuple
    planning_calls: int


@dataclass(frozen=True, eq=False)
class InteractionRead:
    pair_index: int
    roles: tuple
    addresses: tuple
    source: str
    sketch: np.ndarray
    zones: tuple
    weights: tuple
    metabolic_energy: tuple
    lineage: str
    bank_revision: int
    context_epoch: int
    physical_delivery: bool = False  # a plan is never a tick receipt


class NKB2GeometryPort:
    """Adapter over existing authoritative NKB1 + NKB2. No duplicate pages."""
    def __init__(self, owner, bank, view):
        view._guard(owner, bank)
        self.owner,self.bank,self.view=owner,bank,view

    def validate(self, lease):
        return self.view.validate(lease,owner=self.owner,bank=self.bank)

    def plan(self, lease, activation):
        self.validate(lease)
        return plan_role_read(self.view,lease,activation)

    def adapt(self,lease,energy,recurrent,chemistry,role_demand,*,max_budget,coverage=1.):
        """Read-only role-demand budget choice; use only authoritative ZAP.

        Select the smallest prefix of the actual active ranking satisfying
        the requested type mass. Never force a dormant/high-demand zone and
        never modify h or manufacture an Activation. The physical Window
        recomputes physiology with this budget; its receipt is authoritative.
        """
        h=self.validate(lease)
        if set(role_demand)!=set(ROLES) or type(max_budget) is not int or not 1<=max_budget<=self.bank.zones:
            raise ValueError('typed demand and bounded budget required')
        weights={r:number(role_demand[r]) for r in ROLES};total=sum(weights.values())
        if total<=0:raise ValueError('empty type demand')
        coverage=number(coverage,0,1)
        full=self.bank.plan(h,energy,recurrent,chemistry,max_budget)
        fp=self.plan(lease,full)
        zones={r.address.role:r.zone for r in fp.routes}
        chosen=max_budget
        for k in range(1,len(full.zones)+1):
            mass=sum(weights[r] for r,z in zones.items() if z in full.zones[:k])
            if mass+1e-12>=total*coverage:
                chosen=k;break
        activation=full if chosen==max_budget else self.bank.plan(h,energy,recurrent,chemistry,chosen)
        p=self.plan(lease,activation);present={r.address.role for r in p.routes}
        if activation.zones!=full.zones[:chosen]:raise RuntimeError('ZAP ranking changed during choice')
        return ActivationChoice(activation,p,total,sum(weights[r] for r in present),chosen,
                                tuple(r for r in ROLES if weights[r]>0 and r not in present),1+int(chosen!=max_budget))

    def interaction(self, lease, activation):
        h=self.validate(lease);p=self.plan(lease,activation)
        routes={r.address.role:r for r in p.routes}
        before=self.bank.fingerprint();out=[]
        for k in p.interaction_indices:
            i,j=PAIRS[k];a,b=ROLES[i],ROLES[j]
            # Only selected pair computations, no full outer product or
            # fabricated resonance score. Cross-zone provenance remains.
            v=self.bank.operator.pair(h.fields[i],h.fields[j],k)
            out.append(InteractionRead(k,(a,b),(lease.addresses[i],lease.addresses[j]),
                         h.fingerprint,frozen(v),(routes[a].zone,routes[b].zone),
                         (routes[a].lane.weight,routes[b].lane.weight),
                         (activation.energy[routes[a].zone],activation.energy[routes[b].zone]),
                         lease.lineage,lease.bank_revision,lease.context_epoch))
        self.validate(lease)
        if self.bank.fingerprint()!=before:raise RuntimeError('interaction mutated memory')
        return tuple(out)

    def evidence(self,lease,observed,activation):
        """Independent signed constraints per role and active interaction.

        No single nearest-vector score or factual promotion. Unknown/dormant
        roles remain absent. The observed h must already be a typed input;
        this does not assert autonomously acquired type labels.
        """
        h=self.validate(lease)
        if not isinstance(observed,HarmonicCode) or observed.layout!=h.layout:
            raise ValueError('compatible typed observation required')
        plan=self.plan(lease,activation);before=self.bank.fingerprint()
        roles=tuple((r.address.role,float(np.clip(h.fields[ROLES.index(r.address.role)].astype(float)@observed.fields[ROLES.index(r.address.role)].astype(float),-1,1))) for r in plan.routes)
        pairs=[]
        for x in self.interaction(lease,activation):
            i,j=PAIRS[x.pair_index];y=self.bank.operator.pair(observed.fields[i],observed.fields[j],x.pair_index).astype(float);z=x.sketch.astype(float)
            n=float(np.linalg.norm(y)*np.linalg.norm(z))
            pairs.append((x.roles,None if n<=1e-12 else float(np.clip(y@z/n,-1,1))))
        if self.bank.fingerprint()!=before:raise RuntimeError('evidence changed HKB')
        return RelationalEvidence(h.fingerprint,observed.fingerprint,roles,tuple(pairs),tuple(a.role for a in plan.deferred),2*len(pairs))

    def open(self,lease,**options):
        self.validate(lease)
        return role_session(self.owner,self.bank,view=self.view,lease=lease,**options)


@dataclass(frozen=True,eq=False)
class LocalPoint:
    lineage: str
    context_sha: str
    orientation_sha: str
    object_sha: str
    coordinate: np.ndarray
    orthogonal_residual: np.ndarray


class ContextMiniMap:
    """A temporary affine orthonormal chart of a FIT-only oriented subspace.

    The complementary residual is necessary for lossless back projection;
    it is a transient query coordinate, not a second store or compression
    claim. Relation and context fields remain in the canonical lease.
    """
    def __init__(self, view, orientation):
        if not isinstance(view,CoordinateView) or not isinstance(orientation,LocalOrientation):
            raise TypeError('live coordinate authority and orientation required')
        self.view,self.orientation=view,orientation
        self._check()
        ex=orientation.examples
        # The learned right singular basis is orthonormal; check rather than
        # silently fix a forged or numerically broken map.
        b=np.asarray(orientation.object_basis,dtype=np.float64)
        if b.ndim!=2 or not np.allclose(b@b.T,np.eye(len(b)),atol=2e-6,rtol=0):
            raise ValueError('nonorthogonal trained frame')
        self._basis=frozen(b)
        origin=np.mean(np.stack([view._field(e.origin,'object') for e in ex]).astype(float),axis=0)
        self._origin=np.frombuffer(np.ascontiguousarray(origin,dtype="<f8").tobytes(),dtype="<f8")

    def _check(self):
        e=self.orientation.examples[0]
        self.view.orientation_score(self.orientation,e.origin,e.destination,e.relation,e.context)

    def _lease(self,lease):
        self._check();h=self.view.validate(lease)
        if lease.addresses[2]!=self.orientation.context:
            raise ValueError('context mismatch; no cross-context extrapolation')
        return h

    def project(self,lease):
        h=self._lease(lease);x=h.fields[0].astype(float)-self._origin
        b=self._basis.astype(float);u=x@b.T
        r=h.fields[0].astype(float)-(self._origin+u@b)
        # double precision residual to preserve roundtrip, no quantization
        u=np.frombuffer(np.ascontiguousarray(u,dtype='<f8').tobytes(),dtype='<f8')
        r=np.frombuffer(np.ascontiguousarray(r,dtype='<f8').tobytes(),dtype='<f8')
        return LocalPoint(lease.lineage,lease.addresses[2].field_sha,self.orientation.operator_sha,
                          digest(h.fields[0]),u,r)

    def back_project(self,lease,point):
        h=self._lease(lease)
        if (not isinstance(point,LocalPoint) or point.lineage!=lease.lineage
            or point.context_sha!=lease.addresses[2].field_sha
            or point.orientation_sha!=self.orientation.operator_sha
            or point.object_sha!=digest(h.fields[0])):
            raise ValueError('foreign or stale context point')
        b=self._basis.astype(float)
        # Revalidate derived point to prevent altered local coordinates or
        # residuals silently authorizing a different canonical fact.
        expected=self.project(lease)
        if not np.array_equal(expected.coordinate,point.coordinate) or not np.array_equal(expected.orthogonal_residual,point.orthogonal_residual):
            raise ValueError('altered context point')
        x=frozen(self._origin+point.coordinate@b+point.orthogonal_residual)
        if digest(x)!=point.object_sha:raise ValueError('nonexact canonical roundtrip')
        return HarmonicCode(h.layout,(x,*h.fields[1:]))

    def navigate(self,origin,relation,context,**options):
        self._check()
        return self.view.navigate(self.orientation,origin,relation,context,**options)


def blue_readout(bridge, admission, prefix, **options):
    """Direct handoff to Blue's own role_prefix_bridge.observe function.

    This module never constructs physical receipts from hashes. Caller must
    supply Blue's actual RoleAdmission/PrefixReceipt with full basal bytes.
    A diagnostic bridge must not invent a native action.
    """
    result=bridge(admission,prefix,**options)
    if not isinstance(result,dict) or not isinstance(result.get('native_utility_qualified'),bool):
        raise ValueError('unrecognized physical readout contract')
    if not result['native_utility_qualified'] and result.get('action') is not None:
        raise ValueError('unqualified adaptive action')
    return result
