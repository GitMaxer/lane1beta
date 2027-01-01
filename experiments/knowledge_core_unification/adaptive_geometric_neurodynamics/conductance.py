"""AGN branch-local, sparse contact modulation with actual-event receipts.

An independent conductance overlay on native DendriticTree contacts. It never
changes DendriticTree.w_syn, masks, cascade, plateau, MESH or decoder. The
voltage/current source is an AGN correction, not the stock afferent. Explicit
observe/settle stages use actual delivered correction and measured somatic
residual, not the target token. The update is a local three-factor association,
not an exact gradient or a claim that the residual was caused by AGN.

This NumPy prototype is opt-in. The native bridge owns physical observations,
chemistry normalization and an independent physical delta cap.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
from operator import index
from weakref import WeakSet

import numpy as np


BRANCHES = 7
DIM = 64


def _integer(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer")
    try:
        return int(index(value))
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc


def _finite(value, name):
    v = float(value)
    if not np.isfinite(v):
        raise ValueError(f"{name} must be finite")
    return v


def _unit(value, name):
    v = _finite(value, name)
    if not 0 <= v <= 1:
        raise ValueError(f"{name} outside [0,1]")
    return v


def _frozen(value, dtype=None):
    a = np.ascontiguousarray(value, dtype=dtype)
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


def _array(value, name, *, dtype=np.float32):
    a = np.asarray(value)
    if a.dtype.kind not in "biuf" or not np.isfinite(a).all():
        raise ValueError(f"{name} must contain finite real values")
    a = np.asarray(a, dtype=dtype)
    if not np.isfinite(a).all():
        raise ValueError(f"{name} exceeds numeric range")
    return a


def _binary(value, name):
    a = np.asarray(value)
    if a.dtype.kind not in "biuf" or not np.all((a == 0) | (a == 1)):
        raise ValueError(f"{name} must be binary")
    return np.asarray(a, dtype=np.bool_)


def _sha_arrays(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.shape).encode("ascii"))
        h.update(a.dtype.str.encode("ascii"))
        h.update(a.tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class ChemistrySample:
    """Explicit normalized exposure-time observations, not synthetic rewards."""
    atp: float
    ado: float
    da: float = 0.5
    ach: float = 0.5
    f_mod: float = 1.0
    awake: bool = True
    learning: bool = True

    def __post_init__(self):
        for name in ("atp", "ado", "da", "ach"):
            object.__setattr__(self, name, _unit(getattr(self, name), name))
        f = _finite(self.f_mod, "f_mod")
        if f < 0:
            raise ValueError("f_mod must be nonnegative")
        object.__setattr__(self, "f_mod", f)
        if type(self.awake) is not bool or type(self.learning) is not bool:
            raise ValueError("awake/learning must be explicit booleans")

    def gate(self, *, min_atp=.2, max_ado=.9):
        """Conservative local chemical gate; not a native physiology model."""
        if (not self.awake or not self.learning or self.atp < min_atp
                or self.ado > max_ado or self.f_mod <= 0):
            return 0.0
        return float(self.atp * (1.0-self.ado) * (0.25+0.75*self.da)
                     * (0.5+0.5*self.ach) * min(1.0, self.f_mod))


@dataclass(frozen=True, eq=False)
class EventReceipt:
    """Immutable reduced statistics from actual paired physical event rows."""
    tick_id: int
    event_id: str
    parameter_version: int
    delivered_digest: str
    native_weights_digest: str
    observed_digest: str
    chemistry: ChemistrySample
    contact_eligibility: np.ndarray
    delivered_contacts: np.ndarray
    branch_participation: np.ndarray
    branch_residual: np.ndarray
    soma_abs_residual: float
    _owner: object = field(repr=False)

    @property
    def nbytes(self):
        return sum(a.nbytes for a in (self.contact_eligibility, self.delivered_contacts,
                                     self.branch_participation, self.branch_residual))


@dataclass(frozen=True)
class UpdateReceipt:
    accepted: bool
    status: str
    event_id: str
    tick_id: int
    changed_contacts: int
    changed_branches: tuple[int, ...]
    update_norm: float
    gate: float
    before_digest: str
    after_digest: str
    version_before: int
    version_after: int
    changed_groups: int = 0
    clipped_groups: int = 0
    protected_contacts: int = 0

    def __bool__(self):
        return self.accepted


@dataclass(frozen=True, eq=False)
class ConductanceSnapshot:
    grouping_digest: str
    parameters: np.ndarray
    protected: np.ndarray
    digest: str
    _owner: object = field(repr=False)


class AGDConductance:
    """Bounded adaptive scalar conductances on existing native contact edges.

    branch_mask is the actual one-of-seven topology, one contact per input
    coordinate. No dense trainable [7,64] copy is stored. The dense multiplier
    diagnostic is a temporary projection of at most 64 trainable scalars.

    Optional tie_planes shares the multiplier between real/imaginary
    coordinates only when both belong to the same native branch. This gives
    rotational covariance for those planes without inventing cross-branch
    contacts or silently changing the native contact topology.
    """

    def __init__(self, branch_mask, *, initial=1.0, max_contacts=4,
                 min_multiplier=.5, max_multiplier=1.5, max_step=.04,
                 trust_radius=.08, learning_rate=.25, min_atp=.2, max_ado=.9,
                 min_confidence=.8, max_delay=32, max_version_lag=8,
                 receipt_limit=64, tie_planes=False, protected=None,
                 eligibility_floor=1e-8):
        mask = _binary(branch_mask, "branch mask")
        if mask.shape != (BRANCHES, DIM) or not np.all(mask.sum(axis=0) == 1):
            raise ValueError("branch_mask must be one-of-seven [7,64] per input")
        self.branch_mask = _frozen(mask)
        b, d = np.nonzero(mask)
        self._branches = _frozen(b,np.int16)
        self._coords = _frozen(d,np.int16)
        self.contact_count = int(len(b))
        self.tie_planes = bool(tie_planes)
        groups = {}
        ids = []
        for i, (bi, di) in enumerate(zip(b,d)):
            key = (int(bi), int(di)//2) if self.tie_planes else (i,)
            ids.append(groups.setdefault(key, len(groups)))
        self._groups = _frozen(ids,np.int16)
        self.group_count = int(len(groups))
        sizes = np.bincount(self._groups, minlength=self.group_count)
        self._group_sizes = _frozen(sizes,np.int16)
        self.grouping_digest = _sha_arrays(self.branch_mask, self._groups)
        self.min_multiplier = _finite(min_multiplier,"minimum multiplier")
        self.max_multiplier = _finite(max_multiplier,"maximum multiplier")
        initial = _finite(initial,"initial")
        if not 0 < self.min_multiplier <= initial <= self.max_multiplier:
            raise ValueError("invalid multiplier bounds")
        if (self.max_multiplier > np.finfo(np.float32).max
                or np.float32(self.min_multiplier) == 0):
            raise ValueError("multiplier exceeds FP32 bounds")
        self._m = np.full(self.group_count,initial,dtype=np.float32)
        self._protected = np.zeros(self.group_count,dtype=bool)
        self.max_contacts = _integer(max_contacts,"max_contacts")
        self.max_delay = _integer(max_delay,"max_delay")
        self.max_version_lag = _integer(max_version_lag,"max_version_lag")
        self.receipt_limit = _integer(receipt_limit,"receipt_limit")
        if (not 0 <= self.max_contacts <= self.contact_count or self.max_delay < 0
                or self.max_version_lag < 0 or self.receipt_limit <= 0):
            raise ValueError("invalid sparse contact or receipt budget")
        self.max_step = _finite(max_step,"max_step")
        self.trust_radius = _finite(trust_radius,"trust_radius")
        self.learning_rate = _finite(learning_rate,"learning_rate")
        self.eligibility_floor = _finite(eligibility_floor,"eligibility_floor")
        if min(self.max_step,self.trust_radius,self.learning_rate,self.eligibility_floor) <= 0:
            raise ValueError("positive local trust parameters required")
        self.min_atp = _unit(min_atp,"min_atp")
        self.max_ado = _unit(max_ado,"max_ado")
        self.min_confidence = _unit(min_confidence,"min_confidence")
        self._owner=object()
        self._version=0
        self._last_tick=-1
        self._watermark=-1
        self._pending=OrderedDict()
        self._snapshots=WeakSet()
        if protected is not None:
            self.protect_contacts(protected)

    @property
    def parameters(self):
        return _frozen(self._m)

    @property
    def multipliers(self):
        out = np.zeros((BRANCHES,DIM),dtype=np.float32)
        out[self._branches,self._coords] = self._m[self._groups]
        return _frozen(out)

    @property
    def protected_mask(self):
        out=np.zeros((BRANCHES,DIM),dtype=bool)
        out[self._branches,self._coords]=self._protected[self._groups]
        return _frozen(out)

    @property
    def parameter_bytes(self):
        return int(self._m.nbytes)

    @property
    def state_bytes(self):
        """Persistent owned array bytes; excludes receipt/snapshot/metadata."""
        return sum(a.nbytes for a in (self._m,self._protected,self.branch_mask,
                                     self._branches,self._coords,self._groups,self._group_sizes))

    @property
    def receipt_bytes(self):
        return sum(r.nbytes for r in self._pending.values())

    @property
    def parameter_version(self):
        return self._version

    @property
    def digest(self):
        return _sha_arrays(self.branch_mask,self._groups,self._m,self._protected)

    def protect_contacts(self,mask):
        """Monotonic protection of explicit previously qualified contacts."""
        candidate=_binary(mask,"protection")
        if candidate.shape != self.branch_mask.shape or np.any(candidate & ~self.branch_mask):
            raise ValueError("protection cannot invent edges off the native mask")
        selected=candidate[self._branches,self._coords]
        g=np.unique(self._groups[selected])
        old=int(self._protected.sum())
        self._protected[g]=True
        if int(self._protected.sum()) != old:
            self._version+=1
        return int(self.protected_mask.sum())

    def snapshot(self):
        snap=ConductanceSnapshot(self.grouping_digest,_frozen(self._m),
                                 _frozen(self._protected),self.digest,self._owner)
        self._snapshots.add(snap)
        return snap

    def restore(self,snapshot):
        """Exact parameter/protection rollback, not a rewind of physical time."""
        if (not isinstance(snapshot,ConductanceSnapshot)
                or snapshot._owner is not self._owner or snapshot not in self._snapshots
                or snapshot.grouping_digest != self.grouping_digest):
            raise ValueError("unissued/foreign snapshot")
        expected=_sha_arrays(self.branch_mask,self._groups,snapshot.parameters,snapshot.protected)
        if expected != snapshot.digest:
            raise ValueError("corrupt snapshot")
        self._m=snapshot.parameters.copy()
        self._protected=snapshot.protected.copy()
        self._version+=1
        self._pending.clear()
        if self.digest != snapshot.digest:
            raise RuntimeError("conductance rollback mismatch")
        return self.digest

    def modulate(self,branch_values):
        """Return AGN-only contact modulation, never touching the stock input."""
        if hasattr(branch_values,"values") and not isinstance(branch_values,np.ndarray):
            branch_values=branch_values.values
        x=_array(branch_values,"branch values")
        if x.ndim not in (2,3) or x.shape[-2:] != (BRANCHES,DIM) or (x.ndim == 3 and not x.shape[0]):
            raise ValueError("expected [7,64] or [B,7,64] branch values")
        out=np.zeros_like(x)
        out[...,self._branches,self._coords]=(
            x[...,self._branches,self._coords]*self._m[self._groups])
        if not np.isfinite(out).all():
            raise ValueError("nonfinite modulated correction")
        return _frozen(out)

    def scatter(self,branch_values):
        """Combine disjoint contacts into the existing physical [64] source."""
        return _frozen(self.modulate(branch_values).sum(axis=-2))

    def drive(self,branch_values,native_weights):
        """Pre-cascade contact projection diagnostic (not a simulated tick)."""
        w=_array(native_weights,"native weights")
        if w.shape != self.branch_mask.shape:
            raise ValueError("native weights shape mismatch")
        x=self.modulate(branch_values)
        # Match contact projection; accumulate in FP64 for diagnostic stability.
        return _frozen(np.sum(x.astype(np.float64)*w,axis=-1),np.float32)

    def _expire(self,tick):
        while self._pending:
            _, first=next(iter(self._pending.items()))
            if tick-first.tick_id <= self.max_delay and len(self._pending)<=self.receipt_limit:
                break
            self._pending.popitem(last=False)

    def observe(self,tick_id,delivered_pre,native_weights,branch_activity,plateau,
                soma_spikes,predicted_soma,chemistry,*,remember=True):
        """Capture after actual event; delivered_pre is ALREADY modulated/capped.

        Row-wise local error uses actual soma minus its exposure-time native
        prediction, measured branch activity & plateau, and the same example's
        delivered contact delta times the original contact weight. All reductions
        preserve within-example pairing; no vocabulary, target or MESH signal.

        The caller must attest physical origin. We guard receipt identity and
        clock, not the provenance of arbitrary Python-supplied arrays.
        """
        tick=_integer(tick_id,"physical tick")
        if tick<0 or tick<=self._last_tick or tick<self._watermark:
            raise ValueError("physical exposure ticks must strictly increase")
        if not isinstance(chemistry,ChemistrySample):
            raise ValueError("exposure-time ChemistrySample required")
        act=_array(branch_activity,"branch activity")
        if act.ndim==2:
            act=act[None]
        if act.ndim!=3 or act.shape[-1]!=BRANCHES or min(act.shape)<=0:
            raise ValueError("branch activity must be [B,N,7]")
        if np.any(act<0):
            raise ValueError("native branch drive must be nonnegative")
        on=_binary(plateau,"plateau")
        if on.ndim==2:
            on=on[None]
        s=_binary(soma_spikes,"soma spikes")
        if s.ndim==1:
            s=s[None]
        pred=_array(predicted_soma,"predicted soma")
        if pred.ndim==1:
            pred=pred[None]
        if on.shape!=act.shape or s.shape!=act.shape[:2] or pred.shape!=s.shape:
            raise ValueError("actual branch and soma event rows do not align")
        if np.any((pred<0)|(pred>1)):
            raise ValueError("native somatic prediction must be in [0,1]")
        delivered=_array(delivered_pre,"delivered pre-correction")
        if delivered.ndim==2:
            delivered=np.broadcast_to(delivered,(act.shape[0],BRANCHES,DIM))
        if delivered.shape!=(act.shape[0],BRANCHES,DIM):
            raise ValueError("delivered correction must be [7,64] or [B,7,64]")
        if np.any(delivered[...,~self.branch_mask]!=0):
            raise ValueError("delivered correction includes nonexistent contacts")
        w=_array(native_weights,"exposure-time native weights")
        if w.shape!=self.branch_mask.shape:
            raise ValueError("native weights shape mismatch")
        # Actual branch participation and signed measured FEP residual.
        residual=s.astype(np.float64)-pred.astype(np.float64)
        branch_strength=np.tanh(act.astype(np.float64))
        participated=(act>0)|on
        density=np.where(participated,(.25+.75*on)*np.maximum(branch_strength,.1*on),0.)
        local=(residual[...,None]*density).mean(axis=1)  # [B,7]
        contacts=delivered[...,self._branches,self._coords].astype(np.float64)
        native=w[self._branches,self._coords].astype(np.float64)
        physical=contacts*native[None,:]
        # Bound local contributions without changing zero evidence into activity.
        # This is an associative local rule, not derivative of a globally capped
        # and potentially nonlinear native projection.
        if self.tie_planes:
            # For a complete paired plane, jointly rotate delivered x and
            # native w. Their dot product (before the saturating eligibility
            # function) is invariant. The entire plane is one contact group;
            # a coordinate that happens to be zero by phase is not a new
            # disconnected synapse. Split native planes remain singletons.
            joint=np.zeros((act.shape[0],self.group_count),np.float64)
            for i,g in enumerate(self._groups):
                joint[:,g]+=physical[:,i]
            physical=joint[:,self._groups]
        signed=np.tanh(physical)*local[:,self._branches]
        elig=signed.mean(axis=0)
        delivered_any=np.any((np.abs(physical)>self.eligibility_floor)
                             & np.any(participated,axis=1)[:,self._branches],axis=0)
        elig=np.where(delivered_any,elig,0.)
        if not np.isfinite(elig).all():
            raise ValueError("nonfinite local eligibility")
        delivered_digest=_sha_arrays(delivered)
        weights_digest=_sha_arrays(w)
        observed_digest=_sha_arrays(act,on,s,pred)
        event_id=hashlib.sha256((f"agd-event-v1:{tick}:{self._version}:"
                               +delivered_digest+weights_digest+observed_digest+
                               repr(chemistry)).encode("ascii")).hexdigest()
        receipt=EventReceipt(tick,event_id,self._version,delivered_digest,
                             weights_digest,observed_digest,chemistry,_frozen(elig,np.float32),
                             _frozen(delivered_any),_frozen(np.any(participated,axis=(0,1))),
                             _frozen(local.mean(axis=0),np.float32),
                             float(np.abs(residual).mean()),self._owner)
        self._last_tick=tick
        self._watermark=max(self._watermark,tick)
        if remember:
            self._pending[tick]=receipt
        self._expire(tick)
        return receipt

    def settle(self,receipt,*,current_tick,confirmed=True,local=True,confidence=1.0):
        """Consume one actual unexpired receipt under chemistry/trust protections."""
        tick=_integer(current_tick,"current physical tick")
        if tick < self._watermark:
            raise ValueError("settlement clock cannot move backwards")
        before=self.digest
        version=self._version
        event_id=getattr(receipt,"event_id","")
        exposure=getattr(receipt,"tick_id",-1)
        gate=0.0
        def result(status,accepted=False,changed=(),norm=0.0,groups=0,clipped=0):
            return UpdateReceipt(accepted,status,event_id,exposure,len(changed),
                                 tuple(int(x) for x in sorted(set(self._branches[list(changed)]))) if len(changed) else (),
                                 float(norm),float(gate),before,self.digest,version,self._version,
                                 int(groups),int(clipped),int(self.protected_mask.sum()))
        if (not isinstance(receipt,EventReceipt) or receipt._owner is not self._owner
                or self._pending.get(receipt.tick_id) is not receipt):
            return result("unissued_foreign_or_replayed")
        if tick < receipt.tick_id:
            return result("future_exposure")
        confidence=_unit(confidence,"confidence")
        self._watermark=max(self._watermark,tick)
        self._expire(tick)
        if tick-receipt.tick_id>self.max_delay:
            self._pending.pop(receipt.tick_id,None)
            return result("expired")
        if self._version-receipt.parameter_version>self.max_version_lag:
            self._pending.pop(receipt.tick_id,None)
            return result("stale_parameter_version")
        # Consume valid receipt even on a closed gate. Once actual evidence has
        # been adjudicated it must not be replayed later under better chemistry.
        self._pending.pop(receipt.tick_id,None)
        if not confirmed or not local or confidence<self.min_confidence:
            return result("unconfirmed_nonlocal_or_weak")
        gate=receipt.chemistry.gate(min_atp=self.min_atp,max_ado=self.max_ado)*confidence
        if gate<=0:
            return result("chemistry_closed")
        if self.max_contacts==0:
            return result("zero_contact_budget")
        e=receipt.contact_eligibility.astype(np.float64)
        group_e=np.bincount(self._groups,weights=e,minlength=self.group_count)/self._group_sizes
        # A tied group is a complete native same-branch plane with a single
        # joint exposure mark. Singleton contacts require their own delivery.
        active_count=np.bincount(self._groups,weights=receipt.delivered_contacts.astype(np.float64),
                                 minlength=self.group_count)
        eligible=(~self._protected)&(active_count==self._group_sizes)&(np.abs(group_e)>self.eligibility_floor)
        raw=np.clip(self.learning_rate*gate*group_e,-self.max_step,self.max_step)
        raw=np.where(eligible,raw,0.)
        clipped_target=np.clip(self._m.astype(np.float64)+raw,self.min_multiplier,self.max_multiplier)
        delta=clipped_target-self._m.astype(np.float64)
        selected=[]
        budget=self.max_contacts
        for g in np.lexsort((np.arange(self.group_count),-np.abs(delta))):
            if abs(delta[g])<=self.eligibility_floor:
                continue
            cost=int(self._group_sizes[g])
            if cost<=budget:
                selected.append(int(g));budget-=cost
            if budget==0:
                break
        if not selected:
            return result("no_local_unprotected_eligibility")
        proposed=np.zeros_like(delta)
        proposed[selected]=delta[selected]
        contact_norm=float(np.linalg.norm(proposed[self._groups]))
        if contact_norm>self.trust_radius:
            proposed *= self.trust_radius/contact_norm
        candidate=(self._m.astype(np.float64)+proposed).astype(np.float32)
        actual=candidate.astype(np.float64)-self._m.astype(np.float64)
        changed=tuple(int(i) for i in np.flatnonzero(actual[self._groups]!=0.0))
        changed_groups=int(np.count_nonzero(actual))
        if not changed:
            return result("below_fp32_resolution")
        norm=float(np.linalg.norm(actual[self._groups]))
        # Validate all constraints before mutation.
        tol=8*np.finfo(np.float32).eps*max(1.,self.max_multiplier)
        if (not np.isfinite(candidate).all()
                or np.any(candidate<self.min_multiplier-tol) or np.any(candidate>self.max_multiplier+tol)
                or len(changed)>self.max_contacts or norm>self.trust_radius+tol
                or np.max(np.abs(actual))>self.max_step+tol
                or np.any(actual[self._protected]!=0.)):
            raise RuntimeError("candidate violates AGD contact invariant")
        clipped=sum(abs(raw[g]-delta[g])>1e-12 for g in selected)
        self._m=candidate
        self._version+=1
        return result("accepted",True,changed,norm,changed_groups,clipped)
