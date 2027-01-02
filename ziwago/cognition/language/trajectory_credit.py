"""Opt-in NKB5: differential native rank-one geometry and trajectory receipts.

No inference hook, durable answer store or alternate decoder. The caller must
obtain revision evidence from its existing factual authority, and physically
re-observe its own FIT trajectory before committing a native lesson.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from ziwago.cognition.language.phase_credit import EndogenousMargins, PHASES
from ziwago.memory.native_knowledge_core import ROLES
from ziwago.memory import native_knowledge_port as port


@dataclass(frozen=True)
class Trajectory:
    key: str             # opaque FIT-probe identity, never an answer lookup
    address: tuple       # directed source/context/role address
    proof: str           # factual source proof at observation
    anchors: tuple       # eventful native SelfAnchor sequence incl. EOS

    def __post_init__(self):
        if not self.key or len(self.address)!=7 or not self.proof or len(self.anchors)<3:
            raise ValueError('incomplete trajectory receipt')
        if [a.phase for a in self.anchors]!=['onset']+['continuation']*(len(self.anchors)-2)+['closure']:
            raise ValueError('trajectory must contain ordered content and closure')


@dataclass(frozen=True)
class RevisionEvidence:
    """Immutable receipt supplied by the existing source authority adapter.

    This is not a claim that a changed field entails any particular token.
    Validate the current memory AND the live RoleWindow source at use time.
    """
    address: tuple
    prior_proof: str
    current_proof: str
    carrier: str
    role: str
    groups: int
    delta: float

    def __post_init__(self):
        if (len(self.address)!=7 or not self.prior_proof or not self.current_proof or self.prior_proof==self.current_proof
            or not self.carrier or self.role not in ROLES or self.groups<2 or not math.isfinite(self.delta) or self.delta<=1e-8):
            raise ValueError('unqualified source revision')


def release_indices(trajectories, evidence, *, phase, live_role, live_address, live_carrier):
    """Only old, same-address continuation with bilateral role evidence.

    Onset/closure and every unrelated context always retain constraints.
    A proof receipt is not enough: both actual old and live role mass required.
    """
    if evidence is None or phase!='continuation' or evidence.address!=live_address or evidence.carrier!=live_carrier:
        return ()
    j=ROLES.index(evidence.role)
    if live_role.eligible[j]<=1e-10:return ()
    result=[];i=0
    for t in trajectories:
        for a in t.anchors:
            if (t.address==evidence.address and t.proof==evidence.prior_proof
                and a.phase=='continuation' and a.role_mass[j]>1e-10):result.append(i)
            i+=1
    return tuple(result)


def trajectory_gate(before,after,released=()):
    """Compare native causal sequences, not held correctness or fixed logits.

    Missing/early EOS or extra content cannot pass. A release only authorizes
    one continuation slot, not the onset/closure or other source. A changed
    continuation needs concordant independent probe receipts for that address.
    """
    rr=set(released);old={t.key:t for t in before};new={t.key:t for t in after}
    if len(old)!=len(before) or len(new)!=len(after) or not old or len(old)!=len(new):
        return dict(accepted=False,matched=0,total=len(old),changed=0,reason='missing_or_duplicate_trajectory')
    changed=[];matched=0
    for k,t in old.items():
        u=new.get(k)
        if u is None or u.address!=t.address or len(u.anchors)!=len(t.anchors):
            return dict(accepted=False,matched=matched,total=len(old),changed=len(changed),reason='trajectory_shape_or_address')
        for p,(a,b) in enumerate(zip(t.anchors,u.anchors)):
            if a.winner!=b.winner:
                if (k,p) not in rr or a.phase!='continuation' or b.phase!='continuation':
                    return dict(accepted=False,matched=matched,total=len(old),changed=len(changed),reason='unreleased_decision_changed')
                changed.append((t.address,p,b.winner))
        matched+=1
    # A new own winner cannot be installed on a single lucky physical read.
    for address,p,w in changed:
        peers=[u for u in new.values() if u.address==address]
        if len(peers)<2 or any(len(u.anchors)<=p or u.anchors[p].winner!=w for u in peers):
            return dict(accepted=False,matched=matched,total=len(old),changed=len(changed),reason='uncorroborated_replacement')
    return dict(accepted=True,matched=matched,total=len(old),changed=len(changed),reason='qualified')


class DifferentialMargins(EndogenousMargins):
    """Separate rowwise feasible slabs rather than one common alpha.

    For each protected native anchor, intersect all competitor inequalities
    into a scalar interval on a_i · z. Project in the small row-space with
    cyclic Dykstra iterations, then contract to a feasible point on the
    origin ray if needed. The orthogonal component is untouched. No full
    proposed projector or external target solver is constructed.
    """
    def __init__(self,owner,trajectories,*,evidence=None,live_address=None,live_carrier=None,scale=1.):
        self.trajectories=tuple(trajectories);self.evidence=evidence
        self.live_address=live_address;self.live_carrier=live_carrier;self.scale=float(scale)
        if not 0<self.scale<=1 or not math.isfinite(self.scale):raise ValueError('invalid native backoff')
        super().__init__(owner,[a for t in self.trajectories for a in t.anchors],capacity=24)
        self.slots=tuple((t.key,i) for t in self.trajectories for i in range(len(t.anchors)))
        self.released_slots=set()

    @torch.no_grad()
    def direction(self,W,x,e,gain,phase,role,*,sham=False):
        self._weights(W)
        if (sham or phase not in PHASES or x.shape!=(W.shape[0],) or e.shape!=(W.shape[1],)
            or not math.isfinite(gain) or gain<0 or not torch.isfinite(x).all() or not torch.isfinite(e).all()):
            raise ValueError('invalid differential write')
        # Never a source release from an unbound or foreign live port.
        valid=False
        if self.evidence is not None:
            s=port._SESSION.get()
            valid=s is not None and s.owner is self.owner and s.source.fingerprint==self.live_carrier
        released=release_indices(self.trajectories,self.evidence if valid else None,phase=phase,live_role=role,
                                 live_address=self.live_address,live_carrier=self.live_carrier)
        self.released_slots.update(self.slots[i] for i in released)
        xx=x.to(W.device,torch.float64)*self.scale;ed=e.to(W.device,torch.float64)
        p=self.basis@(self.basis.T@xx);free=xx-p;initial=p.clone()
        rows=self.X;norm2=rows.square().sum(1);before=[];floors=[];ratios=[];bounds=[]
        for i,a in enumerate(self.anchors):
            raw=(a.coordinate.to(W)@W).double();diff=raw[a.winner]-raw;diff[a.winner]=torch.inf
            cur=float(diff.min());before.append(cur)
            ratio=.80+.15*(a.phase==phase)+.04*(a.phase==phase)*self._overlap(a.role_mass,role.eligible)
            ratios.append(ratio);floor=min(cur,a.margin*ratio)-self.tolerance
            if i in released:
                floors.append(None);bounds.append((-math.inf,math.inf));continue
            floors.append(floor);de=gain*(ed[a.winner]-ed);slack=diff-floor
            pos=de>0;neg=de<0
            lo=float((-slack[pos]/de[pos]).max()) if bool(pos.any()) else -math.inf
            hi=float((slack[neg]/(-de[neg])).min()) if bool(neg.any()) else math.inf
            if lo>0 or hi<0:raise RuntimeError('origin not feasible')
            bounds.append((lo,hi))
        # Dykstra corrections are scalar multiples of their row. Bound work
        # at 32 sweeps; final radial repair guarantees all slabs, even when
        # nearly collinear anchors prevent fast convergence.
        corrections=torch.zeros(len(bounds),device=W.device,dtype=torch.float64);sweeps=0
        for sweep in range(32):
            old=p.clone()
            for i,(lo,hi) in enumerate(bounds):
                if i in released:continue
                q=p+corrections[i]*rows[i];dot=float(rows[i]@q);v=min(hi,max(lo,dot))
                c=(dot-v)/float(norm2[i]);p=q-c*rows[i];corrections[i]=c
            sweeps=sweep+1
            if float((p-old).norm())<1e-9:break
        radial=min(1.,float(initial.norm()/(p.norm()+1e-30)))
        for i,(lo,hi) in enumerate(bounds):
            d=float(rows[i]@p)
            if d>hi:radial=min(radial,hi/d)
            if d<lo:radial=min(radial,lo/d)
        p=p*max(0.,radial)*(1-1e-6);z=(free+p).to(x)
        # Check represented direction. Released rows have no protection floor;
        # use their predicted actual lower bound only for legacy writer audit.
        for i,a in enumerate(self.anchors):
            raw=(a.coordinate.to(W)@W).double();diff=raw[a.winner]-raw;diff[a.winner]=torch.inf
            pred=float((diff+gain*float(rows[i]@z.double())*(ed[a.winner]-ed)).min())
            if i in released:floors[i]=min(before[i],pred)-2*self.tolerance
            elif pred<floors[i]-self.tolerance:raise RuntimeError('represented slab constraint failed')
        return z,dict(alpha=float(p.norm()/(initial.norm()+1e-30)),phase=phase,phase_used=phase,ratios=ratios,floors=floors,
                      before=before,input_norm=float(x.norm()),direction_norm=float(z.norm()),residual_norm=float(free.norm()),
                      rank=self.basis.shape[1],differential=True,sweeps=sweeps,radial=radial,backoff=self.scale,
                      released=list(released),protected=len(bounds)-len(released),release_authority_live=valid)
