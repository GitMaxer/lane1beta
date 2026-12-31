"""Wave49 causal context lifecycle and adaptive exact engram storage.

Bounded directional atoms, positive-cone mixture witnesses from observed
confirmed atoms, optional prior teacher-consistency qualification for a
genuine composite, and generation-tagged reversible quarantine. No task IDs,
environment labels, future rewards or evaluation labels enter this code.
"""
from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import math
import numpy as np
from contextual_engrams import FALLBACK, RowEngrams, StoreReceipt, _unit


@dataclass(frozen=True)
class LifePolicy:
    slots: int=2
    atoms: int=8
    confirm: int=2
    candidate_ttl: int=24
    stale_after: int=48
    min_norm: float=.035
    cluster: float=.93
    route: float=.88
    separation: float=.10
    ema: float=.125
    endpoint_max: float=.82
    min_fraction: float=.2
    cone_error: float=.12
    merge_similarity: float=.985
    archive_limit: int=2
    teacher_keys: int=96
    teacher_min: int=3
    teacher_fraction: float=.8
    composite_keys: int=2

    def __post_init__(self):
        ints=(self.slots,self.atoms,self.confirm,self.candidate_ttl,self.stale_after,
              self.archive_limit,self.teacher_keys,self.teacher_min,self.composite_keys)
        if any(type(x) is not int or x<1 for x in ints):
            raise ValueError("integer lifecycle policy")
        if not (1<=self.slots<=8 and self.slots+2<=self.atoms<=16
                and 2<=self.confirm<=8 and self.candidate_ttl<=256 and self.stale_after<=1024
                and self.archive_limit<=8 and self.teacher_keys<=1024
                and 2<=self.teacher_min<=16 and 1<=self.composite_keys<=16):
            raise ValueError("bounded lifecycle policy")
        floats=(self.min_norm,self.cluster,self.route,self.separation,self.ema,
                self.endpoint_max,self.min_fraction,self.cone_error,self.merge_similarity,
                self.teacher_fraction)
        if any(type(x) not in (int,float) or not math.isfinite(x) for x in floats):
            raise ValueError("finite lifecycle thresholds")
        if not (0<self.min_norm<=1 and 0<self.endpoint_max<self.route<=self.cluster<self.merge_similarity<=1
                and 0<self.separation<1 and 0<self.ema<=1 and 0<self.min_fraction<.5
                and 0<self.cone_error<.5 and .5<self.teacher_fraction<=1):
            raise ValueError("lifecycle threshold domain")


@dataclass
class Atom:
    uid: int
    center: np.ndarray
    support: int
    last: int
    slot: int|None=None
    ever_active: bool=False
    witness: tuple|None=None
    composite: bool=False


@dataclass(frozen=True)
class LifeEvent:
    kind: str
    uid: int
    slot: int|None
    into: int|None=None
    reason: str=""


@dataclass(frozen=True)
class LifeDecision:
    bank: int
    uid: int|None
    reason: str
    norm: float
    similarity: float
    separation: float
    known: int
    witness: tuple|None
    composite: bool
    events: tuple


class TeacherLedger:
    """Bounded observed sign histograms, keyed by atom generation and cue.
    Stable sign requires repeated same credit and high empirical consistency.
    Counts saturate by halving at 32; rare sign slots evicted conservatively
    into an 'other' count. No true labels and no reward before routing.
    """
    def __init__(self,width,policy):
        self.width,self.policy=width,policy
        self.entries=OrderedDict()

    def observe(self,uid,cue,credit):
        if (type(uid) is not int or uid<0 or type(cue) is not int or cue<0
                or not isinstance(credit,np.ndarray) or credit.dtype!=np.float32
                or credit.shape!=(self.width,) or not np.isfinite(credit).all()):
            raise ValueError("teacher evidence")
        if not np.any(credit):return
        sig=hashlib.sha256(np.sign(credit).astype(np.int8).tobytes()).hexdigest()
        key=(uid,cue)
        hist,other=self.entries.get(key,({},0))
        if sum(hist.values())+other>=32:
            hist={k:v//2 for k,v in hist.items() if v//2};other//=2
        if sig not in hist and len(hist)>=4:
            smallest=min(hist,key=lambda k:(hist[k],k));other+=hist.pop(smallest)
        hist[sig]=hist.get(sig,0)+1
        self.entries[key]=(hist,other);self.entries.move_to_end(key)
        while len(self.entries)>self.policy.teacher_keys:self.entries.popitem(last=False)

    def stable(self,uid,cue):
        h,other=self.entries.get((uid,cue),({},0))
        if not h:return None
        k=max(h,key=lambda k:(h[k],k));n=h[k]
        if n>=self.policy.teacher_min and n/(sum(h.values())+other)>=self.policy.teacher_fraction:return k
        return None

    def distinct(self,uid,a,b):
        cues={cue for u,cue in self.entries if u==uid}
        n=0
        for cue in cues:
            x,y,z=(self.stable(k,cue) for k in (uid,a,b))
            if x is not None and y is not None and z is not None and x not in (y,z):n+=1
        return n

    def compatible(self,a,b):
        cues={cue for u,cue in self.entries if u in (a,b)}
        for cue in cues:
            x,y=self.stable(a,cue),self.stable(b,cue)
            if x is not None and y is not None and x!=y:return False
        return True

    def forget(self,uid):
        for k in list(self.entries):
            if k[0]==uid:del self.entries[k]

    @property
    def signature_bytes(self):
        # portable signature/count payload only, Python allocation excluded
        return sum(36*len(h)+4 for h,_ in self.entries.values())


def _cos(a,b):
    return float(np.clip(np.dot(a,b),0.,1.))


def cone_witness(x,y,z,policy):
    """Solve two-vector nonnegative least squares on unit directions.
    A witness requires two separated endpoints and material contributions
    from both; no projection labels or task IDs.
    """
    c=_cos(y,z)
    if c>policy.endpoint_max:return None
    xy,xz=_cos(x,y),_cos(x,z)
    if max(xy,xz)>=policy.cluster:return None
    den=1.-c*c
    a,b=(xy-c*xz)/den,(xz-c*xy)/den
    if a<=0 or b<=0 or min(a,b)/(a+b)<policy.min_fraction:return None
    error=float(np.linalg.norm(x.astype(np.float64)-a*y-b*z))
    return (error,a,b) if error<=policy.cone_error else None


class SelfOrganizingContexts:
    """One bounded atom committee, independent of slots. Mixture retirement
    never redirects learned weights into endpoints. A previously quarantined
    atom may be readmitted by its immutable UID. Inactive candidates expire;
    active contexts are replaced only under confirmed capacity pressure and
    long inactivity. Uncertain observations go to the common fallback.
    """
    def __init__(self,width,policy=LifePolicy(),*,decompose=True,teacher=True):
        if (type(width) is not int or not 1<=width<=1_000_000 or type(policy) is not LifePolicy
                or type(decompose) is not bool or type(teacher) is not bool):
            raise ValueError("lifecycle domain")
        self.width,self.policy=width,policy
        self.decompose,self.teacher=decompose,teacher
        self.atoms={}
        self.serial=0
        self.next_uid=0
        self.ledger=TeacherLedger(width,policy)
        self.last_decision=None
        self.settled=True

    @property
    def active(self):
        return {a.slot:a.uid for a in self.atoms.values() if a.slot is not None}

    @property
    def retained_bytes(self):return sum(a.center.nbytes for a in self.atoms.values())

    def digest(self):
        h=hashlib.sha256(str((self.serial,self.next_uid,self.settled)).encode())
        for uid,a in sorted(self.atoms.items()):
            h.update(str((uid,a.support,a.last,a.slot,a.ever_active,a.witness,a.composite)).encode())
            h.update(a.center.tobytes())
        for k,(v,o) in self.ledger.entries.items():h.update(str((k,sorted(v.items()),o)).encode())
        return h.hexdigest()

    def _forget(self,a,events,reason):
        if a.slot is not None:raise AssertionError("active atom cannot expire")
        events.append(LifeEvent("expire",a.uid,None,reason=reason))
        self.ledger.forget(a.uid);del self.atoms[a.uid]

    def _retire(self,a,events,reason):
        if a.slot is None:return
        events.append(LifeEvent("retire",a.uid,a.slot,reason=reason))
        a.slot=None

    def _find_witnesses(self):
        p=self.policy
        confirmed=[a for a in self.atoms.values() if a.support>=p.confirm]
        out={}
        if not self.decompose:return out
        for x in confirmed:
            choices=[]
            rest=[a for a in confirmed if a.uid!=x.uid]
            for i,y in enumerate(rest):
                for z in rest[i+1:]:
                    w=cone_witness(x.center,y.center,z.center,p)
                    if w is not None:choices.append((w[0],min(y.uid,z.uid),max(y.uid,z.uid),w))
            if choices:
                _,a,b,w=min(choices)
                out[x.uid]=(a,b,float(w[0]))
        return out

    def _merge(self,safe_pairs,events):
        """Merge near duplicates only when at least one is a never-trained
        candidate with no teacher entries, or both active slots have exact
        equal weights (attested by adapter) and compatible observed teachers.
        Active archive generations never silently alias.
        """
        p=self.policy
        while True:
            pair=None
            vals=sorted(self.atoms.values(),key=lambda a:a.uid)
            for i,a in enumerate(vals):
                for b in vals[i+1:]:
                    if _cos(a.center,b.center)<p.merge_similarity:continue
                    active=a.slot is not None and b.slot is not None
                    if active:
                        if tuple(sorted((a.slot,b.slot))) not in safe_pairs or not self.ledger.compatible(a.uid,b.uid):
                            continue
                        win,lose=a,b
                    else:
                        # Keep a bank owner; discard only a never-active,
                        # teacher-free candidate (no synaptic memory transfer).
                        win,lose=(b,a) if b.ever_active and not a.ever_active else (a,b)
                        if lose.ever_active or any(u==lose.uid for u,_ in self.ledger.entries):continue
                    pair=(win,lose,active);break
                if pair:break
            if not pair:return
            a,b,active=pair
            # Bounded support controls centroid weight; never replace the
            # destination weights or teacher history by an average.
            a.center,_=_unit(a.center*min(a.support,64)+b.center*min(b.support,64))
            a.support=min(65535,a.support+b.support);a.last=max(a.last,b.last)
            events.append(LifeEvent("merge" if active else "candidate_merge",
                                    b.uid,b.slot,a.uid,"identical" if active else "near_duplicate"))
            self.ledger.forget(b.uid);del self.atoms[b.uid]

    def recognize(self,feature,*,learn=False,safe_pairs=()):
        if (type(learn) is not bool or not isinstance(feature,np.ndarray)
                or feature.dtype!=np.float32 or feature.shape!=(self.width,)
                or not np.isfinite(feature).all() or np.any(feature<0) or np.any(feature>2)
                or (learn and not self.settled)):
            raise ValueError("lifecycle feature/order")
        if not learn and safe_pairs:raise ValueError("evaluation cannot merge")
        p=self.policy
        norm=float(np.linalg.norm(feature.astype(np.float64)))
        events=[]
        if learn:
            self.serial+=1
            for a in list(self.atoms.values()):
                if a.slot is None and self.serial-a.last>p.candidate_ttl:
                    self._forget(a,events,"expired")
        def result(a,reason,sim=0.,gap=0.):
            d=LifeDecision(a.slot if a is not None and a.slot is not None and reason in ("matched","admitted") else FALLBACK,
                 a.uid if a else None,reason,norm,sim,gap,len(self.active),
                 a.witness if a else None,a.composite if a else False,tuple(events))
            if learn:self.last_decision=d;self.settled=False
            return d
        if norm<p.min_norm:return result(None,"silent")
        x,_=_unit(feature)
        ranked=sorted(((_cos(x,a.center),uid) for uid,a in self.atoms.items()),key=lambda z:(-z[0],z[1]))
        best,uid=ranked[0] if ranked else (0.,None)
        gap=best-(ranked[1][0] if len(ranked)>1 else 0.)
        a=self.atoms.get(uid)
        if not learn:
            if a is None or best<p.route or gap<p.separation:return result(None,"unknown_or_ambiguous",best,gap)
            if a.slot is None:return result(a,"quarantined" if a.witness else "unqualified",best,gap)
            return result(a,"matched",best,gap)
        # Cluster observations independently of active routing. An intermediate
        # similarity can create a *candidate* but never routes old weights.
        if a is None or best<p.cluster:
            if len(self.atoms)>=p.atoms:
                inactive=[v for v in self.atoms.values() if v.slot is None]
                if not inactive:return result(None,"committee_full",best,gap)
                self._forget(min(inactive,key=lambda v:(v.last,v.support,v.uid)),events,"committee_pressure")
            a=Atom(self.next_uid,x.copy(),1,self.serial)
            self.atoms[a.uid]=a;self.next_uid+=1
            events.append(LifeEvent("candidate",a.uid,None,reason="novel_direction"))
        else:
            a.center,_=_unit((1-p.ema)*a.center+p.ema*x)
            a.support=min(65535,a.support+1);a.last=self.serial
        self._merge(set(tuple(sorted(q)) for q in safe_pairs),events)
        # Resolve UID after a possible candidate/active coalescence.
        ranked=sorted(((_cos(x,v.center),uid) for uid,v in self.atoms.items()),key=lambda z:(-z[0],z[1]))
        best,uid=ranked[0]
        gap=best-(ranked[1][0] if len(ranked)>1 else 0.)
        a=self.atoms[uid]
        witnesses=self._find_witnesses()
        for v in self.atoms.values():
            v.witness=witnesses.get(v.uid)
            v.composite=bool(v.witness and self.teacher and
                self.ledger.distinct(v.uid,*v.witness[:2])>=p.composite_keys)
            if v.witness and not v.composite:self._retire(v,events,"mixture_witness")
        # Admit confirmed eligible directions in observed support order, not
        # by hidden class. Current atom gets first chance at capacity.
        eligible=[v for v in self.atoms.values() if v.slot is None and v.support>=p.confirm
                  and (not v.witness or v.composite)]
        eligible.sort(key=lambda v:(v.uid!=a.uid,-v.support,v.uid))
        for v in eligible:
            free=[i for i in range(p.slots) if i not in self.active]
            if not free and v.uid==a.uid:
                idle=[q for q in self.atoms.values() if q.slot is not None and
                      self.serial-q.last>=p.stale_after]
                if idle:
                    old=min(idle,key=lambda q:(q.last,q.uid))
                    self._retire(old,events,"stale_pressure");free=[i for i in range(p.slots) if i not in self.active]
            if not free:continue
            v.slot=free[0];v.ever_active=True
            events.append(LifeEvent("admit",v.uid,v.slot,reason="qualified_composite" if v.composite else "confirmed_direction"))
        if best>=p.route and gap>=p.separation and a.slot is not None:
            reason="admitted" if any(q.kind=="admit" and q.uid==a.uid for q in events) else "matched"
            return result(a,reason,best,gap)
        if a.witness and not a.composite:return result(a,"mixture_quarantine",best,gap)
        return result(a,"provisional" if a.support<p.confirm else "unqualified",best,gap)

    def settle(self,decision,cue,credit):
        if self.settled or decision is not self.last_decision:
            raise ValueError("unmatched lifecycle reward")
        if (not isinstance(credit,np.ndarray) or credit.dtype!=np.float32
                or credit.shape!=(self.width,) or not np.isfinite(credit).all()
                or (cue is not None and (type(cue) is not int or cue<0))):
            raise ValueError("teacher input")
        if self.teacher and decision.uid is not None and cue is not None:
            self.ledger.observe(decision.uid,cue,credit)
        self.settled=True


@dataclass(frozen=True)
class TransferReceipt:
    kind: str
    uid: int
    slot: int|None
    bytes: int
    l1: float
    restored: bool=False


class HybridRowEngrams(RowEngrams):
    """Exact minimum-payload storage per bank and generation-keyed archive.
    Slot ABA prevented by explicit occupant checks; archive eviction is
    bounded and accounted, never transfers weights to another UID.
    """
    def __init__(self,base,policy=LifePolicy(),*,force=None):
        if force not in (None,"dense","sparse"):raise ValueError("encoding mode")
        super().__init__(base,policy.slots)
        self.policy,self.force=policy,force
        self.occupants={}
        self.archives=OrderedDict()

    @staticmethod
    def _size(v):return sum(x.nbytes for x in v) if v is not None else 0
    @property
    def archive_bytes(self):return sum(self._size(v) for v in self.archives.values())
    @property
    def retained_bytes(self):return super().retained_bytes+self.archive_bytes

    def _decode(self,v):
        out=self.base.copy()
        if v is not None:
            if len(v)==1:out[:]=v[0]
            else:out[v[0]]=v[1]
        return out

    def _l1(self,v):
        return float(np.abs(self._decode(v).astype(np.float64)-self.base).sum())

    def materialize(self,key):
        self._key(key)
        if key!=FALLBACK and key not in self.occupants:raise ValueError("inactive engram slot")
        return self._decode(self.banks.get(key))

    def digest(self):
        h=hashlib.sha256(super().digest().encode())
        h.update(str(sorted(self.occupants.items())).encode())
        for k,v in self.archives.items():
            h.update(str(k).encode()+b":")
            if v:
                for x in v:h.update(x.tobytes())
        return h.hexdigest()

    def encoding(self,key):
        v=self.banks.get(key)
        return "base" if v is None else "dense" if len(v)==1 else "sparse"

    def commit(self,key,weights):
        self._key(key);self._validate(weights)
        if key!=FALLBACK and key not in self.occupants:raise ValueError("unoccupied slot")
        ids=np.flatnonzero(np.any(weights.view(np.uint32)!=self.base.view(np.uint32),axis=1))
        sparse_size=len(ids)*(4+self.base.shape[1]*4)
        dense=self.force=="dense" or (self.force is None and self.base.nbytes<sparse_size)
        v=(weights.copy(),) if dense else (ids.astype(np.int32),weights[ids].copy())
        for x in v:x.flags.writeable=False
        self.banks[key]=v
        return StoreReceipt(len(ids),len(weights) if dense else len(ids),0,0.,
                            self._size(v),self.overlay_bytes)

    def safe_pairs(self,contexts):
        out=[]
        a=[v for v in contexts.atoms.values() if v.slot is not None]
        for i,x in enumerate(a):
            for y in a[i+1:]:
                # Cheap geometry check before materializing any weights.
                if _cos(x.center,y.center)>=contexts.policy.merge_similarity and np.array_equal(
                    self.materialize(x.slot).view(np.uint32),self.materialize(y.slot).view(np.uint32)):
                    out.append(tuple(sorted((x.slot,y.slot))))
        return tuple(out)

    def apply_events(self,events,active):
        out=[]
        for e in events:
            if e.kind=="retire":
                if self.occupants.get(e.slot)!=e.uid:raise AssertionError("retire generation mismatch")
                del self.occupants[e.slot]
                v=self.banks.pop(e.slot,None)
                if e.uid in self.archives:raise AssertionError("duplicate quarantine")
                self.archives[e.uid]=v
                out.append(TransferReceipt("quarantine",e.uid,e.slot,self._size(v),self._l1(v)))
                while len(self.archives)>self.policy.archive_limit:
                    uid,v=self.archives.popitem(last=False)
                    out.append(TransferReceipt("archive_evict",uid,None,self._size(v),self._l1(v)))
            elif e.kind=="admit":
                if e.slot in self.occupants or e.slot in self.banks:raise AssertionError("slot ABA")
                if e.uid in self.occupants.values():raise AssertionError("duplicate active UID")
                self.occupants[e.slot]=e.uid
                restored=e.uid in self.archives
                v=self.archives.pop(e.uid,None)
                if v is not None:self.banks[e.slot]=v
                out.append(TransferReceipt("activate",e.uid,e.slot,self._size(v),self._l1(v),restored))
            elif e.kind=="expire":
                if e.uid in self.archives:
                    v=self.archives.pop(e.uid)
                    out.append(TransferReceipt("archive_expire",e.uid,None,self._size(v),self._l1(v)))
            elif e.kind=="merge":
                if self.occupants.get(e.slot)!=e.uid:raise AssertionError("merge generation")
                dest=next((k for k,u in self.occupants.items() if u==e.into),None)
                if dest is None or not np.array_equal(self.materialize(dest).view(np.uint32),
                                                       self.materialize(e.slot).view(np.uint32)):
                    raise AssertionError("unsafe merge")
                v=self.banks.pop(e.slot,None);del self.occupants[e.slot]
                out.append(TransferReceipt("exact_merge",e.uid,e.slot,self._size(v),0.))
            elif e.kind not in ("candidate","candidate_merge"):
                raise ValueError("unknown life event")
        if self.occupants!=active:raise AssertionError("active generation ledger drift")
        return tuple(out)
