"""Wave48 bounded context recognition, sparse exact row engrams and reward trust.

Pure NumPy; no task IDs, evaluation labels, owner or native learning calls.
A row overlay stores absolute native FP32 weights, not approximate additive
deltas. Frozen common base and identical topology make untouched rows shared.
"""
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import math
import numpy as np


FALLBACK = -1


@dataclass(frozen=True)
class ContextPolicy:
    max_contexts: int = 2
    min_norm: float = .035
    accept: float = .88
    novelty: float = .60
    margin: float = .12
    ema: float = .125
    confirm: int = 2

    def __post_init__(self):
        if (type(self.max_contexts) is not int or not 1<=self.max_contexts<=16
                or type(self.confirm) is not int or not 2<=self.confirm<=8):
            raise ValueError("context bounds")
        if any(type(x) not in (int,float) or not math.isfinite(x) for x in
               (self.min_norm,self.accept,self.novelty,self.margin,self.ema)):
            raise ValueError("finite context parameters")
        if not (0<self.min_norm<=1 and 0<self.novelty<self.accept<=1
                and 0<self.margin<1 and 0<self.ema<=1):
            raise ValueError("context thresholds")


@dataclass(frozen=True)
class ContextDecision:
    bank: int
    reason: str
    norm: float
    similarity: float
    separation: float
    known: int


def _unit(a):
    norm=float(np.linalg.norm(a.astype(np.float64)))
    return (a/norm).astype(np.float32),norm


class RecurrentContexts:
    """Unsupervised bounded prototype admission. Ambiguity never creates a
    context. Novel candidates need repeated similar observations; evaluation
    freezes both confirmed and pending prototypes. No credit enters this API.
    """
    def __init__(self,width,policy=ContextPolicy()):
        if type(width) is not int or not 1<=width<=1_000_000 or type(policy) is not ContextPolicy:
            raise ValueError("context feature domain")
        self.width,self.policy=width,policy
        self.prototypes=[]
        self.candidates=[] # (normalized feature, confirmations)

    @property
    def retained_bytes(self):
        return sum(x.nbytes for x in self.prototypes)+sum(x.nbytes for x,_ in self.candidates)

    def digest(self):
        h=hashlib.sha256()
        for x in self.prototypes:h.update(x.tobytes())
        h.update(b"|")
        for x,n in self.candidates:h.update(x.tobytes());h.update(bytes([n]))
        return h.hexdigest()

    def recognize(self,feature,*,learn=False):
        if (type(learn) is not bool or not isinstance(feature,np.ndarray)
                or feature.dtype!=np.float32 or feature.shape!=(self.width,)
                or not np.isfinite(feature).all() or np.any(feature<0)
                or np.any(feature>2)):
            raise ValueError("native recurrent feature")
        p=self.policy
        norm=float(np.linalg.norm(feature.astype(np.float64)))
        def result(bank,reason,sim=0.,gap=0.):
            return ContextDecision(bank,reason,norm,sim,gap,len(self.prototypes))
        if norm<p.min_norm:return result(FALLBACK,"silent")
        x,_=_unit(feature)
        sims=[float(np.clip(np.dot(x,y),0.,1.)) for y in self.prototypes]
        order=sorted(range(len(sims)),key=lambda i:(-sims[i],i))
        best=sims[order[0]] if order else 0.
        second=sims[order[1]] if len(order)>1 else 0.
        gap=best-second
        if order and best>=p.accept and gap>=p.margin:
            i=order[0]
            if learn:
                self.prototypes[i],_=_unit((1-p.ema)*self.prototypes[i]+p.ema*x)
            return result(i,"matched",best,gap)
        # High/mid similarity without sufficient separation is evidence of
        # ambiguity, never evidence for a new independent context.
        if order and best>=p.novelty:return result(FALLBACK,"ambiguous",best,gap)
        if not learn:return result(FALLBACK,"unknown",best,gap)
        if len(self.prototypes)>=p.max_contexts:return result(FALLBACK,"capacity",best,gap)
        cs=[float(np.clip(np.dot(x,y),0.,1.)) for y,_ in self.candidates]
        if cs and max(cs)>=p.accept:
            i=max(range(len(cs)),key=lambda j:(cs[j],-j))
            y,n=self.candidates[i]
            v,_=_unit(y*n+x)
            if n+1>=p.confirm:
                self.prototypes.append(v.copy())
                self.candidates.pop(i)
                # Retire candidates confusable with the new confirmed context.
                self.candidates=[(c,k) for c,k in self.candidates
                                 if float(np.dot(c,v))<p.novelty]
                return result(len(self.prototypes)-1,"admitted",cs[i],gap)
            self.candidates[i]=(v,n+1)
            return result(FALLBACK,"provisional",cs[i],gap)
        if cs and max(cs)>=p.novelty:
            return result(FALLBACK,"ambiguous_candidate",max(cs),gap)
        if len(self.candidates)>=p.max_contexts:self.candidates.pop(0)
        self.candidates.append((x.copy(),1))
        return result(FALLBACK,"provisional",best,gap)


@dataclass(frozen=True)
class StoreReceipt:
    changed_rows: int
    stored_rows: int
    discarded_rows: int
    discarded_l1: float
    bank_bytes: int
    overlay_bytes: int


class RowEngrams:
    """One immutable dense base; per-bank dense or compact exact row tables.
    Lossy top-drift cap is a separate ablation; it discards full rows and
    never fabricates weights or changes contact support. Compact arrays
    include int32 row indices and FP32 row payload. Python overhead excluded.
    """
    def __init__(self,base,max_contexts=2,*,dense=False,row_cap=None):
        if (not isinstance(base,np.ndarray) or base.dtype!=np.float32 or base.ndim!=2
                or min(base.shape)<1 or base.size>2_000_000 or not np.isfinite(base).all()
                or np.any(base<0) or np.any(base>1)
                or type(max_contexts) is not int or not 1<=max_contexts<=16
                or type(dense) is not bool
                or (row_cap is not None and (type(row_cap) is not int or row_cap<1 or dense))):
            raise ValueError("engram domain")
        self.base=base.copy()
        self.base.flags.writeable=False
        self.mask=self.base>0
        self.mask.flags.writeable=False
        self._validate(self.base)
        self.max_contexts,self.dense,self.row_cap=max_contexts,dense,row_cap
        self.banks={}

    def _key(self,key):
        if type(key) is not int or not FALLBACK<=key<self.max_contexts:
            raise ValueError("bank key")

    def _validate(self,weights):
        if (not isinstance(weights,np.ndarray) or weights.dtype!=np.float32
                or weights.shape!=self.base.shape or not np.isfinite(weights).all()
                or np.any(weights<0) or np.any(weights>1)
                or not np.array_equal(weights>0,self.mask)):
            raise ValueError("weight/support domain")
        sums=weights.sum(-1)
        if not np.all((sums==0)|(np.abs(sums-1)<=2e-6)):
            raise ValueError("normalized rows")

    @property
    def overlay_bytes(self):
        return sum(x.nbytes for v in self.banks.values() for x in v)

    @property
    def retained_bytes(self):
        return self.base.nbytes+self.mask.nbytes+self.overlay_bytes

    def digest(self):
        h=hashlib.sha256(self.base.tobytes())
        for key in sorted(self.banks):
            h.update(str(key).encode()+b":")
            for x in self.banks[key]:h.update(x.tobytes())
        return h.hexdigest()

    def materialize(self,key):
        self._key(key)
        out=self.base.copy()
        if key in self.banks:
            if self.dense:out[:]=self.banks[key][0]
            else:
                ids,rows=self.banks[key]
                out[ids]=rows
        return out

    def commit(self,key,weights):
        self._key(key);self._validate(weights)
        # Compare FP32 bits (including +0/-0); no rounding or thresholding
        # in the exact mode.
        ids=np.flatnonzero(np.any(weights.view(np.uint32)!=self.base.view(np.uint32),axis=1))
        changed=len(ids)
        discarded=0;discarded_l1=0.
        if self.dense:
            v=(weights.copy(),)
            stored=len(weights)
        else:
            if self.row_cap is not None and len(ids)>self.row_cap:
                drift=np.abs(weights[ids].astype(np.float64)-self.base[ids]).sum(axis=1)
                order=np.lexsort((ids,-drift))
                drop=order[self.row_cap:]
                discarded=len(drop);discarded_l1=float(drift[drop].sum())
                ids=np.sort(ids[order[:self.row_cap]])
            stored=len(ids)
            v=(ids.astype(np.int32),weights[ids].copy())
        for x in v:x.flags.writeable=False
        self.banks[key]=v
        return StoreReceipt(changed,stored,discarded,discarded_l1,
                            sum(x.nbytes for x in v),self.overlay_bytes)


@dataclass(frozen=True)
class RewardPolicy:
    capacity: int=64
    confirm: int=2
    trusted_conflict_scale: float=.15
    tentative_conflict_scale: float=.5

    def __post_init__(self):
        if (type(self.capacity) is not int or not 1<=self.capacity<=1024
                or type(self.confirm) is not int or not 2<=self.confirm<=8
                or not 0<self.trusted_conflict_scale<=self.tentative_conflict_scale<=1):
            raise ValueError("reward policy")


@dataclass
class _CreditKey:
    stable: np.ndarray
    support: int=1
    pending: np.ndarray|None=None
    count: int=0


class RewardTrust:
    """Causal consistency of delivered teacher *sign*, keyed by inferred
    bank and observed sparse cue. Lower proposal cap on a contradictory
    sample; release on repeated matching contradiction. True reward quality
    cannot be inferred from consistency alone.
    """
    def __init__(self,width,policy=RewardPolicy()):
        if type(width) is not int or width<1 or type(policy) is not RewardPolicy:
            raise ValueError("reward memory domain")
        self.width,self.policy=width,policy
        self.keys=OrderedDict()

    @property
    def retained_bytes(self):
        return sum(x.stable.nbytes+(x.pending.nbytes if x.pending is not None else 0)
                   for x in self.keys.values())

    def observe(self,bank,cue,credit):
        if (type(bank) is not int or bank<FALLBACK
                or (cue is not None and (type(cue) is not int or cue<0))
                or not isinstance(credit,np.ndarray) or credit.dtype!=np.float32
                or credit.shape!=(self.width,) or not np.isfinite(credit).all()):
            raise ValueError("reward evidence")
        if cue is None or not np.any(credit):return 1.,"unkeyed"
        k=(bank,cue);p=self.policy
        sig=np.sign(credit).astype(np.int8)
        entry=self.keys.get(k)
        if entry is None:
            self.keys[k]=_CreditKey(sig.copy())
            if len(self.keys)>p.capacity:self.keys.popitem(last=False)
            return 1.,"new"
        self.keys.move_to_end(k)
        if np.array_equal(sig,entry.stable):
            entry.support=min(p.confirm,entry.support+1)
            entry.pending=None;entry.count=0
            return 1.,"consistent"
        if entry.pending is not None and np.array_equal(sig,entry.pending):
            entry.count+=1
        else:entry.pending=sig.copy();entry.count=1
        if entry.count>=p.confirm:
            entry.stable=sig.copy();entry.support=p.confirm
            entry.pending=None;entry.count=0
            return 1.,"confirmed_change"
        return (p.trusted_conflict_scale if entry.support>=p.confirm else
                p.tentative_conflict_scale),"challenge"
