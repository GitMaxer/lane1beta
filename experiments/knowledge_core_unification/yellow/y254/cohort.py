"""Empirical co-observation coupling on witnessed categorical HKB fields.

This is a population candidate under an explicit declared cohort, not a fact
about a new entity nor proof of source independence. No active runtime hook.
"""
from dataclasses import dataclass,field
from hashlib import sha256
from math import comb,fsum
import numpy as np
from experiments.knowledge_core_unification.hkb.contract import INDEX,encode,require
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe,values
from experiments.knowledge_core_unification.hkb.joint import factual
from ..y224.batch import recover_many

def _pole(p):
    p=np.asarray(p)
    j=int(np.argmax(p))
    if not np.allclose(p,np.eye(3)[j],atol=1e-10,rtol=0.):raise ValueError('categorical co-observation required')
    return j

def _sign_tail(wins,n):
    if n==0:return 1.
    return fsum(comb(n,k)/2.**n for k in range(wins,n+1))

@dataclass(frozen=True)
class Coupling:
    memory: Memory
    context: tuple
    facets: tuple
    witnesses: tuple
    counts: tuple
    joint: tuple
    independent: tuple
    val_count:int
    val_mean_gain:float
    sign_p:float
    qualified:bool
    _seal:str=field(default='',init=False,repr=False)

    def fingerprint(self):
        return sha256(encode(['yellow.cohort.v1',self.memory.generation,self.memory.epoch,self.context,self.facets,
             self.witnesses,self.counts,self.joint,self.independent,self.val_count,self.val_mean_gain,self.sign_p,self.qualified])).hexdigest()

    def current(self):
        try:return bool(self._seal) and self._seal==self.fingerprint() and self.memory.current() and self.memory.content_current()
        except (ValueError,TypeError,AttributeError,OverflowError):return False

    def inferred_distribution(self):
        """One empirical population distribution, never a factual per-entity read."""
        return self.joint if self.qualified and self.current() else None

    @classmethod
    def compile(cls,memory,fit,cal,left,right):
        if type(memory) is not Memory or type(fit) is not tuple or type(cal) is not tuple or not 24<=len(fit)<=512 or not 24<=len(cal)<=512:
            raise ValueError('bounded fit/cal co-observation keys')
        if left not in INDEX or right not in INDEX or left==right:raise ValueError('distinct known facets')
        if any(type(k) is not tuple or len(k)!=7 for k in fit+cal) or len(set(fit+cal))!=len(fit)+len(cal):raise ValueError('unique typed entities')
        scope=fit[0][:5]+(fit[0][6],)
        if any(k[:5]+(k[6],)!=scope for k in fit+cal):raise ValueError('same directed scope/context/date')
        if not memory.current() or not memory.content_current():return None
        batch=recover_many(memory,fit+cal)
        body=memory.owner;groups=set();sources=set();witnesses=[];classified=[]
        facets=(INDEX[left],INDEX[right]);slots={s.key:s for page in memory.pages for s in page.slots}
        for i,(key,(status,field)) in enumerate(zip(fit+cal,batch.rows,strict=True)):
            if status!='recovered':return None
            f=factual(body,_probe(key))
            if f.evidence.status!='observed' or key not in slots or slots[key].proof!=sha256(encode(f.evidence.pins)).hexdigest():return None
            if tuple((a,b) for a,b,_ in field.rows)!=tuple((a,b) for a,b,_ in f.paired.rows) or not np.allclose(values(field),values(f.paired),atol=1e-8,rtol=0.):return None
            vals={a:p for a,_,p in field.rows}
            if any(k not in vals for k in facets):return None
            try:pair=tuple(_pole(vals[k]) for k in facets)
            except ValueError:return None
            # Do not infer joint observations from two separately attested marginals.
            # At least the body's required quorum must each attest both categorical values in one row.
            seen_groups=set();seen_sources=set();kept=[]
            role=key[4];reverse=role==body.roles[key[3]][1]
            for pin in f.evidence.pins:
                sid,*_=pin
                _,row=body._active[sid]
                coords=dict(row.before if reverse else row.after)
                levels=dict((row.before_levels if reverse else row.after_levels) or ())
                expected='fit' if i<len(fit) else 'validate'
                if not row.present or row.partition!=expected or any(k not in coords or k not in levels for k in facets):return None
                if tuple(_pole(coords[k]) for k in facets)!=pair:return None
                if row.group in seen_groups or row.source in seen_sources:return None
                seen_groups.add(row.group);seen_sources.add(row.source);kept.append(pin)
            if len(seen_groups)<body._minimum or groups&seen_groups or sources&seen_sources:return None
            groups.update(seen_groups);sources.update(seen_sources);witnesses.append((key,tuple(kept)))
            classified.append(pair)
        count=np.zeros((3,3),dtype=int)
        for a,b in classified[:len(fit)]:count[a,b]+=1
        joint=(count+.5)/(len(fit)+4.5)
        independent=np.outer(joint.sum(1),joint.sum(0))
        gains=np.array([np.log(joint[a,b]/independent[a,b]) for a,b in classified[len(fit):]])
        wins=int(np.count_nonzero(gains>1e-12));loss=int(np.count_nonzero(gains< -1e-12));pval=_sign_tail(wins,wins+loss)
        admitted=bool(float(gains.mean())>=.02 and pval<=.05)
        o=cls(memory,scope,(left,right),tuple(witnesses),tuple(tuple(map(int,v)) for v in count),
              tuple(tuple(map(float,v)) for v in joint),tuple(tuple(map(float,v)) for v in independent),
              len(cal),float(gains.mean()),pval,admitted)
        object.__setattr__(o,'_seal',o.fingerprint())
        return o if o.current() else None
