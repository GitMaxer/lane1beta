"""Page-local recalibration of a current source-qualified HKB cohort.
Cache contains only categorical pairs and witnessed fingerprints, not decoded fields.
"""
from dataclasses import dataclass,field
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.hkb.contract import INDEX,encode
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe,values
from experiments.knowledge_core_unification.hkb.joint import factual
from ..y224.batch import recover_many
from ..y254.cohort import Coupling,_pole,_sign_tail
from ..y258.refresh import _page_pin,_inventory

def signatures(m,keys):
    wanted=set(keys);pages={};body=m.owner
    for page in m.pages:
        digest=None
        for s in page.slots:
            if s.key in wanted:
                if digest is None:digest=_page_pin(page)
                pages[s.key]=digest
    if len(pages)!=len(keys):return None
    caps=(body._owner.namespace,tuple(sorted(body.roles.items())),body._minimum,body._fast,body._deep)
    return tuple(sha256(encode([caps,k,body._anchors[k[5]].digest,pages[k],_inventory(body,k)])).hexdigest() for k in keys)

@dataclass(frozen=True)
class Entry:
    key:tuple
    signature:str
    value:tuple
    pins:tuple

def collect(m,keys,parts,sigs,facets):
    batch=recover_many(m,keys);body=m.owner;slots={s.key:s for p in m.pages for s in p.slots};out=[]
    for key,part,sig,(status,field) in zip(keys,parts,sigs,batch.rows,strict=True):
        if status!='recovered':return None
        f=factual(body,_probe(key))
        if f.evidence.status!='observed' or key not in slots or slots[key].proof!=sha256(encode(f.evidence.pins)).hexdigest():return None
        if tuple((a,b) for a,b,_ in field.rows)!=tuple((a,b) for a,b,_ in f.paired.rows) or not np.allclose(values(field),values(f.paired),atol=1e-8,rtol=0.):return None
        vals={a:p for a,_,p in field.rows}
        if any(k not in vals for k in facets):return None
        try:pair=tuple(_pole(vals[k]) for k in facets)
        except ValueError:return None
        seen_groups=set();seen_sources=set();kept=[];reverse=key[4]==body.roles[key[3]][1]
        for pin in f.evidence.pins:
            _,row=body._active[pin[0]];coords=dict(row.before if reverse else row.after)
            levels=dict((row.before_levels if reverse else row.after_levels) or ())
            if not row.present or row.partition!=part or any(k not in coords or k not in levels for k in facets):return None
            try:
                if tuple(_pole(coords[k]) for k in facets)!=pair:return None
            except ValueError:return None
            if row.group in seen_groups or row.source in seen_sources:return None
            seen_groups.add(row.group);seen_sources.add(row.source);kept.append(pin)
        if len(seen_groups)<body._minimum:return None
        out.append(Entry(key,sig,pair,tuple(kept)))
    return tuple(out)

def _issue(m,entries,n,facets,scope):
    groups=set();sources=set();witnesses=[]
    for row in entries:
        g={pin[2] for pin in row.pins};s={pin[0] for pin in row.pins}
        if g&groups or s&sources or len(g)!=len(row.pins) or len(s)!=len(row.pins):return None
        groups.update(g);sources.update(s);witnesses.append((row.key,row.pins))
    count=np.zeros((3,3),dtype=int)
    for row in entries[:n]:count[row.value]+=1
    j=(count+.5)/(n+4.5);ind=np.outer(j.sum(1),j.sum(0))
    gains=np.array([np.log(j[row.value]/ind[row.value]) for row in entries[n:]])
    wins=int(np.count_nonzero(gains>1e-12));loss=int(np.count_nonzero(gains< -1e-12));pval=_sign_tail(wins,wins+loss)
    qualified=bool(float(gains.mean())>=.02 and pval<=.05)
    o=Coupling(m,scope,facets,tuple(witnesses),tuple(tuple(map(int,v)) for v in count),
              tuple(tuple(map(float,v)) for v in j),tuple(tuple(map(float,v)) for v in ind),
              len(entries)-n,float(gains.mean()),pval,qualified)
    object.__setattr__(o,'_seal',o.fingerprint())
    return o if o.current() else None

@dataclass(frozen=True)
class Incremental:
    plan:Coupling
    entries:tuple
    fit_n:int
    _seal:str=field(default='',init=False,repr=False)

    def fingerprint(self):
        return sha256(encode(['yellow.cohort.incremental.v1',self.plan._seal,self.fit_n,
                              tuple((r.key,r.signature,r.value,r.pins) for r in self.entries)])).hexdigest()
    @classmethod
    def compile(cls,m,fit,cal,left,right):
        if type(m) is not Memory or type(fit) is not tuple or type(cal) is not tuple or not 24<=len(fit)<=512 or not 24<=len(cal)<=512:
            raise ValueError('bounded co-observation keys')
        if left not in INDEX or right not in INDEX or left==right:raise ValueError('distinct known facets')
        keys=fit+cal
        if any(type(k) is not tuple or len(k)!=7 for k in keys) or len(set(keys))!=len(keys):raise ValueError('unique typed entities')
        scope=fit[0][:5]+(fit[0][6],)
        if any(k[:5]+(k[6],)!=scope for k in keys):raise ValueError('same directed scope')
        if not m.current() or not m.content_current():return None
        sig=signatures(m,keys)
        if sig is None:return None
        e=collect(m,keys,('fit',)*len(fit)+('validate',)*len(cal),sig,(INDEX[left],INDEX[right]))
        if e is None:return None
        plan=_issue(m,e,len(fit),(left,right),scope)
        if plan is None:return None
        o=cls(plan,e,len(fit));object.__setattr__(o,'_seal',o.fingerprint())
        return o

    def refresh(self,m):
        old=self.plan.memory
        if type(m) is not Memory or m.owner is not old.owner or (m.width,m.seed,m.predicates)!=(old.width,old.seed,old.predicates):
            raise ValueError('same HKB owner and binding layout required')
        if not m.current() or not m.content_current():return None,'invalid_memory',0
        if not self._seal or self._seal!=self.fingerprint() or self.plan._seal!=self.plan.fingerprint() or not old.content_current():return None,'invalid_prior',0
        keys=tuple(e.key for e in self.entries);sig=signatures(m,keys)
        if sig is None:return None,'refused',0
        changed=tuple(i for i,e in enumerate(self.entries) if e.signature!=sig[i])
        out=list(self.entries)
        if changed:
            e=collect(m,tuple(keys[i] for i in changed),tuple('fit' if i<self.fit_n else 'validate' for i in changed),
                      tuple(sig[i] for i in changed),tuple(map(INDEX.__getitem__,self.plan.facets)))
            if e is None:return None,'refused',len(changed)
            for i,new in zip(changed,e,strict=True):out[i]=new
        out=tuple(out);plan=_issue(m,out,self.fit_n,self.plan.facets,self.plan.context)
        if plan is None:return None,'refused',len(changed)
        r=Incremental(plan,out,self.fit_n);object.__setattr__(r,'_seal',r.fingerprint())
        return r,'page_revalidated' if changed else 'reused',len(changed)
