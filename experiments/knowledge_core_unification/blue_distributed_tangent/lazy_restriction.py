"""One learned parent chart, many exact observed-mask restrictions.

Only parent charts are persistent Θ. Each restriction is a deterministic
algebraic descriptor (parent digest, mask, derived basis digest); no duplicate
learned group/proof registry or matrix is stored in M. Recompute/cached
layout-only bases and verify the digest before use. If numerical basis differs
on another runtime, refuse and rebuild from source instead of misdecoding.
"""
from dataclasses import dataclass,field
from hashlib import sha256
from collections import Counter
import numpy as np
from ..hkb.contract import encode,require,name
from ..hkb.superposition import basis
from .manifold import Chart,ManifoldSlot,_pack,_layout
from .memory import free
from .adaptive import _live
from .restricted import restrict

def _directory(body,predicates,width,seed,parents,descriptors,pages,limit,residual_limit):
    ids=tuple(c.digest for c in parents)+tuple(d[2] for d in descriptors)
    index={digest:i for i,digest in enumerate(ids)}
    return encode(["hkb.lazy-restriction.v1",body._owner.namespace,predicates,width,seed,
                   tuple(c.digest for c in parents),[(p,hex(m),d) for p,m,d in descriptors],
                   limit,residual_limit,
                   [[(s.key,hex(s.slot.mask),s.slot.proof,s.count,None if s.chart is None else index[s.chart],hex(s.residual))
                     for s in page.slots] for page in pages]])
def _digest(body,predicates,width,seed,parents,descriptors,pages,limit,residual_limit):
    h=sha256(_directory(body,predicates,width,seed,parents,descriptors,pages,limit,residual_limit))
    for p in pages:h.update(p.signal)
    return h.hexdigest()
@dataclass(frozen=True)
class LazyRestrictionMemory:
    owner:object
    predicates:tuple
    width:int
    seed:int
    charts:tuple
    descriptors:tuple
    epoch:int
    pages:tuple
    generation:str
    limit:int
    residual_limit:int
    _binding:tuple=field(repr=False,compare=False)
    _validated_generation:str=field(default="",init=False,repr=False,compare=False)
    @classmethod
    def acquire(cls,body,predicates,charts,*,width=256,seed=9413,limit=32,residual_limit=0):
        basis(width)
        require(type(seed)is int and 0<=seed<2**32 and type(limit)is int and 0<=limit<=64
                and type(residual_limit)is int and 0<=residual_limit<=2,"bounded memory")
        require(type(predicates)is tuple and 0<len(predicates)<=32 and all(name(p) in body.roles for p in predicates)
                and len(set(predicates))==len(predicates),"predicates")
        require(type(charts)is tuple and len(charts)<=16 and all(type(c)is Chart and c.current() for c in charts)
                and len({c.digest for c in charts})==len(charts),"current parent charts")
        return cls(body,tuple(sorted(predicates)),width,seed,charts,(),-1,(),"",limit,residual_limit,(body._owner,body._atlas)).refresh()
    def _same_owner(self):return self.owner._owner is self._binding[0] and self.owner._atlas is self._binding[1]
    def current(self):
        if not self._same_owner():return False
        self.owner._atlas._check(self.owner._owner)
        return self.epoch==self.owner._atlas.epoch and all(c.current() for c in self.charts)
    def content_current(self):
        try:return self._same_owner() and self.generation==_digest(self.owner,self.predicates,self.width,self.seed,
                                                                self.charts,self.descriptors,self.pages,self.limit,self.residual_limit)
        except (ValueError,TypeError,KeyError,AttributeError):return False
    def effective_charts(self):
        parents={c.digest:c for c in self.charts};out=dict(parents)
        for pin,mask,expected in self.descriptors:
            parent=parents.get(pin)
            require(parent is not None,"unknown parent")
            child=restrict(parent,mask)
            require(child is not None and child.digest==expected,"restricted basis drift")
            out[child.digest]=child
        return out
    def refresh(self):
        require(self._same_owner() and all(c.current() for c in self.charts),"owner/chart stale")
        trusted=self.content_current() and self._validated_generation==self.generation
        if self.current() and trusted:return self
        b=self.owner;epoch=b._atlas.epoch;items=_live(b,self.predicates)
        count=Counter((s.key[:5]+(s.key[6],),s.mask) for s,_,_ in items)
        parents=tuple(c for c in self.charts if c.accepted)
        effective={c.digest:c for c in self.charts};descriptors=[]
        lookup={}
        for c in parents:lookup.setdefault((c.route,c.mask),[]).append(c)
        for (route,mask),n in sorted(count.items(),key=lambda x:(-x[1],x[0])):
            if len(descriptors)>=self.limit:break
            for c in parents:
                if len(descriptors)>=self.limit:break
                if route!=c.route or mask==c.mask or mask&~c.mask:continue
                child=restrict(c,mask)
                if child is None:continue
                descriptors.append((c.digest,mask,child.digest));effective[child.digest]=child
                lookup.setdefault((route,mask),[]).append(child)
        encoded=[]
        for s,f,groups in items:
            candidates=sorted(lookup.get((s.key[:5]+(s.key[6],),s.mask),()),key=lambda c:(c.rank,c.digest))
            best=None;chosen=None;residual=0
            for c in candidates:
                if set(c.groups).intersection(groups):continue
                if self.residual_limit:got=c.project_sparse(f,self.residual_limit)
                else:
                    coeff=c.project(f);got=None if coeff is None else (coeff,0)
                if got is not None and (best is None or len(got[0])<len(best)):
                    best,residual=got;chosen=c
            if best is None:x=free(f);sl=ManifoldSlot(s,len(x),None)
            else:x=best;sl=ManifoldSlot(s,len(x),chosen.digest,residual)
            encoded.append((sl,x,f))
        # Old pages safe only when exact child digest, layout and proof still match.
        old={_layout(p.slots):p for p in self.pages} if trusted else {}
        results=_pack(encoded,self.width,self.seed,old,effective) if encoded else []
        pages=tuple(p for p,_ in results);desc=tuple(descriptors)
        h=_digest(b,self.predicates,self.width,self.seed,self.charts,desc,pages,self.limit,self.residual_limit)
        require(b._atlas.epoch==epoch and all(c.current() for c in self.charts),"concurrent modification")
        result=LazyRestrictionMemory(b,self.predicates,self.width,self.seed,self.charts,desc,epoch,pages,h,
                                     self.limit,self.residual_limit,self._binding)
        object.__setattr__(result,"_validated_generation",h)
        return result
    def recover(self,key):
        if not self.current():return "stale",None
        if not self.content_current():return "interference",None
        try:charts=self.effective_charts()
        except ValueError:return "interference",None
        for p in self.pages:
            if key in (s.key for s in p.slots):
                rows=p.decode(self.seed,charts)
                if not self.current():return "stale",None
                return ("recovered",rows[key]) if rows is not None else ("interference",None)
        return "missing",None
    def read_batch(self,keys):
        require(type(keys)is tuple and 0<len(keys)<=4096 and len(set(keys))==len(keys),"bounded unique keys")
        if not self.current():return {k:("stale",None) for k in keys}
        if not self.content_current():return {k:("interference",None) for k in keys}
        try:charts=self.effective_charts()
        except ValueError:return {k:("interference",None) for k in keys}
        pending=set(keys);result={}
        for p in self.pages:
            selected=pending.intersection(s.key for s in p.slots)
            if selected:
                rows=p.decode(self.seed,charts)
                result.update({k:("recovered",rows[k]) if rows is not None else ("interference",None) for k in selected})
                pending-=selected
        result.update({k:("missing",None) for k in pending})
        if not self.current() or not self.content_current():return {k:("stale",None) for k in keys}
        return result
    def allocation(self):
        slots=[s for p in self.pages for s in p.slots]
        effective=self.effective_charts();parents={c.digest for c in self.charts}
        return dict(pages=len(self.pages),slots=len(slots),compressed=sum(s.chart is not None for s in slots),
                    residual_slots=sum(bool(s.residual) for s in slots),coefficients=sum(s.count for s in slots),
                    payload=sum(len(p.signal) for p in self.pages),directory=len(_directory(self.owner,self.predicates,self.width,self.seed,
                                                                                            self.charts,self.descriptors,self.pages,self.limit,self.residual_limit)),
                    chart_bytes=sum(c.nbytes() for c in self.charts),generation_and_epoch=len(self.generation)+8,
                    restriction_count=len(self.descriptors),derived_basis_array_bytes=sum(len(c.mean)+len(c.axes) for k,c in effective.items() if k not in parents))
