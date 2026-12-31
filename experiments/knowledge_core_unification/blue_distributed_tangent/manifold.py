"""Source-qualified adaptive rank. Learn cross-facet affine subspace from FIT,
admit only if independent CAL reconstructs exact paired fields. M uses the
frozen chart only when a live observation lies inside it; otherwise full
lossless coordinates. No prediction becomes a witness, no unknown fill.

This is learned low-rank coding in a distributed Walsh substrate. Matched flat
PCA has the same mathematical information; claim cost/witness benefits only.
"""
from dataclasses import dataclass,field
from hashlib import sha256,shake_256
from functools import lru_cache
from itertools import combinations
import numpy as np
from ..hkb.contract import encode,require,name,integer
from ..hkb.joint import factual
from ..hkb.superposition import Slot,basis,_probe,values,_field,TOL
from ..hkb.relations import _facts
from ..hkb.body import _id
from ..hkb.lattice import Field
from .memory import _CENTER,_T,free
from .walsh import fwht
from .orthogonal import synthesize

EPS=1e-10
def _field_from_row(r):
    levels=dict(r.after_levels or ())
    require(set(levels)=={i for i,_ in r.after},"joint observed levels")
    return Field(tuple((i,levels[i],p) for i,p in r.after))

@dataclass(frozen=True)
class Chart:
    calibration:object
    epoch:int
    route:tuple
    mask:int
    rank:int
    mean:bytes
    axes:bytes
    accepted:bool
    fit_error:float
    cal_error:float
    groups:tuple
    proof:str
    digest:str
    _binding:tuple=field(repr=False,compare=False)
    _seal:str|None=field(default=None,init=False,repr=False,compare=False)
    def metadata(self):
        return ["hkb.learned-manifold.v1",self.route,hex(self.mask),self.rank,self.accepted,
                self.fit_error,self.cal_error,self.groups,self.proof]
    def computed(self):return sha256(encode(self.metadata())+self.mean+self.axes).hexdigest()
    def current(self):
        try:
            owner,atlas,epoch=self._binding
            if (self.calibration._owner is not owner or self.calibration._atlas is not atlas
                or type(self.epoch)is not int or self.epoch!=epoch or atlas.epoch!=epoch):return False
            atlas._check(owner)
            return self._seal==self.digest and self.digest==self.computed()
        except (AttributeError,TypeError,ValueError):return False
    def arrays(self):
        n=3*self.mask.bit_count()
        return np.frombuffer(self.mean,"<f8"),np.frombuffer(self.axes,"<f8").reshape(n,self.rank)
    def nbytes(self):return len(encode(self.metadata()))+len(self.mean)+len(self.axes)+len(self.digest)+8
    def project(self,field):
        if not self.accepted or field.mask!=self.mask:return None
        x=free(field);mean,a=self.arrays();coeff=a.T@(x-mean)
        if np.max(np.abs(mean+a@coeff-x))>EPS:return None
        return coeff
    def project_sparse(self,field,max_outliers=2):
        """Sparse *exact residuals*, not denoising facts. Search bounded
        leave-facet-out supports from current observed values, never held target.
        """
        require(type(max_outliers)is int and 0<=max_outliers<=2,"bounded residual budget")
        exact=self.project(field)
        if exact is not None:return exact,0
        if not self.accepted or field.mask!=self.mask or max_outliers==0:return None
        axes=[i for i in range(64) if self.mask>>i&1]
        x=free(field);mean,a=self.arrays();d=x-mean;best=None
        trials=0
        for count in range(1,max_outliers+1):
            for dropped in combinations(range(len(axes)),count):
                if trials>=256:break
                trials+=1
                keep=np.ones(len(x),dtype=bool)
                for j in dropped:keep[3*j:3*j+3]=False
                if keep.sum()<self.rank:continue
                coeff,_,rank,s=np.linalg.lstsq(a[keep],d[keep],rcond=1e-12)
                if rank!=self.rank or s[-1]<=0 or s[0]>32*s[-1]:continue
                residual=d-a@coeff
                bad=np.flatnonzero(np.max(np.abs(residual.reshape(-1,3)),axis=1)>EPS)
                if len(bad)>max_outliers or self.rank+3*len(bad)>=len(x):continue
                mask=sum(1<<axes[j] for j in bad)
                packed=np.concatenate([coeff,residual.reshape(-1,3)[bad].ravel()])
                if best is None or (len(packed),mask)<(len(best[0]),best[1]):best=(packed,mask)
            if trials>=256:break
        return best
    def expand_sparse(self,coeff,residual_mask):
        x=self.expand(coeff[:self.rank]).copy()
        axes=[i for i in range(64) if self.mask>>i&1]
        bad=[j for j,i in enumerate(axes) if residual_mask>>i&1]
        require(residual_mask&~self.mask==0 and len(coeff)==self.rank+3*len(bad),"residual layout")
        for j,r in zip(bad,coeff[self.rank:].reshape(-1,3),strict=True):x[3*j:3*j+3]+=r
        return x
    def expand(self,coeff):
        mean,a=self.arrays();return mean+a@coeff

def _issue_chart(chart):
    """Private fit/restriction issuance; replace() never inherits the seal."""
    require(type(chart)is Chart and chart.digest==chart.computed(),"derived chart digest")
    object.__setattr__(chart,"_seal",chart.digest)
    return chart

def evidence_panels(calibration,location,predicate,*,same_mask=True):
    require(type(location)is tuple and len(location)==3,"location")
    location=(name(location[0]),name(location[1]),integer(location[2]))
    require(name(predicate) in calibration.roles,"predicate")
    epoch=calibration._atlas.epoch;facts,pins=_facts(calibration,location,(predicate,))
    groups={};owners={};rows={"fit":[],"validate":[]}
    for r,gs in facts:
        entries=calibration._members_of(calibration._atlas.event(calibration._owner,_id(r.scope,r.event)))
        require(r.partition in rows and r.present and all((v.after,v.after_levels)==(r.after,r.after_levels) for _,v in entries),
                "disputed calibration")
        for group in gs:require(groups.setdefault(group,r.event)==r.event,"group reused across events")
        for who in (r.left,r.right):require(owners.setdefault(who,r.partition)==r.partition,"identity overlap")
        rows[r.partition].append(_field_from_row(r))
    train,cal=rows["fit"],rows["validate"]
    require(len(train)>=16 and len(cal)>=8 and all(f.mask>0 for f in train+cal)
            and type(same_mask)is bool,"independent observed calibration")
    if same_mask:
        require(all(f.mask==train[0].mask for f in train+cal),"independent fixed-mask calibration")
    else:
        mask=0
        for f in train:mask|=f.mask
        require(all(f.mask&~mask==0 for f in cal),"CAL outside FIT support")

    return location,epoch,train,cal,tuple(sorted(groups)),pins
def fit(calibration,location,predicate):
    location,epoch,train,cal,groups,pins=evidence_panels(calibration,location,predicate)
    x=np.stack([free(f) for f in train]);y=np.stack([free(f) for f in cal]);mean=x.mean(0)
    _,s,v=np.linalg.svd(x-mean,full_matrices=False)
    rank=int(np.count_nonzero(s>EPS*max(1.,s[0])))
    # Do not admit zero-rank constant charts: content must remain in M.
    a=v[:rank].T
    error=lambda z:float(np.max(np.abs((z-mean)@a@a.T+mean-z)))
    fe,ce=error(x),error(y)
    accepted=0<rank<x.shape[1] and fe<=EPS and ce<=EPS
    left,right=calibration.roles[predicate]
    route=location+(predicate,left,right)
    proof=sha256(encode([calibration._owner.namespace,pins])).hexdigest()
    binding=(calibration._owner,calibration._atlas,epoch)
    first=Chart(calibration,epoch,route,train[0].mask,rank,mean.astype("<f8").tobytes(),
                a.astype("<f8").tobytes(),accepted,fe,ce,tuple(sorted(groups)),proof,"",binding)
    result=Chart(calibration,epoch,route,first.mask,rank,first.mean,first.axes,accepted,fe,ce,first.groups,proof,first.computed(),binding)
    _issue_chart(result)
    require(result.current(),"concurrent calibration")
    return result

def _route(key):return (*key[:5],key[6])

@dataclass(frozen=True)
class ManifoldSlot:
    slot:Slot
    count:int
    chart:str|None
    residual:int=0
    @property
    def key(self):return self.slot.key

@lru_cache(maxsize=32)
def _assignment(width,seed,layout):
    used=set();result=[]
    for entry in layout:
        key,count,chart=entry[:3]
        r=np.frombuffer(shake_256(encode(["hkb.manifold-bind.v1",seed,key,chart,*entry[3:]])).digest(width*8),"<u8")
        order=np.argsort(r,kind="stable")
        selected=tuple(int(i) for i in order if int(i) not in used)[:count]
        require(len(selected)==count,"manifold page overflow")
        used.update(selected);result.extend(selected)
    return tuple(result)

def _layout(slots):return tuple((s.key,s.count,s.chart,hex(s.residual)) if s.residual else (s.key,s.count,s.chart) for s in slots)
@dataclass(frozen=True)
class Page:
    slots:tuple
    signal:bytes
    @property
    def vector(self):return np.frombuffer(self.signal,"<f8")
    def coefficients(self,seed,*,indices=None):
        width=len(self.vector);indices=_assignment(width,seed,_layout(self.slots)) if indices is None else tuple(map(int,indices))
        f=fwht(self.vector)/np.sqrt(width);coeff=f[list(indices)]
        return coeff if np.max(np.abs(synthesize(coeff,width,indices)-self.vector))<=TOL else None
    def decode(self,seed,charts):
        coeff=self.coefficients(seed)
        if coeff is None:return None
        output={};offset=0
        for sl in self.slots:
            x=coeff[offset:offset+sl.count];offset+=sl.count
            if sl.chart is not None:
                chart=charts.get(sl.chart)
                if chart is None or not chart.current() or chart.mask!=sl.slot.mask:return None
                x=chart.expand_sparse(x,sl.residual) if sl.residual else chart.expand(x)
            row=_field(sl.slot,(x.reshape(-1,3)@_T.T+_CENTER).ravel())
            if row is None:return None
            output[sl.key]=row
        return output

def _page(items,width,seed,old,charts):
    slots=tuple(s for s,_,_ in items);layout=_layout(slots)
    predecessor=old.get(layout)
    if predecessor is not None and predecessor.slots==slots:return predecessor,"unchanged"
    x=np.concatenate([x for _,x,_ in items])
    indices=_assignment(width,seed,layout);signal=None;kind="rebuilt"
    if predecessor is not None:
        before=predecessor.coefficients(seed)
        if before is not None:
            delta=np.zeros_like(x);offset=0
            for s,p in zip(slots,predecessor.slots,strict=True):
                if s.slot.proof!=p.slot.proof:
                    delta[offset:offset+s.count]=x[offset:offset+s.count]-before[offset:offset+s.count]
                offset+=s.count
            signal=predecessor.vector+synthesize(delta,width,indices);kind="local_delta"
    if signal is None:signal=synthesize(x,width,indices)
    page=Page(slots,signal.astype("<f8").tobytes());result=page.decode(seed,charts)
    if result is None or any(np.max(abs(values(result[s.key])-values(f)))>=TOL for s,_,f in items):
        page=Page(slots,synthesize(x,width,indices).astype("<f8").tobytes());result=page.decode(seed,charts)
        require(result is not None and all(np.max(abs(values(result[s.key])-values(f)))<TOL for s,_,f in items),
                "manifold recovery")
        kind="rebuilt"
    return page,kind

def _pack(items,width,seed,old,charts):
    out=[];chunk=[];size=0
    # Rank zero still costs directory, and max 64 records per page bounds
    # zero-rank packing and metadata/latency.
    for item in items:
        n=item[0].count
        if chunk and (size+n>width*3//4 or len(chunk)>=64):
            out.append(_page(chunk,width,seed,old,charts));chunk=[];size=0
        chunk.append(item);size+=n
    if chunk:out.append(_page(chunk,width,seed,old,charts))
    return out

def _directory(body,predicates,width,seed,charts,pages,residual_limit=0):
    chart_index={c.digest:i for i,c in enumerate(charts)}
    header=["hkb.manifold-memory.v1" if not residual_limit else "hkb.manifold-residual.v1",
            body._owner.namespace,predicates,width,seed,tuple(c.digest for c in charts)]
    if residual_limit:header.append(residual_limit)
    records=[]
    for p in pages:
        records.append([(*((s.key,hex(s.slot.mask),s.slot.proof,s.count,None if s.chart is None else chart_index[s.chart])),
                         hex(s.residual)) if residual_limit else
                        (s.key,hex(s.slot.mask),s.slot.proof,s.count,None if s.chart is None else chart_index[s.chart]) for s in p.slots])
    return encode(header+[records])

def _digest(body,predicates,width,seed,charts,pages,residual_limit=0):
    h=sha256(_directory(body,predicates,width,seed,charts,pages,residual_limit))
    for p in pages:h.update(p.signal)
    return h.hexdigest()

@dataclass(frozen=True)
class ManifoldMemory:
    owner:object
    predicates:tuple
    width:int
    seed:int
    charts:tuple
    epoch:int
    pages:tuple
    generation:str
    updates:tuple=()
    _binding:tuple=field(default=(),repr=False,compare=False)
    residual_limit:int=0
    _validated_generation:str=field(default="",init=False,repr=False,compare=False)
    @classmethod
    def acquire(cls,body,predicates,charts,*,width=256,seed=9413,residual_limit=0):
        basis(width)
        require(type(residual_limit)is int and 0<=residual_limit<=2,"bounded residual mode")
        require(type(seed)is int and 0<=seed<2**32,"binding seed")
        require(type(predicates)is tuple and 0<len(predicates)<=32 and
                all(name(p) in body.roles for p in predicates) and len(set(predicates))==len(predicates),"predicates")
        require(type(charts)is tuple and len(charts)<=64 and all(type(c)is Chart and c.current() for c in charts)
                and len({c.digest for c in charts})==len(charts),"current unique charts")
        return cls(body,tuple(sorted(predicates)),width,seed,charts,-1,(),"",(),(body._owner,body._atlas),residual_limit).refresh()
    def _same_owner(self):
        return len(self._binding)==2 and self.owner._owner is self._binding[0] and self.owner._atlas is self._binding[1]
    def current(self):
        if not self._same_owner():return False
        self.owner._atlas._check(self.owner._owner)
        return self.epoch==self.owner._atlas.epoch and all(c.current() for c in self.charts)
    def content_current(self):return self._same_owner() and self.generation==_digest(self.owner,self.predicates,self.width,self.seed,self.charts,self.pages,self.residual_limit)
    def refresh(self):
        require(self._same_owner(),"owner replaced")
        require(all(c.current() for c in self.charts),"stale frozen chart")
        trusted=self.content_current() and self._validated_generation==self.generation
        if self.current() and trusted:return self
        b=self.owner;epoch=b._atlas.epoch;items=[]
        chartmap={}
        for c in sorted(self.charts,key=lambda x:(x.rank,x.digest)):
            if c.accepted:chartmap.setdefault((c.route,c.mask),[]).append(c)
        by_digest={c.digest:c for c in self.charts}
        for prefix in sorted(b._postings):
            pred,role=prefix[3:5]
            if pred not in self.predicates:continue
            left,right=b.roles[pred]
            key=prefix+(right if role==left else left,)
            fs=factual(b,_probe(key))
            if not fs.paired.rows:continue
            slot=Slot.from_facts(key,fs);candidates=chartmap.get((_route(key),slot.mask),())
            coeff=None;c=None;residual=0
            for candidate in candidates:
                if set(candidate.groups).intersection(fs.evidence.groups):continue
                got=candidate.project_sparse(fs.paired,self.residual_limit) if self.residual_limit else None
                if not self.residual_limit:
                    plain=candidate.project(fs.paired)
                    if plain is not None:got=(plain,0)
                if got is not None and (coeff is None or len(got[0])<len(coeff)):
                    coeff,residual=got;c=candidate
            if coeff is None:x=free(fs.paired);sl=ManifoldSlot(slot,len(x),None)
            else:x=coeff;sl=ManifoldSlot(slot,len(x),c.digest,residual)
            items.append((sl,x,fs.paired))
        old={_layout(p.slots):p for p in self.pages} if trusted else {}
        results=_pack(items,self.width,self.seed,old,by_digest) if items else []
        pages=tuple(p for p,_ in results);h=_digest(b,self.predicates,self.width,self.seed,self.charts,pages,self.residual_limit)
        require(b._atlas.epoch==epoch and all(c.current() for c in self.charts),"concurrent modification")
        result=ManifoldMemory(b,self.predicates,self.width,self.seed,self.charts,epoch,pages,h,tuple(kind for _,kind in results),self._binding,self.residual_limit)
        object.__setattr__(result,"_validated_generation",h)
        return result
    def recover(self,key):
        if not self.current():return "stale",None
        if not self.content_current():return "interference",None
        charts={c.digest:c for c in self.charts}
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
        charts={c.digest:c for c in self.charts};pending=set(keys);result={}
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
        return dict(pages=len(self.pages),slots=len(slots),compressed=sum(s.chart is not None for s in slots),
                    coefficients=sum(s.count for s in slots),residual_slots=sum(bool(s.residual) for s in slots),payload=sum(len(p.signal) for p in self.pages),
                    directory=len(_directory(self.owner,self.predicates,self.width,self.seed,self.charts,self.pages,self.residual_limit)),
                    chart_bytes=sum(c.nbytes() for c in self.charts),generation_and_epoch=len(self.generation)+8)
