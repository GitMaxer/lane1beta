"""Transactional local count update under an explicitly frozen source topology.
Verify old and new canonical source records; fit-count deltas never depend on
HELD or answer tokens. CAL/GUARD are re-qualified; topology is not reselected.
This is a research-side candidate, not an automatic production authority.
"""
from dataclasses import dataclass
from hashlib import sha256
import json,time
import numpy as np
from ..hkb.contract import require,encode
from ..global_merge.experience_core import ExperienceCore
from ..blue_wave17_hypergraph.hypergraph import _observations_on_body
from ..blue_wave18_context_charts.charts import Factor,Model,seal,_ll,_lower
from .fixture import Source
from .authority import issue,issued
from .wave22_cached_read import read as verified_cached_read
from ..blue_wave17_hypergraph.benchmark import FACETS

def read(owner,cohorts):
    require(type(owner)is ExperienceCore and type(cohorts)is tuple,'canonical source')
    generation=owner.digest();scope=json.loads(owner.snapshot())['payload']['scope'];_,body=owner.views()
    parsed=[];ids=set();groups=set();locs=[]
    for fq,tq,gq in cohorts:
        parts=tuple(tuple(_observations_on_body(body,scope,q,FACETS,part))for q,part in ((fq,'fit'),(tq,'validate'),(gq,'validate')))
        require(min(map(len,parts))>=24,'independent minima')
        loc=parts[0][0].location;require(loc not in locs and all(r.location==loc for part in parts for r in part),'unique actual context chart')
        locs.append(loc)
        for part in parts:
            for r in part:
                require(r.entity not in ids and not groups.intersection(r.groups),'independent sources');ids.add(r.entity);groups.update(r.groups)
        parsed.append(parts)
    require(owner.digest()==generation,'stable owner through capture')
    pin=sha256(encode([(r.entity,r.pins)for p in parsed for part in p for r in part])).hexdigest()
    return tuple(parsed),tuple(locs),pin

def _array(a):
    return np.asarray([r.labels for r in a],int)

@dataclass(frozen=True)
class Ledger:
    owner_pin:str
    source_pin:str
    query_pin:str
    locations:tuple
    records:tuple
    def digest(self):
        return sha256(encode(dict(owner=self.owner_pin,source=self.source_pin,query=self.query_pin,locations=self.locations,records=[[[vars(r)for r in p]for p in c]for c in self.records]))).hexdigest()

def query_pin(cohorts):
    return sha256(encode([[[sha256(q if isinstance(q,bytes) else encode(q)).hexdigest()for q in group]for group in cohort]for cohort in cohorts])).hexdigest()

def compile_ledger(source,cohorts,*,reader=read):
    require(reader is read or reader is verified_cached_read,'verified source reader only');require(type(source)is Source and source.model.current(source.owner),'current canonical source')
    generation=source.owner.digest();parsed,locs,pin=reader(source.owner,cohorts)
    require(source.owner.digest()==generation and source.model.current(source.owner),'source changed during ledger capture')
    require(pin==source.model.source_pin and locs==source.model.locations,'exact compiled roster')
    return issue(Ledger(generation,pin,query_pin(cohorts),locs,parsed))

def refit(old_source,new_owner,cohorts,ledger,*,reader=read):
    require(reader is read or reader is verified_cached_read,'verified source reader only');require(type(old_source)is Source and old_source.model.current(old_source.owner),'current old source')
    m=old_source.model;require(m.method=='local_shared_theta'and all(f.mode=='local'for c in m.charts for f in c),'fixed local family required')
    started=time.perf_counter()
    qp=query_pin(cohorts)
    require(type(ledger)is Ledger and issued(ledger) and (ledger.owner_pin,ledger.source_pin,ledger.query_pin)==(old_source.owner.digest(),m.source_pin,qp),'issued current verified source ledger')
    old,locs,pin=ledger.records,ledger.locations,ledger.source_pin
    old_generation=old_source.owner.digest();new_generation=new_owner.digest()
    new,locs1,pin1=reader(new_owner,cohorts)
    require(old_source.owner.digest()==old_generation and new_owner.digest()==new_generation and m.current(old_source.owner),'source changed during ledger capture')
    require(locs==locs1==m.locations and pin==m.source_pin and new_generation!=old_generation,'matched source lineage')
    local=[];changes=[];touches=0
    for i,(before,after) in enumerate(zip(old,new,strict=True)):
        for b,a in zip(before,after,strict=True):
            require(tuple((r.entity,r.groups,r.location)for r in b)==tuple((r.entity,r.groups,r.location)for r in a),'fixed verified independent roster')
        X=_array(before[0]);Y=_array(after[0]);changed=np.flatnonzero(np.any(X!=Y,axis=1));changes.append(len(changed));fs=[]
        for f in m.charts[i]:
            a=np.asarray(f.local,dtype=int).reshape((3,)*len(f.axes)).copy()
            # Verify conservation against actual old FIT count, fail closed.
            exact=np.zeros_like(a);np.add.at(exact,tuple(X[:,f.axes].T),1);require(np.array_equal(a,exact),'old local count mismatch')
            old_coord=X[changed][:,f.axes];new_coord=Y[changed][:,f.axes]
            diff=np.any(old_coord!=new_coord,axis=1);touches+=2*int(diff.sum())
            if diff.any():
                np.add.at(a,tuple(old_coord[diff].T),-1);np.add.at(a,tuple(new_coord[diff].T),1)
            require((a>=0).all()and a.sum()==len(Y),'conserved nonnegative local counts')
            fs.append(a)
        local.append(fs)
    pool=[sum(local[i][j]for i in range(len(local)))for j in range(len(m.topology))]
    charts=[];guard=[]
    for i,(a,_,g) in enumerate(new):
        q=tuple(Factor(ax,sep,tuple(map(int,p.ravel())),tuple(map(int,f.ravel())),'local')for (ax,sep),p,f in zip(m.topology,pool,local[i],strict=True))
        Y=_array(g);X=_array(a)
        independent=[]
        for j in range(len(FACETS)):
            c=tuple(map(int,np.bincount(X[:,j],minlength=3)))
            independent.append(Factor((j,),(),c,c,'local'))
        delta=_ll(q,Y)-_ll(independent,Y);prior=_ll(q,Y)-_ll(m.charts[i],Y);gain=_lower(delta);prior_lower=_lower(prior)
        # Separate calibration evidence from canonical storage. Refusal remains
        # possible even when count update itself is exact.
        guard.append(dict(context=i,fit_changed=changes[i],gain_lower=gain,prior_lower=prior_lower,nll=float(-_ll(q,Y).mean()),qualified=bool(gain>0 and prior_lower>=-.05)))
        charts.append(q)
    # Model diagnostic registration only; do not activate unqualified charts.
    require(old_source.owner.digest()==old_generation and new_owner.digest()==new_generation and m.current(old_source.owner),'source changed before ledger issue')
    model=seal(Model(new_generation,m.facets,locs,m.topology,pin1,tuple(charts),tuple(x['qualified']for x in guard),'local_shared_theta'))
    next_ledger=issue(Ledger(new_generation,pin1,qp,locs1,new))
    return Source(new_owner,model,old_source.axes,locs),next_ledger,dict(guard=guard,changed_fit=changes,changed_count_cells=touches,seconds=time.perf_counter()-started,theta_fixed=True,old_source_reads=0)
