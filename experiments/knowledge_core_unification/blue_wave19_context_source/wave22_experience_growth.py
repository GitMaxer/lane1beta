"""Append/revoke independent FIT observations under fixed topology.
Separate contract from revision-only ledger: old retained source records and
TUNE/GUARD are byte-identical; added/revoked groups must actually appear/
disappear in the canonical HKB journal. New observations are not predictions.
"""
from hashlib import sha256
import json,time
import numpy as np
from ..hkb.contract import encode,require
from ..blue_wave18_context_charts.charts import Factor,Model,seal,_ll,_lower
from ..blue_wave17_hypergraph.benchmark import FACETS
from .fixture import Source
from .authority import issue,issued
from .wave22_ledger import Ledger,query_pin
from .wave22_cached_read import read

def active_groups(owner):
    d=json.loads(owner.snapshot())['payload']['hkb']['actions'];live={}
    for op,r in d:
        if op=='write':live[r['source']]=r['group']
        elif op=='revoke':live.pop(r[0],None)
        else:raise ValueError('unknown source action')
    return set(live.values())

def advance(old,new_owner,old_cohorts,new_cohorts,ledger):
    t=time.perf_counter();m=old.model
    require(type(old)is Source and m.current(old.owner) and m.method=='local_shared_theta','current fixed local model')
    require(type(ledger)is Ledger and issued(ledger) and (ledger.owner_pin,ledger.source_pin,ledger.query_pin)==(old.owner.digest(),m.source_pin,query_pin(old_cohorts)),'verified old roster')
    old_generation=old.owner.digest();new_generation=new_owner.digest()
    require(old_generation!=new_generation,'distinct actual current owner')
    A=ledger.records;B,loc,pin=read(new_owner,new_cohorts)
    require(old.owner.digest()==old_generation and new_owner.digest()==new_generation and m.current(old.owner),'source changed during growth capture')
    require(loc==ledger.locations==m.locations,'fixed typed contexts')
    for o,n in zip(old_cohorts,new_cohorts,strict=True):require(o[1:]==n[1:],'unchanged TUNE/GUARD query roster')
    old_groups=active_groups(old.owner);new_groups=active_groups(new_owner)
    local=[];changes=[];touches=0
    for i,(before,after) in enumerate(zip(A,B,strict=True)):
        require(before[1:]==after[1:],'unchanged TUNE/GUARD actual source records')
        u={r.entity:r for r in before[0]};v={r.entity:r for r in after[0]}
        require(len(u)==len(before[0])and len(v)==len(after[0]),'unique exact roster')
        require(all(u[k]==v[k]for k in u.keys()&v.keys()),'retained source observation changed; revision is separate')
        add=[v[k]for k in sorted(v.keys()-u.keys())];remove=[u[k]for k in sorted(u.keys()-v.keys())]
        require(all(not(old_groups&set(r.groups))and set(r.groups)<=new_groups for r in add),'added FIT groups not independently new')
        require(all(not(new_groups&set(r.groups))and set(r.groups)<=old_groups for r in remove),'removed FIT group remains active; roster omission is not revocation')
        require(not(add and remove),'separate append/revoke transaction required')
        changes.append(dict(context=i,added=len(add),revoked=len(remove)))
        fs=[];X=np.asarray([r.labels for r in before[0]],int);Y=np.asarray([r.labels for r in after[0]],int)
        for f in m.charts[i]:
            arr=np.asarray(f.local,int).reshape((3,)*len(f.axes)).copy()
            exact=np.zeros_like(arr);np.add.at(exact,tuple(X[:,f.axes].T),1);require(np.array_equal(arr,exact),'old local count witness mismatch')
            for rs,delta in ((add,1),(remove,-1)):
                if rs:
                    coords=np.asarray([r.labels for r in rs],int)[:,f.axes];np.add.at(arr,tuple(coords.T),delta);touches+=len(rs)
            require((arr>=0).all()and arr.sum()==len(Y),'conserved source counts')
            direct=np.zeros_like(arr);np.add.at(direct,tuple(Y[:,f.axes].T),1);require(np.array_equal(arr,direct),'full fixed topology direct count parity')
            fs.append(arr)
        local.append(fs)
    require(sum(c['added']+c['revoked']for c in changes)>0,'actual new experience or actual revocation required')
    pool=[sum(local[i][j]for i in range(len(local)))for j in range(len(m.topology))];charts=[];guard=[]
    for i,(a,_,g) in enumerate(B):
        q=tuple(Factor(ax,sep,tuple(map(int,p.ravel())),tuple(map(int,f.ravel())),'local')for (ax,sep),p,f in zip(m.topology,pool,local[i],strict=True))
        Y=np.asarray([r.labels for r in g],int);X=np.asarray([r.labels for r in a],int)
        independent=[]
        for j in range(len(FACETS)):
            c=tuple(map(int,np.bincount(X[:,j],minlength=3)));independent.append(Factor((j,),(),c,c,'local'))
        gain=_lower(_ll(q,Y)-_ll(independent,Y));prior=_lower(_ll(q,Y)-_ll(m.charts[i],Y))
        guard.append(dict(context=i,gain_lower=gain,prior_lower=prior,qualified=bool(gain>0 and prior>=-.05)))
        charts.append(q)
    require(old.owner.digest()==old_generation and new_owner.digest()==new_generation and m.current(old.owner),'source changed before growth issue')
    model=seal(Model(new_generation,m.facets,loc,m.topology,pin,tuple(charts),tuple(r['qualified']for r in guard),'local_shared_theta'))
    new=Source(new_owner,model,old.axes,loc);L=issue(Ledger(new_generation,pin,query_pin(new_cohorts),loc,B))
    return new,L,dict(changes=changes,guard=guard,exact_direct_counts=True,touched_count_cells=touches,seconds=time.perf_counter()-t)
