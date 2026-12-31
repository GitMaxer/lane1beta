"""M347 current selective renewal versus fresh qualified path traversal.
Actual OEWN source additions/withdrawals, exact independent oracle, no
stale result used. Prepared owner-private scope; no hostile write guarantee.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from .benchmark_oewn_relation_composition import load,oracle
from .benchmark_oewn_source_acquisition import held_rows
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL,REL
from .typed_semantic_microzone import RelationAtlas
from .typed_relation_composition import TypedRelationComposition
from .dependent_path_lease import DependentPathLease
def run(seed,ids,graph,sources,held):
    rng=np.random.default_rng(seed+347001);a=RelationAtlas(ids,REL,seed,1024,packed=True,packed_popcount=True);o=TypedRelationComposition(a,sources,prepared_prefix=True,split_fallback=True,shard_fallback=True);p=o.pin();qs=[]
    for root in rng.permutation(sorted(graph)):
        for roles in [('hypernym','hypernym'),('hypernym','hypernym','hypernym'),('mero_part','hypernym')]:
            g,un=oracle(graph,root,roles)
            if g or un:qs.append((str(root),roles))
        if len(qs)>=96:break
    qs=qs[:96];t=time.perf_counter();leases=[DependentPathLease(o,r,rr,expected_pin=p) for r,rr in qs];opening=time.perf_counter()-t
    deps={s for L in leases for s in L.dependencies};observed={s.subject:s for s in sources};missing=sorted(deps&set(held));seen=sorted(s for s in deps&set(observed) if observed[s].edges)
    assert len(missing)>=4 and len(seen)>=4;mut=[('admit',s) for s in rng.choice(missing,size=4,replace=False)]+[('revoke',s) for s in rng.choice(seen,size=4,replace=False)];current=dict(graph);steps=[]
    for mode,s in mut:
        old=p
        if mode=='admit':p=o.admit_source(held[s],expected_pin=p);current[s]=set(held[s].edges)
        else:
            src=observed[s];r,t=sorted(current[s])[0];p=o.revoke(s,r,t,expected_pin=p,expected_source=src.digest());current[s]=current[s]-{(r,t)}
        assert all(L.read(expected_pin=old) is None for L in leases)
        start=time.perf_counter();renew=[L.read(expected_pin=p) for L in leases];lease_time=time.perf_counter()-start
        start=time.perf_counter();fresh=[o.query(r,rr,expected_pin=p) for r,rr in qs];fresh_time=time.perf_counter()-start
        affected=sum(s in L.dependencies for L in leases);n=stale=exact=0
        for i,(l,x,y) in enumerate(zip(leases,renew,fresh)):
            r,rr=qs[i];g,un=oracle(current,r,rr);assert set(y.paths)<=set(g);exact+=int(y.paths==g and (y.status=='unresolved')==un)
            if x is not None:assert x==y and s not in l.dependencies;n+=1
            else:
                assert s in l.dependencies;stale+=1;leases[i]=DependentPathLease(o,r,rr,expected_pin=p)
        assert affected==stale
        steps.append(dict(mode=mode,renewed=n,affected_refused=stale,stale_owner_refusals=len(qs),current_oracle_exact=exact,lease_seconds=lease_time,fresh_seconds=fresh_time))
    return dict(seed=seed,queries=len(qs),initial_open_seconds=opening,steps=steps)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();path=a.assets/'oewn'/'english-wordnet-2025-json.zip';ids,g,s=load(path);h=held_rows(path,ids,g);panels=[]
    for seed in (347101,347111,347121):
        x=run(seed,ids,g,s,h);panels.append(x);print(seed,x,flush=True)
    a.out.write_text(json.dumps(dict(scope='selective original owner current proof renewal across real held source acquisitions and observed relation withdrawals, exact fresh traversal comparator',source=OEWN_URL,archive_sha=OEWN_SHA,panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
