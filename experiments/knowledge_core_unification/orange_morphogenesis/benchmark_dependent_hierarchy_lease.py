"""M349 owner-current hierarchy renewal across actual source mutations.
Explicit degree-only invalidation cases, unaffected exact nested proofs.
Fresh warmed counterpart and full affected lease recreation measured.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from .benchmark_oewn_relation_composition import load
from .benchmark_oewn_source_acquisition import held_rows
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL,REL
from .typed_semantic_microzone import RelationAtlas
from .typed_relation_composition import TypedRelationComposition
from .hierarchical_source_field import HierarchicalSourceField
from .dependent_hierarchy_lease import DependentHierarchyLease
def equal(x,y):
    return x.owner_pin==y.owner_pin and x.root==y.root and x.width==y.width and x.mode==y.mode and x.one_hop_limit==y.one_hop_limit and x.evidence==y.evidence and x.unresolved==y.unresolved and x.field_pin==y.field_pin and np.array_equal(x.field,y.field)
def run(seed,ids,graph,sources,held):
    rng=np.random.default_rng(seed+349001);a=RelationAtlas(ids,REL,seed,1024,packed=True,packed_popcount=True);o=TypedRelationComposition(a,sources,prepared_prefix=True,split_fallback=True,shard_fallback=True);p=o.pin();f=HierarchicalSourceField(o,incremental_degree=True,one_hop_limit=256);known={s.subject:s for s in sources}
    pool=sorted(s for s in graph if any(r=='hypernym' for r,t in graph[s]));roots=[str(x) for x in rng.choice(pool,size=24,replace=False)];spec=[(s,m) for s in roots for m in ('multi','specific')]
    t=time.perf_counter();leases=[DependentHierarchyLease(f,s,expected_pin=p,width=1024,mode=m) for s,m in spec];opening=time.perf_counter()-t
    deps={s for L in leases for s in L.dependencies};degree={s for L in leases for s in L.degree_dependencies}
    outside=sorted((s,t) for s,src in known.items() if s not in deps for r,t in src.edges if r=='hypernym' and t in degree);assert len(outside)>=4
    chosen=[]
    for i in rng.permutation(len(outside)):
        s,t=outside[i]
        if s not in {x[1] for x in chosen}:chosen.append(('degree-only',s,t))
        if len(chosen)>=4:break
    for s in roots[:4]:
        t=sorted(t for r,t in graph[s] if r=='hypernym')[0];chosen.append(('path',s,t))
    missing=sorted(deps&set(held));chosen.extend(('admit',str(s),None) for s in rng.choice(missing,size=min(4,len(missing)),replace=False));steps=[]
    for mode,s,dest in chosen:
        old=p
        if mode=='admit':p=o.admit_source(held[s],expected_pin=p)
        else:p=o.revoke(s,'hypernym',dest,expected_pin=p,expected_source=known[s].digest())
        assert all(L.read(expected_pin=old) is None for L in leases)
        # Warm current source path cache for both timings.
        warm=[f.read(r,expected_pin=p,width=1024,mode=m) for r,m in spec]
        t=time.perf_counter();fresh=[f.read(r,expected_pin=p,width=1024,mode=m) for r,m in spec];fresh_seconds=time.perf_counter()-t
        t=time.perf_counter();renew=[L.read(expected_pin=p) for L in leases];renew_seconds=time.perf_counter()-t
        n=changed=degree_only=path_ref=0;t=time.perf_counter()
        for i,(l,x,y) in enumerate(zip(leases,renew,fresh)):
            if x is not None:assert equal(x,y);n+=1
            else:
                if s in l.dependencies:path_ref+=1
                else:degree_only+=1;assert dest in l.degree_dependencies or mode=='admit'
                changed+=int(not np.array_equal(l._result.field,y.field));r,m=spec[i];leases[i]=DependentHierarchyLease(f,r,expected_pin=p,width=1024,mode=m)
        rebuild=time.perf_counter()-t;steps.append(dict(mode=mode,renewed=n,path_refused=path_ref,degree_only_refused=degree_only,changed_fields=changed,stale_owner_refusals=len(spec),fresh_seconds=fresh_seconds,renew_seconds=renew_seconds,rebuild_seconds=rebuild))
    return dict(seed=seed,fields=len(spec),initial_open_seconds=opening,steps=steps)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();path=a.assets/'oewn'/'english-wordnet-2025-json.zip';ids,g,s=load(path);h=held_rows(path,ids,g);panels=[]
    for seed in (349101,349111,349121):
        x=run(seed,ids,g,s,h);panels.append(x);print(seed,x,flush=True)
    a.out.write_text(json.dumps(dict(scope='exact selective hierarchy renewal including degree-only invalidation, actual source retraction and acquisition, warm current path cache comparator',source=OEWN_URL,archive_sha=OEWN_SHA,panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
