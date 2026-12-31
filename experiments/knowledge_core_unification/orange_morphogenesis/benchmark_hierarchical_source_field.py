"""M313 actual source-current hierarchy from decoded paths and metadata,
independent graph oracle for vector parity and exact source-revoke locality.
Observed incomplete paths explicitly reported, no factual or execution claim.
"""
import argparse,json,math,time
from collections import Counter
from pathlib import Path
import numpy as np
from .benchmark_oewn_relation_composition import load,oracle
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL,REL
from .typed_semantic_microzone import RelationAtlas
from .typed_relation_composition import TypedRelationComposition
from .hierarchical_source_field import HierarchicalSourceField,RELW

def reference(atlas,graph,sid,mode,width,degree):
    v={sid:1.};levels=[];seen={sid}
    for role,w in RELW.items():
        ts={t for r,t in graph[sid] if r==role}
        for t in ts:v[t]=v.get(t,0.)+w/math.sqrt(len(ts))
        if role=='hypernym':levels.append(ts-{sid});seen|=ts
    for depth in (2,3):
        paths,un=oracle(graph,sid,('hypernym',)*depth);ts={p[-1] for p in paths}-seen;levels.append(ts);seen|=ts
        for t in ts:
            w=(.6 if depth==2 else .35)/math.sqrt(len(ts));w*=1/math.sqrt(1+math.log1p(degree[t])) if mode=='specific' else 1.;v[t]=v.get(t,0.)+w
    if mode=='specific':
        for t in levels[0]:v[t]-=.8/math.sqrt(len(levels[0]))*(1-1/math.sqrt(1+math.log1p(degree[t])))
    ts=sorted(v);h=np.asarray([v[t] for t in ts],dtype=np.float64)@atlas.key_rows([atlas.index[t] for t in ts],0,width).astype(np.float64);n=float(np.linalg.norm(h));return h/n if n>0 else h

def run(seed,ids,graph,sources):
    atlas=RelationAtlas(ids,REL,seed,1024);o=TypedRelationComposition(atlas,sources,split_fallback=True,prepared_prefix=True);f=HierarchicalSourceField(o);p=o.pin();rng=np.random.default_rng(seed+313000);chosen=[];strata={(1,3):0,(4,10):0,(11,100000):0}
    for sid in rng.permutation(sorted(graph)):
        d=len(graph[sid]);k=next((k for k in strata if k[0]<=d<=k[1]),None)
        if k is None or strata[k]>=12:continue
        chosen.append(sid);strata[k]+=1
        if len(chosen)>=36:break
    deg=Counter(t for sid,r in graph.items() for role,t in r if role=='hypernym');spec=[('multi',256),('specific',1024)];before={};start=time.perf_counter();exact=partial=0;err=[];discrepancies=[]
    for sid in chosen:
        for mode,w in spec:
            x=f.read(sid,expected_pin=p,width=w,mode=mode);assert x is not None and f.verify(x,expected_pin=p);y=reference(atlas,graph,sid,mode,w,deg);exact+=int(np.array_equal(x.field,y));err.append(float(np.max(abs(x.field-y))));partial+=int(bool(x.unresolved));before[sid,mode]=x
            if not np.array_equal(x.field,y):discrepancies.append(dict(subject=str(sid),degree=len(graph[sid]),mode=mode,partial=bool(x.unresolved),unresolved=[(q.roles,tuple((u[0],u[2]) for u in q.unresolved)) for q in x.evidence if q.unresolved],max_delta=err[-1]))
    pre=time.perf_counter()-start;target=next(x for x in before.values() if any(y.paths for y in x.evidence));y=next(y for y in target.evidence if y.paths);path=y.paths[0];sub=path[0];role=y.roles[0];dest=path[1];s=next(s for s in sources if s.subject==sub);p2=o.revoke(sub,role,dest,expected_pin=p,expected_source=s.digest());mut=graph.copy();mut[sub]=graph[sub]-{(role,dest)};deg2=deg.copy()
    if role=='hypernym':deg2[dest]-=1
    updated_exact=stale=unaffected=affected=0;err2=[]
    for (sid,mode),x in before.items():
        assert not f.verify(x,expected_pin=p2) and f.read(sid,expected_pin=p,width=x.width,mode=mode) is None;stale+=1;y=f.read(sid,expected_pin=p2,width=x.width,mode=mode);ref=reference(atlas,mut,sid,mode,x.width,deg2);updated_exact+=int(np.array_equal(y.field,ref));err2.append(float(np.max(abs(y.field-ref))));unaffected+=int(np.array_equal(x.field,y.field));affected+=int(not np.array_equal(x.field,y.field))
    return dict(seed=seed,queries=len(chosen),fields=len(before),exact_fields=exact,partial_fields=partial,max_error=max(err),discrepancies=discrepancies,updated_exact=updated_exact,updated_max_error=max(err2),stale_refusals=stale,unchanged_fields=unaffected,changed_fields=affected,seconds=pre,strata={str(k):v for k,v in strata.items()})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();ids,g,s=load(a.assets/'oewn'/'english-wordnet-2025-json.zip');panels=[]
    for seed in (313101,313111,313121):
        x=run(seed,ids,g,s);panels.append(x);print(x,flush=True)
    a.out.write_text(json.dumps(dict(scope='current qualified typed graph hierarchy field, exact source oracle, partial path status and selective source revocation',source=OEWN_URL,archive_sha=OEWN_SHA,synsets=len(ids),panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
