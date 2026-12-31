"""M311 actual OEWN complete qualified path comparison with incremental
prefix score reuse. Same atlas, source rows, candidate ties, proofs and
source revocation. Cold per-owner query caches, detached CPU only.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from .benchmark_oewn_relation_composition import load,oracle
from .benchmark_oewn_degree_composition import degree
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL,REL
from .typed_semantic_microzone import RelationAtlas
from .typed_relation_composition import TypedRelationComposition

def run(seed,ids,graph,sources):
    atlas=RelationAtlas(ids,REL,seed,1024);rng=np.random.default_rng(seed+311000);roots=list(rng.permutation(sorted(graph)));spec=[];strata={(1,3):0,(4,10):0,(11,100000):0}
    for root in roots:
        for roles in (('hypernym','hypernym'),('hypernym','hypernym','hypernym'),('hypernym','mero_part')):
            d=degree(graph,root,roles);gold,un=oracle(graph,root,roles)
            if d<1 or (not gold and not un):continue
            key=next(k for k in strata if k[0]<=d<=k[1])
            if strata[key]>=12:continue
            spec.append((root,roles,d,gold,un));strata[key]+=1
        if len(spec)>=36:break
    owners=[TypedRelationComposition(atlas,sources,split_fallback=True,prepared_prefix=b) for b in (False,True)];out=[None,None];times=[0.,0.]
    for arm in ([0,1] if seed%2 else [1,0]):
        o=owners[arm];p=o.pin();t=time.perf_counter();rs=[o.query(root,roles,expected_pin=p) for root,roles,d,gold,un in spec];times[arm]=time.perf_counter()-t;out[arm]=rs
    exact=proofs=targets=0
    for x,y,(_,_,d,gold,un) in zip(*out,spec):
        assert (x.paths,x.witnesses,x.unresolved,x.status)==(y.paths,y.witnesses,y.unresolved,y.status);assert set(y.paths)<=set(gold);exact+=1;proofs+=len(y.witnesses);targets+=len(y.paths)
    target=next(x.paths[0] for x in out[0] if x.paths and len(x.paths[0])>=3);row=target[1];dest=target[2];role=next(x.roles[1] for x in out[0] if target in x.paths);source=next(x for x in sources if x.subject==row);updated=[];stale=0
    for i,o in enumerate(owners):
        old=o.pin();new=o.revoke(row,role,dest,expected_pin=old,expected_source=source.digest());assert o.query(spec[0][0],spec[0][1],expected_pin=old) is None;stale+=1;updated.append([o.query(root,roles,expected_pin=new) for root,roles,d,gold,un in spec])
    for x,y in zip(*updated):assert (x.paths,x.witnesses,x.unresolved,x.status)==(y.paths,y.witnesses,y.unresolved,y.status)
    return dict(seed=seed,queries=len(spec),exact_queries=exact,exact_witnesses=proofs,exact_paths=targets,updated_exact=len(spec),stale_refusals=stale,scalar_time=times[0],prepared_time=times[1],speedup=times[0]/times[1],strata={str(k):v for k,v in strata.items()})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();ids,g,s=load(a.assets/'oewn'/'english-wordnet-2025-json.zip');panels=[]
    for seed in (311101,311112,311121):
        x=run(seed,ids,g,s);panels.append(x);print(x,flush=True)
    a.out.write_text(json.dumps(dict(scope='exact prepared prefix path composition and revocation on actual OEWN full atlas, detached CPU cold-cache comparison',source=OEWN_URL,archive_sha=OEWN_SHA,synsets=len(ids),panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
