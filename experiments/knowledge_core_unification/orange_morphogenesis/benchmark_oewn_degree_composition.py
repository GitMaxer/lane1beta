"""M306 stress typed composition on high-degree actual OEWN microzones.
Prestratify by max observed source degree along the query path, no decode
used to choose query. Compare fixed256, fixed1024, adaptive prefixes and
adaptive split fallback. Same full atlas, observed source inventory.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
from .benchmark_oewn_relation_composition import load,oracle
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL,REL
from .typed_semantic_microzone import RelationAtlas
from .typed_relation_composition import TypedRelationComposition

def degree(graph,root,roles):
    front=[root];mx=0
    for role in roles:
        nxt=[]
        for p in front:
            if p not in graph:continue
            mx=max(mx,len(graph[p]));nxt.extend(t for r,t in graph[p] if r==role)
        if len(nxt)>64:return -1
        front=nxt
    return mx

def run(seed,ids,graph,sources):
    atlas=RelationAtlas(ids,REL,seed,1024);rng=np.random.default_rng(seed+306000);roots=list(rng.permutation(sorted(graph)));spec=[];strata={(1,3):0,(4,10):0,(11,100000):0}
    for root in roots:
        for roles in (('hypernym','hypernym'),('hypernym','hypernym','hypernym'),('hypernym','mero_part')):
            d=degree(graph,root,roles);gold,un=oracle(graph,root,roles)
            if d<1 or (not gold and not un):continue
            key=next(k for k in strata if k[0]<=d<=k[1])
            if strata[key]>=8:continue
            spec.append((root,roles,d,gold,un));strata[key]+=1
        if len(spec)>=24:break
    res={}
    for arm,widths,split in (('fixed256',(256,),False),('fixed1024',(1024,),False),('adaptive',(256,512,1024),False),('adaptive_split',(256,512,1024),True)):
        o=TypedRelationComposition(atlas,sources,widths=widths,split_fallback=split);p=o.pin();t=time.perf_counter();rows=[]
        for root,roles,d,gold,un in spec:
            x=o.query(root,roles,expected_pin=p);assert o.verify(x,expected_pin=p) and set(x.paths)<=set(gold);rows.append(dict(degree=d,hops=len(roles),expected=len(gold),got=len(x.paths),exact=x.paths==gold and un==(x.status=='unresolved'),oracle_unresolved=un,actual_unresolved=x.status=='unresolved',false_complete=un and x.status!='unresolved',witnesses=len(x.witnesses),split=sum(v.candidate.layout=='split' for _,v in x.witnesses),width_sum=sum(v.candidate.width for _,v in x.witnesses),max_width=max([v.candidate.width for _,v in x.witnesses],default=0)))
        res[arm]=dict(seconds=time.perf_counter()-t,rows=rows)
    return dict(seed=seed,queries=len(spec),strata={str(k):v for k,v in strata.items()},arms=res)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();ids,g,s=load(a.assets/'oewn'/'english-wordnet-2025-json.zip');result=[]
    for seed in (306101,306111,306121):
        z=run(seed,ids,g,s);result.append(z);print(seed,{k:{'exact':sum(r['exact'] for r in v['rows']),'got':sum(r['got'] for r in v['rows']),'expected':sum(r['expected'] for r in v['rows']),'split':sum(r['split'] for r in v['rows'])} for k,v in z['arms'].items()},flush=True)
    a.out.write_text(json.dumps(dict(scope='degree-stratified actual OEWN typed HDC composition, fixed/adaptive/split exact source verification',source=OEWN_URL,archive_sha=OEWN_SHA,synsets=len(ids),observed_subjects=len(s),panels=result,complete=True),indent=2,sort_keys=True)+'\n')
