"""M375 certified progressive numeric ranking vs full 4096D cosine.
Resident actual source-qualified hierarchy fields, same primary bank
across independent queries. Compare dot-coordinate work and measured
warm timing separately from preparation; exact winner, not fact truth.
"""
import argparse,json,time
from pathlib import Path
from collections import defaultdict
import numpy as np
from .benchmark_oewn_relation_composition import load
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL,REL
from .typed_semantic_microzone import RelationAtlas
from .typed_relation_composition import TypedRelationComposition
from .hierarchical_source_field import HierarchicalSourceField
from .adaptive_semantic_width import scores,winner
from .certified_semantic_rank import PreparedSemanticBank
def run(seed,ids,graph,sources):
    rng=np.random.default_rng(seed+375000);a=RelationAtlas(ids,REL,seed,4096,packed=True,packed_popcount=True);o=TypedRelationComposition(a,sources,widths=(256,512,1024,2048,4096),prepared_prefix=True,split_fallback=True,shard_fallback=True);f=HierarchicalSourceField(o,one_hop_limit=256,incremental_degree=True);p=o.pin();parents=defaultdict(list)
    for s,es in graph.items():
        for r,t in es:
            if r=='hypernym':parents[t].append(s)
    root_pool=sorted(s for s,es in graph.items() if any(r=='hypernym' and len(parents[t])>=3 for r,t in es));queries=[root_pool[i]for i in rng.permutation(len(root_pool))[:48]];qset=set(queries);candidates=set()
    for q in queries:
        near=sorted({s for r,t in graph[q] if r=='hypernym' for s in parents[t] if s not in qset})
        for i in rng.permutation(len(near))[:4]:candidates.add(near[i])
    far=sorted(set(graph)-qset-candidates);candidates.update(far[i]for i in rng.permutation(len(far))[:max(0,256-len(candidates))]);candidates=sorted(candidates)
    def read(s):
        x=f.read(s,expected_pin=p,width=4096,mode='specific');assert x is not None and f.verify(x,expected_pin=p);return x.field
    t=time.perf_counter();C=np.stack([read(s)for s in candidates]);Q=np.stack([read(s)for s in queries]);projection=time.perf_counter()-t;arms={}
    for block in (256,512,1024):
        t=time.perf_counter();bank=PreparedSemanticBank(C,block=block);prepare=time.perf_counter()-t;rows=[];times={'full':[],'progressive':[]}
        for q in Q:
            ref=winner(scores(q,C))[0];got=bank.rank(q);assert got['winner']==ref
            for rep in range(3):
                for mode in ('full','progressive') if rep%2==0 else ('progressive','full'):
                    t=time.perf_counter();x=winner(scores(q,C))[0] if mode=='full' else bank.rank(q)['winner'];times[mode].append(time.perf_counter()-t);assert x==ref
            rows.append(got)
        arms[str(block)]=dict(prepare_seconds=prepare,full_median_seconds=float(np.median(times['full'])),progressive_median_seconds=float(np.median(times['progressive'])),exact_winners=len(rows),coordinate_work=sum(r['coords']for r in rows),full_coordinate_work=len(rows)*len(C)*4096,rows=rows)
    return dict(seed=seed,queries=len(Q),candidates=len(C),source_projection_seconds=projection,arms=arms)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();ids,g,s=load(a.assets/'oewn'/'english-wordnet-2025-json.zip');panels=[]
    for seed in (375101,375111,375121):
        x=run(seed,ids,g,s);panels.append(x);print(seed,{k:{z:v[z]for z in ('exact_winners','coordinate_work','full_coordinate_work','full_median_seconds','progressive_median_seconds')}for k,v in x['arms'].items()},flush=True)
        a.out.write_text(json.dumps(dict(scope='resident actual source hierarchy 4096D cosine exact progressive ranking, Cauchy-Schwarz suffix bound, no semantic truth or organism performance claim',source=OEWN_URL,archive_sha=OEWN_SHA,panels=panels,complete=len(panels)==3),indent=2,sort_keys=True)+'\n')
