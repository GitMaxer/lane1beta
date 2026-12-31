"""M373 actual observed HDC semantic ranking adaptive width under CAL.
Fixed 4096D packed atlas, source-qualified hierarchy fields, candidate
queries include actual same-parent neighbors + random controls; 4096D
ranking is numerical reference, not ground-truth meaning or relation.
No human labels; CAL policy on independent query roots, held comparison.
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
from .adaptive_semantic_width import stability,fit_thresholds,select_width,scores,winner
WIDTHS=(256,512,1024,2048,4096)
def run(seed,ids,graph,sources):
    rng=np.random.default_rng(seed+373000);a=RelationAtlas(ids,REL,seed,4096,packed=True,packed_popcount=True);o=TypedRelationComposition(a,sources,widths=WIDTHS,prepared_prefix=True,split_fallback=True,shard_fallback=True);f=HierarchicalSourceField(o,one_hop_limit=256,incremental_degree=True);p=o.pin();parents=defaultdict(list)
    for s,es in graph.items():
        for r,t in es:
            if r=='hypernym':parents[t].append(s)
    root_pool=sorted(s for s,es in graph.items() if any(r=='hypernym' and len(parents[t])>=3 for r,t in es));allroots=sorted(graph);records=[];cache={}
    def read(s,w):
        k=(s,w)
        if k not in cache:
            x=f.read(s,expected_pin=p,width=w,mode='specific')
            if x is None or not f.verify(x,expected_pin=p) or np.linalg.norm(x.field)<1e-12:raise ValueError('qualified observed hierarchy field')
            cache[k]=x.field
        return cache[k]
    start=time.perf_counter()
    # Distinct query roots; candidate overlap permitted but no human labels.
    for i in rng.permutation(len(root_pool))[:64]:
        q=root_pool[i];related=sorted({s for r,t in graph[q] if r=='hypernym' for s in parents[t] if s!=q});n=min(12,len(related));near=[related[i]for i in rng.permutation(len(related))[:n]];other=[s for s in allroots if s!=q and s not in set(near)];far=[other[i]for i in rng.permutation(len(other))[:32-n]];cand=sorted(near+far);res={}
        for w in WIDTHS:
            x=read(q,w);C=np.stack([read(s,w)for s in cand]);res[w]=stability(x,C)
        ref=res[4096]['winner']
        if ref is None:continue
        records.append(dict(reference=ref,scores=res,near=int(cand[ref] in near)))
        if len(records)%16==0:print(seed,'qualified query roots',len(records),flush=True)
    split=len(records)//2;cal=records[:split];held=records[split:];thresholds=fit_thresholds(cal,WIDTHS)
    def audit(rows):
        fixed={str(w):sum(r['scores'][w]['winner']==r['reference']for r in rows)for w in WIDTHS};selection=[select_width(r['scores'],WIDTHS,thresholds)for r in rows];correct=sum(j==r['reference']for (w,j),r in zip(selection,rows));return dict(queries=len(rows),fixed_exact_reference_winner=fixed,adaptive_exact_reference_winner=correct,selected_widths={str(w):sum(x==w for x,_ in selection)for w in WIDTHS},mean_final_width=float(np.mean([w for w,_ in selection])),mean_cumulative_requested_width=float(np.mean([sum(x for x in WIDTHS if x<=w) for w,_ in selection])),near_reference=sum(r['near']for r in rows))
    return dict(seed=seed,atlas_ids=len(ids),atlas_key_bytes=a.key_storage_bytes,queries=len(records),thresholds={str(k):v for k,v in thresholds.items()},cal=audit(cal),held=audit(held),cached_fields=len(cache),seconds=time.perf_counter()-start)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();ids,g,s=load(a.assets/'oewn'/'english-wordnet-2025-json.zip');panels=[]
    for seed in (373101,373111,373121):
        x=run(seed,ids,g,s);panels.append(x);print(x,flush=True)
        a.out.write_text(json.dumps(dict(scope='actual observed hierarchy numeric rank adaptive nested widths under independent CAL; 4096 reference not semantic truth, coordinate budget not runtime acceleration',source=OEWN_URL,archive_sha=OEWN_SHA,panels=panels,complete=len(panels)==3),indent=2,sort_keys=True)+'\n')
