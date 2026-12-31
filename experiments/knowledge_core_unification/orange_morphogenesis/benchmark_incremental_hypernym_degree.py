"""M348 exact lazy owner hypernym degree metadata through actual transactions.
Degree is only broadness weighting, never candidate selection. Full fresh
Counter and identical HDC field/proof compare every update. Packed optional.
"""
import argparse,json,time
from pathlib import Path
from collections import Counter
import numpy as np
from .benchmark_oewn_relation_composition import load
from .benchmark_oewn_source_acquisition import held_rows
from .benchmark_observed_source_revision import packet
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL,REL
from .typed_semantic_microzone import RelationAtlas
from .typed_relation_composition import TypedRelationComposition
from .hierarchical_source_field import HierarchicalSourceField
def run(seed,ids,graph,sources,held):
    rng=np.random.default_rng(seed+348001);a=RelationAtlas(ids,REL,seed,1024,packed=True,packed_popcount=True);o=TypedRelationComposition(a,sources,prepared_prefix=True,split_fallback=True,shard_fallback=True);p=o.pin();fast=HierarchicalSourceField(o,incremental_degree=True,one_hop_limit=256);slow=HierarchicalSourceField(o,one_hop_limit=256)
    known={s.subject:s for s in sources};cur=dict(graph);roots=[str(x) for x in rng.choice(sorted(graph),size=24,replace=False)]
    affected=sorted(s for s in graph if any(r=='hypernym' for r,t in graph[s]));rev=[str(x) for x in rng.choice(affected,size=8,replace=False)]
    additions=sorted(s for s,x in held.items() if any(r=='hypernym' for r,t in x.edges));new=[str(x) for x in rng.choice(additions,size=4,replace=False)]
    # Include affected root fields and random unrelated fields.
    roots=tuple(dict.fromkeys(roots+rev));start=time.perf_counter();initial=o._current_hypernym_degree().copy();initial_seconds=time.perf_counter()-start;stats=[]
    for mode,s in [('admit',x) for x in new]+[('revoke',x) for x in rev[:4]]+[('revision',x) for x in rev[4:]]:
        before=o._current_hypernym_degree().copy();t=time.perf_counter()
        if mode=='admit':p=o.admit_source(held[s],expected_pin=p);cur[s]=set(held[s].edges)
        elif mode=='revoke':
            role,dest=sorted(e for e in cur[s] if e[0]=='hypernym')[0];p=o.revoke(s,role,dest,expected_pin=p,expected_source=known[s].digest());cur[s]=cur[s]-{(role,dest)}
        else:
            src=known[s];target=sorted(e for e in cur[s] if e[0]=='hypernym')[0];n=packet(src,set(src.edges)-{target});p=o.replace_source(n,expected_pin=p,expected_source=src.digest());cur[s]=set(n.edges)
        mutation_seconds=time.perf_counter()-t;st=time.perf_counter();d0=slow._degrees(p);scan=time.perf_counter()-st;st=time.perf_counter();d1=fast._degrees(p);incremental=time.perf_counter()-st;oracle=Counter(t for rs in cur.values() for r,t in rs if r=='hypernym');assert d0==d1==oracle
        # Warm identical current path cache before timing either arm. Force
        # full counter rebuild only in the scan arm to include real cost.
        warm=[fast.read(r,expected_pin=p,width=1024,mode='specific') for r in roots]
        assert all(v is not None for v in warm);slow._degree_pin=None
        st=time.perf_counter();x=[slow.read(r,expected_pin=p,width=1024,mode='specific') for r in roots];slow_seconds=time.perf_counter()-st;st=time.perf_counter();y=[fast.read(r,expected_pin=p,width=1024,mode='specific') for r in roots];fast_seconds=time.perf_counter()-st
        assert all(u.evidence==v.evidence and u.unresolved==v.unresolved and u.field_pin==v.field_pin and np.array_equal(u.field,v.field) for u,v in zip(x,y))
        stats.append(dict(mode=mode,degree_exact=True,changed_degree_targets=sum(before[k]!=d1[k] for k in set(before)|set(d1)),fields_exact=len(roots),mutation_seconds=mutation_seconds,full_scan_seconds=scan,incremental_read_seconds=incremental,full_batch_seconds=slow_seconds,incremental_batch_seconds=fast_seconds))
    return dict(seed=seed,roots=len(roots),initial_seconds=initial_seconds,steps=stats)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();path=a.assets/'oewn'/'english-wordnet-2025-json.zip';ids,g,s=load(path);h=held_rows(path,ids,g);panels=[]
    for seed in (348101,348111,348121):
        x=run(seed,ids,g,s,h);panels.append(x);print(seed,x,flush=True)
    a.out.write_text(json.dumps(dict(scope='exact lazy incremental hypernym degree weighting metadata on actual source mutations, full Counter and field proof controls',source=OEWN_URL,archive_sha=OEWN_SHA,panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
