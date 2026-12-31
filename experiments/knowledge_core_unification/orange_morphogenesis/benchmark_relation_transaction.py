"""M336 actual OEWN source-local transactional withdrawal with fault injection.
Staged joint/split/shard derived zones are not published until all succeed;
compare current proofs after failed transaction and fresh independent
source reconstruction after two actual edge revocations per query.
"""
import argparse,json,time
from pathlib import Path
from collections import Counter
from unittest.mock import patch
import numpy as np
from .benchmark_oewn_relation_composition import load
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL,REL
from .typed_semantic_microzone import RelationAtlas,RelationSource
from .typed_relation_composition import TypedRelationComposition
from .sharded_relation_role import ShardedRelationRole

def run(seed,ids,sources):
    atlas=RelationAtlas(ids,REL,seed,1024);rng=np.random.default_rng(seed+336000);choices=[]
    for s in sources:
        for r,n in Counter(r for r,t in s.edges).items():
            if 25<=n<=200:choices.append((s,r,n))
    results=[]
    for j in rng.permutation(len(choices))[:48]:
        s,r,n=choices[j];control=next(x for x in sources if x.subject!=s.subject and any(rr=='hypernym' for rr,t in x.edges));o=TypedRelationComposition(atlas,[s,control],split_fallback=True,prepared_prefix=True,shard_fallback=True);p=o.pin();x=o.query(s.subject,(r,),expected_pin=p,frontier_limit=256);y=o.query(control.subject,('hypernym',),expected_pin=p);want={t for rr,t in s.edges if rr==r}
        if set(z[-1] for z in x.paths)!=want or not o._shards:continue
        old_z=dict(o._zones);old_s=dict(o._shards);old_diag={k:v.diagnostic() for k,v in old_z.items()};first=sorted(want)[0]
        with patch.object(ShardedRelationRole,'revoke',side_effect=RuntimeError('injected later-stage failure')):
            try:o.revoke(s.subject,r,first,expected_pin=p,expected_source=s.digest())
            except RuntimeError:pass
            else:raise AssertionError('injected failure must abort')
        assert o.pin()==p and o._zones==old_z and o._shards==old_s and old_diag=={k:v.diagnostic() for k,v in o._zones.items()} and o.verify(x,expected_pin=p,frontier_limit=256) and o.verify(y,expected_pin=p);removed=[];updates=[]
        for target in sorted(want)[:2]:
            t0=time.perf_counter();q=o.revoke(s.subject,r,target,expected_pin=p,expected_source=s.digest());elapsed=time.perf_counter()-t0;removed.append((r,target));assert o.query(s.subject,(r,),expected_pin=p,frontier_limit=256) is None;z=o.query(s.subject,(r,),expected_pin=q,frontier_limit=256);u=o.query(control.subject,('hypernym',),expected_pin=q);assert u.paths==y.paths and u.witnesses==y.witnesses
            refsrc=RelationSource.observe(s.subject,s.raw_pin,set(s.edges)-set(removed));ref=TypedRelationComposition(atlas,[refsrc,control],split_fallback=True,prepared_prefix=True,shard_fallback=True);refz=ref.query(s.subject,(r,),expected_pin=ref.pin(),frontier_limit=256);assert z.paths==refz.paths and z.status==refz.status;updates.append(dict(seconds=elapsed,paths=len(z.paths),oracle_exact=z.paths==tuple(sorted((s.subject,v) for v in want-set(t for rr,t in removed))),unaffected_exact=True));p=q
        results.append(dict(degree=n,role=r,failed_transaction_unchanged=True,updates=updates));
        if len(results)>=8:break
    return dict(seed=seed,cases=results,source_roles=len(results))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();ids,g,s=load(a.assets/'oewn'/'english-wordnet-2025-json.zip');panels=[]
    for seed in (336101,336111,336121):
        x=run(seed,ids,s);panels.append(x);print(seed,x,flush=True)
    a.out.write_text(json.dumps(dict(scope='actual high degree OEWN source-local staged transaction with injected later-shard failure, reconstruction parity',source=OEWN_URL,archive_sha=OEWN_SHA,panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
