"""M339: atomic online revision of an existing source subject.
Controlled disclosure of different subsets of actual OEWN source rows;
not a new WordNet release or independent factual source. New packet hashes
identify actual recorded subsets, not invented asserted edges. Test new
knowledge geometry plus old receipts, late-stage faults and unaffected M.
"""
import argparse,json,time
from pathlib import Path
from collections import Counter
from hashlib import sha256
from unittest.mock import patch
import numpy as np
from .benchmark_oewn_relation_composition import load
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL,REL
from .typed_semantic_microzone import RelationAtlas,RelationSource
from .typed_relation_composition import TypedRelationComposition
from .sharded_relation_role import ShardedRelationRole
from .hierarchical_source_field import HierarchicalSourceField

def packet(s,edges):
    rows=tuple(sorted(edges));return RelationSource.observe(s.subject,sha256(repr(('controlled-actual-observation-packet-v1',s.raw_pin,s.subject,rows)).encode()).hexdigest(),rows)
def run(seed,ids,sources):
    a=RelationAtlas(ids,REL,seed,1024,packed=True);rng=np.random.default_rng(seed+339000);options=[]
    for s in sources:
        for r,n in Counter(r for r,t in s.edges).items():
            if 12<=n<=160:options.append((s,r,n))
    results=[]
    for j in rng.permutation(len(options)):
        s,r,n=options[j];role=sorted(t for rr,t in s.edges if rr==r);other={e for e in s.edges if e[0]!=r};p0=packet(s,other|{(r,t) for t in role[:n//2]});p1=packet(s,other|{(r,t) for t in role[1:n]})
        c=next(x for x in sources if x.subject!=s.subject and any(rr=='hypernym' for rr,t in x.edges) and x.subject not in set(role));owner=lambda x:TypedRelationComposition(a,[x,c],prepared_prefix=True,split_fallback=True,shard_fallback=True)
        o=owner(p0);f=HierarchicalSourceField(o,one_hop_limit=256);p=o.pin();x=o.query(s.subject,(r,),expected_pin=p,frontier_limit=256);y=o.query(c.subject,('hypernym',),expected_pin=p);hx=f.read(s.subject,expected_pin=p,width=1024,mode='specific');hy=f.read(c.subject,expected_pin=p,width=1024,mode='specific')
        if set(t[-1] for t in x.paths)!={t for rr,t in p0.edges if rr==r}:continue
        # Materialize valid source-local shard to exercise the late stage even
        # where the normal prefix successfully qualifies at this lower degree.
        key=(s.subject,r,2);o._shards.setdefault(key,ShardedRelationRole(a,p0,r,buckets=2))
        oldz=dict(o._zones);olds=dict(o._shards);diag={k:z.diagnostic() for k,z in oldz.items()};hist=dict(o._source_history)
        with patch('experiments.knowledge_core_unification.orange_morphogenesis.typed_relation_composition.ShardedRelationRole',side_effect=RuntimeError('injected late stage failure')):
            try:o.replace_source(p1,expected_pin=p,expected_source=p0.digest())
            except RuntimeError:pass
            else:raise AssertionError('late failure must abort')
        assert o.pin()==p and o._sources[s.subject]==p0 and o._zones==oldz and o._shards==olds and o._source_history==hist and {k:z.diagnostic() for k,z in o._zones.items()}==diag and o.verify(x,expected_pin=p,frontier_limit=256)
        t0=time.perf_counter();q=o.replace_source(p1,expected_pin=p,expected_source=p0.digest());elapsed=time.perf_counter()-t0
        assert not o.verify(x,expected_pin=q,frontier_limit=256) and not f.verify(hx,expected_pin=q) and o.query(s.subject,(r,),expected_pin=p,frontier_limit=256) is None
        z=o.query(s.subject,(r,),expected_pin=q,frontier_limit=256);u=o.query(c.subject,('hypernym',),expected_pin=q);hz=f.read(s.subject,expected_pin=q,width=1024,mode='specific');hu=f.read(c.subject,expected_pin=q,width=1024,mode='specific')
        ref=owner(p1);rf=HierarchicalSourceField(ref,one_hop_limit=256);refx=ref.query(s.subject,(r,),expected_pin=ref.pin(),frontier_limit=256);rh=rf.read(s.subject,expected_pin=ref.pin(),width=1024,mode='specific')
        assert z.paths==refx.paths and z.status==refx.status and z.witnesses==refx.witnesses and np.array_equal(hz.field,rh.field) and hz.unresolved==rh.unresolved
        # Replayed old observations are not a fresh source revision.
        rejected=0
        for bad,ep,es in [(p0,q,p1.digest()),(p1,q,p1.digest()),(p0,p,p1.digest()),(p0,q,p0.digest())]:
            try:o.replace_source(bad,expected_pin=ep,expected_source=es)
            except ValueError:rejected+=1
        assert rejected==4
        results.append(dict(degree=n,role=r,old_paths=len(x.paths),new_paths=len(z.paths),oracle_exact=(set(t[-1] for t in z.paths)=={t for rr,t in p1.edges if rr==r}),fresh_reconstruction_exact=True,knowledge_field_changed=not np.array_equal(hx.field,hz.field),unrelated_witness_exact=(y.paths==u.paths and y.witnesses==u.witnesses),unrelated_field_exact=np.array_equal(hy.field,hu.field),failed_stage_unchanged=True,stale_rejections=rejected+2,seconds=elapsed,adds=len(set(p1.edges)-set(p0.edges)),removes=len(set(p0.edges)-set(p1.edges))))
        if len(results)>=8:break
    return dict(seed=seed,cases=results)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();ids,g,s=load(a.assets/'oewn'/'english-wordnet-2025-json.zip');panels=[]
    for seed in (339101,339111,339121):
        x=run(seed,ids,s);panels.append(x);print(seed,x,flush=True)
    a.out.write_text(json.dumps(dict(scope='controlled staged acquisition and revision of one existing subject using different subsets of actual source rows from same archive, no new independent source inference',source=OEWN_URL,archive_sha=OEWN_SHA,panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
