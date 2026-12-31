"""M317 source-current hierarchy with one-hop cardinality bound and shards.
Same atlas and root set including M313's difficult observed degree73 node;
compare original split fallback and lazy 2/4/8 role shards. Actual source
correction and current oracle, no unqualified target fill.
"""
import argparse,json,time
from pathlib import Path
from collections import Counter
import numpy as np
from .benchmark_oewn_relation_composition import load
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL,REL
from .benchmark_hierarchical_source_field import reference
from .typed_semantic_microzone import RelationAtlas
from .typed_relation_composition import TypedRelationComposition
from .hierarchical_source_field import HierarchicalSourceField

def run(seed,ids,graph,sources):
    atlas=RelationAtlas(ids,REL,seed,1024);rng=np.random.default_rng(seed+316000);worst='02150471-a';chosen=[worst] if worst in graph else [];v=sorted(sid for sid,rs in graph.items() if len(rs)>=25 and sid!=worst);chosen.extend(v[i] for i in rng.permutation(len(v))[:15]);deg=Counter(t for sid,r in graph.items() for role,t in r if role=='hypernym');spec=[('multi',256),('specific',1024)];arms={};owners={};saved={}
    for mode in ('ordinary','sharded','sharded_singlehop256'):
        o=TypedRelationComposition(atlas,sources,split_fallback=True,prepared_prefix=True,shard_fallback=mode!='ordinary');f=HierarchicalSourceField(o,one_hop_limit=256 if mode=='sharded_singlehop256' else 64);p=o.pin();t=time.perf_counter();rs={};stats=[]
        for sid in chosen:
            for k,w in spec:
                x=f.read(sid,expected_pin=p,width=w,mode=k);assert x is not None and f.verify(x,expected_pin=p);y=reference(atlas,graph,sid,k,w,deg);rs[sid,k]=x;sh=sum(v.candidate.layout=='role-shards' for q in x.evidence for _,v in q.witnesses);stats.append(dict(subject=str(sid),degree=len(graph[sid]),mode=k,exact=np.array_equal(x.field,y),partial=bool(x.unresolved),max_error=float(np.max(abs(x.field-y))),shard_witnesses=sh))
        arms[mode]=dict(seconds=time.perf_counter()-t,rows=stats);owners[mode]=(o,f);saved[mode]=rs
    # Real target from problematic high-degree role. Preserve unrelated
    # source-local shard proof and independent field geometry when possible.
    sub=chosen[0];role='similar' if any(r=='similar' for r,t in graph[sub]) else next(iter(graph[sub]))[0];dest=sorted(t for r,t in graph[sub] if r==role)[0];src=next(s for s in sources if s.subject==sub);mut=graph.copy();mut[sub]=graph[sub]-{(role,dest)};deg2=deg.copy()
    if role=='hypernym':deg2[dest]-=1
    o,f=owners['sharded_singlehop256'];old=o.pin();new=o.revoke(sub,role,dest,expected_pin=old,expected_source=src.digest());same=changed=stale=exact=0;bad=[]
    for (sid,k),x in saved['sharded_singlehop256'].items():
        assert not f.verify(x,expected_pin=new) and f.read(sid,expected_pin=old,width=x.width,mode=k) is None;stale+=1;y=f.read(sid,expected_pin=new,width=x.width,mode=k);ref=reference(atlas,mut,sid,k,x.width,deg2);exact+=int(np.array_equal(y.field,ref));same+=int(np.array_equal(x.field,y.field));changed+=int(not np.array_equal(x.field,y.field));
        if not np.array_equal(y.field,ref):bad.append(dict(subject=str(sid),mode=k,partial=bool(y.unresolved)))
    return dict(seed=seed,roots=len(chosen),arms=arms,withdrawal=dict(stale=stale,unchanged=same,changed=changed,updated_exact=exact,discrepancies=bad))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();ids,g,s=load(a.assets/'oewn'/'english-wordnet-2025-json.zip');panels=[]
    for seed in (316101,316111,316121):
        x=run(seed,ids,g,s);panels.append(x);print(seed,{m:(sum(r['exact'] for r in v['rows']),sum(r['shard_witnesses'] for r in v['rows']),v['seconds']) for m,v in x['arms'].items()},x['withdrawal'],flush=True)
    a.out.write_text(json.dumps(dict(scope='high degree hierarchy with full-atlas shards and explicit single-hop cardinality256, multi-hop64 cap unchanged, actual source retraction',source=OEWN_URL,archive_sha=OEWN_SHA,synsets=len(ids),panels=panels,complete=True),indent=2,sort_keys=True)+'\n')
