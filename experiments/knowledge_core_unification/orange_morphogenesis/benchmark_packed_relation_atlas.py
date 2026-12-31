"""M338 exact opt-in bipolar atlas packing (no semantic layout or proof change).
Real OEWN corpus, full-vocabulary equal scores at all tested prefixes,
prepared/sharded path receipts, hierarchy fields, and source-local retraction.
Separate processes measure peak RSS of dense/packed keys with same workload.
"""
import argparse,json,resource,time
from pathlib import Path
from hashlib import sha256
import numpy as np
from .benchmark_oewn_relation_composition import load
from .benchmark_oewn_hdc_semantic import OEWN_SHA,OEWN_URL,REL
from .typed_semantic_microzone import RelationAtlas
from .typed_relation_composition import TypedRelationComposition
from .hierarchical_source_field import HierarchicalSourceField
from .corpus_context_bank import _digest_array

def run(seed,ids,graph,sources,packed,width,packed_popcount=False):
    rng=np.random.default_rng(seed+338000);t=time.perf_counter();a=RelationAtlas(ids,REL,seed,width,packed=packed,packed_popcount=packed_popcount);build=time.perf_counter()-t
    choices=sorted(s for s,rs in graph.items() if len(rs)>=25);high=[choices[i] for i in rng.permutation(len(choices))[:8]]
    low=sorted(s for s,rs in graph.items() if any(r=='hypernym' for r,_ in rs) and len(rs)<=3);low=[low[i] for i in rng.permutation(len(low))[:8]]
    o=TypedRelationComposition(a,sources,widths=(256,512,1024) if width==1024 else (256,512,1024,width),split_fallback=True,prepared_prefix=True,shard_fallback=True);f=HierarchicalSourceField(o,one_hop_limit=256);p=o.pin()
    rows=[];t=time.perf_counter()
    for sid in high+low:
        role=sorted(graph[sid])[0][0];z=o._zone(sid,'split');m=z._memory[role]
        for w in (255,256,512,1024,width):
            scores=a.scores(m,role,w);rows.append((sid,role,w,_digest_array(scores)))
    score_seconds=time.perf_counter()-t
    t=time.perf_counter();proof=[];saved=[]
    for sid in high+low:
        for mode,w in [('multi',256),('specific',1024)]:
            x=f.read(sid,expected_pin=p,width=w,mode=mode);assert f.verify(x,expected_pin=p);saved.append(x);proof.append((sid,mode,x.field_pin,sha256(repr(x.evidence).encode()).hexdigest(),x.unresolved))
    field_seconds=time.perf_counter()-t
    sid=high[0];role,dest=sorted(graph[sid])[0];src=next(s for s in sources if s.subject==sid);q=o.revoke(sid,role,dest,expected_pin=p,expected_source=src.digest())
    post=[]
    for x in saved:
        assert not f.verify(x,expected_pin=q) and f.read(x.root,expected_pin=p,width=x.width,mode=x.mode) is None
        y=f.read(x.root,expected_pin=q,width=x.width,mode=x.mode);assert f.verify(y,expected_pin=q)
        post.append((y.root,y.mode,y.field_pin,sha256(repr(y.evidence).encode()).hexdigest(),y.unresolved))
    return dict(seed=seed,width=width,packed=packed,packed_popcount=packed_popcount,atlas_pin=a.pin,owner_pin=p,next_pin=q,keys_bytes=a.key_storage_bytes,score_rows=rows,field_proof=proof,post_proof=post,build_seconds=build,score_seconds=score_seconds,field_seconds=field_seconds,rss_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--width',type=int,default=1024);p.add_argument('--packed',action='store_true');p.add_argument('--popcount',action='store_true');a=p.parse_args();ids,g,s=load(a.assets/'oewn'/'english-wordnet-2025-json.zip');x=run(a.seed,ids,g,s,a.packed,a.width,a.popcount);a.out.write_text(json.dumps(dict(source=OEWN_URL,archive_sha=OEWN_SHA,complete=True,synsets=len(ids),panel=x),indent=2,sort_keys=True)+'\n');print({k:v for k,v in x.items() if k not in ('score_rows','field_proof','post_proof')},flush=True)
