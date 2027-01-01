"""Supplemental held mixed-density page world, frozen v2 cost model."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.bound_world import record
from ..purple_compact_sole_jan01.carrier import CodecPolicy
from ..purple_compact_sole_jan01.gate import CompactGate
from . import benchmark as bench
from .decoder import CostModel

def make(seed,n):
    rng=np.random.default_rng(seed);ids=[f'datum-{i:04}'for i in range(n)]
    b=KnowledgeBody('issued-heterogeneous',ids+['duplicate','spare','sensor'],{'sense':('agent','patient')},deep_limit=4096)
    states={};places={};receipts={}
    for i,w in enumerate(ids):
        pattern=((1,1,2,2,3,4),(1,3,7,9,13,16),(8,16,24,40,56,64))[(i//6)%3]
        mask=pattern[i%6];indices=rng.choice(64,mask,replace=False)
        state={int(j):tuple(map(float,rng.dirichlet(np.ones(3)))) if i%2 else tuple(map(float,np.eye(3)[i%3])) for j in indices}
        place=('lab',f'context-{i//6}',7);states[w]=state;places[w]=place;receipts[w]=record(b,'obs-'+w,w,state,place=place)
    w='duplicate';states[w]=dict(states[ids[0]]);places[w]=places[ids[0]];receipts[w]=record(b,'obs-'+w,w,states[w],place=places[w])
    return b,states,places,receipts

def build_hetero(seed,n,regime):
    b,states,places,receipts=make(seed,n);fb,fs,fp,fr=make(seed,n)
    cb=n*4096+65536
    compact,cm=bench.timed(lambda:CompactGate(b,CodecPolicy(('sense',),seed,'compact','context',cb,1<<20,128<<10),2**30))
    flat,fm=bench.timed(lambda:CompactGate(fb,CodecPolicy(('sense',),seed,'flat','direct',cb,0,0),2**30))
    cap=max(compact.allocation()['combined'],flat.allocation()['combined'])*5//4+4096;compact.combined_budget=flat.combined_budget=cap
    return compact,flat,states,places,receipts,fr,dict(compact_build_ms=cm,flat_build_ms=fm,cap=cap)

if __name__=='__main__':
    raw=bench.MODE_PATH.read_bytes();model=CostModel.parse(json.loads(raw));h=sha256(raw).hexdigest()
    # Local benchmark dependency injection only; no shared source gate or
    # decoder policy modified. New source density mix is independent held.
    bench.build_gates=build_hetero
    result=bench.run(22049,48,'heterogeneous',model,h)
    Path(__file__).with_name('heterogeneous_results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
