"""Actual canonical BPE source, certified angular shortlist vs full read."""
from pathlib import Path
import argparse,json
from time import perf_counter
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ..orange_morphogenesis.hmt_prefix_composer import HMTPrefixComposer,generation
from .benchmark_blue_hmt_roles import ASSETS,UD,triples,verify
from .nested_role_binding import NestedBinding
from .role_binding import RoleBinding
from .lazy_phase_source import CanonicalPhaseSource
from .lazy_candidate_read import stream_top
from .quantized_phase_read import AngularCode,certified_top
from .benchmark_blocked_relation_atlas import pin

def run(seed,assets,src):
    rng=np.random.default_rng(seed);vp=assets/"data/gpt2/vocab.json";mp=assets/"data/gpt2/merges.txt";verify(vp,ASSETS["vocab.json"]);verify(mp,ASSETS["merges.txt"])
    enc=CompositionalVSABPEEncoder(str(vp),str(mp),seed=seed);g0=generation(enc)
    actual=np.asarray(triples(assets/f"ud-{src}"/f"en_{src}-ud-test.conllu",UD[src],enc),dtype=int)
    tab,_=HMTPrefixComposer(enc).compile(tuple(range(enc.vocab_size)));B=tab.bins
    source=CanonicalPhaseSource(B,pin(g0),512);binder=NestedBinding.seeded(seed+20000,8);Q=[]
    for size in (2,8,16):
        for _ in range(24):
            t=actual[rng.choice(len(actual),size=size,replace=False)];j=int(rng.integers(size))
            if np.sum(np.all(t[:,:2]==t[j,:2],axis=1))!=1:continue
            z=source.rows(t);v=binder.bundle(z);Q.append(RoleBinding.real(binder.query(v,{0:z[j,0],1:z[j,1]},2)))
    Q=np.asarray(Q);codes={b:AngularCode(source,b)for b in (8,16)};rows=[]
    for w in (64,256,512):
        q=Q[:,:w];t=perf_counter();ref=stream_top(source,q,width=w,chunk=512,direct_prefix=True);base=perf_counter()-t
        for b,code in codes.items():
            timings=[];result=None
            for _ in range(2):
                t=perf_counter();a,s=certified_top(source,code,q,width=w,chunk=512);timings.append(perf_counter()-t)
                assert np.array_equal(a.unique,ref.unique)
                assert np.array_equal(a.winner[a.unique],ref.winner[ref.unique])
                result=dict(width=w,bits=b,count=len(q),source_bytes=source.memory_bytes,code_bytes=code.memory_bytes,exact_unique_parity=int(np.sum(a.unique==ref.unique)),score_delta=float(np.max(abs(a.score-ref.score))),margin_delta=float(np.max(abs(a.margin-ref.margin))),base_ms=base*1000,**s)
            result["certified_ms"]=float(np.median(timings)*1000);rows.append(result)
    return dict(seed=seed,corpus=src,rows=rows)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);rows=[]
    for s,src in zip((9601,9602,9603),("ewt","gum","pud")):
        q=run(s,a.assets,src);rows.append(q);print(q,flush=True)
        Path(__file__).with_name("A32_RESULTS.json").write_text(json.dumps(dict(scope="detached certified angular candidate shortlist, exact full-source ranking compare",rows=rows,complete=len(rows)==3),indent=2,sort_keys=True)+"\n")
