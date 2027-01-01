"""A31 width-local lazy source scoring without generating unused planes."""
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
from .benchmark_blocked_relation_atlas import pin

def run(seed,assets,src):
    rng=np.random.default_rng(seed);vp=assets/"data/gpt2/vocab.json";mp=assets/"data/gpt2/merges.txt";verify(vp,ASSETS["vocab.json"]);verify(mp,ASSETS["merges.txt"])
    enc=CompositionalVSABPEEncoder(str(vp),str(mp),seed=seed);g0=generation(enc)
    actual=np.asarray(triples(assets/f"ud-{src}"/f"en_{src}-ud-test.conllu",UD[src],enc),dtype=int)
    tab,_=HMTPrefixComposer(enc).compile(tuple(range(enc.vocab_size)));B=tab.bins
    source=CanonicalPhaseSource(B,pin(g0),512);binder=NestedBinding.seeded(seed+20000,8);Q=[]
    for _ in range(32):
        t=actual[rng.choice(len(actual),size=8,replace=False)];j=int(rng.integers(8))
        if np.sum(np.all(t[:,:2]==t[j,:2],axis=1))!=1:continue
        z=source.rows(t);v=binder.bundle(z);Q.append(RoleBinding.real(binder.query(v,{0:z[j,0],1:z[j,1]},2)))
    Q=np.asarray(Q);rows=[]
    for w in (64,256,512):
        q=Q[:,:w];times={False:[],True:[]};parity=0
        for rep in range(3):
            r={}
            for direct in rng.permutation([False,True]):
                flag=bool(direct);t=perf_counter();r[flag]=stream_top(source,q,width=w,chunk=512,direct_prefix=flag);times[flag].append(perf_counter()-t)
            a,b=r[False],r[True]
            assert np.array_equal(a.winner,b.winner)and np.array_equal(a.score,b.score)and np.array_equal(a.margin,b.margin)and np.array_equal(a.unique,b.unique);parity+=len(q)
        rows.append(dict(width=w,queries=len(q),parity=parity,full_ms=float(np.median(times[False])*1000),direct_ms=float(np.median(times[True])*1000),speedup=float(np.median(times[False])/np.median(times[True]))))
    return dict(seed=seed,corpus=src,rows=rows)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);rows=[]
    for s,src in zip((9501,9502,9503),("ewt","gum","pud")):
        q=run(s,a.assets,src);rows.append(q);print(q,flush=True)
        Path(__file__).with_name("A31_RESULTS.json").write_text(json.dumps(dict(scope="CPU exact lazy source prefix scoring, avoids unused harmonic rows",rows=rows,complete=len(rows)==3),indent=2,sort_keys=True)+"\n")
