"""Full-vocabulary stream vs resident table, actual BPE source queries."""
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
from .lazy_candidate_read import stream_top,dense_top
from .benchmark_blocked_relation_atlas import pin

def run(seed,assets,src):
    rng=np.random.default_rng(seed);vp=assets/"data/gpt2/vocab.json";mp=assets/"data/gpt2/merges.txt";verify(vp,ASSETS["vocab.json"]);verify(mp,ASSETS["merges.txt"])
    enc=CompositionalVSABPEEncoder(str(vp),str(mp),seed=seed);g0=generation(enc)
    actual=np.asarray(triples(assets/f"ud-{src}"/f"en_{src}-ud-test.conllu",UD[src],enc),dtype=int)
    tab,_=HMTPrefixComposer(enc).compile(tuple(range(enc.vocab_size)));B=tab.bins
    source=CanonicalPhaseSource(B,pin(g0),512);binder=NestedBinding.seeded(seed+20000,8)
    Q=[];targets=[]
    for _ in range(32):
        t=actual[rng.choice(len(actual),size=8,replace=False)];j=int(rng.integers(8))
        if np.sum(np.all(t[:,:2]==t[j,:2],axis=1))!=1:continue
        z=source.rows(t);v=binder.bundle(z);Q.append(RoleBinding.real(binder.query(v,{0:z[j,0],1:z[j,1]},2)));targets.append(t[j,2])
    Q=np.asarray(Q);targets=np.asarray(targets)
    # Construct resident comparison outside timed reads, same lazy source
    # row calculation as stream. It is not retained by lazy reader.
    table=np.concatenate([RoleBinding.real(source.rows(np.arange(i,min(i+1024,len(B))))).astype(np.float32)for i in range(0,len(B),1024)])
    rows=[]
    for w in (64,256,512):
        q=Q[:,:w];T=table[:,:w];r0=dense_top(T,q)
        t=perf_counter();r=dense_top(T,q);dense=perf_counter()-t
        for c in (512,2048):
            t=perf_counter();s=stream_top(source,q,width=w,chunk=c);elapsed=perf_counter()-t
            assert np.array_equal(r0.unique,s.unique)
            assert np.array_equal(r0.winner[r0.unique],s.winner[s.unique])
            rows.append(dict(width=w,chunk=c,queries=len(q),correct=int(np.sum((s.winner==targets)&s.unique)),
                dense_ms=dense*1000,stream_ms=elapsed*1000,score_delta=float(np.max(abs(r.score-s.score))),
                margin_delta=float(np.max(abs(r.margin-s.margin))),unique_parity=int(np.sum(r0.unique==s.unique)),
                dense_table_bytes=int(T.nbytes),stream_candidate_block_fp32_bytes=c*w*4,
                stream_source_bytes=source.memory_bytes))
    assert generation(enc)==g0
    return dict(seed=seed,corpus=src,vocab=len(B),rows=rows)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);rows=[]
    for s,src in zip((9401,9402,9403),("ewt","gum","pud")):
        q=run(s,a.assets,src);rows.append(q);print(q,flush=True)
        Path(__file__).with_name("A30_RESULTS.json").write_text(json.dumps(dict(scope="CPU full-vocabulary detached candidate scoring, bounded streaming vs resident",rows=rows,complete=len(rows)==3),indent=2,sort_keys=True)+"\n")
