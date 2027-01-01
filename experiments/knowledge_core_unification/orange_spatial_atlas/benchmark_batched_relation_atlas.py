from pathlib import Path
import argparse,json
from time import perf_counter_ns
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ..orange_morphogenesis.hmt_prefix_composer import HMTPrefixComposer,generation
from ..orange_morphogenesis.ordered_harmonic_binding import encode
from .benchmark_blue_hmt_roles import ASSETS,UD,triples,verify
from .nested_role_binding import NestedBinding
from .source_relation_atlas import PhaseSource,Fact,SourceRelationAtlas
from .benchmark_blocked_relation_atlas import pin

def run(seed,assets,src):
    rng=np.random.default_rng(seed);vp=assets/"data/gpt2/vocab.json";mp=assets/"data/gpt2/merges.txt";verify(vp,ASSETS["vocab.json"]);verify(mp,ASSETS["merges.txt"])
    enc=CompositionalVSABPEEncoder(str(vp),str(mp),seed=seed);g0=generation(enc)
    actual=triples(assets/f"ud-{src}"/f"en_{src}-ud-test.conllu",UD[src],enc)
    tab,_=HMTPrefixComposer(enc).compile(tuple(range(enc.vocab_size)));B=tab.bins
    H=encode(B,32).reshape(len(B),8,8,8).transpose(0,2,1,3).reshape(len(B),512)
    Z=H[:,::2]+1j*H[:,1::2];m=abs(Z);assert np.all(m>1e-12);Z/=m;del H,m
    source=PhaseSource(Z,pin(g0));del Z;binder=NestedBinding.seeded(seed+20000,8)
    capacity=64;active={};ops=[]
    for slot in range(32):
        f=Fact(f"initial-{slot}",src,pin((seed,"init",slot)),actual[int(rng.integers(len(actual)))]);active[slot]=f;ops.append((slot,f))
    for step in range(64):
        slot=int(rng.integers(capacity));old=active.get(slot)
        if old is not None and step%4==0:f=None;del active[slot]
        else:
            f=Fact(old.identity if old else f"new-{step}",src,pin((seed,"update",step)),actual[int(rng.integers(len(actual)))]);active[slot]=f
        ops.append((slot,f))
    specs=[(b,m)for b in (1,4,16,64)for m in (False,True)];owners={s:SourceRelationAtlas(source,binder,64,block_size=s[0],batched=s[1])for s in specs}
    leases={s:a.lease for s,a in owners.items()};times={s:[]for s in specs};checks=0
    for step,(slot,f)in enumerate(ops):
        for j in rng.permutation(len(specs)):
            s=specs[j];a=owners[s];t=perf_counter_ns();l,p=a.revise(leases[s],slot,f);dt=perf_counter_ns()-t;leases[s]=l
            if step>=32:times[s].append(dt)
        ref=owners[1,False].geometry(leases[1,False])
        for s in specs:
            assert np.array_equal(ref,owners[s].geometry(leases[s]))and leases[s].root==leases[1,False].root;checks+=512
    assert all(a.verify_rebuild(leases[s])for s,a in owners.items())
    return dict(seed=seed,corpus=src,checks=checks,updates=64,rows={str(b):dict(scalar_us=float(np.median(times[b,False])/1000),batch_us=float(np.median(times[b,True])/1000),speedup=float(np.median(times[b,False])/np.median(times[b,True])),geometry_bytes=owners[b,True].geometry_bytes)for b in (1,4,16,64)})

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);rows=[]
    for s,src in zip((9201,9202,9203),("ewt","gum","pud")):
        q=run(s,a.assets,src);rows.append(q);print(q,flush=True)
        Path(__file__).with_name("A28_RESULTS.json").write_text(json.dumps(dict(scope="CPU exact component batch update, same source and fixed tree",rows=rows,complete=len(rows)==3),indent=2,sort_keys=True)+"\n")
