"""A29 exact lazy canonical source vs full phase snapshot, actual BPE.

Benchmarks source storage and source-bank update latency only. Full-vocab
candidate scoring is a separate cost; no claimed native speedup.
"""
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
from .lazy_phase_source import CanonicalPhaseSource
from .benchmark_blocked_relation_atlas import pin

def run(seed,assets,src):
    rng=np.random.default_rng(seed);vp=assets/"data/gpt2/vocab.json";mp=assets/"data/gpt2/merges.txt";verify(vp,ASSETS["vocab.json"]);verify(mp,ASSETS["merges.txt"])
    enc=CompositionalVSABPEEncoder(str(vp),str(mp),seed=seed);g0=generation(enc)
    actual=triples(assets/f"ud-{src}"/f"en_{src}-ud-test.conllu",UD[src],enc)
    tab,_=HMTPrefixComposer(enc).compile(tuple(range(enc.vocab_size)));B=tab.bins
    H=encode(B,32).reshape(len(B),8,8,8).transpose(0,2,1,3).reshape(len(B),512)
    Z=H[:,::2]+1j*H[:,1::2];m=abs(Z);assert np.all(m>1e-12);Z/=m;del H,m
    dense=PhaseSource(Z,pin(g0));del Z;lazy=CanonicalPhaseSource(B,pin(g0),512)
    low=CanonicalPhaseSource(B,pin(g0),64);wide=CanonicalPhaseSource(B,pin(g0),256)
    checks=prefix=0
    for start in range(0,len(B),512):
        ids=np.arange(start,min(start+512,len(B)));a=lazy.rows(ids)
        assert np.array_equal(a,dense.rows(ids));checks+=a.size*2
        assert np.array_equal(a[:,:32],low.rows(ids))and np.array_equal(a[:,:128],wide.rows(ids));prefix+=len(ids)*(64+256)
    binder=NestedBinding.seeded(seed+20000,8);capacity=64;active={};ops=[]
    for slot in range(32):
        f=Fact(f"initial-{slot}",src,pin((seed,"init",slot)),actual[int(rng.integers(len(actual)))]);active[slot]=f;ops.append((slot,f))
    for step in range(48):
        slot=int(rng.integers(capacity));old=active.get(slot)
        if old is not None and step%4==0:f=None;del active[slot]
        else:
            f=Fact(old.identity if old else f"new-{step}",src,pin((seed,"update",step)),actual[int(rng.integers(len(actual)))]);active[slot]=f
        ops.append((slot,f))
    specs=[(mode,b)for mode in ("dense","lazy")for b in (1,4,16)]
    owners={s:SourceRelationAtlas(dense if s[0]=="dense"else lazy,binder,capacity,block_size=s[1],batched=True)for s in specs}
    leases={s:a.lease for s,a in owners.items()};times={s:[]for s in specs};roots=0
    for step,(slot,f)in enumerate(ops):
        for j in rng.permutation(len(specs)):
            s=specs[j];a=owners[s];t=perf_counter_ns();l,p=a.revise(leases[s],slot,f);dt=perf_counter_ns()-t;leases[s]=l
            if step>=32:times[s].append(dt)
        ref=owners["dense",1].geometry(leases["dense",1]);root=leases["dense",1].root
        for s in specs:
            assert np.array_equal(ref,owners[s].geometry(leases[s]))and leases[s].root==root;roots+=512
    assert all(a.verify_rebuild(leases[s])for s,a in owners.items())
    assert generation(enc)==g0
    return dict(seed=seed,corpus=src,vocab=len(B),exact_phase_coordinates=checks,exact_prefix_coordinates=prefix,exact_root_coordinates=roots,
        dense_bytes=dense.memory_bytes,lazy_bytes=lazy.memory_bytes,
        median_update_us={str(b):{m:float(np.median(times[m,b])/1000)for m in ("dense","lazy")}for b in (1,4,16)})

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);rows=[]
    for s,src in zip((9301,9302,9303),("ewt","gum","pud")):
        q=run(s,a.assets,src);rows.append(q);print(q,flush=True)
        Path(__file__).with_name("A29_RESULTS.json").write_text(json.dumps(dict(scope="actual canonical source table lazy exact phase view, CPU bank maintenance timing only",rows=rows,complete=len(rows)==3),indent=2,sort_keys=True)+"\n")
