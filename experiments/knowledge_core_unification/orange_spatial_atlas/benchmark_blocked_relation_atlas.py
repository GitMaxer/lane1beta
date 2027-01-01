"""A27 exact partial tree materialization over actual observed BPE facts."""
from pathlib import Path
import argparse,json
from hashlib import sha256
from time import perf_counter_ns
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ..orange_morphogenesis.hmt_prefix_composer import HMTPrefixComposer,generation
from ..orange_morphogenesis.ordered_harmonic_binding import encode
from .benchmark_blue_hmt_roles import ASSETS,UD,triples,verify
from .nested_role_binding import NestedBinding
from .source_relation_atlas import PhaseSource,Fact,SourceRelationAtlas

def pin(x):return sha256(repr(x).encode()).hexdigest()

def run(seed,assets,src):
    rng=np.random.default_rng(seed);vp=assets/"data/gpt2/vocab.json";mp=assets/"data/gpt2/merges.txt";verify(vp,ASSETS["vocab.json"]);verify(mp,ASSETS["merges.txt"])
    enc=CompositionalVSABPEEncoder(str(vp),str(mp),seed=seed);g0=generation(enc)
    actual=triples(assets/f"ud-{src}"/f"en_{src}-ud-test.conllu",UD[src],enc)
    tab,_=HMTPrefixComposer(enc).compile(tuple(range(enc.vocab_size)));B=tab.bins
    H=encode(B,32).reshape(len(B),8,8,8).transpose(0,2,1,3).reshape(len(B),512)
    Z=H[:,::2]+1j*H[:,1::2];m=abs(Z);assert np.all(m>1e-12);Z/=m;del H,m
    source=PhaseSource(Z,pin(g0));del Z;binder=NestedBinding.seeded(seed+20000,8)
    rows=[]
    for capacity in (16,64):
        blocks=sorted({1,4,16,capacity})
        owners={b:SourceRelationAtlas(source,binder,capacity,block_size=b)for b in blocks}
        leases={b:a.lease for b,a in owners.items()}
        active={};ops=[]
        for slot in range(capacity//2):
            f=Fact(f"initial-{slot}",src,pin((seed,capacity,"init",slot)),actual[int(rng.integers(len(actual)))]);active[slot]=f;ops.append((slot,f))
        for step in range(48):
            slot=int(rng.integers(capacity));old=active.get(slot)
            if old is not None and step%4==0:f=None;del active[slot]
            else:
                f=Fact(old.identity if old else f"new-{step}",src,pin((seed,capacity,"update",step)),actual[int(rng.integers(len(actual)))]);active[slot]=f
            ops.append((slot,f))
        time={b:[]for b in blocks};nodes={b:[]for b in blocks};contrib={b:[]for b in blocks}
        comparisons=rebuilds=0
        for step,(slot,f)in enumerate(ops):
            for b in rng.permutation(blocks):
                a=owners[int(b)];t=perf_counter_ns();l,p=a.revise(leases[int(b)],slot,f);elapsed=perf_counter_ns()-t;leases[int(b)]=l
                if step>=capacity//2:time[int(b)].append(elapsed);nodes[int(b)].append(p.updated_nodes);contrib[int(b)].append(p.computed_contributions)
            ref=owners[1].geometry(leases[1]);root=leases[1].root
            for b in blocks:
                assert np.array_equal(owners[b].geometry(leases[b]),ref)and leases[b].root==root;comparisons+=512
                if step%12==0 or step==len(ops)-1:assert owners[b].verify_rebuild(leases[b]);rebuilds+=1
        rows.append(dict(capacity=capacity,updates=48,exact_coordinate_comparisons=comparisons,exact_rebuilds=rebuilds,
            shared_phase_table_bytes=source.table.nbytes,
            blocks={str(b):dict(geometry_bytes=owners[b].geometry_bytes,
                median_update_us=float(np.median(time[b])/1000),mean_updated_nodes=float(np.mean(nodes[b])),
                mean_computed_contributions=float(np.mean(contrib[b])))for b in blocks}))
    assert generation(enc)==g0
    return dict(seed=seed,corpus=src,rows=rows)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);rows=[]
    for seed,src in zip((9101,9102,9103),("ewt","gum","pud")):
        q=run(seed,a.assets,src);rows.append(q);print(seed,q["rows"],flush=True)
        Path(__file__).with_name("A27_RESULTS.json").write_text(json.dumps(dict(scope="actual BPE/UD source update fixture, fixed canonical binary sums, CPU component timing only",rows=rows,complete=len(rows)==3),indent=2,sort_keys=True)+"\n")
