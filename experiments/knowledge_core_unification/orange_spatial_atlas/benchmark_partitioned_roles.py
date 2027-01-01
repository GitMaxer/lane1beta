"""A23 equal 256D payload: global nested vs four local conjunctive charts.

Route determined by two known role inputs only, not missing target. Hash
route requires exact supplied IDs; geometric route uses their bound phase.
"""
from pathlib import Path
import argparse,json
from hashlib import sha256
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ..orange_morphogenesis.hmt_prefix_composer import HMTPrefixComposer
from ..orange_morphogenesis.ordered_harmonic_binding import encode
from .benchmark_blue_hmt_roles import ASSETS,UD,triples,verify,unit,rank
from .role_binding import RoleBinding
from .nested_role_binding import NestedBinding

def route(pair,z,b,mode):
    if mode=="id":return int.from_bytes(sha256(np.asarray(pair,dtype="<u4").tobytes()).digest()[:2],"little")%4
    q=b.role(z[pair[0],:32],0)*b.role(z[pair[1],:32],1)
    return int(q[0].real>=0)+2*int(q[1].real>=0)

def run(seed,assets):
    rng=np.random.default_rng(seed);vp=assets/"data/gpt2/vocab.json";mp=assets/"data/gpt2/merges.txt";verify(vp,ASSETS["vocab.json"]);verify(mp,ASSETS["merges.txt"])
    enc=CompositionalVSABPEEncoder(str(vp),str(mp),seed=seed)
    corpus={src:triples(assets/f"ud-{src}"/f"en_{src}-ud-test.conllu",h,enc)for src,h in UD.items()}
    tab,_=HMTPrefixComposer(enc).compile(tuple(range(enc.vocab_size)));B=tab.bins
    H=encode(B,16).reshape(len(B),8,4,8).transpose(0,2,1,3).reshape(len(B),256)
    Z=H[:,::2]+1j*H[:,1::2];valid=np.all(abs(Z)>1e-12,axis=1);Z[valid]/=abs(Z[valid]);Z[~valid]=0;del H
    table=RoleBinding.real(Z).astype(np.float32);T64=unit(table[:,:64]);T256=unit(table)
    global_b=NestedBinding.seeded(seed+20000,4);b=global_b.bands[0];out={}
    for src,all_rows in corpus.items():
        rows=np.array([r for r in all_rows if np.all(valid[list(r)])],int);stats={}
        for size in (4,8,16,32):
            q={"global":[],"id":[],"geometry":[]};target=[];loads={"id":[],"geometry":[]};swaps={"id":[],"geometry":[]}
            for _ in range(48):
                t=rows[rng.choice(len(rows),size=size,replace=False)];i=int(rng.integers(size));pair=t[i,:2]
                if np.sum(np.all(t[:,:2]==pair,axis=1))!=1:continue
                target.append(t[i,2]);z=Z[t];C=global_b.bundle(z);v=global_b.query(C,{0:z[i,0],1:z[i,1]},2);q["global"].append(RoleBinding.real(v))
                for mode in ("id","geometry"):
                    rr=np.array([route(x[:2],Z,b,mode)for x in t]);j=rr[i];local=t[rr==j]
                    # 4 independent C64 banks; allocate fixed total 256D,
                    # including empty banks. Only selected one read.
                    C=b.bundle(Z[local,:32]);v=b.query(C,{0:Z[pair[0],:32],1:Z[pair[1],:32]},2)
                    q[mode].append(RoleBinding.real(v));loads[mode].append(len(local))
            target=np.asarray(target,dtype=int);stats[str(size)]={m:rank(unit(np.asarray(v)),T256 if m=="global"else T64,target)for m,v in q.items()}
            for m in loads:stats[str(size)][m]["mean_load"]=float(np.mean(loads[m]))
        out[src]=stats
    return dict(seed=seed,vocab=len(B),corpora=out)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);rows=[]
    for s in (8801,8802,8803):
        q=run(s,a.assets);rows.append(q);print(s,{src:{n:{m:v["top1"]for m,v in r.items()}for n,r in z.items()}for src,z in q["corpora"].items()},flush=True)
        Path(__file__).with_name("A23_RESULTS.json").write_text(json.dumps(dict(scope="same real canonical BPE and annotated relations, fixed total 256D per bank, route from known pair not target",rows=rows,complete=len(rows)==3),indent=2,sort_keys=True)+"\n")
