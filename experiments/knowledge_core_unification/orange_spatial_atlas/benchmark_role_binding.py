"""A20 actual UD triples, equal 64D superposition and conditional cleanup."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from ziwago.core.sdr import CompositionalVSABPEEncoder
from ziwago.core import harmonic_microzones as h
from ..orange_morphogenesis.hmt_prefix_composer import HMTPrefixComposer,generation
from .benchmark_blue_hmt_roles import ASSETS,UD,blue_module,triples,verify,unit,rank
from .role_binding import RoleBinding,phases

def run(seed,assets,blue):
    rng=np.random.default_rng(seed);vp=assets/"data/gpt2/vocab.json";mp=assets/"data/gpt2/merges.txt";verify(vp,ASSETS["vocab.json"]);verify(mp,ASSETS["merges.txt"])
    enc=CompositionalVSABPEEncoder(str(vp),str(mp),seed=seed);pin=generation(enc)
    corpus={src:triples(assets/f"ud-{src}"/f"en_{src}-ud-test.conllu",sha,enc)for src,sha in UD.items()}
    tab,_=HMTPrefixComposer(enc).compile(tuple(range(enc.vocab_size)));V=unit(h.encode(tab.bins,dtype=np.float64).reshape(-1,64))
    mag=abs(V[:,::2]+1j*V[:,1::2]);valid=np.all(mag>1e-12,axis=1)
    # No silently fabricated phase: rows with missing plane refused for
    # phase encoding, all-vocabulary score uses explicit zero candidate.
    Z=np.zeros((len(V),32),complex);Z[valid]=phases(V[valid])
    real=unit(RoleBinding.real(Z));binder=RoleBinding.seeded(seed+20000);geo=blue.Geometry(seed+10000)
    perms=[rng.permutation(64)for _ in range(3)];bip=np.where(V>=0,1.,-1.);bip_table=unit(bip)
    blue_table=[unit(V@p)for p in geo.proj]
    out={}
    for src,all_rows in corpus.items():
        rows=np.array([r for r in all_rows if np.all(valid[list(r)])],int);stats={}
        for size in (1,2,4,8,16):
            qs={k:[]for k in ("phase","bipolar","blue_additive","hmt_additive")};targets=[];swaps=[];ambiguous=0
            for b in range(64):
                t=rows[rng.choice(len(rows),size=size,replace=False)];i=int(rng.integers(size));j=2
                if np.sum(np.all(t[:,:2]==t[i,:2],axis=1))!=1:
                    ambiguous+=1;continue
                targets.append(t[i,j])
                z=Z[t];C=binder.bundle(z);q=binder.query(C,{0:z[i,0],1:z[i,1]},2);qs["phase"].append(RoleBinding.real(q))
                code=np.prod(np.stack([bip[t[:,k]][:,perms[k]]for k in range(3)]),axis=0).sum(0)
                p=code*bip[t[i,0]][perms[0]]*bip[t[i,1]][perms[1]];u=np.empty(64);u[perms[2]]=p;qs["bipolar"].append(u)
                c=np.stack([geo.frame(V[r],"factorized").h for r in t]).sum(0)
                qs["blue_additive"].append(c[48:])
                c2=np.stack([geo.frame(V[r],"embedded").h for r in t]).sum(0)
                qs["hmt_additive"].append(h.rotate(c2.reshape(8,8),-geo.shifts[2]).reshape(64))
                if size>=2 and len(set(t[:2,2]))==2 and not np.array_equal(t[0,:2],t[1,:2]):
                    s=t.copy();s[:2,2]=s[[1,0],2]
                    pp=binder.bundle(Z[s])
                    old=np.stack([geo.frame(V[r],"factorized").h for r in s]).sum(0)
                    swaps.append((np.linalg.norm(C-pp)>1e-10,np.linalg.norm(c-old)>1e-10))
            target=np.asarray(targets)
            stats[str(size)]=dict(ambiguous_refused=ambiguous,
                phase=rank(unit(np.asarray(qs["phase"])),real,target),
                bipolar=rank(unit(np.asarray(qs["bipolar"])),bip_table,target),
                blue_additive=rank(unit(np.asarray(qs["blue_additive"])),blue_table[2],target),
                hmt_additive=rank(unit(np.asarray(qs["hmt_additive"])),V,target),
                checked_swaps=len(swaps),phase_swap_separation=sum(int(x[0])for x in swaps),
                blue_swap_separation=sum(int(x[1])for x in swaps))
        out[src]=dict(available=len(all_rows),phase_valid=len(rows),sizes=stats)
    assert generation(enc)==pin
    return dict(seed=seed,vocab=len(V),phase_valid_vocab=int(valid.sum()),corpora=out)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--blue",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);m=blue_module(a.blue);rows=[]
    for seed in (8501,8502,8503):
        q=run(seed,a.assets,m);rows.append(q);print(seed,{s:{n:(v["phase"]["top1"],v["bipolar"]["top1"],v["blue_additive"]["top1"])for n,v in z["sizes"].items()}for s,z in q["corpora"].items()},flush=True)
        Path(__file__).with_name("A20_RESULTS.json").write_text(json.dumps(dict(scope="actual UD annotated triples; conditional source cleanup not learned syntax or native speech",rows=rows,complete=len(rows)==3),indent=2,sort_keys=True)+"\n")
